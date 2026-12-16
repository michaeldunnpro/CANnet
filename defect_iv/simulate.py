"""Synthetic C-AFM bias sweeps with known mechanism, drift, streaks, clipping, rings and in-gap states.

A sweep is a ``list[defect_iv.io.Scan]`` exactly like ``io.load_dataset`` returns (dataset id
>= 100, ``file = "SIM_<case>_<k>"``, ``note = ""``), plus a ``SimTruth`` with every true
parameter. ``current_nA`` holds the **raw** signed current:

    I_raw = S(V) + sum_k contrast_k(V, r_k) + offset + noise,   then clipped at +-clip_nA

* ``S(V)``: smooth surface I-V (nA, analysis frame = raw minus the adopted offset, which the
  contract sets to 0), non-monotonic-capable. The default is a smoothing spline through the
  Dataset 1 surface table measured in Step 0 (``default_surface_iv``).
* ``offset``: instrument offset added after the mechanisms; 0 by default (contract frame).
* ``contrast_k``: defect k with mechanism ``model`` (see ``defect_iv.models``) and radial
  parameter profiles T(r) = 1 + (T - 1) g(r), dV(r) = dV g(r), alpha(r) = 1 + (alpha - 1) g(r),
  g = exp(-r^2 / 2 sigma^2); optional ring (active at chosen biases) and optional in-gap feature
  (extra core current over a bias window).
* Drift: every defect centre moves with *acquisition time* (linear + quadratic + random walk),
  applied per row through the down/up row timing, so scans are distorted as in real data.
* Noise: pixel noise and per-row streaks, both with std a + b |I|. Pixel noise is blue (MA(1))
  at the current floor and red along the fast axis (AR(1)) at high current, as measured in
  Dataset 1; row streaks are AR(1) between rows, shared between trace and retrace, with bursts.

Run ``python -m defect_iv.simulate`` for preview figures in ``results/sim/``.
"""

from __future__ import annotations

import argparse
import functools
import csv
import json
import math
import warnings
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from . import io
from . import models as mdl

REPO = io.REPO
OUT_DIR = REPO / "results" / "sim"
AUDIT_DIR = REPO / "results" / "audit"
BACKGROUND_DIR = REPO / "synthetic_output" / "library" / "backgrounds"

# Dataset 1 surface level measured in Step 0 by this module's author: mean of the pixels more
# than 10 nm from both defects, averaged over both repeats and trace/retrace (raw, offset in).
# Columns: bias_V, I_raw_nA, spread_nA (max - min over the 4 values).
DATASET1_SURFACE_RAW = (
    (-2.0, -0.05989, 0.0004), (-1.9, -0.05645, 0.0002), (-1.8, -0.05510, 0.0001),
    (-1.7, -0.05362, 0.0006), (-1.6, -0.05300, 0.0006), (-1.5, -0.05252, 0.0007),
    (-1.4, -0.05254, 0.0001), (-1.3, -0.05170, 0.0001), (-1.2, -0.05145, 0.0002),
    (-1.1, -0.05127, 0.0002), (-1.0, -0.05082, 0.0002), (-0.9, -0.05034, 0.0002),
    (-0.8, -0.04940, 0.0005), (-0.7, -0.04885, 0.0007), (-0.6, -0.04844, 0.0002),
    (-0.5, -0.04702, 0.0011), (-0.4, -0.04374, 0.0004), (-0.3, -0.03493, 0.0018),
    (-0.2, -0.02608, 0.0001), (-0.1, -0.02277, 0.0000), (0.0, -0.02079, 0.0001),
    (0.1, -0.01703, 0.0010), (0.2, -0.01128, 0.0001), (0.3, -0.00556, 0.0010),
    (0.4, 0.00774, 0.0060), (0.5, 0.01988, 0.0196), (0.6, 0.11564, 0.0114),
    (0.7, 0.18709, 0.0054), (0.8, 0.38985, 0.1349), (0.9, 0.48454, 0.0250),
    (1.0, 0.77292, 0.0698), (1.1, 1.17052, 0.0227), (1.2, 1.66240, 0.0345),
    (1.3, 2.87484, 0.3294), (1.4, 3.52033, 0.0225), (1.5, 3.50188, 1.0525),
    (1.6, 4.17698, 0.4710), (1.7, 4.92648, 0.1036), (1.8, 6.76961, 0.4160),
    (1.9, 7.76826, 0.7138), (2.0, 6.19658, 0.0339),
)
# Zero-bias current measured in Step 0 (about -0.0205 nA in all datasets). The contract's
# adopted offset is 0 (user decision 2026-12-16: no offset correction), so by default the
# simulator works in the same frame as the analysis: S is the raw table and offset_nA = 0.
MEASURED_ZERO_BIAS_NA = -0.0205
DEFAULT_OFFSET_NA = 0.0


# --------------------------------------------------------------------------
# Surface I-V
# --------------------------------------------------------------------------

class SurfaceIV:
    """Smooth surface I-V: callable, biases (V) -> signed current (nA, analysis frame).

    Fitted as a cubic smoothing spline of y = asinh(I / I0) against V, so the tiny negative
    branch and the large positive branch are smoothed on comparable scales. Monotonicity is
    not imposed. Outside the tabulated range y continues linearly with the secant slope of
    the last ``extrap_window_V`` (exponential growth of |I|, never decreasing); ``v_range``
    tells callers where S is measured, and nothing beyond it should be fitted.

    err_nA: per-point 1-sigma; None gives an interpolating spline. lam: smoothing parameter
    of ``scipy.interpolate.make_smoothing_spline`` (None = generalised cross-validation).
    """

    def __init__(self, bias_V, I_nA, err_nA=None, *, lam=None, I0_nA=0.01, source="",
                 extrap_window_V=0.5):
        from scipy.interpolate import CubicSpline, make_smoothing_spline
        V = np.asarray(bias_V, float)
        I = np.asarray(I_nA, float)
        o = np.argsort(V)
        V, I = V[o], I[o]
        if len(V) < 4 or np.any(np.diff(V) <= 0):
            raise ValueError("SurfaceIV needs >= 4 distinct biases")
        self.bias_V, self.I_nA, self.I0_nA, self.source = V, I, float(I0_nA), source
        y = np.arcsinh(I / self.I0_nA)
        if err_nA is None:
            self.err_nA = None
            self._spl = CubicSpline(V, y, bc_type="natural")
        else:
            e = np.asarray(err_nA, float)[o]
            e = np.where(np.isfinite(e) & (e > 0), e, np.nanmax(e[e > 0]) if np.any(e > 0) else 1.0)
            self.err_nA = e
            ey = e / np.sqrt(self.I0_nA ** 2 + I ** 2)
            self._spl = make_smoothing_spline(V, y, w=1.0 / ey ** 2, lam=lam)
        self.v_range = (float(V[0]), float(V[-1]))
        lo, hi = self.v_range
        h = min(extrap_window_V, 0.5 * (hi - lo))
        # end slopes for extrapolation: secant over the last extrap_window_V (robust to a
        # wiggle at the very end), never pointing back towards zero current
        self._slope_lo = max(0.0, float(self._spl(lo + h) - self._spl(lo)) / h)
        self._slope_hi = max(0.0, float(self._spl(hi) - self._spl(hi - h)) / h)

    def _y(self, V):
        lo, hi = self.v_range
        Vc = np.clip(V, lo, hi)
        y = np.asarray(self._spl(Vc), float)
        y = np.where(V < lo, y + self._slope_lo * (V - lo), y)
        return np.where(V > hi, y + self._slope_hi * (V - hi), y)

    def __call__(self, V):
        V = np.asarray(V, float)
        return self.I0_nA * np.sinh(self._y(V))

    def __repr__(self):
        return f"SurfaceIV({self.source or 'table'}, {len(self.bias_V)} points, {self.v_range} V)"


@functools.lru_cache(maxsize=8)
def default_surface_iv(offset_nA: float = DEFAULT_OFFSET_NA) -> SurfaceIV:
    """S(V) matching Dataset 1: the Step-0 surface table minus ``offset_nA``.

    Default (offset_nA = 0, the contract's adopted offset): raw current, S(-2) = -0.060,
    S(-1) = -0.051, S(-0.3) = -0.035, S(0) = -0.021, S(+0.5) = +0.033, S(+1) = +0.77,
    S(+1.5) = +3.6, S(+2) = +6.3 nA. With offset_nA = MEASURED_ZERO_BIAS_NA (-0.0205) the
    zero-bias current is removed (S(0) = 0, negative plateau ~ -0.03 nA): use that, together
    with SimConfig(offset_nA=-0.0205), to simulate a genuine instrument offset that the
    analysis does not correct. The positive branch rectifies strongly in both frames.
    """
    V, I, spread = (np.array(c) for c in zip(*DATASET1_SURFACE_RAW))
    # GUESS: point error = repeat spread or a noise floor, evaluated on the zero-bias-corrected
    # magnitude so that the smoothing is the same whatever offset_nA is
    err = np.maximum(spread / 2, 0.0007 + 0.08 * np.abs(I - MEASURED_ZERO_BIAS_NA))
    return SurfaceIV(V, I - offset_nA, err, lam=3e-3,
                     source=f"Dataset 1 Step-0 table - ({offset_nA:+.4f} nA)")


def surface_iv_from_table(rows, *, lam=None, channel=None) -> SurfaceIV:
    """S(V) from the auditor's surface table (rows as dicts, or a path to the CSV).

    Uses ``bias_V`` and ``I_surface_nA`` (minus the adopted offset, which is 0: raw), weighted by ``I_surface_err_tot_nA``
    (or ``I_surface_err_nA``) when present; rows with ``surface_valid`` false are dropped.
    Repeats and channels at one bias are averaged (pass ``channel`` to keep one); the error of
    each point is the larger of the propagated error and the scatter between the rows.
    """
    if isinstance(rows, (str, Path)):
        with open(rows, newline="") as fh:
            rows = list(csv.DictReader(fh))
    groups: dict[float, list[tuple[float, float]]] = {}
    for r in rows:
        if "surface_valid" in r and str(r["surface_valid"]).strip().lower() in ("false", "0", "no", ""):
            continue
        if channel is not None and r.get("channel") not in (None, channel):
            continue
        try:
            v = round(float(r["bias_V"]), 3)
            i = float(r["I_surface_nA"])
        except (KeyError, TypeError, ValueError):
            continue
        e = math.nan
        for key in ("I_surface_err_tot_nA", "I_surface_err_nA"):
            try:
                e = float(r[key])
                break
            except (KeyError, TypeError, ValueError):
                pass
        if math.isfinite(i):
            groups.setdefault(v, []).append((i, e))
    if len(groups) < 4:
        raise ValueError(f"surface table has only {len(groups)} usable biases")
    V, I, E = [], [], []
    have_err = all(math.isfinite(e) and e > 0 for g in groups.values() for _, e in g)
    for v in sorted(groups):
        vals = np.array([i for i, _ in groups[v]])
        errs = np.array([e for _, e in groups[v]])
        if have_err:
            w = 1 / errs ** 2
            m = float(np.sum(w * vals) / np.sum(w))
            e = float(np.sqrt(1 / np.sum(w)))
        else:
            m, e = float(vals.mean()), 0.0
        if len(vals) > 1:
            e = max(e, float(vals.std(ddof=1) / np.sqrt(len(vals))))
        V.append(v), I.append(m), E.append(e)
    E = np.array(E)
    use_err = np.all(E > 0)
    return SurfaceIV(V, I, E if use_err else None, lam=lam, source="auditor surface table")


def load_surface_iv(dataset: int = 1, path=None, *, fallback: bool = True):
    """S(V) from ``results/audit/dataset{N}_surface.csv``; the default S if it is missing."""
    p = Path(path) if path else AUDIT_DIR / f"dataset{dataset}_surface.csv"
    if p.is_file():
        return surface_iv_from_table(p)
    if not fallback:
        raise FileNotFoundError(p)
    warnings.warn(f"{p} not found; using default_surface_iv()")
    return default_surface_iv()


# --------------------------------------------------------------------------
# Configuration and truth
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class RingSpec:
    """Ring of extra current around a defect: amp_frac * |S(V)| * exp(-(r - R)^2 / 2 w^2).

    Active only at ``biases_V``. amp_frac is signed: > 0 makes the current more positive
    (at negative bias that is a smaller |I|, i.e. a "bright" ring in signed current).
    """
    radius_nm: float = 2.6
    width_nm: float = 0.6
    amp_frac: float = 0.3
    biases_V: tuple = (-1.9, -2.0)

    def dI(self, V, r_nm, S) -> np.ndarray:
        V = np.asarray(V, float)
        on = np.zeros(V.shape, bool)
        for b in self.biases_V:
            on |= np.isclose(V, b, atol=1e-6)
        prof = np.exp(-0.5 * ((np.asarray(r_nm, float) - self.radius_nm) / self.width_nm) ** 2)
        return np.where(on, self.amp_frac * np.abs(S(V)), 0.0) * prof


@dataclass(frozen=True)
class InGapSpec:
    """Extra core current over a bias window: amp_nA * sign * exp(-(V - Vc)^2 / 2 s^2) * g(r).

    fwhm_V = 2.3548 s. sign: "enhance" adds current with the sign of the bias (|I| grows,
    which is the sign of S everywhere for the default S; zero at exactly 0 V), "reduce" the
    opposite, or +1 / -1 for a fixed sign. sigma_nm: spatial width (None = the defect's).
    snr: nominal amplitude / core-mean noise at centre_V (information only).
    """
    centre_V: float = -0.3
    fwhm_V: float = 0.3
    amp_nA: float = 0.003
    sign: object = "enhance"
    sigma_nm: float | None = None
    snr: float = math.nan

    def window(self, V) -> np.ndarray:
        s = self.fwhm_V / (2 * math.sqrt(2 * math.log(2)))
        V = np.asarray(V, float)
        w = np.exp(-0.5 * ((V - self.centre_V) / s) ** 2)
        if self.sign == "enhance":
            return w * np.sign(V)
        if self.sign == "reduce":
            return -w * np.sign(V)
        return w * float(np.sign(float(self.sign)))

    def dI_core(self, V) -> np.ndarray:
        """Signed extra current (nA) at the defect centre."""
        return self.amp_nA * self.window(V)


@dataclass(frozen=True)
class DefectSpec:
    """One defect. (x_nm, y_nm) is its centre at t = 0 (start of the first returned scan)."""
    x_nm: float = 58.0
    y_nm: float = 56.0
    sigma_nm: float = 4.2  # Gaussian sigma of g(r); FWHM = 2.3548 sigma
    model: str = "M1"
    sigma_neg_nm: float | None = None  # sigma used at V < 0 (None = sigma_nm); real spots shrink there
    T: float = 1.0
    dV_V: float = 0.0
    alpha: float = 1.0
    ring: RingSpec | None = None
    in_gap: InGapSpec | None = None
    label: str = "A"

    def params(self) -> dict:
        return {"T": self.T, "dV_V": self.dV_V, "alpha": self.alpha}

    def sigma_at(self, V):
        """Gaussian sigma (nm) of g(r) at bias V (array in, array out)."""
        V = np.asarray(V, float)
        if self.sigma_neg_nm is None:
            return np.full(V.shape, float(self.sigma_nm)) if V.ndim else float(self.sigma_nm)
        out = np.where(V < 0, float(self.sigma_neg_nm), float(self.sigma_nm))
        return out if V.ndim else float(out)


@dataclass(frozen=True)
class DriftSpec:
    """Frame drift (same for every defect): d(t) = v t + a t^2 + random walk, t in s."""
    vx_nm_s: float = -0.0032  # Dataset 1: about -2.5 nm in x over the first ~780 s
    vy_nm_s: float = 0.0005
    ax_nm_s2: float = 1.0e-6  # slows the x drift down over the 25 min sweep
    ay_nm_s2: float = 0.0
    rw_nm_sqrt_s: float = 0.001  # random-walk step std per sqrt(second)


@dataclass(frozen=True)
class NoiseSpec:
    """Noise model. Pixel and row std are a + b |I_clean| (nA), times ``scale``.

    a and b differ by branch: ``*_a_nA``, ``*_b_frac`` apply at V > 0; ``*_a_neg_nA`` (None =
    same a) and ``*_b_neg_frac`` at V <= 0 (at 0 V |I| ~ 0, and the measured floor there
    matches the negative branch).
    In Dataset 1 the noise grows with |I| on the positive branch only; at negative bias it
    stays near the floor although |I| is 0.03-0.04 nA. Defaults are this module's Step-0
    fits to Dataset 1 surface pixels (pixel: robust std after subtracting row medians; row:
    std of the row means), see docs/notes_simulate.md. ``load_noise_model`` replaces them
    with the auditor's values when results/audit/noise_model.csv exists.
    """
    px_a_nA: float = 0.0064
    px_b_frac: float = 0.073
    px_b_neg_frac: float = 0.009
    px_a_neg_nA: float | None = None
    row_a_nA: float = 0.0003
    row_b_frac: float = 0.10
    row_b_neg_frac: float = 0.008
    row_a_neg_nA: float | None = None
    row_scan_jitter: float = 0.35  # log-normal sd of the streak amplitude from scan to scan
    row_rho: float = 0.7  # AR(1) correlation between consecutive rows (acquisition order)
    tr_row_corr: float = 0.9  # correlation of the row streaks in trace and retrace
    px_floor_theta: float = -0.5  # MA(1) of the floor noise along the fast axis (lag-1 corr -0.4)
    px_prop_rho: float = 0.9  # AR(1) along the fast axis of the |I|-proportional pixel noise
    burst_rate: float = 0.3  # streak bursts per scan (Poisson)
    burst_rows: tuple = (1, 8)  # rows per burst (uniform, inclusive)
    burst_factor: tuple = (3.0, 8.0)  # burst offset / row std (uniform), random sign
    step_rate: float = 0.15  # tip-change level steps per scan (Poisson): bands along the slow axis
    step_frac: float = 0.1  # std of the relative gain change at a step (applies to all current)
    scale: float = 1.0
    background_dir: str | None = None  # real spot-free backgrounds replace the pixel noise texture


@dataclass
class SimConfig:
    """Every knob of a synthetic sweep. Defaults mimic Dataset 1 (86 nm, +2 -> -2 V, two defects)."""
    case: str = "0"
    dataset: int = 100
    kind: str = "custom"  # "mixed", "null", "ingap" (set by make_cases) or "custom"
    size_nm: float = 86.0
    n_px: int = 256  # pixels per side; the physical size stays size_nm
    line_rate_Hz: float = 15.625
    gap_s: float = 2.3  # dead time between scans (real save times are ~18.7 s apart)
    saved_resolution_s: float = 1.0  # saved_at is rounded like the real 1 s Date/Time (0 = exact)
    t0: datetime = field(default_factory=lambda: datetime(2026, 1, 1, 12, 0, 0))
    direction: str = "down"  # "down": +bias_max -> -bias_max (D1, D3); "up": the reverse (D2, D4)
    bias_max_V: float = 2.0
    bias_step_V: float = 0.1
    drop_first_scan: bool = False  # Dataset 1 has no down scan at its first bias
    surface: Callable | None = None  # None = default_surface_iv()
    offset_nA: float = DEFAULT_OFFSET_NA  # instrument offset added after the mechanisms (contract: 0)
    # D1-like look, chosen by eye for previews; NOT a fit to Dataset 1 (that is Wave 2's job)
    defects: tuple = field(default_factory=lambda: (
        DefectSpec(58.0, 56.0, 3.6, "M3", alpha=0.75, sigma_neg_nm=1.5, label="A"),
        DefectSpec(25.0, 28.0, 3.4, "M3", alpha=0.8, sigma_neg_nm=1.2, label="B",
                   ring=RingSpec(radius_nm=2.6, width_nm=0.6, amp_frac=0.3, biases_V=(-1.9, -2.0))),
    ))
    drift: DriftSpec = field(default_factory=DriftSpec)
    noise: NoiseSpec = field(default_factory=NoiseSpec)
    clip_nA: float = io.CLIP_NA
    retrace_shift_nm: float = 0.0  # defects appear at x + shift in the retrace (truth centres are trace)

    def biases(self) -> np.ndarray:
        n = int(round(2 * self.bias_max_V / self.bias_step_V)) + 1
        v = np.round(np.linspace(self.bias_max_V, -self.bias_max_V, n), 10)
        v[np.abs(v) < 1e-9] = 0.0
        return v if self.direction == "down" else v[::-1]

    @property
    def duration_s(self) -> float:
        return self.n_px / self.line_rate_Hz


@dataclass
class SimTruth:
    """True parameters of a sweep. Times are seconds from the start of the first returned scan.

    Per-scan arrays follow the order of ``SimSweep.scans``: ``centre_nm[i, k] = (x, y)`` of
    defect k at the row where its centre lies in scan i, acquired at ``centre_t_s[i, k]``.
    """
    case: str
    kind: str
    seed: int
    config: SimConfig
    surface: Callable
    offset_nA: float
    defects: tuple
    bias_V: np.ndarray
    t_start_s: np.ndarray
    centre_nm: np.ndarray  # (n_scans, n_defects, 2)
    centre_t_s: np.ndarray  # (n_scans, n_defects)
    centre_row: np.ndarray  # (n_scans, n_defects), fractional row index
    clipped_frac: np.ndarray  # (n_scans, 2): trace, retrace
    gain_steps: list = field(repr=False, default_factory=list)  # per scan: row gain (None = 1)
    rw_t_s: np.ndarray = field(repr=False, default=None)
    rw_xy_nm: np.ndarray = field(repr=False, default=None)

    @classmethod
    def from_config(cls, cfg: SimConfig, seed: int = 0) -> "SimTruth":
        """Truth without rendered scans (for evaluating S, D and the drift law of a config)."""
        z = np.zeros
        return cls(cfg.case, cfg.kind, seed, cfg, cfg.surface or default_surface_iv(), cfg.offset_nA,
                   tuple(cfg.defects), z(0), z(0), z((0, len(cfg.defects), 2)), z((0, len(cfg.defects))),
                   z((0, len(cfg.defects))), z((0, 2)))

    @property
    def has_in_gap(self) -> bool:
        return any(d.in_gap is not None for d in self.defects)

    def S(self, V) -> np.ndarray:
        """True surface current (nA, analysis frame: raw minus offset_nA)."""
        return np.asarray(self.surface(np.asarray(V, float)), float)

    def drift_at(self, t_s) -> np.ndarray:
        """Frame displacement (dx, dy) in nm at time t_s (array -> [..., 2])."""
        t = np.asarray(t_s, float)
        d = self.config.drift
        x = d.vx_nm_s * t + d.ax_nm_s2 * t ** 2
        y = d.vy_nm_s * t + d.ay_nm_s2 * t ** 2
        if self.rw_t_s is not None and len(self.rw_t_s):
            x = x + np.interp(t, self.rw_t_s, self.rw_xy_nm[:, 0])
            y = y + np.interp(t, self.rw_t_s, self.rw_xy_nm[:, 1])
        return np.stack([x, y], axis=-1)

    def centre_at(self, t_s, k: int = 0) -> np.ndarray:
        """True centre (x, y) in nm of defect k at time t_s."""
        dft = self.defects[k]
        return np.array([dft.x_nm, dft.y_nm]) + self.drift_at(t_s)

    def D_mech(self, V, k: int = 0, r_nm=0.0) -> np.ndarray:
        """Mechanism-only current (nA, analysis frame) at distance r from defect k."""
        d = self.defects[k]
        return mdl.predict_radial(d.model, self.surface, V, r_nm, d.sigma_at(V), **d.params())

    def in_gap_dI(self, V, k: int = 0, r_nm=0.0) -> np.ndarray:
        """In-gap extra current (nA) of defect k at distance r (0 when it has none)."""
        d = self.defects[k]
        V = np.asarray(V, float)
        if d.in_gap is None:
            return np.zeros(np.broadcast(V, np.asarray(r_nm)).shape)
        return d.in_gap.dI_core(V) * mdl.profile_g(r_nm, d.in_gap.sigma_nm or d.sigma_at(V))

    def D(self, V, k: int = 0, r_nm=0.0, *, ring: bool = True) -> np.ndarray:
        """Noise-free current (nA, analysis frame) at distance r from defect k alone.

        Includes the mechanism, the in-gap feature and (optionally) the ring, but not the
        other defects' tails (negligible when they are > 5 sigma apart).
        """
        d = self.defects[k]
        out = self.D_mech(V, k, r_nm) + self.in_gap_dI(V, k, r_nm)
        if ring and d.ring is not None:
            out = out + d.ring.dI(V, r_nm, self.surface)
        return out

    def in_gap_enhances(self, k: int = 0):
        """True if defect k's in-gap feature raises |I| at its centre bias (None: no feature).

        "enhance" adds current with the sign of the bias; in the uncorrected frame the surface
        current is negative up to about +0.35 V, so there it can lower |I| instead.
        """
        d = self.defects[k]
        if d.in_gap is None:
            return None
        vc = np.array(d.in_gap.centre_V)
        return bool(np.sign(d.in_gap.dI_core(vc)) * np.sign(self.D_mech(vc, k)) > 0)

    def summary(self) -> dict:
        """JSON-friendly summary of the true parameters."""
        cfg = self.config
        return {
            "case": self.case, "kind": self.kind, "seed": self.seed, "dataset": cfg.dataset,
            "size_nm": cfg.size_nm, "n_px": cfg.n_px, "direction": cfg.direction,
            "drop_first_scan": cfg.drop_first_scan, "offset_nA": self.offset_nA,
            "clip_nA": cfg.clip_nA, "drift": asdict(cfg.drift), "noise": asdict(cfg.noise),
            "defects": [asdict(d) for d in self.defects], "has_in_gap": self.has_in_gap,
            "max_clipped_frac": float(self.clipped_frac.max()) if self.clipped_frac.size else 0.0,
        }


@dataclass
class SimSweep:
    scans: list
    truth: SimTruth


# --------------------------------------------------------------------------
# Noise model loader
# --------------------------------------------------------------------------

def load_noise_model(dataset: int = 1, path=None, base: NoiseSpec | None = None) -> NoiseSpec:
    """NoiseSpec from the auditor's ``results/audit/noise_model.csv`` (dataset, kind, a_nA, b_frac).

    Branch-specific kinds win: ``px_posV`` / ``row_posV`` set a and b for V > 0, ``px_negV`` /
    ``row_negV`` (or ``px_neg`` / ``row_neg``) set them for V <= 0. A plain ``px`` / ``row``
    row (one fit over both branches) is used only when no branch rows exist, and then only for
    V > 0: in Dataset 1 a single b overstates the negative-bias noise ~10x. Anything missing
    keeps the value of ``base`` (default NoiseSpec()). Missing file: ``base`` unchanged.
    """
    base = base or NoiseSpec()
    p = Path(path) if path else AUDIT_DIR / "noise_model.csv"
    if not p.is_file():
        return base
    got: dict[str, tuple[float, float]] = {}
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                if int(float(r["dataset"])) != dataset:
                    continue
                kind = r["kind"].strip()
                a, b = float(r["a_nA"]), float(r["b_frac"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(a) and math.isfinite(b):
                got[kind] = (a, b)
    upd = {}
    for k in ("px", "row"):
        pos = got.get(f"{k}_posV") or got.get(k)
        neg = got.get(f"{k}_negV") or got.get(f"{k}_neg")
        if pos:
            upd[f"{k}_a_nA"], upd[f"{k}_b_frac"] = pos
        if neg:
            upd[f"{k}_a_neg_nA"], upd[f"{k}_b_neg_frac"] = neg
    return replace(base, **upd)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def _row_time(row, n, rate, down):
    """Same as io.Scan.row_time_s: seconds from scan start at which a row is acquired."""
    k = (n - 1 - np.asarray(row, float)) if down else np.asarray(row, float)
    return (k + 0.5) / rate


def _ar1(rng, n_series, n, rho, burn=None):
    """Unit-variance AR(1) series along the last axis, shape (n_series, n)."""
    if rho == 0:
        return rng.standard_normal((n_series, n))
    from scipy.signal import lfilter
    burn = burn if burn is not None else int(min(400, max(20, 6 / max(1e-3, 1 - abs(rho)))))
    e = rng.standard_normal((n_series, n + burn))
    x = lfilter([math.sqrt(1 - rho ** 2)], [1, -rho], e, axis=1)
    return x[:, burn:]


def _ma1(rng, n_series, n, theta):
    e = rng.standard_normal((n_series, n + 1))
    return (e[:, 1:] + theta * e[:, :-1]) / math.sqrt(1 + theta ** 2)


class _Backgrounds:
    """Real spot-free backgrounds (sort_spots.py output), used as unit-variance noise texture."""

    def __init__(self, folder):
        self.images = []
        for f in sorted(Path(folder).glob("*.npz")):
            d = np.load(f)
            img = np.asarray(d["image"], float)
            rs = 1.4826 * np.median(np.abs(img - np.median(img)))
            if rs > 0:
                self.images.append((img - np.median(img)) / rs)
        if not self.images:
            raise FileNotFoundError(f"no backgrounds in {folder}")

    def draw(self, rng, n):
        from scipy import ndimage
        img = self.images[rng.integers(len(self.images))]
        if rng.random() < 0.5:
            img = img[::-1]
        if rng.random() < 0.5:
            img = img[:, ::-1]  # never transposed: streaks stay along the fast axis
        if img.shape != (n, n):
            img = ndimage.zoom(img, (n / img.shape[0], n / img.shape[1]), order=1)
        out = img[:n, :n]
        return out / (out.std() or 1.0)


def _clean_image(cfg, S, V, X, Y, cx_rows, cy_rows):
    """Noise-free current (nA, analysis frame, before offset) for one scan; cx_rows[k]: x per row."""
    img = np.full(X.shape, float(S(np.array([V]))[0]))
    S_V = img[0, 0]
    dx = cfg.size_nm / cfg.n_px
    for k, d in enumerate(cfg.defects):
        sig = d.sigma_at(V)
        reach = 6.0 * max(sig, (d.in_gap.sigma_nm or 0) if d.in_gap else 0)
        if d.ring is not None:
            reach = max(reach, d.ring.radius_nm + 5 * d.ring.width_nm)
        cx, cy = cx_rows[k], cy_rows[k]
        rows = np.nonzero(np.abs(Y[:, 0] - cy) < reach)[0]
        if rows.size == 0:
            continue
        c0 = max(0, int((cx.min() - reach) / dx))
        c1 = min(X.shape[1], int((cx.max() + reach) / dx) + 2)
        if c1 <= c0:
            continue
        xs, ys = X[rows, c0:c1], Y[rows, c0:c1]
        r = np.hypot(xs - cx[rows, None], ys - cy[rows, None])
        contrast = mdl.predict_radial(d.model, S, V, r, sig, **d.params()) - S_V
        if d.in_gap is not None:
            contrast = contrast + d.in_gap.dI_core(V) * mdl.profile_g(r, d.in_gap.sigma_nm or sig)
        if d.ring is not None:
            contrast = contrast + d.ring.dI(V, r, S)
        img[rows, c0:c1] += contrast
    return img


def _noise_unit_px(rng, cfg, n, bg):
    """Two unit-variance within-line textures: floor (blue) and proportional (red along x)."""
    nz = cfg.noise
    if bg is not None:
        t = bg.draw(rng, n)
        return t, t
    return _ma1(rng, n, n, nz.px_floor_theta), _ar1(rng, n, n, nz.px_prop_rho)


def noise_sigma(nz: NoiseSpec, V: float, I_nA) -> tuple:
    """(pixel, row) noise std in nA at bias V and clean current I_nA (before scan jitter)."""
    a_px, b_px, a_row, b_row = _branch(nz, V)
    absI = np.abs(I_nA)
    return nz.scale * (a_px + b_px * absI), nz.scale * (a_row + b_row * absI)


def _branch(nz: NoiseSpec, V: float) -> tuple:
    """(px_a, px_b, row_a, row_b) for the bias branch of V."""
    if V <= 0:
        return (nz.px_a_nA if nz.px_a_neg_nA is None else nz.px_a_neg_nA, nz.px_b_neg_frac,
                nz.row_a_nA if nz.row_a_neg_nA is None else nz.row_a_neg_nA, nz.row_b_neg_frac)
    return nz.px_a_nA, nz.px_b_frac, nz.row_a_nA, nz.row_b_frac


def _render_noise(rng, cfg, V, clean, e_row, bursts, bg, row_gain):
    nz = cfg.noise
    n = clean.shape[0]
    fl, pr = _noise_unit_px(rng, cfg, n, bg)
    sa, b_px, _, _ = _branch(nz, V)
    sb = b_px * np.abs(clean)
    w = np.sqrt(sa ** 2 + sb ** 2)
    unit = (sa * fl + sb * pr) / np.where(w > 0, w, 1.0)  # unit variance, mixed spectrum
    px_sig, row_sig = noise_sigma(nz, V, clean)
    return px_sig * unit + (e_row + bursts)[:, None] * (row_gain * row_sig)


def make_sweep(cfg: SimConfig | None = None, seed: int = 0) -> SimSweep:
    """Render one synthetic sweep (list of io.Scan, acquisition order) and its truth."""
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(seed)
    S = cfg.surface or default_surface_iv()
    for d in cfg.defects:
        mdl._check(d.model)
    n, rate = int(cfg.n_px), float(cfg.line_rate_Hz)
    dur = n / rate
    period = dur + cfg.gap_s
    biases = cfg.biases()
    plan = [(v, down) for v in biases for down in (True, False)]
    if cfg.drop_first_scan:
        plan = plan[1:]
    n_scans, n_def = len(plan), len(cfg.defects)
    t_start = np.arange(n_scans) * period

    # random walk of the frame drift on the row-time grid of the whole sweep
    rows = np.arange(n)
    t_rows = np.stack([t_start[i] + _row_time(rows, n, rate, down) for i, (_, down) in enumerate(plan)])
    t_all = np.sort(t_rows.ravel())
    t_all = np.concatenate([[0.0], t_all])
    rw_sd = cfg.drift.rw_nm_sqrt_s
    steps = rng.standard_normal((len(t_all), 2)) * rw_sd * np.sqrt(np.diff(t_all, prepend=0.0))[:, None]
    rw = np.cumsum(steps, axis=0)
    truth = SimTruth(case=cfg.case, kind=cfg.kind, seed=seed, config=cfg, surface=S,
                     offset_nA=cfg.offset_nA, defects=tuple(cfg.defects),
                     bias_V=np.array([v for v, _ in plan]), t_start_s=t_start,
                     centre_nm=np.zeros((n_scans, n_def, 2)), centre_t_s=np.zeros((n_scans, n_def)),
                     centre_row=np.zeros((n_scans, n_def)), clipped_frac=np.zeros((n_scans, 2)),
                     rw_t_s=t_all, rw_xy_nm=rw)

    dx = cfg.size_nm / n
    xs = (np.arange(n) + 0.5) * dx
    X, Y = np.meshgrid(xs, xs)
    Xr = X - cfg.retrace_shift_nm  # the retrace image shows the defects at x + shift
    bg = None
    if cfg.noise.background_dir:
        bg = _Backgrounds(cfg.noise.background_dir)
    nz = cfg.noise
    scans = []
    for i, (V, down) in enumerate(plan):
        tr = t_rows[i]
        drift = truth.drift_at(tr)  # (n, 2)
        cx = [d.x_nm + drift[:, 0] for d in cfg.defects]
        cy = [d.y_nm + drift[:, 1] for d in cfg.defects]
        for k, d in enumerate(cfg.defects):  # row where the centre lies (fixed point)
            row = d.y_nm / dx - 0.5
            for _ in range(6):
                t = t_start[i] + _row_time(np.clip(row, 0, n - 1), n, rate, down)
                row = (d.y_nm + truth.drift_at(t)[1]) / dx - 0.5
            t = t_start[i] + _row_time(np.clip(row, 0, n - 1), n, rate, down)
            truth.centre_row[i, k] = row
            truth.centre_t_s[i, k] = t
            truth.centre_nm[i, k] = truth.centre_at(t, k)
        clean_t = _clean_image(cfg, S, V, X, Y, cx, cy)
        clean_r = clean_t if cfg.retrace_shift_nm == 0 else _clean_image(cfg, S, V, Xr, Y, cx, cy)
        # row streaks: AR(1) in acquisition order, shared by trace and retrace
        e_t = _ar1(rng, 1, n, nz.row_rho)[0]
        e_r = nz.tr_row_corr * e_t + math.sqrt(max(0.0, 1 - nz.tr_row_corr ** 2)) * _ar1(rng, 1, n, nz.row_rho)[0]
        if down:
            e_t, e_r = e_t[::-1], e_r[::-1]
        bursts = np.zeros(n)
        for _ in range(rng.poisson(nz.burst_rate)):
            L = int(rng.integers(nz.burst_rows[0], nz.burst_rows[1] + 1))
            r0 = int(rng.integers(0, max(1, n - L + 1)))
            bursts[r0:r0 + L] += rng.choice([-1.0, 1.0]) * rng.uniform(*nz.burst_factor)
        row_gain = float(np.exp(nz.row_scan_jitter * rng.standard_normal() - 0.5 * nz.row_scan_jitter ** 2))
        gain = np.ones(n)  # tip-change steps: from a random row on (acquisition order) the gain changes
        for _ in range(rng.poisson(nz.step_rate)):
            r0, g = int(rng.integers(1, n)), 1.0 + nz.scale * nz.step_frac * rng.standard_normal()
            if down:
                gain[: n - r0] *= g
            else:
                gain[r0:] *= g
        if nz.scale > 0 and not np.all(gain == 1.0):
            clean_t = clean_t * gain[:, None]
            clean_r = clean_r * gain[:, None]
        truth.gain_steps.append(gain if not np.all(gain == 1.0) else None)
        cur = {}
        for j, (ch, clean, e) in enumerate((("trace", clean_t, e_t), ("retrace", clean_r, e_r))):
            raw = clean + cfg.offset_nA + _render_noise(rng, cfg, V, clean, e, bursts, bg, row_gain)
            raw = np.clip(raw, -cfg.clip_nA, cfg.clip_nA)
            cur[ch] = raw
            truth.clipped_frac[i, j] = float(np.mean(np.abs(raw) >= cfg.clip_nA - io.CLIP_TOL_NA))
        end = cfg.t0 + timedelta(seconds=float(t_start[i] + dur))
        if cfg.saved_resolution_s > 0:
            q = cfg.saved_resolution_s
            secs = round((end - cfg.t0).total_seconds() / q) * q
            end = cfg.t0 + timedelta(seconds=secs)
        k_file = i + (1 if cfg.drop_first_scan else 0)
        scans.append(io.Scan(dataset=cfg.dataset, file=f"SIM_{cfg.case}_{k_file}", file_number=k_file,
                             acq_index=i, bias_V=float(V), bias_note_V=float(V), step_index=-1, repeat=-1,
                             has_repeat=False, scan_down=bool(down), saved_at=end, line_rate_Hz=rate,
                             fast_size_nm=float(cfg.size_nm), slow_size_nm=float(cfg.size_nm),
                             current_nA=cur, note=""))
    scans = io.assign_steps(scans, -1 if cfg.direction == "down" else +1)
    return SimSweep(scans=scans, truth=truth)


# --------------------------------------------------------------------------
# Random cases
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CaseRanges:
    """Random ranges used by make_cases (all uniform unless noted)."""
    size_nm: float = 86.0  # 86 or 10
    n_px: int = 256
    n_defects: int | None = None  # None: 2 for 86 nm frames, 1 for 10 nm frames
    models: tuple = mdl.MODELS
    T_range: tuple = (0.25, 4.0)  # log-uniform
    T_exclude: tuple = (0.8, 1.25)  # too close to M0 to tell apart; redrawn
    dV_abs_range: tuple = (0.1, 0.6)  # V, random sign
    alpha_range: tuple = (0.5, 1.3)
    alpha_exclude: tuple = (0.9, 1.1)
    sigma_nm_86: tuple = (3.0, 5.5)  # FWHM 7-13 nm
    sigma_nm_10: tuple = (2.0, 5.0)
    p_sigma_neg: float = 0.0  # chance of a smaller apparent radius at V < 0 (real spots shrink)
    sigma_neg_frac: tuple = (0.35, 1.0)
    edge_margin_nm_86: float = 12.0
    min_sep_nm: float = 25.0
    centre_jitter_nm_10: float = 1.5
    p_ring: float = 0.3
    ring_radius_sigma: tuple = (1.6, 2.5)
    ring_width_sigma: tuple = (0.3, 0.6)
    ring_amp_frac: tuple = (0.05, 0.3)  # random sign
    ring_bias_sets: tuple = ((-2.0,), (-1.9, -2.0))
    p_ingap_mixed: float = 0.5  # fraction of "mixed" cases with an in-gap feature (one defect)
    ingap_centre_V: tuple = (-1.7, 1.7)
    ingap_fwhm_V: tuple = (0.2, 0.5)
    ingap_snr: tuple = (3.0, 30.0)  # log-uniform, amplitude / core-mean noise at the centre
    p_ingap_reduce: float = 0.2
    p_up: float = 0.5
    p_drop_first: float = 0.25
    offset_nA: tuple = (DEFAULT_OFFSET_NA, DEFAULT_OFFSET_NA)  # instrument offset; contract frame: 0
    v_nm_s: tuple = (-0.005, 0.005)
    a_nm_s2: tuple = (-2e-6, 2e-6)
    rw_nm_sqrt_s: tuple = (0.0, 0.003)
    drift_scale_10: float = 0.25  # GUESS: smaller drift for the 10 nm frames
    noise_scale: float = 1.0


def _corr_sum_factor(L: float, rho1: float, rho: float) -> float:
    """Var(mean of L correlated samples) * L / var, for lag-k correlation rho1 * rho**(k-1)."""
    L = max(1, int(round(L)))
    k = np.arange(1, L)
    return float(1 + 2 * np.sum((1 - k / L) * rho1 * rho ** (k - 1))) if L > 1 else 1.0


def core_mean_noise_nA(cfg: SimConfig, V: float, I_nA: float, sigma_nm: float) -> float:
    """Approximate 1-sigma (nA) of the mean current inside r < sigma_nm, from the noise model.

    Pixel noise: rows of mean chord length (pi/2) sigma, floor part MA(1) and |I| part AR(1)
    along the fast axis, independent between rows. Row streaks: AR(1) over the ~2 sigma / dy
    rows the disc spans, with the per-scan amplitude jitter. Bursts are ignored. Used to set
    in-gap amplitudes in units of the measurement noise (InGapSpec.snr).
    """
    nz = cfg.noise
    dx = cfg.size_nm / cfg.n_px
    n_rows = max(1.0, 2 * sigma_nm / dx)
    L = max(1.0, 0.5 * math.pi * sigma_nm / dx)
    th = nz.px_floor_theta
    f_fl = _corr_sum_factor(L, th / (1 + th ** 2), 0.0)
    f_pr = _corr_sum_factor(L, nz.px_prop_rho, nz.px_prop_rho)
    sa, b_px, _, _ = _branch(nz, V)
    sb = b_px * abs(I_nA)
    sp, sr = noise_sigma(nz, V, I_nA)
    mix = (sa ** 2 * f_fl + sb ** 2 * f_pr) / max(sa ** 2 + sb ** 2, 1e-30)  # unit-noise mixing
    var_px = float(sp) ** 2 * mix / (L * n_rows)
    f_row = _corr_sum_factor(n_rows, nz.row_rho, nz.row_rho)
    var_row = float(sr) ** 2 * math.exp(nz.row_scan_jitter ** 2) * f_row / n_rows
    return math.sqrt(var_px + var_row)


def _loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _draw_excluding(rng, draw, excl):
    for _ in range(1000):
        x = draw()
        if not (excl[0] < x < excl[1]):
            return x
    return x


def _case_seed(seed: int, i: int) -> int:
    return int(np.random.SeedSequence([int(seed), int(i)]).generate_state(1)[0])


def case_config(i: int, seed: int = 0, kind: str = "mixed", ranges: CaseRanges | None = None,
                surface: Callable | None = None, noise: NoiseSpec | None = None, **overrides) -> tuple[SimConfig, int]:
    """Random SimConfig of case i (independent of how many cases are drawn) and its render seed."""
    if kind not in ("mixed", "null", "ingap"):
        raise ValueError("kind must be 'mixed', 'null' or 'ingap'")
    R = ranges or CaseRanges()
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(i), 1]))
    S = surface or default_surface_iv()
    small = R.size_nm < 30
    n_def = R.n_defects or (1 if small else 2)
    models = tuple(R.models)
    # balanced models: block-randomised over consecutive cases for defect 0
    block = np.random.default_rng(np.random.SeedSequence([int(seed), int(i) // len(models), 2])).permutation(len(models))
    m_idx = [int(block[i % len(models)])]
    for _ in range(1, n_def):
        m_idx.append((m_idx[0] + 1 + int(rng.integers(len(models) - 1))) % len(models) if len(models) > 1 else 0)
    noise = replace(noise or NoiseSpec(), scale=R.noise_scale)
    base = SimConfig(size_nm=R.size_nm, n_px=R.n_px, noise=noise)
    # geometry overrides must also set the in-gap amplitude scale (core_mean_noise_nA)
    base = replace(base, **{k: overrides[k] for k in ("n_px", "line_rate_Hz") if k in overrides})
    # positions
    if small:
        pos = [tuple(R.size_nm / 2 + rng.uniform(-R.centre_jitter_nm_10, R.centre_jitter_nm_10, 2))]
    else:
        pos = []
        lo, hi = R.edge_margin_nm_86, R.size_nm - R.edge_margin_nm_86
        for _ in range(10000):
            p = tuple(rng.uniform(lo, hi, 2))
            if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= R.min_sep_nm for q in pos):
                pos.append(p)
            if len(pos) == n_def:
                break
    direction = "up" if rng.random() < R.p_up else "down"
    # the in-gap feature has its own stream: "null" and "ingap" case i share everything else
    # (defects, drift, noise seed), so they form matched pairs
    rng_ig = np.random.default_rng(np.random.SeedSequence([int(seed), int(i), 3]))
    p_on = rng_ig.random()
    ingap_on = {"null": False, "ingap": True, "mixed": p_on < R.p_ingap_mixed}[kind]
    ingap_k = int(rng_ig.integers(n_def))
    ig_draw = (rng_ig.uniform(*R.ingap_centre_V), _loguniform(rng_ig, *R.ingap_snr),
               rng_ig.uniform(*R.ingap_fwhm_V), rng_ig.random() < R.p_ingap_reduce)
    defects = []
    for k in range(n_def):
        model = models[m_idx[k]]
        T = _draw_excluding(rng, lambda: _loguniform(rng, *R.T_range), R.T_exclude) if mdl.uses(model, "T") else 1.0
        dV = float(rng.choice([-1, 1]) * rng.uniform(*R.dV_abs_range)) if mdl.uses(model, "dV_V") else 0.0
        al = _draw_excluding(rng, lambda: rng.uniform(*R.alpha_range), R.alpha_exclude) if mdl.uses(model, "alpha") else 1.0
        sig = rng.uniform(*(R.sigma_nm_10 if small else R.sigma_nm_86))
        sig_neg = float(sig * rng.uniform(*R.sigma_neg_frac)) if rng.random() < R.p_sigma_neg else None
        ring = None
        if rng.random() < R.p_ring:
            bset = R.ring_bias_sets[int(rng.integers(len(R.ring_bias_sets)))]
            sig_r = sig_neg or sig  # rings sit at negative bias
            ring = RingSpec(radius_nm=sig_r * rng.uniform(*R.ring_radius_sigma),
                            width_nm=sig_r * rng.uniform(*R.ring_width_sigma),
                            amp_frac=float(rng.choice([-1, 1]) * rng.uniform(*R.ring_amp_frac)),
                            biases_V=tuple(float(b) for b in bset))
        ig = None
        if ingap_on and k == ingap_k:
            vc = float(np.round(ig_draw[0], 3))
            sig_v = sig_neg if (sig_neg is not None and vc < 0) else sig
            snr = float(ig_draw[1])
            I_core = float(mdl.predict(model, S, np.array([vc]), T=T, dV_V=dV, alpha=al)[0])
            amp = snr * core_mean_noise_nA(base, vc, I_core, sig_v)
            ig = InGapSpec(centre_V=vc, fwhm_V=float(ig_draw[2]), amp_nA=amp,
                           sign="reduce" if ig_draw[3] else "enhance", snr=snr)
        defects.append(DefectSpec(x_nm=float(pos[k][0]), y_nm=float(pos[k][1]), sigma_nm=float(sig),
                                  model=model, sigma_neg_nm=sig_neg, T=float(T), dV_V=dV, alpha=float(al), ring=ring,
                                  in_gap=ig, label="ABCDEFG"[k]))
    ds = R.drift_scale_10 if small else 1.0
    drift = DriftSpec(vx_nm_s=ds * rng.uniform(*R.v_nm_s), vy_nm_s=ds * rng.uniform(*R.v_nm_s),
                      ax_nm_s2=ds * rng.uniform(*R.a_nm_s2), ay_nm_s2=ds * rng.uniform(*R.a_nm_s2),
                      rw_nm_sqrt_s=ds * rng.uniform(*R.rw_nm_sqrt_s))
    cfg = replace(base, case=f"{kind}{seed}_{i}", dataset=100 + (i % 900), kind=kind, direction=direction,
                  drop_first_scan=bool(rng.random() < R.p_drop_first), surface=S,
                  offset_nA=float(rng.uniform(*R.offset_nA)), defects=tuple(defects), drift=drift)
    valid = {f.name for f in fields(SimConfig)}
    bad = set(overrides) - valid
    if bad:
        raise TypeError(f"unknown SimConfig overrides: {sorted(bad)}")
    return replace(cfg, **overrides), _case_seed(seed, i)


def iter_cases(n: int, seed: int = 0, kind: str = "mixed", start: int = 0, **overrides) -> Iterator[SimSweep]:
    """Yield cases start .. start + n - 1 one at a time (same sweeps as make_cases; low memory)."""
    S = overrides.pop("surface", None) or default_surface_iv()
    for i in range(start, start + n):
        cfg, s = case_config(i, seed, kind, surface=S, **overrides)
        yield make_sweep(cfg, s)


def make_cases(n: int, seed: int = 0, kind: str = "mixed", **overrides) -> list[SimSweep]:
    """n random sweeps, reproducible from ``seed``; case i does not depend on n.

    kind: "mixed" (an in-gap feature on one defect in ~half the cases), "null" (none) or
    "ingap" (always one). True models are balanced over consecutive blocks of 6 cases.
    Overrides: ``ranges=CaseRanges(...)``, ``surface=``, ``noise=`` or any SimConfig field.
    A 256 px sweep holds ~86 MB of float64 images: for hundreds of cases use ``iter_cases``
    or a smaller ``ranges.n_px``.
    """
    return list(iter_cases(n, seed, kind, **overrides))


# --------------------------------------------------------------------------
# CLI: preview figures
# --------------------------------------------------------------------------

def _noise_stats(scan, centres_nm, radius_nm=10.0, ch="trace"):
    X, Y = scan.coords_nm()
    m = np.ones(scan.shape, bool)
    for (x, y) in centres_nm:
        m &= np.hypot(X - x, Y - y) > radius_nm
    img = scan.current_nA[ch]
    rm = np.array([np.median(img[r][m[r]]) if m[r].any() else np.nan for r in range(img.shape[0])])
    res = (img - rm[:, None])[m]
    return float(np.mean(img[m])), float(1.4826 * np.median(np.abs(res - np.median(res)))), float(np.nanstd(rm))


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser(description="Preview synthetic sweeps next to real Dataset 1.")
    p.add_argument("--out", default=str(OUT_DIR))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-real", action="store_true", help="skip the real-data comparison")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = SimConfig(case="preview", noise=load_noise_model(1))
    sw = make_sweep(cfg, a.seed)
    real = None
    if not a.no_real:
        try:
            real = io.load_dataset(1)
        except Exception as exc:  # noqa: BLE001
            print(f"real data not loaded: {exc}")
    show = [1.8, 1.2, 0.6, 0.3, 0.0, -0.3, -0.5, -1.0, -2.0]

    def pick(scans, v):
        c = [s for s in scans if abs(s.bias_V - v) < 1e-6]
        return c[-1] if c else None  # the up scan (repeat 1)

    # 1. montage
    nrow = 2 if real else 1
    fig, axs = plt.subplots(nrow, len(show), figsize=(2.1 * len(show), 2.3 * nrow + 0.4), squeeze=False)
    for j, v in enumerate(show):
        s_sim = pick(sw.scans, v)
        s_real = pick(real, v) if real else None
        ref = (s_real or s_sim).current_nA["trace"]
        lo, hi = np.percentile(ref, [1, 99])
        for i, s in enumerate([s_sim] + ([s_real] if real else [])):
            ax = axs[i, j]
            ax.imshow(s.current_nA["trace"], origin="lower", cmap="gray", vmin=lo, vmax=hi,
                      extent=[0, s.fast_size_nm, 0, s.slow_size_nm])
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(f"{v:+.1f} V\n[{lo:+.3f}, {hi:+.3f}] nA", fontsize=7)
            if j == 0:
                ax.set_ylabel("simulated" if i == 0 else "real D1", fontsize=8)
    fig.suptitle("Raw signed current I_raw_nA (trace, up scan); same grey scale per column", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "montage_sim_vs_real.png", dpi=130)
    plt.close(fig)

    # 2. line profiles through defect A (rows) to compare streaks / contrast / noise
    if real:
        fig, axs = plt.subplots(3, 3, figsize=(11, 7))
        for ax, v in zip(axs.ravel(), show):
            for s, lab, col in ((pick(real, v), "real D1", "k"), (pick(sw.scans, v), "sim", "C1")):
                img = s.current_nA["trace"]
                r = int(56 / s.dy_nm)
                ax.plot((np.arange(img.shape[1]) + 0.5) * s.dx_nm, img[r - 1:r + 2].mean(0), col, lw=0.7, label=lab)
            ax.set_title(f"{v:+.1f} V: rows through y = 56 nm", fontsize=8)
            ax.set_xlabel("x_nm", fontsize=7), ax.set_ylabel("I_raw_nA", fontsize=7)
            ax.tick_params(labelsize=6)
        axs[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "lineprofiles_sim_vs_real.png", dpi=130)
        plt.close(fig)

    # 3. noise vs bias, sim vs real
    rows_out = []
    for lab, scans, cen in (("sim", sw.scans, None), ("real", real or [], [(58, 56), (25, 28)])):
        for s in scans:
            c = cen if cen is not None else [tuple(xy) for xy in sw.truth.centre_nm[s.acq_index]]
            I, px, rw = _noise_stats(s, c)
            rows_out.append(dict(source=lab, bias_V=s.bias_V, repeat=s.repeat, I_surface_raw_nA=I,
                                 noise_px_nA=px, noise_row_nA=rw))
    with open(out / "noise_sim_vs_real.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        for r in rows_out:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for lab, col in (("real", "k"), ("sim", "C1")):
        rr = [r for r in rows_out if r["source"] == lab]
        if not rr:
            continue
        V = np.array([r["bias_V"] for r in rr])
        for ax, key in zip(axs, ("I_surface_raw_nA", "noise_px_nA", "noise_row_nA")):
            y = np.array([r[key] for r in rr])
            if key == "I_surface_raw_nA":
                ax.plot(V, y, ".", color=col, ms=3, label=lab)
                ax.set_yscale("symlog", linthresh=0.01)
            else:
                ax.semilogy(V, y, ".", color=col, ms=3, label=lab)
            ax.set_xlabel("bias_V"), ax.set_ylabel(key)
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(out / "noise_sim_vs_real.png", dpi=130)
    plt.close(fig)

    # 4. true S(V) and D(V) for a few random cases (and the default config)
    V = np.round(np.arange(-2.0, 2.0001, 0.02), 4)
    cases = [case_config(i, a.seed, "ingap" if i % 2 else "mixed")[0] for i in range(6)]
    fig, axs = plt.subplots(2, 4, figsize=(15, 7))
    S = default_surface_iv()
    axs[0, 0].plot(V, S(V), "k")
    axs[0, 0].plot(*np.array(DATASET1_SURFACE_RAW)[:, :2].T, "o", ms=3, mfc="none", color="C0",
                   label="D1 Step-0 table (raw)")
    axs[0, 0].set_yscale("symlog", linthresh=0.01)
    axs[0, 0].set_title("default S(V)", fontsize=9)
    axs[0, 0].legend(fontsize=7)
    tr0 = sw.truth
    for ax, (c, title) in zip(axs.ravel()[1:], [(cfg, "default config")] + [(c, c.case) for c in cases]):
        t = tr0 if c is cfg else SimTruth.from_config(c)
        ax.plot(V, t.S(V), "k", lw=1.2, label="S")
        for k, d in enumerate(c.defects):
            lab = f"{d.label}: {d.model} T={d.T:.2f} dV={d.dV_V:+.2f} a={d.alpha:.2f}"
            if d.in_gap is not None:
                lab += f"\n in-gap {d.in_gap.centre_V:+.2f} V snr {d.in_gap.snr:.0f}"
            ax.plot(V, t.D(V, k, ring=False), lw=1, label=lab)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=6)
        ax.set_xlabel("bias_V"), ax.set_ylabel("I_nA (raw; adopted offset 0)")
    fig.tight_layout()
    fig.savefig(out / "true_S_and_D.png", dpi=130)
    plt.close(fig)

    # 5. random cases as the calibration agents will see them (flattened per row for display)
    kinds = ("null", "mixed", "ingap")
    show2 = [1.5, 0.5, -0.3, -1.0, -2.0]
    fig, axs = plt.subplots(len(kinds), len(show2) + 1, figsize=(2.2 * (len(show2) + 1), 2.5 * len(kinds)))
    for i, kind in enumerate(kinds):
        c = make_cases(1, a.seed + 11, kind, ranges=CaseRanges(n_px=128))[0]
        ig = [(d.label, d.in_gap) for d in c.truth.defects if d.in_gap is not None]
        for j, v in enumerate(show2):
            sc = pick(c.scans, v)
            img = sc.current_nA["trace"]
            img = img - np.median(img, axis=1, keepdims=True)  # display only
            lo, hi = np.percentile(img, [1, 99])
            axs[i, j].imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi,
                             extent=[0, sc.fast_size_nm, 0, sc.slow_size_nm])
            axs[i, j].set_xticks([]), axs[i, j].set_yticks([])
            axs[i, j].set_title(f"{c.truth.case} {v:+.1f} V", fontsize=7)
        txt = "\n".join(f"{d.label} ({d.x_nm:.0f},{d.y_nm:.0f}) nm: {d.model}\n T={d.T:.2f} dV={d.dV_V:+.2f} a={d.alpha:.2f}"
                        f" sig={d.sigma_nm:.1f}" + (" ring" if d.ring else "") for d in c.truth.defects)
        txt += "".join(f"\nin-gap {lab}: {g.centre_V:+.2f} V, fwhm {g.fwhm_V:.2f}, {g.sign}, snr {g.snr:.0f}"
                       for lab, g in ig)
        txt += f"\n{c.truth.config.direction} sweep, drop first: {c.truth.config.drop_first_scan}"
        axs[i, -1].axis("off")
        axs[i, -1].text(0, 0.5, txt, fontsize=6.5, va="center", family="monospace")
    fig.suptitle("Random cases (128 px, row-median subtracted for display only)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "case_examples.png", dpi=130)
    plt.close(fig)

    with open(out / "preview_truth.json", "w") as fh:
        json.dump(sw.truth.summary(), fh, indent=1, default=str)
    print(f"wrote previews to {out}")


if __name__ == "__main__":
    main()
