"""Feature 2: contrast-mechanism fit of a defect I-V D(V) against the surface I-V S(V).

Models (``defect_iv.models``): M0 D = S(V); M1 D = T S(V); M2 D = S(V - dV); M3 D = S(alpha V);
M1+M2; M1+M3. Bounds ``models.BOUNDS``. Units: nA, V. Current is signed.

Frame (contract, "Decisions for Waves 2-4", point 2): the fits use the **offset-corrected**
current ``S - I0`` and ``D - I0``. ``I0`` (and its error) comes from ``fit_offset_nA``: the
``combined`` row of ``results/audit/offsets.csv`` for real data, the true simulated offset plus
a realistic random error for simulated sweeps (dataset id >= 100). The offset is attached to
the ``SurfaceModel`` (``smooth_surface(..., offset=(I0, err))``) and ``fit_model`` subtracts the
same value from D, so S and D are always corrected together. Fit outputs carry
``offset_corrected`` and ``I_offset_nA``.

Likelihood (docs/notes_mechanism.md has the derivation)
-------------------------------------------------------
``SurfaceModel`` is an interpolating cubic spline of the S points in asinh(S / s). Every model
is D_i = T * S_model(x_i) with x_i = V_i, V_i - dV or alpha V_i, so the S noise propagates
through the linearisation L = dS_model / dS_j: the residual r = D - T S_model(x) has covariance

    C = diag(var D) + T^2 L diag(var S) L^T - T (M + M^T) + var(I0) u u^T,

with M[i, k] = cov(D_i, S_j(i)) L[k, j(i)] (D_i and S_j(i) are measured on the same scan rows,
so their errors are correlated; the covariance follows from the joint bootstrap errors as
(var D + var S - var dI) / 2) and u_i = T sum_j L_ij - 1 = T - 1 (the common offset error
shifts S and D together). L is the exact linearisation of the asinh-space spline. The
objective is chi2 = r^T C^-1 r, the profile likelihood over the true S values (York /
effective-variance form; no ln det C term, see ``_Problem.evaluate``). BIC = chi2 + k ln n.
95 % intervals: profile likelihood, Delta chi2 = 3.84. The errors are the block-16 bootstrap
errors plus two scan-to-scan terms calibrated on the repeat scans (``repeat_excess_frac``).

No extrapolation: S is only evaluated inside ``SurfaceModel.domain_V`` (it raises otherwise).
All models of one ``fit_all`` call share the same biases ``V_used``; the rule is in
``fit_all`` and in the notes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import optimize
from scipy.interpolate import BSpline, make_smoothing_spline
from scipy.linalg import cho_factor, cho_solve

from . import io
from . import models as mdl

REPO = io.REPO
OUT_DIR = REPO / "results" / "mechanism"
CACHE_DIR = REPO / "results" / "cache" / "mechanism"
OFFSETS_CSV = REPO / "results" / "audit" / "offsets.csv"

N_BOOT = 2000
BLOCK_ROWS = 16  # contract decision 1: circular block bootstrap over 16 consecutive rows
DCHI2_95 = 3.841458820694124  # chi2(1 dof) 95 % quantile: profile-likelihood interval
DBIC_THRESHOLD = 6.0  # calibrated on 400 synthetic defects: wrong unique selections 5/400 = 1.3 %
#                      (95 % upper 2.9 %); docs/notes_mechanism.md
INTERP_LAM = 1e-12  # smoothing parameter of SurfaceModel: effectively interpolating
DBIC_TRIM = 10.0  # models worse than this on the inner set do not shrink V_used (fit_all)
SIM_TRACK_JITTER_NM = 0.3  # measured tracking scatter (per axis) used for simulated centres
FALLBACK_SIM_OFFSET_ERR_NA = 0.0018  # Dataset 1 'combined' error, used when offsets.csv is missing
T_MIN, ALPHA_MIN = 1e-3, 1e-3  # open lower bounds of T and alpha
HALF_MAX_SIGMA = math.sqrt(2 * math.log(2))  # half-contrast radius of a Gaussian g(r), in sigma

# models strictly nested in each model (parsimony rule of select_model)
NESTED_IN = {"M0": (), "M1": ("M0",), "M2": ("M0",), "M3": ("M0",),
             "M1+M2": ("M0", "M1", "M2"), "M1+M3": ("M0", "M1", "M3")}
PARAM_NAMES = ("T", "dV_V", "alpha")


class DomainError(ValueError):
    """S was asked for outside the measured bias range."""


# --------------------------------------------------------------------------
# Surface model
# --------------------------------------------------------------------------

def _spline_operator(V, w, lam):
    """Coefficient operator A (ncoef x n), knots t and degree k of the smoothing spline."""
    n = len(V)
    s = make_smoothing_spline(V, np.eye(n), w=w, lam=lam)
    return np.asarray(s.c), s.t, s.k


def _gcv_lambda(V, y, w):
    """Smoothing parameter minimising generalised cross-validation (log grid)."""
    n = len(V)
    best = (math.inf, None)
    for lam in np.logspace(-14, 3, 52):
        A, t, k = _spline_operator(V, w, lam)
        H = BSpline.design_matrix(V, t, k).toarray() @ A
        res = y - H @ y
        tr = n - np.trace(H)
        if tr < 0.5:
            continue
        g = n * float(np.sum(w * res ** 2)) / tr ** 2
        if g < best[0]:
            best = (g, float(lam))
    return best[1] if best[1] is not None else 1e-6


class SurfaceModel:
    """Smooth surface I-V (nA, offset-corrected when an offset was given), not forced monotonic.

    A cubic spline of y = asinh(S / s) against V; S_model = s sinh(y). Default
    ``lam=INTERP_LAM``: it interpolates the S points (C^2, not monotonic). Interpolation keeps
    S_model(V_i) = S_i, so the scan-level noise that D_i and S_i share cancels in the fit,
    and it adds no smoothing bias (the exponential branch is too curved on a 0.1 V grid for
    any smoothing that does not bias it; see the notes). ``lam="gcv"`` chooses a smoothing
    parameter by generalised cross-validation (weights 1/err_y^2); a number sets it.
    The asinh scale ``s`` (``scale_nA``) defaults to the median |S| of the points, so the
    small negative branch and the exponential positive branch are both handled (a spline in
    linear current has 3-5 % interpolation error at the turn-on knee; see the notes).
    ``basis(x)`` gives the exact linearisation dS_model(x)/dS_j, which ``fit_model`` uses to
    propagate the S errors.

    domain_V: the measured bias range. ``__call__``, ``err`` and ``basis`` raise
    ``DomainError`` outside it (tolerance 1e-9 V): S is never extrapolated.
    """

    def __init__(self, V, S_nA, S_err_nA, *, lam=None, scale_nA=None, offset_nA=0.0,
                 offset_err_nA=0.0, offset_corrected=False, _ops=None):
        V = np.asarray(V, float)
        o = np.argsort(V)
        V, S, E = V[o], np.asarray(S_nA, float)[o], np.asarray(S_err_nA, float)[o]
        if len(V) < 5 or np.any(np.diff(V) <= 0):
            raise ValueError("SurfaceModel needs >= 5 distinct biases")
        if not (np.all(np.isfinite(S)) and np.all(np.isfinite(E)) and np.all(E > 0)):
            raise ValueError("S and S_err must be finite, S_err > 0")
        self.V, self.S_nA, self.S_err_nA = V, S, E
        self.domain_V = (float(V[0]), float(V[-1]))
        self.offset_nA, self.offset_err_nA = float(offset_nA), float(offset_err_nA)
        self.offset_corrected = bool(offset_corrected)
        if _ops is None:
            sc = float(np.median(np.abs(S))) if scale_nA is None else float(scale_nA)
            sc = max(sc, 1e-6)
            y = np.arcsinh(S / sc)
            ey = E / np.sqrt(sc ** 2 + S ** 2)
            w = 1.0 / ey ** 2
            w = w / np.mean(w)
            lam = _gcv_lambda(V, y, w) if lam == "gcv" else float(INTERP_LAM if lam is None else lam)
            A, t, k = _spline_operator(V, w, lam)
            _ops = (lam, A, t, k, sc)
        self.lam, self._A, self._t, self._k, self.scale_nA = _ops
        self._y = np.arcsinh(S / self.scale_nA)
        self._dy = 1.0 / np.sqrt(self.scale_nA ** 2 + S ** 2)  # dy_j / dS_j
        self._spl = BSpline(self._t, self._A @ self._y, self._k, extrapolate=False)

    def _check(self, x):
        x = np.asarray(x, float)
        lo, hi = self.domain_V
        if np.any(~np.isfinite(x)) or np.any(x < lo - 1e-9) or np.any(x > hi + 1e-9):
            raise DomainError(f"S requested at {np.nanmin(x):.4g}..{np.nanmax(x):.4g} V, outside {self.domain_V}")
        return np.clip(x, lo, hi)

    def in_domain(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        return (x >= self.domain_V[0] - 1e-9) & (x <= self.domain_V[1] + 1e-9)

    def basis(self, x) -> np.ndarray:
        """Linearised weights J (len(x) x n): dS_model(x) / dS_j (exact at the fitted S)."""
        x = self._check(np.atleast_1d(x))
        L = BSpline.design_matrix(x, self._t, self._k).toarray() @ self._A
        yx = np.asarray(self._spl(x), float)
        return (self.scale_nA * np.cosh(yx))[:, None] * L * self._dy[None, :]

    def __call__(self, V) -> np.ndarray:
        x = self._check(V)
        return self.scale_nA * np.sinh(np.asarray(self._spl(x), float))

    def err(self, V) -> np.ndarray:
        """1-sigma of S_model(V) from the S point errors (offset error not included)."""
        x = np.asarray(V, float)
        J = self.basis(x.ravel())
        return np.sqrt((J ** 2) @ self.S_err_nA ** 2).reshape(x.shape)

    def draw(self, rng) -> "SurfaceModel":
        """One realisation: the S points moved by their errors, same smoother (offset unchanged)."""
        S = self.S_nA + self.S_err_nA * rng.standard_normal(len(self.S_nA))
        return SurfaceModel(self.V, S, self.S_err_nA, offset_nA=self.offset_nA,
                            offset_err_nA=self.offset_err_nA, offset_corrected=self.offset_corrected,
                            _ops=(self.lam, self._A, self._t, self._k, self.scale_nA))

    def __repr__(self):
        return (f"SurfaceModel({len(self.V)} points, domain {self.domain_V} V, lam {self.lam:.2g}, "
                f"asinh scale {self.scale_nA:.3g} nA, offset {self.offset_nA:+.5f} nA)")


def smooth_surface(V, S_nA, S_err_nA, *, offset=None, lam=None) -> SurfaceModel:
    """SurfaceModel from surface points (raw signed nA).

    offset: ``(I0_nA, I0_err_nA)`` (e.g. ``fit_offset_nA(dataset)``) is subtracted from S here
    and later, by ``fit_model``, from D; its error enters the fit as a term common to S and D.
    None: no correction (``offset_corrected = False``).
    """
    S = np.asarray(S_nA, float)
    lam = INTERP_LAM if lam is None else lam
    if offset is None:
        return SurfaceModel(V, S, S_err_nA, lam=lam)
    I0, e0 = float(offset[0]), float(offset[1])
    return SurfaceModel(V, S - I0, S_err_nA, lam=lam, offset_nA=I0, offset_err_nA=e0,
                        offset_corrected=True)


class _ExactSurface:
    """Noise-free callable S (simulation truth) with a domain; used for pseudo-true parameters."""

    def __init__(self, S, domain_V):
        self._S, self.domain_V = S, (float(domain_V[0]), float(domain_V[1]))
        self.offset_nA = self.offset_err_nA = 0.0
        self.offset_corrected = False

    def in_domain(self, x):
        x = np.asarray(x, float)
        return (x >= self.domain_V[0] - 1e-9) & (x <= self.domain_V[1] + 1e-9)

    def __call__(self, V):
        if not np.all(self.in_domain(V)):
            raise DomainError("outside domain")
        return np.asarray(self._S(np.asarray(V, float)), float)


# --------------------------------------------------------------------------
# Offset
# --------------------------------------------------------------------------

def _read_offsets(path=None) -> dict:
    p = Path(path) if path else OFFSETS_CSV
    out = {}
    if not p.is_file():
        return out
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                out[(int(float(r["dataset"])), r["method"].strip())] = (float(r["I_offset_nA"]),
                                                                       float(r["I_offset_err_nA"]))
            except (KeyError, TypeError, ValueError):
                continue
    return out


def sim_offset_err_nA(path=None) -> float:
    """Realistic offset error for simulations: Dataset 1's 'combined' error (the largest)."""
    v = _read_offsets(path).get((1, "combined"))
    return float(v[1]) if v else FALLBACK_SIM_OFFSET_ERR_NA


def fit_offset_nA(dataset: int, *, truth=None, seed: int = 0, err_nA: float | None = None,
                  path=None) -> tuple[float, float]:
    """(I0_nA, err_nA) subtracted from S and D by the mechanism fit.

    Real data (dataset < 100): the ``combined`` row of ``results/audit/offsets.csv`` (value =
    the zero_bias estimate, error including the spread of the other estimators).
    Simulations (dataset >= 100): ``truth`` (SimTruth) is required. I0 = the true offset
    ``truth.config.offset_nA`` plus one Gaussian draw of the realistic error (``err_nA``,
    default Dataset 1's combined error), so the analysis carries a real offset error that the
    likelihood has to cover. The draw uses ``seed``.
    """
    if dataset < 100:
        v = _read_offsets(path).get((int(dataset), "combined"))
        if v is None:
            raise KeyError(f"no 'combined' offset row for dataset {dataset} in {path or OFFSETS_CSV}")
        return v
    if truth is None:
        raise ValueError("simulated dataset: pass truth=SimTruth to fit_offset_nA")
    e = sim_offset_err_nA(path) if err_nA is None else float(err_nA)
    z = np.random.default_rng(seed).standard_normal()
    return float(truth.config.offset_nA + e * z), e


def real_offset_nA(dataset: int, path=None) -> tuple[float, float]:
    """(I0, err) to subtract from currents that ``radial`` already corrected by the ``adopted``
    offset: combined - adopted (``radial.core_current`` and the profile CSVs subtract the adopted
    row, 0 today). The result is always the frame raw - combined, whatever the adopted row says;
    the error is the combined error."""
    I0, e0 = fit_offset_nA(dataset, path=path)
    adopted = _read_offsets(path).get((int(dataset), "adopted"), (0.0, 0.0))[0]
    return float(I0 - adopted), float(e0)


# --------------------------------------------------------------------------
# Likelihood
# --------------------------------------------------------------------------

class _Problem:
    """Offset-corrected D points, their errors and their pairing with the S points."""

    def __init__(self, V, D_nA, D_err_nA, surface, cov_DS_nA2=None):
        self.V = np.asarray(V, float)
        self.Dc = np.asarray(D_nA, float) - surface.offset_nA
        self.vD = np.asarray(D_err_nA, float) ** 2
        self.surface = surface
        self.s0sq = surface.offset_err_nA ** 2
        self.exact = not hasattr(surface, "basis")
        m = len(self.V)
        self.jS = np.full(m, -1)
        self.c = np.zeros(m)
        if not self.exact:
            self.vS = surface.S_err_nA ** 2
            if cov_DS_nA2 is not None:
                cov = np.asarray(cov_DS_nA2, float)
                for i, v in enumerate(self.V):
                    j = np.nonzero(np.abs(surface.V - v) < 1e-6)[0]
                    if j.size and np.isfinite(cov[i]):
                        lim = 0.999 * math.sqrt(self.vD[i] * self.vS[j[0]])
                        self.jS[i], self.c[i] = j[0], float(np.clip(cov[i], -lim, lim))
        self.paired = np.nonzero(self.jS >= 0)[0]

    def terms(self, x):
        """(mu, A2, A1, sL) at S arguments x: S_model(x), J var_S J^T, M + M^T, row sums of J."""
        m = len(x)
        if self.exact:
            z = np.zeros((m, m))
            return self.surface(x), z, z, np.ones(m)
        L = self.surface.basis(x)
        mu = self.surface(x)
        A2 = (L * self.vS) @ L.T
        M = np.zeros((m, m))
        if self.paired.size:
            p = self.paired
            M[p, :] = self.c[p, None] * L[:, self.jS[p]].T
        return mu, A2, M + M.T, L.sum(axis=1)

    def evaluate(self, T, terms):
        """(objective, chi2, diag C) for transmission T and precomputed terms.

        objective = chi2 = r^T C(T)^-1 r: the profile likelihood over the unknown true S values
        (effective-variance / York form). The marginal likelihood would add ln det C(T), which
        rewards small T (the S-noise part of C scales as T^2) and drags degenerate fits (M1+M2
        on an exponential S) to T -> 0."""
        mu, A2, A1, sL = terms
        r = self.Dc - T * mu
        C = np.diag(self.vD) + T * T * A2 - T * A1
        if self.s0sq > 0:
            u = T * sL - 1.0
            C = C + self.s0sq * np.outer(u, u)
        try:
            cf = cho_factor(C, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return math.inf, math.inf, np.diag(C)
        chi2 = float(r @ cho_solve(cf, r, check_finite=False))
        return chi2, chi2, np.diag(C)


def _param_limits(model, V_used, domain, bounds) -> tuple[dict, dict]:
    """Allowed range per free parameter: model bounds, then the no-extrapolation constraint.

    Returns (limits, model_bounds) with open lower bounds of T and alpha replaced by T_MIN, ALPHA_MIN.
    """
    lo_d, hi_d = domain
    V = np.asarray(V_used, float)
    lim, mb = {}, {}
    for p in mdl.PARAMS[model]:
        b_lo, b_hi = (float(bounds[p][0]), float(bounds[p][1]))
        if p == "T":
            b_lo = max(b_lo, T_MIN)
        if p == "alpha":
            b_lo = max(b_lo, ALPHA_MIN)
        mb[p] = (b_lo, b_hi)
        lo, hi = b_lo, b_hi
        if p == "dV_V":
            lo, hi = max(lo, V.max() - hi_d), min(hi, V.min() - lo_d)
        elif p == "alpha":
            if V.max() > 0:
                hi = min(hi, hi_d / V.max())
            if V.min() < 0:
                hi = min(hi, lo_d / V.min())
        if hi < lo:  # no in-domain value (cannot happen for V_used inside the domain)
            hi = lo = float(np.clip(mdl.NEUTRAL[p], lo, hi))
        lim[p] = (float(lo), float(hi))
    return lim, mb


class _Fitter:
    """Minimise -2 ln L for one model: T profiled inside, one S-argument parameter outside."""

    N_GRID_X, N_GRID_T = 41, 31

    def __init__(self, prob: _Problem, model: str, lim: dict):
        self.prob, self.model, self.lim = prob, model, lim
        self.uses_T = mdl.uses(model, "T")
        self.xname = "dV_V" if mdl.uses(model, "dV_V") else ("alpha" if mdl.uses(model, "alpha") else None)
        self._terms = {}
        if self.xname:
            lo, hi = lim[self.xname]
            self.xgrid = np.linspace(lo, hi, self.N_GRID_X) if hi > lo else np.array([lo])
        if self.uses_T:
            lo, hi = lim["T"]
            self.Tgrid = np.geomspace(lo, hi, self.N_GRID_T)

    def terms(self, xval):
        key = None if xval is None else round(float(xval), 12)
        t = self._terms.get(key)
        if t is None:
            kw = {} if xval is None else {self.xname: float(xval)}
            x = mdl.s_argument(self.model, self.prob.V, **kw)
            t = self.prob.terms(x)
            if len(self._terms) < 4000:
                self._terms[key] = t
        return t

    def f(self, T, xval):
        return self.prob.evaluate(T, self.terms(xval))[0]

    def best_T(self, xval, T_fixed=None):
        """(T, -2 ln L) minimised over T (or at T_fixed / T = 1 when T is not free)."""
        if not self.uses_T:
            return 1.0, self.f(1.0, xval)
        if T_fixed is not None:
            return T_fixed, self.f(T_fixed, xval)
        tr = self.terms(xval)
        vals = np.array([self.prob.evaluate(T, tr)[0] for T in self.Tgrid])
        i = int(np.argmin(vals))
        a = self.Tgrid[max(i - 1, 0)]
        b = self.Tgrid[min(i + 1, len(self.Tgrid) - 1)]
        res = optimize.minimize_scalar(lambda lt: self.prob.evaluate(math.exp(lt), tr)[0],
                                       bounds=(math.log(a), math.log(b)), method="bounded",
                                       options={"xatol": 1e-7})
        if res.fun < vals[i]:
            return math.exp(res.x), float(res.fun)
        return float(self.Tgrid[i]), float(vals[i])

    def best_x(self, T_fixed=None):
        """(x, T, -2 ln L) minimised over the S-argument parameter (and T unless fixed)."""
        if self.xname is None:
            T, v = self.best_T(None, T_fixed)
            return None, T, v
        prof = [self.best_T(x, T_fixed) for x in self.xgrid]
        vals = np.array([p[1] for p in prof])
        i = int(np.argmin(vals))
        best = (float(self.xgrid[i]), prof[i][0], float(vals[i]))
        if len(self.xgrid) > 1:
            a = self.xgrid[max(i - 1, 0)]
            b = self.xgrid[min(i + 1, len(self.xgrid) - 1)]
            res = optimize.minimize_scalar(lambda x: self.best_T(x, T_fixed)[1], bounds=(a, b),
                                           method="bounded", options={"xatol": 1e-7})
            if res.fun < best[2]:
                T, v = self.best_T(res.x, T_fixed)
                best = (float(res.x), T, v)
        self._last_profile = (self.xgrid, vals)
        return best

    def fit(self):
        x, T, v = self.best_x()
        return {"T": T, self.xname: x} if self.xname else {"T": T}, v

    def profile(self, name, value):
        """-2 ln L minimised over the other parameters with ``name`` fixed at ``value``."""
        if name == "T":
            return self.best_x(T_fixed=value)[2]
        return self.best_T(value)[1]

    def interval(self, name, est, vmin):
        """Profile-likelihood 95 % interval; endpoints that reach the limit are the limit."""
        lo, hi = self.lim[name]
        log = name == "T"
        tf = (math.log if log else (lambda z: z))
        inv = (math.exp if log else (lambda z: z))
        g = lambda z: self.profile(name, inv(z)) - vmin - DCHI2_95  # noqa: E731
        out, hit = [], []
        for end in (lo, hi):
            a, b = tf(est), tf(end)
            if abs(b - a) < 1e-12:
                out.append(end), hit.append(True)
                continue
            # walk outward in steps until the profile crosses the threshold
            steps = np.linspace(a, b, 9)[1:]
            prev, found = a, None
            for z in steps:
                gz = g(z)
                if gz > 0:
                    found = (prev, z)
                    break
                prev = z
            if found is None:
                out.append(end), hit.append(True)
            else:
                try:
                    root = optimize.brentq(g, found[0], found[1], xtol=1e-6) if g(found[0]) < 0 else found[0]
                except ValueError:
                    root = found[1]
                out.append(inv(root)), hit.append(False)
        return (min(out), max(out)), hit


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------

def _clean(V, D, E, cov):
    V, D, E = (np.asarray(a, float) for a in (V, D, E))
    cov = np.full(V.shape, np.nan) if cov is None else np.asarray(cov, float)
    ok = np.isfinite(V) & np.isfinite(D) & np.isfinite(E) & (E > 0)
    o = np.argsort(V[ok])
    return V[ok][o], D[ok][o], E[ok][o], cov[ok][o]


def fit_model(model, V, D_nA, D_err_nA, surface, *, bounds=mdl.BOUNDS, cov_DS_nA2=None,
              V_used=None, ci=True) -> dict:
    """Fit one model to D(V) (raw signed nA; the surface's offset is subtracted here).

    cov_DS_nA2: per-bias covariance of D with the S point at the same bias (same scan rows),
    e.g. ``(I_err^2 + I_surface_err^2 - dI_err^2) / 2`` from a joint bootstrap; None = 0.
    V_used: biases to fit (default: all). Parameters are restricted so that every S argument
    stays inside ``surface.domain_V`` on V_used (no extrapolation); an estimate on that
    restriction is listed in ``domain_limited``.

    Keys: model, params {T, dV_V, alpha} (unused ones at their neutral value), ci95 {free
    name: (lo, hi)}, ci_at_bound {name: (lo_hits, hi_hits)}, chi2 (= -2 ln L up to a
    constant), n, k, bic (= chi2 + k ln n), at_bound (free parameters on a model bound), domain_limited,
    alpha_gt_1, pred_nA, resid_nA, err_eff_nA (sqrt diag of the residual covariance),
    V_used, D_corr_nA, offset_corrected, I_offset_nA, I_offset_err_nA.
    """
    V, D, E, cov = _clean(V, D_nA, D_err_nA, cov_DS_nA2)
    if V_used is not None:
        keep = np.isin(np.round(V, 6), np.round(np.asarray(V_used, float), 6))
        V, D, E, cov = V[keep], D[keep], E[keep], cov[keep]
    k = mdl.n_params(model)
    if len(V) < k + 2:
        raise ValueError(f"{model}: only {len(V)} usable biases")
    if not np.all(surface.in_domain(V)):
        raise DomainError("V outside the surface domain")
    prob = _Problem(V, D, E, surface, cov)
    lim, mb = _param_limits(model, V, surface.domain_V, bounds)
    ft = _Fitter(prob, model, lim)
    est, vmin = ft.fit()
    params = dict(mdl.NEUTRAL)
    params.update({p: float(est[p]) for p in mdl.PARAMS[model]})
    kw = {p: params[p] for p in PARAM_NAMES}
    x = mdl.s_argument(model, V, dV_V=kw["dV_V"], alpha=kw["alpha"])
    tr = prob.terms(x)
    m2, chi2, diagC = prob.evaluate(params["T"], tr)
    pred = params["T"] * tr[0]
    at_bound, dom_lim, ci95, ci_hit = [], [], {}, {}
    for p in mdl.PARAMS[model]:
        lo, hi = lim[p]
        blo, bhi = mb[p]
        tol = 1e-4 * (bhi - blo)
        v = params[p]
        if abs(v - blo) < tol or abs(v - bhi) < tol:
            at_bound.append(p)
        elif abs(v - lo) < tol or abs(v - hi) < tol:
            dom_lim.append(p)
        if ci:
            (a, b), hit = ft.interval(p, v, vmin)
            ci95[p], ci_hit[p] = (float(a), float(b)), (bool(hit[0]), bool(hit[1]))
    n = len(V)
    return {
        "model": model, "params": params, "ci95": ci95, "ci_at_bound": ci_hit,
        "limits": lim, "chi2": float(chi2), "n": n, "k": k,
        "bic": float(chi2 + k * math.log(n)), "at_bound": at_bound, "domain_limited": dom_lim,
        "alpha_gt_1": bool(mdl.uses(model, "alpha") and params["alpha"] > 1.0),
        "pred_nA": pred, "resid_nA": prob.Dc - pred, "err_eff_nA": np.sqrt(diagC),
        "V_used": V, "D_corr_nA": prob.Dc, "offset_corrected": bool(surface.offset_corrected),
        "I_offset_nA": float(surface.offset_nA), "I_offset_err_nA": float(surface.offset_err_nA),
    }


def _branch_mask(V, branch):
    if branch == "full":
        return np.ones(V.shape, bool)
    if branch == "pos":
        return V > 1e-9
    if branch == "neg":
        return V < -1e-9
    raise ValueError("branch must be 'full', 'pos' or 'neg'")


def _inner_limits(domain, bounds):
    """|V| range where every model's S argument is in-domain for any parameter in bounds."""
    lo, hi = domain
    dv = max(abs(bounds["dV_V"][0]), abs(bounds["dV_V"][1]))
    am = max(1.0, float(bounds["alpha"][1]))
    return max(lo + dv, lo / am), min(hi - dv, hi / am)


def _in_domain_for_box(V, model, box, domain):
    """True where the S argument stays in-domain for every parameter value in the box."""
    lo, hi = domain
    ok = np.ones(V.shape, bool)
    if mdl.uses(model, "dV_V"):
        a, b = box["dV_V"]
        ok &= (V - b >= lo - 1e-9) & (V - a <= hi + 1e-9)
    if mdl.uses(model, "alpha"):
        b = box["alpha"][1]
        ok &= (b * V >= lo - 1e-9) & (b * V <= hi + 1e-9)
    return ok


def _next_vused(fits, V, current, surface, bounds, dbic_trim):
    """One step of the V_used rule: intersect with the in-domain set of every competitive
    model's 95 % box; a competitive model whose interval or estimate sits on the domain
    restriction (not on a model bound) also loses the outermost bias on that side."""
    lo_d, hi_d = surface.domain_V
    bmin = min(f["bic"] for f in fits.values())
    nxt = current.copy()
    Vc = V[current]
    for m, f in fits.items():
        if f["bic"] - bmin > dbic_trim:
            continue
        box = {p: f["ci95"][p] for p in mdl.PARAMS[m]}
        nxt &= _in_domain_for_box(V, m, box, surface.domain_V)
        for p in mdl.PARAMS[m]:
            if p == "T":
                continue
            lim_lo, lim_hi = f["limits"][p]
            b_lo, b_hi = bounds[p]
            ci_lo, ci_hi = f["ci95"][p]
            tol = 1e-4 * (b_hi - b_lo)
            if ci_hi >= lim_hi - tol and lim_hi < b_hi - tol:  # limited from above
                if p == "dV_V":
                    nxt &= V > Vc.min() + 1e-9
                else:  # alpha: whichever end binds
                    if Vc.max() > 0 and abs(lim_hi - hi_d / Vc.max()) < tol:
                        nxt &= V < Vc.max() - 1e-9
                    if Vc.min() < 0 and abs(lim_hi - lo_d / Vc.min()) < tol:
                        nxt &= V > Vc.min() + 1e-9
            if p == "dV_V" and ci_lo <= lim_lo + tol and lim_lo > b_lo + tol:  # limited from below
                nxt &= V < Vc.max() - 1e-9
    return nxt


def fit_all(V, D_nA, D_err_nA, surface, *, branch="full", models=mdl.MODELS, bounds=mdl.BOUNDS,
            cov_DS_nA2=None, dbic_trim=DBIC_TRIM, max_iter=8) -> dict:
    """Fit every model on one common set of biases V_used.

    V_used rule (stable; docs/notes_mechanism.md):
      1. Inner set: biases of the branch where *every* model is in-domain for *any* parameter
         inside the bounds (|V| <= 1 V for the default bounds and a +-2 V surface). Fit all
         models there, with intervals.
      2. First V_used: the branch biases where every *competitive* model (Delta BIC <=
         ``dbic_trim`` on the current set) stays in-domain over its whole 95 % interval box.
      3. Refit all models on V_used, with parameters restricted to in-domain values. New
         V_used = old V_used intersected with the in-domain set of the new boxes; a competitive
         model whose interval reaches the domain restriction also removes the outermost bias on
         the limiting side. After step 2, V_used can only shrink, so the loop terminates; it
         stops when V_used is unchanged (at most ``max_iter`` refits), or when the next set would
         leave fewer biases than the largest model needs (k + 2): the last feasible set is kept
         and the limited parameter is reported in ``domain_limited``.
    Non-competitive models are fitted on the same V_used with their parameters restricted to
    keep S in-domain (``domain_limited`` lists estimates on that restriction). Every returned
    fit has the same ``V_used``; ``vused_history`` records the set sizes.
    """
    V, D, E, cov = _clean(V, D_nA, D_err_nA, cov_DS_nA2)
    sel = _branch_mask(V, branch) & surface.in_domain(V)
    a, b = _inner_limits(surface.domain_V, bounds)
    current = sel & (V >= a - 1e-9) & (V <= b + 1e-9)

    def run(mask):
        return {m: fit_model(m, V[mask], D[mask], E[mask], surface, bounds=bounds,
                             cov_DS_nA2=cov[mask]) for m in models}

    fits = run(current)
    history = [int(current.sum())]
    need = max(mdl.n_params(m) for m in models) + 2  # fit_model's minimum for the largest model
    nxt = _next_vused(fits, V, sel, surface, bounds, dbic_trim)
    for _ in range(max_iter):
        if np.array_equal(nxt, current) or nxt.sum() < need:
            break
        current = nxt
        fits = run(current)
        history.append(int(current.sum()))
        nxt = _next_vused(fits, V, current, surface, bounds, dbic_trim)
    for f in fits.values():
        f["branch"] = branch
        f["vused_history"] = history
    return fits


def select_model(fits, *, dbic_threshold=DBIC_THRESHOLD) -> dict:
    """Model choice from BIC.

    best: lowest BIC. dbic: BIC - min BIC per model. within: models with dbic < threshold.
    Parsimony: a model in ``within`` that strictly contains another model in ``within``
    (e.g. M1+M2 when M1 is within) is dropped. selected: the single remaining model, else
    "not distinguishable". indistinguishable: the remaining models when there are several
    (else []).
    """
    fits = {m: f for m, f in fits.items() if not m.startswith("_")}
    bic = {m: f["bic"] for m, f in fits.items()}
    bmin = min(bic.values())
    dbic = {m: float(v - bmin) for m, v in bic.items()}
    best = min(bic, key=bic.get)
    within = sorted([m for m in fits if dbic[m] < dbic_threshold], key=lambda m: bic[m])
    reduced = [m for m in within if not any(o in NESTED_IN[m] for o in within)]
    selected = reduced[0] if len(reduced) == 1 else "not distinguishable"
    return {"best": best, "dbic": dbic, "within": within, "selected": selected,
            "indistinguishable": reduced if len(reduced) > 1 else []}


def m2_zero_bias_current_nA(fit, surface) -> float:
    """Current (nA, offset-corrected frame) the fitted model predicts at V = 0.

    For M2 / M1+M2 this is T S(-dV): non-zero means a rigid shift implies current at zero
    bias, unphysical for a passive junction. Other models give T S(0) (about 0 after the
    offset correction). NaN if -dV lies outside the surface domain.
    """
    p = fit["params"]
    x = mdl.s_argument(fit["model"], np.array([0.0]), dV_V=p["dV_V"], alpha=p["alpha"])
    if not np.all(surface.in_domain(x)):
        return float("nan")
    return float(mdl.predict(fit["model"], surface, np.array([0.0]), T=p["T"], dV_V=p["dV_V"],
                             alpha=p["alpha"])[0])


def cov_from_errors(I_err, S_err, dI_err):
    """cov(D, S) from a joint bootstrap: (var D + var S - var(D - S)) / 2."""
    I_err, S_err, dI_err = (np.asarray(a, float) for a in (I_err, S_err, dI_err))
    return 0.5 * (I_err ** 2 + S_err ** 2 - dI_err ** 2)


# --------------------------------------------------------------------------
# Radial fits
# --------------------------------------------------------------------------

def _f(r, key, default=float("nan")):
    try:
        v = r[key]
        if isinstance(v, str):
            s = v.strip().lower()
            if s in ("true", "false"):
                return s == "true"
            return float(v) if s not in ("", "nan", "none") else default
        return v
    except (KeyError, TypeError, ValueError):
        return default


def _bin_series(rows) -> dict:
    g = lambda k: np.array([_f(r, k) for r in rows], float)  # noqa: E731
    V = g("bias_V")
    o = np.argsort(V)
    ser = {"V": V[o], "D_nA": g("I_nA")[o], "D_err_nA": g("I_err_nA")[o], "S_nA": g("I_surface_nA")[o],
           "S_err_nA": g("I_surface_err_nA")[o], "dI_err_nA": g("dI_err_nA")[o],
           "clipped_frac": np.nan_to_num(g("clipped_frac")[o], nan=0.0)}
    ser["cov_DS_nA2"] = cov_from_errors(ser["D_err_nA"], ser["S_err_nA"], ser["dI_err_nA"])
    return ser


def fit_radial(profile_rows, surface, *, models=("M1", "M2", "M3"), branch="full", offset=None,
               dbic_threshold=DBIC_THRESHOLD, repeat_excess=False) -> list[dict]:
    """Per-radial-bin fits: T(r), dV(r), alpha(r).

    profile_rows: rows in the contract's ``dataset{N}_{defect}_profiles.csv`` format (dicts;
    strings or numbers). Grouped by (dataset, defect, channel, repeat, r_lo_nm, r_hi_nm);
    rows with ``valid`` false are dropped. D = ``I_nA`` with ``I_err_nA``.
    surface: a SurfaceModel used for every bin (D-S covariance then 0), or None to build a
    per-bin surface from that bin's same-row reference (``I_surface_nA``,
    ``I_surface_err_nA``), with the D-S covariance from ``dI_err_nA``; ``offset`` =
    (I0, err) is then required for the correction.
    repeat_excess (surface=None only): add the repeat-measured error terms
    (``repeat_excess_frac``) per bin, from the same bin of the other repeat (same channel);
    bins without a partner repeat keep the block-16 errors (``errors`` column says which).
    Returns one row per bin and model: dataset, defect, channel, repeat, branch, r_lo_nm,
    r_hi_nm, r_nm, model, T, T_lo, T_hi, dV_V, dV_lo_V, dV_hi_V, alpha, alpha_lo, alpha_hi,
    chi2, n, k, bic, dbic, at_bound, alpha_gt_1, selected, indistinguishable_from,
    offset_corrected, I_offset_nA, errors, f_pos, f_neg, g_pos, g_neg, status.
    """
    groups: dict[tuple, list] = {}
    for r in profile_rows:
        if _f(r, "valid", True) is False:
            continue
        key = (int(_f(r, "dataset")), str(r.get("defect", "")), str(r.get("channel", "")),
               int(_f(r, "repeat", -1)), round(float(_f(r, "r_lo_nm")), 6), round(float(_f(r, "r_hi_nm")), 6))
        groups.setdefault(key, []).append(r)
    out = []
    for key in sorted(groups):
        rows = groups[key]
        r_mid = float(np.nanmean([_f(r, "r_nm") for r in rows]))
        base = dict(zip(("dataset", "defect", "channel", "repeat", "r_lo_nm", "r_hi_nm"), key))
        base.update(branch=branch, r_nm=r_mid)
        try:
            if surface is None:
                if offset is None:
                    raise ValueError("fit_radial with surface=None needs offset=(I0, err)")
                ser = _bin_series(rows)
                excess, errors = None, "block16"
                partner = (key[0], key[1], key[2], 1 - key[3], key[4], key[5])
                if repeat_excess and partner in groups:
                    excess = repeat_excess_frac(ser, _bin_series(groups[partner]), offset[0])
                    errors = "block16+repeat"
                fits, _, _ = fit_series(ser, offset, excess=excess, branch=branch, models=models)
                ex = excess or {}
                base.update(errors=errors, f_pos=ex.get("pos", 0.0), f_neg=ex.get("neg", 0.0),
                            g_pos=ex.get("g_pos", 0.0), g_neg=ex.get("g_neg", 0.0))
            else:
                V = np.array([_f(r, "bias_V") for r in rows], float)
                D = np.array([_f(r, "I_nA") for r in rows], float)
                E = np.array([_f(r, "I_err_nA") for r in rows], float)
                fits = fit_all(V, D, E, surface, branch=branch, models=models)
                base.update(errors="block16")
            sel = select_model(fits, dbic_threshold=dbic_threshold)
            for m in models:
                out.append({**base, **_fit_row(fits[m], sel), "status": "ok"})
        except (ValueError, DomainError) as exc:
            for m in models:
                out.append({**base, "model": m, "status": f"failed: {exc}"})
    return out


def _ci_limit_text(f) -> str:
    """95 % interval endpoints that reached their limit: "name:lo(bound)" when the limit is a model
    bound, "name:hi(domain)" when it is the no-extrapolation restriction (``_param_limits``)."""
    out = []
    for name, hits in f.get("ci_at_bound", {}).items():
        b_lo, b_hi = mdl.BOUNDS[name]
        if name == "T":
            b_lo = max(b_lo, T_MIN)
        elif name == "alpha":
            b_lo = max(b_lo, ALPHA_MIN)
        tol = 1e-4 * (b_hi - b_lo)
        for side, hit, b in (("lo", hits[0], b_lo), ("hi", hits[1], b_hi)):
            if hit:
                end = f["ci95"][name][0 if side == "lo" else 1]
                out.append(f"{name}:{side}({'bound' if abs(end - b) < tol else 'domain'})")
    return ";".join(out)


def _fit_row(f, sel) -> dict:
    p, ci = f["params"], f["ci95"]
    nan = (float("nan"), float("nan"))
    T_ci, d_ci, a_ci = ci.get("T", nan), ci.get("dV_V", nan), ci.get("alpha", nan)
    return {
        "model": f["model"], "T": p["T"], "T_lo": T_ci[0], "T_hi": T_ci[1],
        "dV_V": p["dV_V"], "dV_lo_V": d_ci[0], "dV_hi_V": d_ci[1],
        "alpha": p["alpha"], "alpha_lo": a_ci[0], "alpha_hi": a_ci[1],
        "chi2": f["chi2"], "n": f["n"], "k": f["k"], "bic": f["bic"],
        "dbic": sel["dbic"][f["model"]], "at_bound": ";".join(f["at_bound"] + [f"{q}(domain)" for q in f["domain_limited"]]),
        "ci_at_limit": _ci_limit_text(f),
        "alpha_gt_1": f["alpha_gt_1"], "selected": sel["selected"],
        "indistinguishable_from": ";".join(sel["indistinguishable"]),
        "offset_corrected": f["offset_corrected"], "I_offset_nA": f["I_offset_nA"],
    }


def fit_table_rows(fits, sel, surface, **meta) -> list[dict]:
    """Rows of the contract's ``dataset{N}_{defect}_fits.csv`` (meta: dataset, defect, channel,
    repeat, branch, r_core_scale, r_core_nm)."""
    rows = []
    for m, f in fits.items():
        if m.startswith("_"):
            continue
        row = {k: meta.get(k, "") for k in ("dataset", "defect", "channel", "repeat", "branch",
                                              "r_core_scale", "r_core_nm")}
        row.update(_fit_row(f, sel))
        row["M2_I0_nA"] = m2_zero_bias_current_nA(f, surface)
        if sel["selected"] == m:
            row["selected"] = "yes"
        elif m in sel["indistinguishable"]:
            row["selected"] = "tie"
        else:
            row["selected"] = "no"
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Extraction of D(V) and S(V) from scans
# --------------------------------------------------------------------------

def _block_draws(n, n_boot, seed, block):
    rng = np.random.default_rng(seed)
    if block <= 1:
        return rng.integers(0, n, size=(n_boot, n))
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, nb))
    return ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]


def core_current_private(scan, channel, centre_nm, r_core_nm, *, exclude=(), mask_discs=None,
                         n_boot=N_BOOT, seed=0, block=BLOCK_ROWS, own_radius_nm=15.0) -> dict:
    """Fallback for ``radial.core_current`` when radial.py doesn't import (same keys and disc semantics).

    Core: unclipped pixels with r <= r_core_nm outside the ``exclude`` discs (x, y, r).
    Surface: unclipped pixels on the rows that hold core pixels, outside ``exclude``,
    ``mask_discs`` and a disc of ``own_radius_nm`` around the centre. One circular block
    bootstrap over those rows (``block`` consecutive rows, the draw scheme of
    ``audit.row_bootstrap_mean``) resamples core and surface together, so I_err, I_surface_err
    and dI_err come from the same draws. Raw current (no offset). The surface mean is the plain
    pixel mean on those rows (radial.core_current weights the rows like the core).
    """
    img = np.asarray(scan.current_nA[channel], float)
    X, Y = scan.coords_nm()
    good = ~scan.clipped(channel)
    rr = np.hypot(X - centre_nm[0], Y - centre_nm[1])
    core_reg = rr <= r_core_nm
    surf = rr >= own_radius_nm
    for (x, y, rad) in exclude:
        out_disc = np.hypot(X - x, Y - y) >= rad
        core_reg &= out_disc
        surf &= out_disc
    for (x, y, rad) in (mask_discs or ()):
        surf &= np.hypot(X - x, Y - y) >= rad
    core = core_reg & good
    rows = np.nonzero(core.any(axis=1))[0]
    surf_rows = np.zeros(img.shape, bool)
    surf_rows[rows] = True
    surf &= surf_rows & good
    keep = surf[rows].any(axis=1)
    rows = rows[keep]
    out = {"n_px": int(core[rows].sum()), "n_rows": int(rows.size), "surface_kind": "same_rows",
           "clipped_frac": float((core_reg & ~good).sum() / max(1, core_reg.sum()))}
    if rows.size < 2:
        return {**out, **{k: float("nan") for k in ("I_nA", "I_err_nA", "I_surface_nA", "I_surface_err_nA",
                                                       "dI_nA", "dI_err_nA")}}
    cs = np.where(core[rows], img[rows], 0).sum(1)
    cn = core[rows].sum(1)
    ss = np.where(surf[rows], img[rows], 0).sum(1)
    sn = surf[rows].sum(1)
    I, S = cs.sum() / cn.sum(), ss.sum() / sn.sum()
    d = _block_draws(rows.size, n_boot, seed, block)
    bI = cs[d].sum(1) / cn[d].sum(1)
    bS = ss[d].sum(1) / sn[d].sum(1)
    return {**out, "I_nA": float(I), "I_err_nA": float(bI.std(ddof=1)), "I_surface_nA": float(S),
            "I_surface_err_nA": float(bS.std(ddof=1)), "dI_nA": float(I - S),
            "dI_err_nA": float((bI - bS).std(ddof=1))}


def default_extractor():
    """``radial.core_current`` when importable, else ``core_current_private``; and its name."""
    try:
        from .radial import core_current  # noqa: PLC0415
        return core_current, "radial.core_current"
    except Exception:  # noqa: BLE001  (radial.py missing or broken)
        return core_current_private, "mechanism.core_current_private"


def extract_series(scans, centres_nm, r_core_nm, *, channel="trace", repeat=0, exclude=(),
                   extractor=None, n_boot=N_BOOT, seed=0) -> dict:
    """D(V), S(V) and errors of one defect over a sweep (one channel, one repeat).

    centres_nm: per scan (same order as ``scans``) the (x, y) centre. Scans whose step lacks
    ``repeat`` are skipped. Returns arrays V, D_nA, D_err_nA, S_nA, S_err_nA, dI_err_nA,
    cov_DS_nA2, n_rows, clipped_frac (raw current, sorted by bias). Combine two repeats with
    ``repeat_excess_frac`` / ``fit_series(..., excess=)``.
    """
    ex = extractor or default_extractor()[0]
    rows = []
    for sc, c in zip(scans, centres_nm):
        if sc.repeat != repeat:
            continue
        r = ex(sc, channel, (float(c[0]), float(c[1])), float(r_core_nm), exclude=exclude,
               n_boot=n_boot, seed=seed)
        rows.append((sc.bias_V, r))
    rows.sort(key=lambda t: t[0])
    g = lambda k: np.array([r[k] for _, r in rows], float)  # noqa: E731
    out = {"V": np.array([v for v, _ in rows], float), "D_nA": g("I_nA"), "D_err_nA": g("I_err_nA"),
           "S_nA": g("I_surface_nA"), "S_err_nA": g("I_surface_err_nA"), "dI_err_nA": g("dI_err_nA"),
           "n_rows": g("n_rows"), "clipped_frac": g("clipped_frac"),
           "valid": np.array([float(bool(r.get("valid", True))) for _, r in rows])}
    out["cov_DS_nA2"] = cov_from_errors(out["D_err_nA"], out["S_err_nA"], out["dI_err_nA"])
    return out


def _matched(s0, s1, sel):
    for i, v in enumerate(s0["V"]):
        j = np.nonzero(np.abs(s1["V"] - v) < 1e-6)[0]
        if sel(v) and j.size:
            yield i, int(j[0])


def repeat_excess_frac(s0, s1, offset_nA) -> dict:
    """Scan-to-scan scatter beyond the block bootstrap, per bias branch, from the two repeats.

    Two terms, both proportional to the current (streaks, gain steps and centre scatter all
    scale with |I|; docs/notes_mechanism.md):

    * f (common): every scan's current is multiplied by (1 + e), sd(e) = f, the same for D and
      S of that scan (tip-change gain steps; the proportional streak variance that a block-16
      bootstrap misses on a core only 20-40 rows tall).
    * g (core only): extra independent noise of D with sd g |Sc| (streak left over because
      core and surface weight the rows differently, bursts, centre scatter).

    Method of moments over the biases with both repeats, separately for V > 0 ("pos") and
    V <= 0 ("neg"); Xc are offset-corrected, e the bootstrap errors:
        f^2 = sum_X sum[(X0 - X1)^2 - e0^2 - e1^2] / sum_X sum[X0^2 + X1^2],  X in {D, S}
        g^2 = sum[(q0 - q1)^2 - E0^2 - E1^2] / sum[S0^2 + S1^2],  q = D - S,
              E^2 = e_dI^2 + f^2 (Dc - Sc)^2;  both clipped at 0.
    """
    out = {}
    for br, sel in (("pos", lambda v: v > 1e-9), ("neg", lambda v: v <= 1e-9)):
        num = den = 0.0
        pairs = list(_matched(s0, s1, sel))
        for i, j in pairs:
            for X, E in (("D_nA", "D_err_nA"), ("S_nA", "S_err_nA")):
                a, b = s0[X][i] - offset_nA, s1[X][j] - offset_nA
                ea, eb = s0[E][i], s1[E][j]
                if np.all(np.isfinite([a, b, ea, eb])):
                    num += (a - b) ** 2 - ea ** 2 - eb ** 2
                    den += a ** 2 + b ** 2
        f2 = max(0.0, num / den) if den > 0 else 0.0
        num = den = 0.0
        for i, j in pairs:
            Da, Sa = s0["D_nA"][i] - offset_nA, s0["S_nA"][i] - offset_nA
            Db, Sb = s1["D_nA"][j] - offset_nA, s1["S_nA"][j] - offset_nA
            Ea2 = s0["dI_err_nA"][i] ** 2 + f2 * (Da - Sa) ** 2
            Eb2 = s1["dI_err_nA"][j] ** 2 + f2 * (Db - Sb) ** 2
            if np.all(np.isfinite([Da, Sa, Db, Sb, Ea2, Eb2])):
                num += ((Da - Sa) - (Db - Sb)) ** 2 - Ea2 - Eb2
                den += Sa ** 2 + Sb ** 2
        g2 = max(0.0, num / den) if den > 0 else 0.0
        out[br], out[f"g_{br}"], out[f"n_{br}"] = math.sqrt(f2), math.sqrt(g2), len(pairs)
    return out


def apply_excess(series, excess, offset_nA) -> dict:
    """Series with the repeat-calibrated terms added (``repeat_excess_frac``):
    var D += f^2 Dc^2 + g^2 Sc^2, var S += f^2 Sc^2, cov(D, S) += f^2 Dc Sc,
    var(D - S) += f^2 (Dc - Sc)^2 + g^2 Sc^2 (Dc, Sc offset-corrected; f, g by branch)."""
    s = dict(series)
    pos = s["V"] > 1e-9
    f = np.where(pos, excess.get("pos", 0.0), excess.get("neg", 0.0))
    g = np.where(pos, excess.get("g_pos", 0.0), excess.get("g_neg", 0.0))
    Dc, Sc = s["D_nA"] - offset_nA, s["S_nA"] - offset_nA
    s["D_err_nA"] = np.sqrt(s["D_err_nA"] ** 2 + (f * Dc) ** 2 + (g * Sc) ** 2)
    s["S_err_nA"] = np.sqrt(s["S_err_nA"] ** 2 + (f * Sc) ** 2)
    s["dI_err_nA"] = np.sqrt(s["dI_err_nA"] ** 2 + (f * (Dc - Sc)) ** 2 + (g * Sc) ** 2)
    s["cov_DS_nA2"] = series["cov_DS_nA2"] + f * f * Dc * Sc
    return s


def _series_ok(s, max_clipped=0.05):
    return (np.isfinite(s["D_nA"]) & np.isfinite(s["S_nA"]) & (s["D_err_nA"] > 0) & (s["S_err_nA"] > 0)
            & ~(s["clipped_frac"] > max_clipped) & (np.asarray(s.get("valid", 1.0)) > 0))


def fit_series(series, offset, *, excess=None, branch="full", models=mdl.MODELS, max_clipped=0.05,
               d_keep=None):
    """smooth_surface + fit_all + select_model on an ``extract_series`` dict.

    excess: ``repeat_excess_frac`` result (None: bootstrap errors only). Biases with more than
    ``max_clipped`` of the core clipped, or ``valid`` false (radial.core_current), are dropped.
    d_keep: optional boolean mask over the series: only these biases enter the D fit, while the
    surface still uses every usable bias (e.g. D only at biases with a fitted centre).
    Returns (fits, sel, surface).
    """
    s = apply_excess(series, excess, offset[0]) if excess else series
    ok = _series_ok(s, max_clipped)
    surf = smooth_surface(s["V"][ok], s["S_nA"][ok], s["S_err_nA"][ok], offset=offset)
    okd = ok if d_keep is None else ok & np.asarray(d_keep, bool)
    fits = fit_all(s["V"][okd], s["D_nA"][okd], s["D_err_nA"][okd], surf, branch=branch, models=models,
                   cov_DS_nA2=s["cov_DS_nA2"][okd])
    return fits, select_model(fits), surf


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

MODEL_COLORS = {"M0": "#257de0", "M1": "#f47230", "M2": "#00b894", "M3": "#f2a600",
                "M1+M2": "#ee7fac", "M1+M3": "#008a17"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def plot_fit(path, fits, surface, *, sel=None, title="", truth_D=None, excluded=None,
             s_label="S (surface, same rows)"):
    """Fit figure: (a) S, D and the model curves (symlog current), (b) D - S contrast with the
    model contrasts, (c) normalised residuals (D - model) / sqrt(C_ii) against bias.

    Everything is in the offset-corrected frame of the fit (I - I0). ``truth_D``: optional
    (V, D) noise-free curve (simulations) drawn dashed. ``excluded``: optional list of
    (V, D_corr, label) of measured biases left out of the fit, drawn as crosses in (a).
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415
    fits = {m: f for m, f in fits.items() if not m.startswith("_")}
    f0 = next(iter(fits.values()))
    Vu, Dc = f0["V_used"], f0["D_corr_nA"]
    Vs = surface.V
    vfine = np.linspace(Vu.min(), Vu.max(), 400)
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 9.5), sharex=True,
                           gridspec_kw={"height_ratios": [2.2, 1.6, 1.6]})
    lt = max(1e-3, float(np.nanpercentile(np.abs(surface.S_nA), 20)))
    a = ax[0]
    a.errorbar(Vs, surface.S_nA, surface.S_err_nA, fmt="s", ms=3.5, color=INK2, mfc="white",
               lw=1, label=s_label, zorder=3)
    vs_f = np.linspace(*surface.domain_V, 400)
    a.plot(vs_f, surface(vs_f), color=INK2, lw=1, alpha=0.8, zorder=2)
    a.plot(Vu, Dc, "o", ms=4, color=INK, label="D (core)", zorder=4)
    curves = {}
    for m, f in fits.items():
        p = f["params"]
        x = mdl.s_argument(m, vfine, dV_V=p["dV_V"], alpha=p["alpha"])
        okx = surface.in_domain(x)
        y = np.full(vfine.shape, np.nan)
        y[okx] = p["T"] * surface(x[okx])
        curves[m] = y
        lab = f"{m}  chi2/n {f['chi2'] / f['n']:.2f}"
        if sel is not None:
            lab += f", dBIC {sel['dbic'][m]:.1f}"
        a.plot(vfine, y, color=MODEL_COLORS[m], lw=2 if (sel and sel["best"] == m) else 1.4, label=lab)
    if truth_D is not None:
        a.plot(truth_D[0], truth_D[1], "--", color=INK, lw=1, label="true D (noise-free)")
    for j, (xv, yv, lab) in enumerate(excluded or ()):
        if len(xv):
            mk, col = (("x", "#c0392b"), ("+", INK2), ("*", "#8e44ad"))[min(j, 2)]
            a.plot(xv, yv, mk, ms=7, mew=1.5, color=col, label=lab, zorder=5)
    a.set_yscale("symlog", linthresh=lt)
    a.set_ylabel("current I - I0 (nA, symlog)")
    a.legend(fontsize=7, ncol=2, frameon=False)
    b = ax[1]
    Sx = surface(Vu)
    b.axhline(0, color=INK2, lw=0.8)
    b.plot(Vu, Dc - Sx, "o", ms=4, color=INK, label="D - S_model", zorder=4)
    for m, y in curves.items():
        b.plot(vfine, y - surface(vfine), color=MODEL_COLORS[m], lw=1.4)
    lt_c = max(1e-4, 3 * float(np.nanmedian(f0["err_eff_nA"])))
    b.set_yscale("symlog", linthresh=lt_c, linscale=2.0)
    b.set_ylabel("contrast D - S_model (nA, symlog)")
    c = ax[2]
    c.axhline(0, color=INK2, lw=0.8)
    for lvl in (-2, 2):
        c.axhline(lvl, color=GRID, lw=1.2, ls="--")
    lim = 6.0
    for m, f in fits.items():
        z = f["resid_nA"] / f["err_eff_nA"]
        zc = np.clip(z, -lim, lim)
        c.plot(f["V_used"], zc, "-", lw=1, color=MODEL_COLORS[m])
        out = np.abs(z) > lim
        c.plot(f["V_used"][~out], zc[~out], "o", ms=2.5, color=MODEL_COLORS[m])
        c.plot(f["V_used"][out], zc[out], "D", ms=5, color=MODEL_COLORS[m], mfc="white")
    c.set_ylim(-lim * 1.08, lim * 1.08)
    c.set_ylabel("(D - model) / sigma_eff")
    c.set_xlabel("bias V (V);  open diamonds: |residual| > 6 sigma, drawn at +-6")
    if sel is not None:
        title = f"{title}\nselected: {sel['selected']}" + (
            f" ({', '.join(sel['indistinguishable'])})" if sel["indistinguishable"] else "")
    title += f"   V_used {Vu.min():+.1f}..{Vu.max():+.1f} V (n={len(Vu)}), offset-corrected (I0 = {f0['I_offset_nA']:+.4f} nA)"
    fig.suptitle(title, fontsize=8.5)
    for z in ax:
        z.grid(True, color=GRID, lw=0.6)
        z.set_axisbelow(True)
        for s in ("top", "right"):
            z.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Synthetic calibration
# --------------------------------------------------------------------------

def sim_frame():
    """Surface and case ranges of the calibration: a true instrument offset that the analysis
    subtracts (docs/notes_simulate.md, "Frame (offset)")."""
    from . import simulate as sim  # noqa: PLC0415
    surface = sim.default_surface_iv(sim.MEASURED_ZERO_BIAS_NA)
    ranges = sim.CaseRanges(offset_nA=(-0.024, -0.017))
    return surface, ranges


def _true_core_mean(truth, k, scan, centre_nm, r_core_nm, V):
    """Noise-free mechanism-only mean current (nA, offset-free) over the core pixels at the true centre."""
    X, Y = scan.coords_nm()
    r = np.hypot(X - centre_nm[0], Y - centre_nm[1])
    rr = r[r < r_core_nm]
    return np.array([float(np.mean(truth.D_mech(np.full(rr.shape, v), k, rr))) for v in V])


SERIES_KEYS = ("V", "D_nA", "D_err_nA", "S_nA", "S_err_nA", "dI_err_nA", "n_rows", "clipped_frac")


def extract_case(i, seed=0, *, extractor=None, kind="null", jitter_nm=SIM_TRACK_JITTER_NM,
                 channel="trace"):
    """Render synthetic case i and extract each defect's D(V), S(V) the way the real analysis does.

    Both repeats (0 and 1) of ``channel``. Centres: truth per scan plus Gaussian jitter
    (``jitter_nm`` per axis). Core radius: the true half-contrast radius of g(r),
    sqrt(2 ln 2) sigma. Surface exclusion: discs of max(15 nm, 4 sigma) around every defect.
    Returns a list of per-defect dicts (series per repeat under "r0", "r1", plus truth).
    """
    from . import simulate as sim  # noqa: PLC0415
    surface, ranges = sim_frame()
    cfg, rseed = sim.case_config(i, seed, kind, ranges=ranges, surface=surface)
    sw = sim.make_sweep(cfg, rseed)
    tr = sw.truth
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(i), 77]))
    cen = tr.centre_nm + rng.normal(0.0, jitter_nm, tr.centre_nm.shape)
    oseed = int(np.random.SeedSequence([int(seed), int(i), 78]).generate_state(1)[0])
    I0, e0 = fit_offset_nA(cfg.dataset, truth=tr, seed=oseed)
    ex = extractor or default_extractor()[0]
    excl_r = [max(15.0, 4.0 * dd.sigma_nm) for dd in tr.defects]
    out = []
    for k, d in enumerate(tr.defects):
        rc = HALF_MAX_SIGMA * d.sigma_nm
        rec = {"case": int(i), "seed": int(seed), "defect": d.label, "model": d.model, "T_true": d.T,
               "dV_true": d.dV_V, "alpha_true": d.alpha, "sigma_nm": d.sigma_nm, "r_core_nm": rc,
               "ring": d.ring is not None, "offset_true_nA": tr.offset_nA, "I0_nA": I0, "I0_err_nA": e0,
               "direction": cfg.direction, "drop_first": cfg.drop_first_scan}
        j_mid = None
        for rep in (0, 1):
            res = []
            for j, sc in enumerate(sw.scans):
                if sc.repeat != rep:
                    continue
                discs = [(cen[j, q, 0], cen[j, q, 1], excl_r[q]) for q in range(len(tr.defects))]
                others = tuple(dsc for q, dsc in enumerate(discs) if q != k)
                res.append((sc.bias_V, ex(sc, channel, tuple(cen[j, k]), rc, exclude=others, mask_discs=discs,
                                          n_boot=N_BOOT, seed=0)))
                j_mid = j if j_mid is None and abs(sc.bias_V) < 1e-9 else j_mid
            res.sort(key=lambda t: t[0])
            ser = {"V": np.array([v for v, _ in res])}
            for key, src in (("D_nA", "I_nA"), ("D_err_nA", "I_err_nA"), ("S_nA", "I_surface_nA"),
                             ("S_err_nA", "I_surface_err_nA"), ("dI_err_nA", "dI_err_nA"),
                             ("n_rows", "n_rows"), ("clipped_frac", "clipped_frac")):
                ser[key] = np.array([r[src] for _, r in res], float)
            ser["valid"] = np.array([float(bool(r.get("valid", True))) for _, r in res])
            rec[f"r{rep}"] = ser
        V = rec["r0"]["V"]
        rec["V_true"] = V
        rec["D_true_nA"] = _true_core_mean(tr, k, sw.scans[j_mid], tr.centre_nm[j_mid, k], rc, V)
        rec["S_true_nA"] = tr.S(V)
        out.append(rec)
    return out


def _cache_path(i, seed, tag):
    return CACHE_DIR / f"cases_{tag}" / f"case_s{seed}_{i:04d}.json"


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def _from_json(recs):
    out = []
    for r in recs:
        r = dict(r)
        for rep in ("r0", "r1"):
            r[rep] = {k: np.asarray(v, float) for k, v in r[rep].items()}
        for k in ("V_true", "D_true_nA", "S_true_nA"):
            r[k] = np.asarray(r[k], float)
        out.append(r)
    return out


def _extract_cached(args):
    i, seed, tag, refresh = args
    p = _cache_path(i, seed, tag)
    if p.is_file() and not refresh:
        return _from_json(json.loads(p.read_text()))
    ex = core_current_private if tag.startswith("private") else default_extractor()[0]
    recs = extract_case(i, seed, extractor=ex)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_jsonable(recs)))
    return _from_json(json.loads(p.read_text()))


def _series_of(ser):
    s = {k: ser[k] for k in SERIES_KEYS}
    s["valid"] = ser.get("valid", np.ones(len(ser["V"])))
    s["cov_DS_nA2"] = cov_from_errors(ser["D_err_nA"], ser["S_err_nA"], ser["dI_err_nA"])
    return s


def pseudo_true(rec, fit):
    """Parameters of the true model fitted to the noise-free core mean (true S, same V_used,
    weights = the fit's effective errors): what the core-mean fit should recover. For M1 this
    is exactly T_eff = 1 + (T - 1) mean(g) over the core; M2 and M3 are diluted similarly
    (and are not exactly of model form after averaging over the core)."""
    S_true = sim_frame()[0]
    V = rec["V_true"]
    surf = _ExactSurface(S_true, (float(V.min()), float(V.max())))
    Vu = fit["V_used"]
    m = np.isin(np.round(V, 6), np.round(Vu, 6))
    f = fit_model(fit["model"], V[m], rec["D_true_nA"][m], fit["err_eff_nA"], surf, ci=False)
    return f["params"]


def calibrate_record(rec, *, branches=("full",), use_excess=True) -> list[dict]:
    """Fit one synthetic defect series (repeat 0); one row per branch with selection, CIs, truth."""
    rows = []
    s0, s1 = _series_of(rec["r0"]), _series_of(rec["r1"])
    offset = (rec["I0_nA"], rec["I0_err_nA"])
    excess = repeat_excess_frac(s0, s1, offset[0]) if use_excess else None
    for br in branches:
        fits, sel, surf = fit_series(s0, offset, excess=excess, branch=br)
        tm = rec["model"]
        ft = fits[tm]
        row = {k: rec[k] for k in ("case", "seed", "defect", "model", "T_true", "dV_true", "alpha_true",
                                   "sigma_nm", "r_core_nm", "ring", "offset_true_nA", "I0_nA", "I0_err_nA")}
        ex_ = excess or {}
        row.update(branch=br, excess_pos=ex_.get("pos", 0.0), excess_neg=ex_.get("neg", 0.0),
                   excess_g_pos=ex_.get("g_pos", 0.0), excess_g_neg=ex_.get("g_neg", 0.0),
                   n_used=ft["n"], V_lo=float(ft["V_used"].min()), V_hi=float(ft["V_used"].max()),
                   chi2_true_model=ft["chi2"], selected=sel["selected"], best=sel["best"],
                   indistinguishable=";".join(sel["indistinguishable"]),
                   at_bound=";".join(ft["at_bound"]), domain_limited=";".join(ft["domain_limited"]))
        for m in mdl.MODELS:
            row[f"bic_{m}"] = fits[m]["bic"]
        pt = pseudo_true(rec, ft)
        for p in mdl.PARAMS[tm]:
            lo, hi = ft["ci95"][p]
            row[f"{p}_pt"] = pt[p]
            row[f"{p}_fit"] = ft["params"][p]
            row[f"{p}_lo"], row[f"{p}_hi"] = lo, hi
            row[f"{p}_covered"] = bool(lo <= pt[p] <= hi)
        rows.append(row)
    return rows


def _calibrate_case(args):
    """Worker: extract (cached) and fit one case; returns its rows."""
    i, seed, tag, refresh = args
    recs = _extract_cached((i, seed, tag, refresh))
    rows = []
    for rec in recs:
        try:
            rows += calibrate_record(rec)
        except Exception as exc:  # noqa: BLE001  (recorded, never silently dropped)
            rows.append({"case": i, "seed": seed, "defect": rec["defect"], "model": rec["model"],
                         "error": repr(exc)})
    return rows


def selection_at(row, thr) -> dict:
    """select_model from the stored BICs of a calibration row at threshold ``thr``."""
    fake = {m: {"bic": float(row[f"bic_{m}"])} for m in mdl.MODELS}
    return select_model(fake, dbic_threshold=thr)


def threshold_scan(rows, thresholds) -> list[dict]:
    """Honesty of the selection rule against the threshold.

    For each threshold: unique = a single model selected; wrong_unique = selected != true;
    set_contains_true = true model in the reported set ({selected} or the indistinguishable
    list); wrong_rate = wrong_unique / unique (with a 95 % Wilson upper bound).
    """
    out = []
    for thr in thresholds:
        n = len(rows)
        uniq = wrong = contain = nd = 0
        for r in rows:
            s = selection_at(r, thr)
            reported = [s["selected"]] if s["selected"] != "not distinguishable" else s["indistinguishable"]
            if s["selected"] != "not distinguishable":
                uniq += 1
                wrong += s["selected"] != r["model"]
            else:
                nd += 1
            contain += r["model"] in reported
        rate = wrong / uniq if uniq else float("nan")
        out.append({"dbic_threshold": thr, "n": n, "unique": uniq, "not_distinguishable": nd,
                    "wrong_unique": wrong, "wrong_rate": rate, "wrong_rate_hi95": _wilson_hi(wrong, uniq),
                    "set_contains_true": contain / n if n else float("nan")})
    return out


def _wilson_hi(k, n, z=1.96):
    if n == 0:
        return float("nan")
    p = k / n
    c = (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    return float(c)


def _wilson_lo(k, n, z=1.96):
    if n == 0:
        return float("nan")
    p = k / n
    c = (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    return float(c)


def coverage_table(rows) -> list[dict]:
    """Coverage of the 95 % intervals of the true model's parameters (pseudo-true values)."""
    out = []
    groups = [("all", lambda r: True)] + [(m, (lambda mm: lambda r: r["model"] == mm)(m)) for m in mdl.MODELS[1:]]
    for p in PARAM_NAMES:
        for gname, g in groups:
            vals = [bool(r[f"{p}_covered"]) for r in rows if g(r) and r.get(f"{p}_covered") not in (None, "")]
            if not vals:
                continue
            k, n = sum(vals), len(vals)
            out.append({"param": p, "true_model": gname, "n": n, "covered": k, "coverage": k / n,
                        "lo95": _wilson_lo(k, n), "hi95": _wilson_hi(k, n)})
    return out


def confusion(rows, thr) -> tuple[list[str], list[str], np.ndarray]:
    cols = list(mdl.MODELS) + ["not distinguishable"]
    M = np.zeros((len(mdl.MODELS), len(cols)), int)
    for r in rows:
        s = selection_at(r, thr)
        M[mdl.MODELS.index(r["model"]), cols.index(s["selected"])] += 1
    return list(mdl.MODELS), cols, M


def _write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def plot_calibration(path, rows, thr):
    """Pulls (fit - pseudo-true) / half-width of the 95 % interval * 1.96, and the confusion table."""
    import matplotlib.pyplot as plt  # noqa: PLC0415
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    a = ax[0]
    bins = np.linspace(-5, 5, 41)
    xs = np.linspace(-5, 5, 300)
    for p, col in zip(PARAM_NAMES, ("#257de0", "#f47230", "#00b894")):
        z = []
        for r in rows:
            if r.get(f"{p}_covered") in (None, ""):
                continue
            est, pt, lo, hi = (float(r[f"{p}_{s}"]) for s in ("fit", "pt", "lo", "hi"))
            half = (hi - est) if pt > est else (est - lo)
            if half > 0:
                z.append(1.96 * (est - pt) / half)
        z = np.clip(np.array(z), -4.99, 4.99)
        cov = np.mean(np.abs(z) <= 1.96) if len(z) else float("nan")
        a.hist(z, bins=bins, histtype="step", lw=2, color=col, density=True,
               label=f"{p}: n={len(z)}, |pull|<=1.96: {cov:.1%}")
    a.plot(xs, np.exp(-0.5 * xs ** 2) / math.sqrt(2 * math.pi), color=INK2, lw=1, ls="--", label="N(0, 1)")
    a.axvline(-1.96, color=GRID), a.axvline(1.96, color=GRID)
    a.set_xlabel("pull = 1.96 (fit - pseudo-true) / (95 % half-width on that side); clipped at +-5")
    a.set_ylabel("density")
    a.set_title("true-model fits: interval calibration", fontsize=10)
    a.legend(fontsize=8, frameon=False)
    b = ax[1]
    rlab, clab, M = confusion(rows, thr)
    frac = M / np.maximum(M.sum(axis=1, keepdims=True), 1)
    b.imshow(frac, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                b.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=9,
                       color="white" if frac[i, j] > 0.6 else INK)
    b.set_xticks(range(len(clab)), [c.replace("not distinguishable", "not\ndistinguishable") for c in clab], fontsize=8)
    b.set_yticks(range(len(rlab)), rlab, fontsize=8)
    b.set_xlabel("selected model")
    b.set_ylabel("true model")
    b.set_title(f"confusion (counts; shade = row fraction), dBIC threshold {thr:g}", fontsize=10)
    for z in (a,):
        for s in ("top", "right"):
            z.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def demo_fit_figures(cases, seed, tag, out_dir):
    """Fit figures for a few synthetic defects (demonstrates plot_fit)."""
    paths = []
    for (i, k) in cases:
        rec = _extract_cached((i, seed, tag, False))[k]
        s0, s1 = _series_of(rec["r0"]), _series_of(rec["r1"])
        offset = (rec["I0_nA"], rec["I0_err_nA"])
        excess = repeat_excess_frac(s0, s1, offset[0])
        fits, sel, surf = fit_series(s0, offset, excess=excess)
        tp = {p: rec[f"{p if p != 'dV_V' else 'dV'}_true"] for p in ("T", "dV_V", "alpha")}
        tstr = ", ".join(f"{p}={tp[p]:.3g}" for p in mdl.PARAMS[rec["model"]]) or "-"
        title = (f"synthetic case {i} defect {rec['defect']}: true {rec['model']} ({tstr}; core values, "
                 f"r_core {rec['r_core_nm']:.1f} nm)")
        p = out_dir / f"fit_demo_case{i}_{rec['defect']}.png"
        plot_fit(p, fits, surf, sel=sel, title=title,
                 truth_D=(rec["V_true"], rec["D_true_nA"] + rec["offset_true_nA"] - offset[0]))
        paths.append(p)
    return paths


# --------------------------------------------------------------------------
# Real data: Datasets 1 and 2 (contract decisions 6 and 7)
# --------------------------------------------------------------------------

REAL_DATASETS = (1, 2)
REAL_DEFECTS = ("A", "B")
BRANCHES = ("full", "pos", "neg")
BRIGHT_WINDOW_V = (-0.7, -0.1)  # union of the bright windows in notes_radial.md (A, B; D1, D2)
OUTSIDE_NEG_MAX_V = -0.8  # "negative branch outside the bright window": V <= -0.8 V
PRIMARY_KEY = "rule|same_rows"
# contract decision 9: D2 acq 0 and 1 (-2.0 V) are an anomalous junction state; the main fits exclude
# them, a sensitivity run keeps them (column includes_d2_acq01)
ANOMALOUS_ACQ = {2: (0, 1)}
FIT_FIELDS = ["dataset", "defect", "channel", "repeat", "branch", "r_core_scale", "r_core_nm", "model", "T",
              "T_lo", "T_hi", "dV_V", "dV_lo_V", "dV_hi_V", "alpha", "alpha_lo", "alpha_hi", "chi2", "n", "k",
              "bic", "dbic", "at_bound", "alpha_gt_1", "M2_I0_nA", "selected", "indistinguishable_from",
              "ci_at_limit", "surface_kind", "offset_corrected", "I_offset_nA", "radius_variant",
              "includes_d2_acq01", "centres", "series_selected", "errors", "f_pos", "f_neg", "g_pos", "g_neg", "n_pairs_pos",
              "n_pairs_neg", "V_min_used", "V_max_used", "single_repeat_V", "excluded_V", "status"]
RADIAL_FIT_FIELDS = ["dataset", "defect", "includes_d2_acq01", "channel", "repeat", "branch", "r_lo_nm", "r_hi_nm", "r_nm", "model",
                     "T", "T_lo", "T_hi", "dV_V", "dV_lo_V", "dV_hi_V", "alpha", "alpha_lo", "alpha_hi", "chi2",
                     "n", "k", "bic", "dbic", "at_bound", "alpha_gt_1", "selected", "indistinguishable_from",
                     "ci_at_limit", "offset_corrected", "I_offset_nA", "errors", "f_pos", "f_neg", "g_pos", "g_neg", "status"]
WINDOW_FIELDS = ["dataset", "defect", "radius_variant", "surface_kind", "includes_d2_acq01", "centres", "channel", "repeat", "scope", "V_lo",
                 "V_hi", "model", "T", "T_lo", "T_hi", "dV_V", "dV_lo_V", "dV_hi_V", "alpha", "alpha_lo",
                 "alpha_hi", "chi2", "n", "dbic", "at_bound", "ci_at_limit", "scope_selected", "chi2_window", "n_window",
                 "mean_z_window"]
_EXTRACT_KEYS = ("I_nA", "I_err_nA", "I_surface_nA", "I_surface_err_nA", "dI_nA", "dI_err_nA", "n_px", "n_rows",
                 "clipped_frac", "cover_frac", "surface_kind", "valid", "reason")


def real_variants(dataset, defect, core=None) -> list[dict]:
    """Radius/surface variants of decision 6: the rule radius, 0.5x, 1.5x and the strongest
    negative-bias radius with the same-row surface, plus the rule radius with the local annulus."""
    from . import radial  # noqa: PLC0415
    row = (core or radial.load_core_radius())[(dataset, defect)]
    r, rn = float(row["r_core_nm"]), float(row["r_core_negV_nm"])
    out = [dict(variant=v, scale=sc, r_core_nm=sc * r, surface="same_rows")
           for v, sc in (("rule", 1.0), ("0.5x", 0.5), ("1.5x", 1.5))]
    out.append(dict(variant="negV", scale=rn / r, r_core_nm=rn, surface="same_rows"))
    out.append(dict(variant="rule", scale=1.0, r_core_nm=r, surface="annulus"))
    for v in out:
        v["key"] = f"{v['variant']}|{v['surface']}"
    return out


def _real_cache(dataset, defect, n_boot, seed, centres="main"):
    tag = "" if centres == "main" else "_" + {"interp+xerr": "interp_plus", "interp-xerr": "interp_minus",
                                              "anchored": "anchored"}[centres]
    return CACHE_DIR / f"real_d{dataset}_{defect}_b{n_boot}_s{seed}{tag}.json"


# centre sensitivity variants (extracted for the primary variant only):
#   interp+xerr / interp-xerr: this defect's interpolated (not `fitted`) centres moved by +/- x_err_nm in x
#   (contract decision 11); anchored: D2 A centres from results/tracking/dataset2_anchored_sensitivity.csv
#   (decision 8, reverted to a sensitivity)
CENTRE_VARIANTS = ("interp+xerr", "interp-xerr")
ANCHORED_CSV = REPO / "results" / "tracking" / "dataset{d}_anchored_sensitivity.csv"


def _anchored_rows(dataset, defect) -> dict:
    p = Path(str(ANCHORED_CSV).format(d=dataset))
    if not p.is_file():
        return {}
    from . import tracking  # noqa: PLC0415
    return {r["acq_index"]: r for r in tracking.load_centres(dataset, path=p) if r["defect"] == defect}


def centre_variants(dataset, defect) -> tuple:
    return CENTRE_VARIANTS + (("anchored",) if _anchored_rows(dataset, defect) else ())


def _shift_centres(centres, defect, mode, dataset):
    """Copy of the centre rows with this defect's centres changed for a sensitivity variant."""
    out = []
    anch = _anchored_rows(dataset, defect) if mode == "anchored" else {}
    for r in centres:
        r = dict(r)
        if r["defect"] == defect:
            if mode in ("interp+xerr", "interp-xerr") and r.get("status") != "fitted":
                sgn = 1.0 if mode == "interp+xerr" else -1.0
                r["x_nm"] = float(r["x_nm"]) + sgn * float(r["x_err_nm"])
                r["status"] = f"{r.get('status', '')}{'+' if sgn > 0 else '-'}xerr"
            elif mode == "anchored" and r["acq_index"] in anch:
                a = anch[r["acq_index"]]
                r.update(x_nm=a["x_nm"], y_nm=a["y_nm"], status=f"{a.get('status', '')}+anchored")
        out.append(r)
    return out


def _inputs_stamp(dataset, defect, centres="main") -> dict:
    """sha1 of the inputs an extraction depends on (the dataset's centres table, this defect's
    core_radius.csv row, the auditor's mask, the adopted offset row of offsets.csv), so a
    regenerated input invalidates the cache."""
    import hashlib  # noqa: PLC0415
    files = {"centres": REPO / "results" / "tracking" / f"dataset{dataset}_centres.csv",
             "mask": REPO / "results" / "cache" / "audit" / f"mask_d{dataset}.json"}
    out = {k: (hashlib.sha1(p.read_bytes()).hexdigest() if p.is_file() else "") for k, p in files.items()}
    cr = REPO / "results" / "radial" / "core_radius.csv"
    row = ""
    if cr.is_file():
        with open(cr, newline="") as fh:
            row = next((",".join(r.values()) for r in csv.DictReader(fh)
                        if r.get("dataset") == str(dataset) and r.get("defect") == defect), "")
    out["core_radius_row"] = hashlib.sha1(row.encode()).hexdigest()
    # radial.core_current subtracts the adopted offset, so the cached currents depend on it
    out["adopted_offset"] = repr(_read_offsets().get((int(dataset), "adopted")))
    if centres == "anchored":
        p = Path(str(ANCHORED_CSV).format(d=dataset))
        out["anchored"] = hashlib.sha1(p.read_bytes()).hexdigest() if p.is_file() else ""
    return out


def extract_real(dataset, defect, *, n_boot=N_BOOT, seed=0, refresh=False, centres="main") -> dict:
    """D (core) and S (surface) per scan, channel and variant for one real defect (cached JSON).

    Centres: ``tracking.load_centres``. Surface mask as ``radial.analyse_defect``: the auditor's
    dataset mask plus the discs (auditor radius) of this defect and the other one; the other
    defect's disc is also excluded from the core. ``radial.core_current`` with n_boot, seed and
    16-row blocks; surface "same_rows", or "annulus" from ``radial.ANNULUS_R_IN_NM[defect]`` to
    30 nm. Raw current (the fit subtracts the offset). centres: "main", or a centre sensitivity
    variant ("interp+xerr", "interp-xerr", "anchored"; primary radius/surface variant only).
    """
    path = _real_cache(dataset, defect, n_boot, seed, centres)
    stamp = _inputs_stamp(dataset, defect, centres)
    if path.is_file() and not refresh:
        cached = json.loads(path.read_text())
        if cached.get("inputs") == stamp:
            return cached
    from . import audit, radial, tracking  # noqa: PLC0415
    scans = io.load_dataset(dataset)
    mode = centres
    centres = tracking.load_centres(dataset)
    spec = audit.mask_spec(dataset, scans)
    radii = radial._label_radii(scans, centres, spec, None)
    if mode != "main":
        centres = _shift_centres(centres, defect, mode, dataset)
    by = {(r["acq_index"], r["defect"]): r for r in centres}
    variants = real_variants(dataset, defect)
    if mode != "main":
        variants = [v for v in variants if v["key"] == PRIMARY_KEY]
    base, rows = None, []
    for sc in scans:
        c = by.get((sc.acq_index, defect))
        if c is None or not (np.isfinite(c["x_nm"]) and np.isfinite(c["y_nm"])):
            continue
        xy = (float(c["x_nm"]), float(c["y_nm"]))
        others = [(float(o["x_nm"]), float(o["y_nm"]), radii[o["defect"]]) for (a, lab), o in by.items()
                  if a == sc.acq_index and lab != defect and np.isfinite(o["x_nm"]) and np.isfinite(o["y_nm"])]
        if base is None:
            base = audit.mask_from_spec(sc, spec)
        smask = base | radial._discs_mask(sc, others + [(xy[0], xy[1], radii[defect])])
        for v in variants:
            r_in = radial.ANNULUS_R_IN_NM[defect] if v["surface"] == "annulus" else None
            for ch in io.CHANNELS:
                r = radial.core_current(sc, ch, xy, v["r_core_nm"], exclude=others, n_boot=n_boot, seed=seed,
                                        surface_mask=smask, surface=v["surface"], annulus_r_in_nm=r_in)
                rows.append({"key": v["key"], "channel": ch, "repeat": int(sc.repeat), "bias_V": float(sc.bias_V),
                             "acq_index": int(sc.acq_index), "file": sc.file,
                             "centre_status": str(c.get("status", "")), **{k: r[k] for k in _EXTRACT_KEYS}})
    out = {"dataset": dataset, "defect": defect, "n_boot": n_boot, "seed": seed, "block_rows": BLOCK_ROWS,
           "inputs": _inputs_stamp(dataset, defect, mode), "centres": mode,
           "mask_radii_nm": radii, "variants": variants, "rows": rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(out)))
    return json.loads(path.read_text())


def real_series(ext, key, channel, repeat, exclude_acq=()) -> dict:
    """One (variant, channel, repeat) series of an ``extract_real`` result, sorted by bias;
    scans whose acq_index is in ``exclude_acq`` are left out."""
    rows = sorted((r for r in ext["rows"] if r["key"] == key and r["channel"] == channel and r["repeat"] == repeat
                   and r["acq_index"] not in exclude_acq), key=lambda r: r["bias_V"])
    g = lambda k: np.array([np.nan if r[k] is None else float(r[k]) for r in rows], float)  # noqa: E731
    ser = {"V": g("bias_V"), "D_nA": g("I_nA"), "D_err_nA": g("I_err_nA"), "S_nA": g("I_surface_nA"),
           "S_err_nA": g("I_surface_err_nA"), "dI_err_nA": g("dI_err_nA"), "n_rows": g("n_rows"),
           "clipped_frac": np.nan_to_num(g("clipped_frac"), nan=0.0),
           "valid": np.array([float(bool(r["valid"])) for r in rows]),
           "fitted_centre": np.array([r["centre_status"] == "fitted" for r in rows]),
           "surface_kind": [str(r["surface_kind"]) for r in rows]}
    ser["cov_DS_nA2"] = cov_from_errors(ser["D_err_nA"], ser["S_err_nA"], ser["dI_err_nA"])
    return ser


_EXT_MEMO: dict = {}


def _ext(dataset, defect, n_boot, seed, centres="main"):
    k = (dataset, defect, n_boot, seed, centres)
    if k not in _EXT_MEMO:
        _EXT_MEMO[k] = extract_real(dataset, defect, n_boot=n_boot, seed=seed, centres=centres)
    return _EXT_MEMO[k]


def _vstr(V):
    return ";".join(f"{v:+.1f}" for v in V)


def real_series_pair(ext, key, channel, repeat, offset_nA, exclude_acq=()):
    """(series, excess, single-repeat biases) for one (variant, channel, repeat): the repeat terms
    come from both repeats of the same variant and channel; biases with one repeat only (D1
    +2.0 V) do not enter f, g but are fitted with their branch's f, g."""
    s = {r: real_series(ext, key, channel, r, exclude_acq) for r in (0, 1)}
    excess = repeat_excess_frac(s[0], s[1], offset_nA)
    ser, other = s[repeat], s[1 - repeat]
    single = np.array([not np.any(np.abs(other["V"] - v) < 1e-6) for v in ser["V"]])
    return ser, excess, ser["V"][single]


def bright_window_fits(series, offset, *, excess=None, window=BRIGHT_WINDOW_V, outside_max=OUTSIDE_NEG_MAX_V,
                       models=("M0", "M1", "M2", "M3"), max_clipped=0.05) -> dict:
    """Fits restricted to the bright window and to the negative branch outside it.

    The surface uses every usable bias (as in ``fit_series``); only D is restricted. Returns
    {scope: (fits, sel)} for scope "window" (window[0] <= V <= window[1]) and "neg_outside"
    (V <= outside_max), plus "ratio": per-bias Dc / Sc and its 1-sigma error (with the D-S
    covariance), for the usable biases.
    """
    s = apply_excess(series, excess, offset[0]) if excess else series
    ok = _series_ok(s, max_clipped)
    surf = smooth_surface(s["V"][ok], s["S_nA"][ok], s["S_err_nA"][ok], offset=offset)
    V = s["V"]
    out = {}
    for scope, m_ in (("window", ok & (V >= window[0] - 1e-9) & (V <= window[1] + 1e-9)),
                      ("neg_outside", ok & (V <= outside_max + 1e-9))):
        fits = {}
        for m in models:
            try:
                fits[m] = fit_model(m, V[m_], s["D_nA"][m_], s["D_err_nA"][m_], surf, cov_DS_nA2=s["cov_DS_nA2"][m_])
            except (ValueError, DomainError):
                continue
        out[scope] = (fits, select_model(fits) if fits else None)
    Dc, Sc = s["D_nA"][ok] - offset[0], s["S_nA"][ok] - offset[0]
    vD = s["D_err_nA"][ok] ** 2 + offset[1] ** 2
    vS = s["S_err_nA"][ok] ** 2 + offset[1] ** 2
    cv = s["cov_DS_nA2"][ok] + offset[1] ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        q = Dc / Sc
        qe = np.abs(q) * np.sqrt(np.maximum(vD / Dc ** 2 + vS / Sc ** 2 - 2 * cv / (Dc * Sc), 0.0))
    out["ratio"] = {"V": V[ok], "ratio": q, "ratio_err": qe}
    return out


def _window_rows(meta, scope, fits, sel, window):
    rows = []
    for m, f in fits.items():
        r = {**meta, "scope": scope, "V_lo": window[0], "V_hi": window[1], **_fit_row(f, sel)}
        r["scope_selected"] = sel["selected"]
        rows.append(r)
    return rows


def _fit_real_job(args):
    """All branch fits of one (dataset, defect, variant, channel, repeat, centres) series."""
    dataset, defect, key, channel, repeat, centres, n_boot, seed, include_anom = args
    ext = _ext(dataset, defect, n_boot, seed, centres if centres in CENTRE_VARIANTS + ("anchored",) else "main")
    v = next(x for x in ext["variants"] if x["key"] == key)
    offset = real_offset_nA(dataset)
    excl = () if include_anom else ANOMALOUS_ACQ.get(dataset, ())
    ser, excess, single = real_series_pair(ext, key, channel, repeat, offset[0], excl)
    ok = _series_ok(ser)
    d_keep = ser["fitted_centre"] if centres == "fitted_only" else None
    kinds = sorted(set(k for k, o in zip(ser["surface_kind"], ok) if o))
    meta = dict(dataset=dataset, defect=defect, channel=channel, repeat=repeat, r_core_scale=v["scale"],
                r_core_nm=v["r_core_nm"], radius_variant=v["variant"], surface_kind=";".join(kinds),
                includes_d2_acq01=_anom_flag(dataset, include_anom), centres=centres, errors="block16+repeat", f_pos=excess["pos"], f_neg=excess["neg"],
                g_pos=excess["g_pos"], g_neg=excess["g_neg"], n_pairs_pos=excess["n_pos"],
                n_pairs_neg=excess["n_neg"], single_repeat_V=_vstr(single), excluded_V=_vstr(ser["V"][~ok]))
    rows, wrows = [], []
    for br in BRANCHES:
        try:
            fits, sel, surf = fit_series(ser, offset, excess=excess, branch=br, d_keep=d_keep)
        except (ValueError, DomainError) as exc:
            rows.append({**meta, "branch": br, "status": f"failed: {exc}"})
            continue
        Vu = next(f for m, f in fits.items() if not m.startswith("_"))["V_used"]
        for r in fit_table_rows(fits, sel, surf, branch=br, **meta):
            rows.append({**meta, **r, "series_selected": sel["selected"], "V_min_used": float(Vu.min()),
                         "V_max_used": float(Vu.max()), "status": "ok"})
        if br == "full" and centres != "fitted_only":
            wmeta = {k: meta[k] for k in ("dataset", "defect", "radius_variant", "surface_kind", "includes_d2_acq01",
                                          "centres", "channel", "repeat")}
            for m, f in fits.items():
                if m.startswith("_"):
                    continue
                w = (f["V_used"] >= BRIGHT_WINDOW_V[0] - 1e-9) & (f["V_used"] <= BRIGHT_WINDOW_V[1] + 1e-9)
                z = f["resid_nA"][w] / f["err_eff_nA"][w]
                r = {**wmeta, "scope": "full_fit", "V_lo": float(Vu.min()), "V_hi": float(Vu.max()),
                     **_fit_row(f, sel), "scope_selected": sel["selected"], "chi2_window": float(np.sum(z ** 2)),
                     "n_window": int(w.sum()), "mean_z_window": float(np.mean(z)) if z.size else float("nan")}
                wrows.append(r)
            bw = bright_window_fits(ser, offset, excess=excess)
            for scope, win in (("window", BRIGHT_WINDOW_V), ("neg_outside", (-2.0, OUTSIDE_NEG_MAX_V))):
                fs, sl = bw[scope]
                if fs:
                    wrows += _window_rows(wmeta, scope, fs, sl, win)
    return rows, wrows


def _anom_flag(dataset, include_anom):
    return ("yes" if include_anom else "no") if dataset in ANOMALOUS_ACQ else "n/a"


def _fit_radial_job(args):
    rows, offset, branch = args
    return fit_radial(rows, None, models=("M0", "M1", "M2", "M3"), branch=branch, offset=offset,
                      repeat_excess=True)


def _num(r, k):
    v = r.get(k, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def run_real(*, n_boot=N_BOOT, seed=0, workers=5, refresh=False, out_dir=None, datasets=REAL_DATASETS,
             defects=REAL_DEFECTS, radial_fits=True) -> dict:
    """Real-data fits of Datasets 1 and 2 (defects A, B): fit tables, radial fits, window check,
    figures and the D1-vs-D2 comparison in ``out_dir`` (default results/mechanism)."""
    from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415
    from . import radial  # noqa: PLC0415
    out_dir = Path(out_dir) if out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pairs = [(d, lab) for d in datasets for lab in defects]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        ex_jobs = [(d, lab, n_boot, seed, refresh, "main") for d, lab in pairs]
        ex_jobs += [(d, lab, n_boot, seed, refresh, cv) for d, lab in pairs for cv in centre_variants(d, lab)]
        list(pool.map(_extract_job, ex_jobs))
        print(f"extraction done, {time.time() - t0:.0f} s", flush=True)
        jobs = []
        for d, lab in pairs:
            for v in real_variants(d, lab):
                for ch in io.CHANNELS:
                    for rep in (0, 1):
                        jobs.append((d, lab, v["key"], ch, rep, "all", n_boot, seed, False))
                        if v["key"] == PRIMARY_KEY:
                            jobs.append((d, lab, v["key"], ch, rep, "fitted_only", n_boot, seed, False))
                            if d in ANOMALOUS_ACQ:  # decision 9 sensitivity run
                                jobs.append((d, lab, v["key"], ch, rep, "all", n_boot, seed, True))
                            for cv in centre_variants(d, lab):  # decisions 8 and 11 sensitivity runs
                                jobs.append((d, lab, v["key"], ch, rep, cv, n_boot, seed, False))
        fit_rows, win_rows = {p: [] for p in pairs}, []
        for job, (rows, wrows) in zip(jobs, pool.map(_fit_real_job, jobs, chunksize=1)):
            fit_rows[(job[0], job[1])] += rows
            win_rows += wrows
        print(f"series fits done, {time.time() - t0:.0f} s", flush=True)
        rad_rows = {p: [] for p in pairs}
        if radial_fits:
            rjobs, rkeys = [], []
            for d, lab in pairs:
                anom = ANOMALOUS_ACQ.get(d, ())
                prof = [r for r in radial.load_profiles(d, lab) if r["acq_index"] not in anom]
                groups: dict = {}
                for r in prof:
                    groups.setdefault((r["channel"], round(float(r["r_lo_nm"]), 6)), []).append(r)
                for g in sorted(groups):
                    for br in BRANCHES:
                        rjobs.append((groups[g], real_offset_nA(d), br))
                        rkeys.append((d, lab))
            for k, rows in zip(rkeys, pool.map(_fit_radial_job, rjobs, chunksize=4)):
                rad_rows[k] += [{**r, "includes_d2_acq01": _anom_flag(k[0], False)} for r in rows]
            print(f"radial fits done, {time.time() - t0:.0f} s", flush=True)
    order = {"rule|same_rows": 0, "0.5x|same_rows": 1, "1.5x|same_rows": 2, "negV|same_rows": 3, "rule|annulus": 4}
    for (d, lab) in pairs:
        rows = sorted(fit_rows[(d, lab)], key=lambda r: (
            order.get(f"{r['radius_variant']}|{r['surface_kind'].split(';')[0]}", 9), r["centres"] != "all",
            r["includes_d2_acq01"] == "yes",
            r["channel"] != "trace", r["repeat"], BRANCHES.index(r["branch"])))
        _write_csv(out_dir / f"dataset{d}_{lab}_fits.csv", rows, FIT_FIELDS)
        if radial_fits:
            rr = sorted(rad_rows[(d, lab)], key=lambda r: (BRANCHES.index(r["branch"]), r["channel"] != "trace",
                                                            r["repeat"], r["r_lo_nm"]))
            _write_csv(out_dir / f"dataset{d}_{lab}_radial_fits.csv", rr, RADIAL_FIT_FIELDS)
    _write_csv(out_dir / "bright_window.csv", win_rows, WINDOW_FIELDS)
    _write_csv(out_dir / "selection_summary.csv", selection_summary(
        [r for p in pairs for r in fit_rows[p]]), SUMMARY_FIELDS)
    real_figures(out_dir, n_boot=n_boot, seed=seed, pairs=pairs, radial_fits=radial_fits)
    comp = compare_datasets(out_dir, defects=defects)
    print(f"real-data run done, {time.time() - t0:.0f} s", flush=True)
    return {"pairs": pairs, "comparison": comp, "runtime_s": time.time() - t0}


def _extract_job(args):
    d, lab, n_boot, seed, refresh, centres = args
    extract_real(d, lab, n_boot=n_boot, seed=seed, refresh=refresh, centres=centres)
    return d, lab


def load_fits(dataset, defect, path=None) -> list[dict]:
    """Rows of ``dataset{N}_{defect}_fits.csv`` (strings)."""
    path = Path(path) if path else OUT_DIR / f"dataset{dataset}_{defect}_fits.csv"
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


SUMMARY_FIELDS = ["dataset", "defect", "radius_variant", "r_core_nm", "surface_kind", "includes_d2_acq01", "centres", "channel", "repeat",
                  "branch", "series_selected", "best", "within_dbic", "n", "V_min_used", "V_max_used",
                  "chi2_per_n_best", "T", "T_lo", "T_hi", "dV_V", "dV_lo_V", "dV_hi_V", "alpha", "alpha_lo",
                  "alpha_hi", "at_bound", "ci_at_limit", "alpha_gt_1", "M2_I0_nA", "f_pos", "f_neg", "g_pos", "g_neg",
                  "single_repeat_V", "excluded_V"]


def selection_summary(fit_rows) -> list[dict]:
    """One row per series and branch: the selection, the models within DBIC_THRESHOLD, and the
    parameters of the selected model (of the best-BIC model when not distinguishable). The M2_I0_nA
    column is always M2's zero-bias current, whatever the selection."""
    groups: dict = {}
    for r in fit_rows:
        if r.get("status") != "ok":
            continue
        k = tuple(r[c] for c in ("dataset", "defect", "radius_variant", "surface_kind", "includes_d2_acq01",
                                 "centres", "channel", "repeat", "branch"))
        groups.setdefault(k, []).append(r)
    out = []
    for k, rows in groups.items():
        best = min(rows, key=lambda r: _num(r, "bic"))
        sel = rows[0]["series_selected"]
        pick = next((r for r in rows if r["model"] == sel), best)
        m2 = next((r for r in rows if r["model"] == "M2"), {})
        within = [r["model"] for r in sorted(rows, key=lambda r: _num(r, "dbic")) if _num(r, "dbic") < DBIC_THRESHOLD]
        row = {c: pick.get(c, "") for c in SUMMARY_FIELDS}
        row.update(best=best["model"], within_dbic=";".join(within), chi2_per_n_best=_num(best, "chi2") / _num(best, "n"),
                   M2_I0_nA=m2.get("M2_I0_nA", ""), series_selected=sel)
        out.append(row)
    return out


def _style(ax):
    for z in np.atleast_1d(ax).ravel():
        z.grid(True, color=GRID, lw=0.6)
        z.set_axisbelow(True)
        for s in ("top", "right"):
            z.spines[s].set_visible(False)


SERIES_STYLE = {("trace", 0): ("#257de0", "o"), ("trace", 1): ("#00b894", "s"),
                ("retrace", 0): ("#f47230", "^"), ("retrace", 1): ("#8e44ad", "D")}
DATASET_COLORS = {1: "#257de0", 2: "#f47230"}


def plot_real_fit(path, dataset, defect, *, key=PRIMARY_KEY, channel="trace", repeat=0, branch="full",
                  n_boot=N_BOOT, seed=0):
    """``plot_fit`` for one real series, with the excluded and not-fitted biases marked."""
    ext = _ext(dataset, defect, n_boot, seed)
    v = next(x for x in ext["variants"] if x["key"] == key)
    offset = real_offset_nA(dataset)
    excl = ANOMALOUS_ACQ.get(dataset, ())
    ser, excess, single = real_series_pair(ext, key, channel, repeat, offset[0], excl)
    allser = real_series(ext, key, channel, repeat)
    anom = ~np.isin(np.round(allser["V"], 6), np.round(ser["V"], 6)) if excl else np.zeros(len(allser["V"]), bool)
    fits, sel, surf = fit_series(ser, offset, excess=excess, branch=branch)
    ok = _series_ok(ser)
    Vu = next(f for m, f in fits.items() if not m.startswith("_"))["V_used"]
    used = np.isin(np.round(ser["V"], 6), np.round(Vu, 6))
    Dc = ser["D_nA"] - offset[0]
    sl = "S (surface, same rows)" if v["surface"] == "same_rows" else "S (local annulus)"
    title = (f"Dataset {dataset}, defect {defect}: {channel}, repeat {repeat}, branch {branch}; r_core "
             f"{v['r_core_nm']:.2f} nm ({v['variant']}), surface {v['surface']}\n"
             f"errors block-16 + repeat terms f+ {excess['pos']:.3f}, f- {excess['neg']:.3f}, g+ {excess['g_pos']:.3f}, "
             f"g- {excess['g_neg']:.3f}" + (f"; single-repeat biases {_vstr(single)} V" if len(single) else "")
             + ("; D2 acq 0/1 excluded (decision 9)" if excl else ""))
    plot_fit(path, fits, surf, sel=sel, title=title, s_label=sl,
             excluded=[(ser["V"][~ok], Dc[~ok], "excluded (>5 % clipped or invalid)"),
                       (ser["V"][ok & ~used], Dc[ok & ~used], "measured, not in V_used / branch"),
                       (allser["V"][anom], allser["D_nA"][anom] - offset[0],
                        "excluded: D2 acq 0/1 anomalous junction state (decision 9)")])
    return fits, sel, surf


def plot_radial_fits(path, rows, *, dataset, defect, r_core_nm=None, r_max_nm=30.0):
    """T(r) of M1, dV(r) of M2 and alpha(r) of M3 per branch (rows) and the selected model."""
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.lines import Line2D  # noqa: PLC0415
    cols = (("M1", "T", "T_lo", "T_hi", "T (M1)"), ("M2", "dV_V", "dV_lo_V", "dV_hi_V", "dV (M2), V"),
            ("M3", "alpha", "alpha_lo", "alpha_hi", "alpha (M3)"))
    sel_models = ["M0", "M1", "M2", "M3", "not distinguishable"]
    fig, ax = plt.subplots(len(BRANCHES), 4, figsize=(17, 10.5), sharex=True)
    off = {k: (i - 1.5) * 0.06 for i, k in enumerate(SERIES_STYLE)}
    for bi, br in enumerate(BRANCHES):
        for ci, (m, p, lo, hi, lab) in enumerate(cols):
            a = ax[bi, ci]
            for (ch, rep), (col, mk) in SERIES_STYLE.items():
                rr = [r for r in rows if r["branch"] == br and r["model"] == m and r["channel"] == ch
                      and int(r["repeat"]) == rep and r.get("status") == "ok"]
                if not rr:
                    continue
                x = np.array([_num(r, "r_nm") for r in rr]) + off[(ch, rep)]
                y = np.array([_num(r, p) for r in rr])
                yl = np.array([_num(r, lo) for r in rr])
                yh = np.array([_num(r, hi) for r in rr])
                fav = np.array([r["selected"] == m or m in str(r["indistinguishable_from"]).split(";") for r in rr])
                a.errorbar(x, y, [np.clip(y - yl, 0, None), np.clip(yh - y, 0, None)], fmt="none", ecolor=col,
                           elinewidth=0.6, alpha=0.6)
                a.plot(x[fav], y[fav], mk, ms=3.5, color=col, ls="none")
                a.plot(x[~fav], y[~fav], mk, ms=3.5, color=col, mfc="white", ls="none")
            a.axhline({"T": 1.0, "dV_V": 0.0, "alpha": 1.0}[p], color=INK2, lw=0.8)
            if r_core_nm:
                a.axvline(r_core_nm, color=INK2, ls="--", lw=0.8)
            a.set_ylabel(f"{lab}  [{br}]")
            if p == "T":
                a.set_ylim(0, 2.0)
            elif p == "alpha":
                a.set_ylim(0.4, 1.55)
            else:
                a.set_ylim(-0.4, 0.4)
        a = ax[bi, 3]
        for (ch, rep), (col, mk) in SERIES_STYLE.items():
            rr = [r for r in rows if r["branch"] == br and r["model"] == "M0" and r["channel"] == ch
                  and int(r["repeat"]) == rep and r.get("status") == "ok"]
            x = np.array([_num(r, "r_nm") for r in rr])
            y = np.array([sel_models.index(r["selected"]) if r["selected"] in sel_models else np.nan for r in rr])
            a.plot(x, y + off[(ch, rep)] * 3, mk, ms=3, color=col, ls="none")
        a.set_yticks(range(len(sel_models)))
        a.set_yticklabels(sel_models, fontsize=7)
        a.set_ylim(-0.6, len(sel_models) - 0.4)
        a.set_ylabel(f"selected (dBIC {DBIC_THRESHOLD:g})  [{br}]")
        if r_core_nm:
            a.axvline(r_core_nm, color=INK2, ls="--", lw=0.8)
    for a in ax[-1]:
        a.set_xlabel("bin centre r (nm)")
        a.set_xlim(0, r_max_nm)
    handles = [Line2D([], [], color=c, marker=mk, ls="none", label=f"{ch}, repeat {rep}")
               for (ch, rep), (c, mk) in SERIES_STYLE.items()]
    handles.append(Line2D([], [], color=INK2, marker="o", mfc="white", ls="none", label="open: model not selected/tied"))
    handles.append(Line2D([], [], color=INK2, ls="--", label="r_core (rule)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=6, fontsize=8, frameon=False)
    fig.suptitle(f"Dataset {dataset}, defect {defect}: per-bin fits of the radial profile (bin current vs its "
                 f"same-row surface), errors block-16 + per-bin repeat terms, 95 % profile intervals", fontsize=9,
                 y=0.995)
    _style(ax)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_bright_window(path, pairs, *, n_boot=N_BOOT, seed=0, window=BRIGHT_WINDOW_V):
    """Local transmission Dc / Sc against bias for the primary variant (four series per defect),
    with M1's T from the positive branch and from the negative branch outside the window, and the
    window-only M1 and M2 fits."""
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.lines import Line2D  # noqa: PLC0415
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True, sharey=True)
    for a, (d, lab) in zip(ax.ravel(), pairs):
        ext = _ext(d, lab, n_boot, seed)
        offset = real_offset_nA(d)
        a.axvspan(*window, color="#fff3c4", zorder=0)
        a.axhline(1.0, color=INK2, lw=0.8)
        for (ch, rep), (col, mk) in SERIES_STYLE.items():
            ser, excess, _ = real_series_pair(ext, PRIMARY_KEY, ch, rep, offset[0], ANOMALOUS_ACQ.get(d, ()))
            bw = bright_window_fits(ser, offset, excess=excess)
            q = bw["ratio"]
            good = np.isfinite(q["ratio_err"]) & (q["ratio_err"] < 0.25)
            a.errorbar(q["V"][good] + (0.012 if ch == "retrace" else 0) + 0.006 * rep, q["ratio"][good],
                       q["ratio_err"][good], fmt=mk, ms=3.2, color=col, elinewidth=0.7, lw=0)
            if (ch, rep) == ("trace", 0):
                fits_pos, _, _ = fit_series(ser, offset, excess=excess, branch="pos", models=("M1",))
                Tp = fits_pos["M1"]
                a.hlines(Tp["params"]["T"], 0.05, 2.0, color=MODEL_COLORS["M1"], lw=1.5)
                a.fill_between([0.05, 2.0], *Tp["ci95"]["T"], color=MODEL_COLORS["M1"], alpha=0.2, lw=0)
                fo, _ = bw["neg_outside"]
                if "M1" in fo:
                    a.hlines(fo["M1"]["params"]["T"], -2.0, OUTSIDE_NEG_MAX_V, color=MODEL_COLORS["M1"], lw=1.5,
                             ls="-.")
                fw, sw = bw["window"]
                surf = smooth_surface(ser["V"][_series_ok(ser)], ser["S_nA"][_series_ok(ser)],
                                      ser["S_err_nA"][_series_ok(ser)], offset=offset)
                vf = np.linspace(window[0], window[1], 100)
                for m, ls in (("M1", ":"), ("M2", "--")):
                    if m in fw:
                        p = fw[m]["params"]
                        x = mdl.s_argument(m, vf, dV_V=p["dV_V"], alpha=p["alpha"])
                        okx = surf.in_domain(x)
                        a.plot(vf[okx], p["T"] * surf(x[okx]) / surf(vf[okx]), ls, color=MODEL_COLORS[m], lw=1.6)
                txt = [f"trace rep 0: pos-branch M1 T = {Tp['params']['T']:.2f} [{Tp['ci95']['T'][0]:.2f}, "
                       f"{Tp['ci95']['T'][1]:.2f}]"]
                if "M1" in fo:
                    f1 = fo["M1"]
                    txt.append(f"V <= {OUTSIDE_NEG_MAX_V} V: M1 T = {f1['params']['T']:.3f} "
                               f"[{f1['ci95']['T'][0]:.3f}, {f1['ci95']['T'][1]:.3f}], chi2/n {f1['chi2'] / f1['n']:.1f}")
                for m in ("M1", "M2", "M3"):
                    if m in fw:
                        f = fw[m]
                        par = {"M1": f"T {f['params']['T']:.2f}", "M2": f"dV {f['params']['dV_V']:+.3f} V",
                               "M3": f"alpha {f['params']['alpha']:.2f}"}[m]
                        txt.append(f"window {m}: {par}, chi2/n {f['chi2'] / f['n']:.1f}, dBIC {sw['dbic'][m]:.0f}")
                a.text(0.02, 0.98, "\n".join(txt), transform=a.transAxes, va="top", fontsize=7,
                       bbox=dict(facecolor="white", edgecolor=GRID, alpha=0.9))
        a.set_title(f"Dataset {d}, defect {lab} (r_core rule, same-row surface)", fontsize=9)
        a.set_ylim(-0.1, 1.6)
    for a in ax[-1]:
        a.set_xlabel("bias V (V)")
    for a in ax[:, 0]:
        a.set_ylabel("local transmission (D - I0) / (S - I0)")
    handles = [Line2D([], [], color=c, marker=mk, ls="none", label=f"{ch}, rep {rep}")
               for (ch, rep), (c, mk) in SERIES_STYLE.items()]
    handles += [Line2D([], [], color=MODEL_COLORS["M1"], lw=1.5, label="M1 T, positive branch (band: 95 %)"),
                Line2D([], [], color=MODEL_COLORS["M1"], lw=1.5, ls="-.", label=f"M1 T, V <= {OUTSIDE_NEG_MAX_V} V"),
                Line2D([], [], color=MODEL_COLORS["M1"], lw=1.6, ls=":", label="M1 fitted to the window only"),
                Line2D([], [], color=MODEL_COLORS["M2"], lw=1.6, ls="--", label="M2 fitted to the window only")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"Bright window {window[0]:+.1f}..{window[1]:+.1f} V (shaded): points with ratio error < 0.25 "
                 "shown (|S - I0| too small near 0 V); D2 acq 0/1 (-2.0 V) excluded (decision 9)", fontsize=9, y=0.995)
    _style(ax)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=120)
    plt.close(fig)


COMPARE_PARAMS = (("T", "T_lo", "T_hi", ("M1", "M1+M2", "M1+M3")), ("dV_V", "dV_lo_V", "dV_hi_V", ("M2", "M1+M2")),
                  ("alpha", "alpha_lo", "alpha_hi", ("M3", "M1+M3")))
COMPARE_FIELDS = ["defect", "branch", "channel", "repeat", "model", "param", "D1", "D1_lo", "D1_hi", "D2", "D2_lo",
                  "D2_hi", "overlap_95", "D1_at_bound", "D2_at_bound", "D1_series_selected", "D2_series_selected",
                  "D1_dbic", "D2_dbic"]


def compare_datasets(out_dir=None, *, defects=REAL_DEFECTS) -> list[dict]:
    """D1 against D2 per defect, branch, series and model parameter (primary variant, all centres).
    Writes comparison_D1_D2.csv and comparison_{defect}.png; nothing is averaged."""
    out_dir = Path(out_dir) if out_dir else OUT_DIR
    rows = []
    for lab in defects:
        fr = {d: [r for r in load_fits(d, lab, out_dir / f"dataset{d}_{lab}_fits.csv") if r["status"] == "ok"
                  and r["radius_variant"] == "rule" and r["surface_kind"].startswith("same_rows")
                  and r["centres"] == "all" and r["includes_d2_acq01"] != "yes"] for d in (1, 2)}
        idx = {d: {(r["branch"], r["channel"], r["repeat"], r["model"]): r for r in fr[d]} for d in (1, 2)}
        for k in sorted(set(idx[1]) & set(idx[2]), key=lambda k: (BRANCHES.index(k[0]), k[1] != "trace", k[2], k[3])):
            a, b = idx[1][k], idx[2][k]
            # a model with a parameter fixed by the domain (interval of zero width) is not a free fit:
            # its pairs are reported as "pinned", not counted as overlaps (M1+M2 with dV = 0 is M1)
            pinned = any(_pinned(r, p, lo, hi) for r in (a, b) for p, lo, hi, ms in COMPARE_PARAMS if k[3] in ms)
            for p, lo, hi, ms in COMPARE_PARAMS:
                if k[3] not in ms:
                    continue
                ov = not (_num(a, hi) < _num(b, lo) or _num(b, hi) < _num(a, lo))
                rows.append({"defect": lab, "branch": k[0], "channel": k[1], "repeat": k[2], "model": k[3], "param": p,
                             "D1": _num(a, p), "D1_lo": _num(a, lo), "D1_hi": _num(a, hi), "D2": _num(b, p),
                             "D2_lo": _num(b, lo), "D2_hi": _num(b, hi),
                             "overlap_95": "pinned" if pinned else ("yes" if ov else "no"),
                             "D1_at_bound": a["at_bound"], "D2_at_bound": b["at_bound"],
                             "D1_series_selected": a["series_selected"], "D2_series_selected": b["series_selected"],
                             "D1_dbic": _num(a, "dbic"), "D2_dbic": _num(b, "dbic")})
        plot_comparison(out_dir / f"comparison_{lab}.png", [r for r in rows if r["defect"] == lab], lab)
    _write_csv(out_dir / "comparison_D1_D2.csv", rows, COMPARE_FIELDS)
    return rows


def _pinned(r, p, lo, hi) -> bool:
    a, b = _num(r, lo), _num(r, hi)
    return (np.isfinite(a) and np.isfinite(b) and abs(b - a) < 1e-12) or f"{p}(domain)" in str(r.get("at_bound", ""))


def plot_comparison(path, rows, defect):
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.lines import Line2D  # noqa: PLC0415
    fig, ax = plt.subplots(len(BRANCHES), 3, figsize=(14, 10))
    sers = list(SERIES_STYLE)
    for bi, br in enumerate(BRANCHES):
        for ci, (p, lo, hi, ms) in enumerate(COMPARE_PARAMS):
            a = ax[bi, ci]
            for mi, m in enumerate(ms):
                for si, (ch, rep) in enumerate(sers):
                    r = next((r for r in rows if r["branch"] == br and r["model"] == m and r["param"] == p
                              and r["channel"] == ch and int(r["repeat"]) == rep), None)
                    if r is None or r["overlap_95"] == "pinned":
                        continue
                    for d, dx in ((1, -0.2), (2, 0.2)):
                        x = mi + dx + (si - 1.5) * 0.04
                        y, yl, yh = r[f"D{d}"], r[f"D{d}_lo"], r[f"D{d}_hi"]
                        fav = r[f"D{d}_series_selected"] == m
                        a.errorbar([x], [y], [[max(0, y - yl)], [max(0, yh - y)]], fmt=SERIES_STYLE[(ch, rep)][1],
                                   ms=4, color=DATASET_COLORS[d], mfc=DATASET_COLORS[d] if fav else "white",
                                   elinewidth=0.8)
            a.axhline({"T": 1.0, "dV_V": 0.0, "alpha": 1.0}[p], color=INK2, lw=0.8)
            a.set_xticks(range(len(ms)))
            a.set_xticklabels(ms)
            a.set_xlim(-0.6, len(ms) - 0.4)
            a.set_ylabel(f"{p}  [{br}]")
    handles = [Line2D([], [], color=c, marker="o", ls="none", label=f"Dataset {d}") for d, c in DATASET_COLORS.items()]
    handles += [Line2D([], [], color=INK2, marker=mk, ls="none", mfc="white", label=f"{ch}, rep {rep}")
                for (ch, rep), (_, mk) in SERIES_STYLE.items()]
    handles.append(Line2D([], [], color=INK2, marker="o", ls="none", label="filled: model selected in that series"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=7, fontsize=8, frameon=False)
    fig.suptitle(f"Defect {defect}: Dataset 1 vs Dataset 2 (r_core rule, same-row surface), parameters with 95 % "
                 "profile intervals per series; not averaged; models with a domain-pinned parameter not drawn",
                 fontsize=9, y=0.995)
    _style(ax)
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def real_figures(out_dir=None, *, n_boot=N_BOOT, seed=0, pairs=None, radial_fits=True):
    """Fit figures (primary series, full / pos / neg branch), radial-fit figures and the bright-window figure."""
    from . import radial  # noqa: PLC0415
    out_dir = Path(out_dir) if out_dir else OUT_DIR
    pairs = pairs or [(d, lab) for d in REAL_DATASETS for lab in REAL_DEFECTS]
    core = radial.load_core_radius()
    for d, lab in pairs:
        for br in BRANCHES:
            suffix = "" if br == "full" else f"_{br}"
            plot_real_fit(out_dir / f"dataset{d}_{lab}_fit{suffix}.png", d, lab, branch=br, n_boot=n_boot, seed=seed)
        if radial_fits:
            p = out_dir / f"dataset{d}_{lab}_radial_fits.csv"
            with open(p, newline="") as fh:
                rows = list(csv.DictReader(fh))
            plot_radial_fits(out_dir / f"dataset{d}_{lab}_radial_fits.png", rows, dataset=d, defect=lab,
                             r_core_nm=float(core[(d, lab)]["r_core_nm"]))
    plot_bright_window(out_dir / "bright_window.png", pairs, n_boot=n_boot, seed=seed)


def main(argv=None):
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description="Mechanism fit. Default: real-data fits of Datasets 1 and 2 "
                                             "(defects A, B). --synthetic: the synthetic calibration.")
    ap.add_argument("--synthetic", action="store_true", help="run the synthetic calibration instead")
    ap.add_argument("--n-cases", type=int, default=320, help="synthetic: number of simulated frames")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--extractor", choices=("auto", "private"), default="auto",
                    help="synthetic: radial.core_current when importable, else the private stand-in")
    ap.add_argument("--refresh", action="store_true", help="re-extract cached series / re-render cached cases")
    ap.add_argument("--thresholds", default="2,4,6,8,10,12,15,20,30", help="synthetic: dBIC thresholds to scan")
    ap.add_argument("--no-radial", action="store_true", help="real data: skip the per-bin radial fits")
    ap.add_argument("--figures-only", action="store_true", help="real data: redraw figures and the comparison")
    args = ap.parse_args(argv)
    if not args.synthetic:
        if args.figures_only:
            real_figures(OUT_DIR, seed=args.seed, radial_fits=not args.no_radial)
            compare_datasets(OUT_DIR)
            return 0
        run_real(seed=args.seed, workers=args.workers, refresh=args.refresh, radial_fits=not args.no_radial)
        return 0
    return run_synthetic(args)


def run_synthetic(args):
    from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415
    ex_fn, ex_name = default_extractor() if args.extractor == "auto" else (core_current_private, "mechanism.core_current_private")
    tag = "radial" if ex_name.startswith("radial") else "private"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(i, args.seed, tag, args.refresh) for i in range(args.n_cases)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(_calibrate_case, jobs, chunksize=1):
            rows += r
    bad = [r for r in rows if "error" in r]
    good = [r for r in rows if "error" not in r]
    print(f"{len(good)} defect fits, {len(bad)} failed, {time.time() - t0:.0f} s, extractor {ex_name}")
    _write_csv(OUT_DIR / "calibration_cases.csv", rows)
    cov = coverage_table(good)
    _write_csv(OUT_DIR / "coverage.csv", cov)
    thr_list = [float(x) for x in args.thresholds.split(",")]
    scan = threshold_scan(good, thr_list)
    _write_csv(OUT_DIR / "threshold_scan.csv", scan)
    thr = DBIC_THRESHOLD
    rlab, clab, M = confusion(good, thr)
    conf_rows = [{"true_model": rlab[i], **{c: int(M[i, j]) for j, c in enumerate(clab)}} for i in range(len(rlab))]
    _write_csv(OUT_DIR / "confusion.csv", conf_rows, ["true_model"] + clab)
    plot_calibration(OUT_DIR / "calibration.png", good, thr)
    demo = demo_fit_figures([(0, 1), (1, 1), (2, 0)], args.seed, tag, OUT_DIR)
    summary = {"n_cases": args.n_cases, "seed": args.seed, "n_defect_fits": len(good), "n_failed": len(bad),
               "extractor": ex_name, "dbic_threshold": thr, "block_rows": BLOCK_ROWS, "n_boot": N_BOOT,
               "frame": "simulate.default_surface_iv(MEASURED_ZERO_BIAS_NA), CaseRanges(offset_nA=(-0.024, -0.017)), kind=null",
               "coverage": cov, "threshold_scan": scan, "confusion": conf_rows,
               "figures": [str(p.relative_to(REPO)) for p in [OUT_DIR / "calibration.png", *demo]],
               "runtime_s": time.time() - t0}
    (OUT_DIR / "calibration_summary.json").write_text(json.dumps(summary, indent=1))
    for c in cov:
        if c["true_model"] == "all":
            print(f"coverage {c['param']}: {c['covered']}/{c['n']} = {c['coverage']:.3f} [{c['lo95']:.3f}, {c['hi95']:.3f}]")
    for s in scan:
        print(f"thr {s['dbic_threshold']:>4g}: unique {s['unique']}, wrong {s['wrong_unique']} ({s['wrong_rate']:.3f}, hi {s['wrong_rate_hi95']:.3f}), set contains true {s['set_contains_true']:.3f}")
    print("confusion (rows true, cols selected):", clab)
    for i, r in enumerate(rlab):
        print(f"  {r:6s}", M[i])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
