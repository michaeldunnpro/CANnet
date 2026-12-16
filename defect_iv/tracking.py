"""Defect tracking: one centre per scan and defect, a drift model in acquisition time, and a
fitted / interpolated / rejected flag. Wraps ``blob_fit.py`` (imported, never edited).

Pipeline (``track_scans`` / ``_track``):

1. ``blob_fit_rows``: blob_fit in-process (preprocess -> track_blobs -> fit_all) on a list of
   ``io.Scan`` (real or simulated). Rows are cached under ``results/cache/tracking/``.
2. blob_fit tracks -> stable labels (A/B for Datasets 1-2, C for 3-4).
3. A first drift model from the good fits of frames blob_fit detected.
4. Every frame blob_fit did not detect (its fit is forced to +-0.25 FWHM-guess around a stale
   seed) is refitted with ``blob_fit.fit_blob(forced=False)`` around the drift prediction, on a
   copy line-flattened with the predicted defects masked. This recovers the dark-core frames at
   -1.9 / -2.0 V that blob_fit's sign rule never detects (reason ``refit_dark_core``).
5. Per channel: good-fit criteria (``Thresholds``). Trace and retrace are combined by an
   inverse-variance mean after inflating blob_fit's covariance errors; the error model is
   err^2 = (f * sigma_cov)^2 + j^2 per axis, (f, j) fitted by maximum likelihood to the scatter
   about the drift track (j is a per-frame jitter common to both channels).
6. Drift: robust (Huber) Legendre polynomial in acquisition time, order by contiguous-block
   cross-validation, bootstrap band. By default the defects of one dataset share one rigid
   drift curve (plus a constant offset each); optional anchors from the partner dataset
   (same field of view) constrain the sweep ends. Fits further than ``jump_sigma`` from the
   track are rejected; scans without a usable fit get the drift prediction (interpolated).
   Good fits whose contrast *enhances* |I| (sign of amplitude = sign of bias; e.g. defect B's
   dark feature at -1.6 to -2.0 V, which sits about 3 nm from the positive-bias spot) form
   their own regime: they keep their fitted centre (reason suffix ``+enhanced_absI``) but are
   left out of the drift fit, the jump test and the partner anchors (user decision 2026-12-16).
   The enhanced features at -1.6..-2 V sit ~+3 nm in x from the defect sites given by the drift
   track (both defects in D1, B in D2): most likely a tip/image shift, so they are never used as
   drift points (``RIGID_AS_DRIFT = False``; decisions 8 and the drift-point half of 11 were
   tried and reverted, contract). ``anchor_enhanced_to_partner`` gives the "A = B + separation"
   alternative as a sensitivity table only. Interpolated/drift errors get a floor ``k * gap``
   (gap = time to the nearest drift point; ``k`` per axis from leave-block-out refits,
   ``calibrate_gap_floor``; decision 11).

Coordinates are the contract's: x = fast (column), y = slow (row), nm, pixel centres at
(i + 0.5) * d, origin lower-left. ``t_s`` is seconds from the start of the dataset's first
scan to the acquisition of the row holding the centre (``Scan.row_time_s``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from defect_iv import io

REPO = io.REPO
OUT_DIR = REPO / "results" / "tracking"
CACHE_DIR = REPO / "results" / "cache" / "tracking"

CENTRE_COLS = ["dataset", "file", "acq_index", "step_index", "repeat", "bias_V", "defect",
               "blob_track", "t_s", "x_nm", "y_nm", "x_err_nm", "y_err_nm", "x_fit_nm",
               "y_fit_nm", "x_fit_err_nm", "y_fit_err_nm", "x_drift_nm", "y_drift_nm",
               "drift_err_nm", "trace_minus_retrace_x_nm", "status", "reason"]

# Stable labels: reference positions in each dataset's own frame coordinates (nm). A and B
# are the D1/D2 defects (positions from blob_fit on D1 at +2 V); C is the single D3/D4 defect.
LABEL_REFS = {1: {"A": (57.8, 55.8), "B": (25.5, 28.4)},
              2: {"A": (57.8, 55.8), "B": (25.5, 28.4)}}
LABEL_MAX_DIST_FRAC = 0.15  # a track maps to a label only within 15 % of the scan size

# Sensitivity only (decision 8 reverted): the "A = B + normal-regime separation" alternative for
# enhanced-|I| fits of A that depart from it by more than ANCHOR_DEV_NM (normal scatter 0.2-0.4 nm).
ANCHOR_TO = {"A": "B"}
ANCHOR_DEV_NM = 1.5
# Decision 11 drift-point half, reverted: enhanced fits keeping the pair separation are NOT drift
# (the -2 V features are shifted ~+3 nm from the sites); kept as an option for checks.
RIGID_AS_DRIFT = False
GAP_BLOCKS = (4, 8, 12)  # held-out block lengths (drift points) for the gap-error calibration


# --------------------------------------------------------------------------------------
# blob_fit in-process
# --------------------------------------------------------------------------------------

def _blob_fit():
    import blob_fit  # repo root is on sys.path when run as python -m from the repo
    return blob_fit


def _ensure_repo_on_path():
    import sys
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))


def make_frames(scans, channels=io.CHANNELS):
    """blob_fit.Frame objects for a list of Scans (index = position in the list).

    The bias is the wave-note value with blob_fit's -0 -> 0 rule, exactly as blob_fit's own
    loader does, so the in-process run reproduces the CLI.
    """
    _ensure_repo_on_path()
    bf = _blob_fit()
    frames = []
    for i, s in enumerate(scans):
        bias = s.bias_note_V
        bias = 0.0 if abs(bias) < 1e-9 else bias
        frames.append(bf.Frame(Path(s.file), s.file, i, float(bias), float(s.fast_size_nm),
                               float(s.slow_size_nm),
                               {ch: np.asarray(s.current_nA[ch], float) for ch in channels}))
    return frames


def make_args(scans, args_overrides=None):
    """blob_fit's argparse namespace with the defaults main() would pick for these scans."""
    _ensure_repo_on_path()
    bf = _blob_fit()
    args = bf.parse_args([str(scans[0].dataset), "--outdir", str(CACHE_DIR / "unused")])
    for k, v in (args_overrides or {}).items():
        if not hasattr(args, k):
            raise KeyError(f"blob_fit has no argument {k!r}")
        setattr(args, k, v)
    if args_overrides and "channel" in args_overrides:
        args.channels = ["trace", "retrace"] if args.channel == "both" else [args.channel]
        args.plot_channel = args.channels[0]
    f0 = make_frames(scans[:1], args.channels)[0]
    zoom = bf.is_zoom(f0, args.fwhm_for(f0))
    if args.k_sigma is None:
        args.k_sigma = 2.5 if zoom else 5.0
    if args.max_blobs is None:
        args.max_blobs = 1 if zoom else 4
    return args


def _py(v):
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v)
    return v


def _row_dict(r, scans):
    out = {k: _py(v) for k, v in r.items() if k not in ("window", "popt", "perr")}
    s = scans[out["index"]]
    out["file"] = s.file
    out["acq_index"] = s.acq_index
    out["dataset"] = s.dataset
    return out


def _scans_key(scans, args_overrides):
    h = hashlib.sha1()
    bf_src = (REPO / "blob_fit.py").read_bytes()
    h.update(bf_src)
    h.update(json.dumps(sorted((args_overrides or {}).items()), default=str).encode())
    for s in scans:
        h.update(f"{s.dataset}|{s.file}|{s.bias_note_V}|{s.fast_size_nm}|{s.slow_size_nm}".encode())
        for ch in io.CHANNELS:
            h.update(np.ascontiguousarray(s.current_nA[ch], dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def run_blob_fit(scans, args_overrides=None):
    """Run blob_fit on Scans. Returns (rows, tracks_info, args, frames).

    ``rows`` are typed dicts (blob_fit's result keys plus file / acq_index / dataset);
    ``tracks_info`` is a list of {"tid", "hits": {index: (x, y, significance)}}.
    """
    _ensure_repo_on_path()
    bf = _blob_fit()
    args = make_args(scans, args_overrides)
    frames = make_frames(scans, args.channels)
    detections = bf.preprocess(frames, args)
    tracks = bf.track_blobs(frames, detections, args)
    rows = bf.fit_all(frames, tracks, detections, args) if tracks else []
    rows = [_row_dict(r, scans) for r in rows]
    tinfo = [{"tid": int(t.tid), "hits": {int(i): [float(v) for v in h] for i, h in t.hits.items()}}
             for t in tracks]
    return rows, tinfo, args, frames


def blob_fit_rows(scans, *, args_overrides=None, cache=True, return_tracks=False):
    """blob_fit's per-(frame, channel, track, model) fit rows for a list of Scans, as typed dicts.

    Units (blob_fit's column names carry none): ``amp``/``offset``/``background`` nA,
    ``x0``/``y0``/``fwhm*``/``r_ring`` nm (x = fast/column, y = slow/row), ``bias`` V (the
    note value), ``index`` = position in ``scans``. Cached by a hash of blob_fit.py, the
    overrides and the current arrays.
    """
    key = _scans_key(scans, args_overrides)
    path = CACHE_DIR / f"blobfit_d{scans[0].dataset}_{key}.json"
    if cache and path.exists():
        data = json.loads(path.read_text())
        rows = data["rows"]
        tinfo = [{"tid": t["tid"], "hits": {int(i): h for i, h in t["hits"].items()}}
                 for t in data["tracks"]]
    else:
        rows, tinfo, _, _ = run_blob_fit(scans, args_overrides)
        if cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"rows": rows, "tracks": tinfo}, default=_py))
    return (rows, tinfo) if return_tracks else rows


# --------------------------------------------------------------------------------------
# Drift model: robust polynomial in acquisition time, order by cross-validation
# --------------------------------------------------------------------------------------

HUBER_C = 1.345


def robust_std(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def _vander(u, order):
    return np.polynomial.legendre.legvander(u, order)


def _design(u, order, group, n_groups):
    """Legendre columns in u plus one constant offset column per group > 0."""
    A = _vander(u, order)
    if n_groups > 1:
        oh = (np.asarray(group)[:, None] == np.arange(1, n_groups)[None, :]).astype(float)
        A = np.hstack([A, oh])
    return A


def _irls(A, y, sig, n_iter=30):
    """Huber-weighted least squares y ~ A c with per-point errors sig. Returns c."""
    w0 = 1.0 / sig ** 2
    w = w0.copy()
    coef = None
    for _ in range(n_iter):
        sw = np.sqrt(w)
        coef_new, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
        r = (y - A @ coef_new) / sig
        s = robust_std(r) if r.size > A.shape[1] + 1 else 1.0
        s = s if np.isfinite(s) and s > 0 else 1.0
        a = np.abs(r) / s
        hw = np.where(a <= HUBER_C, 1.0, HUBER_C / np.maximum(a, 1e-12))
        w = w0 * hw
        if coef is not None and np.allclose(coef_new, coef, rtol=1e-8, atol=1e-10):
            coef = coef_new
            break
        coef = coef_new
    return coef


def _huber_loss(r):
    a = np.abs(r)
    return np.where(a <= HUBER_C, 0.5 * a ** 2, HUBER_C * (a - 0.5 * HUBER_C))


@dataclass
class DriftModel:
    """x(t), y(t) drift track. ``predict(t) -> (xy (n, 2), err (n, 2))`` in nm.

    With several groups (defects sharing one rigid drift) the track of group g is the common
    curve plus a constant offset; ``for_group(g)`` returns the view for g (default 0).
    ``err`` per axis = sqrt(bootstrap std of the curve ** 2 + resid_std ** 2): the uncertainty
    of the defect centre at an unobserved time (curve uncertainty plus the scatter of the good
    centres about the curve). ``curve_err`` gives the bootstrap part alone.
    """
    orders: tuple  # (order_x, order_y)
    coefs: tuple  # per axis: Legendre coefficients, then the group offsets
    boot: tuple  # per axis: (n_boot, n_params) coefficient draws, or None
    t_mid: float
    t_half: float
    resid_std_g: np.ndarray  # (n_groups, 2) robust std of good-centre residuals (nm)
    used: np.ndarray  # bool mask of input points used in the fit
    cv: dict = field(default_factory=dict)  # axis -> {order: cv score}
    n_used_g: tuple = ()
    n_groups: int = 1
    group: int = 0

    def for_group(self, g):
        from dataclasses import replace
        return replace(self, group=int(g))

    @property
    def resid_std(self):
        return self.resid_std_g[self.group]

    @property
    def n_used(self):
        return int(self.n_used_g[self.group]) if self.n_used_g else 0

    def _A(self, t, order):
        u = np.atleast_1d((np.asarray(t, float) - self.t_mid) / self.t_half)
        return _design(u, order, np.full(u.shape, self.group), self.n_groups)

    def curve(self, t):
        return np.stack([self._A(t, o) @ c for o, c in zip(self.orders, self.coefs)], axis=-1)

    def curve_err(self, t):
        out = []
        for o, b in zip(self.orders, self.boot):
            A = self._A(t, o)
            out.append(np.zeros(A.shape[0]) if b is None or len(b) < 2 else np.std(A @ b.T, axis=1, ddof=1))
        return np.stack(out, axis=-1)

    def predict(self, t):
        xy = self.curve(t)
        err = np.sqrt(self.curve_err(t) ** 2 + self.resid_std[None, :] ** 2)
        return xy, err

    def offsets(self):
        """(n_groups, 2) constant offset of each group's track from group 0's (nm)."""
        out = np.zeros((self.n_groups, 2))
        for a, (o, c) in enumerate(zip(self.orders, self.coefs)):
            out[1:, a] = c[o + 1:]
        return out

    def rate_nm_per_min(self, t):
        """Drift speed |d(xy)/dt| in nm/min at times t (from the curve)."""
        t = np.atleast_1d(np.asarray(t, float))
        d = (self.curve(t + 1.0) - self.curve(t - 1.0)) / 2.0
        return np.hypot(d[:, 0], d[:, 1]) * 60.0


def _cv_score(u, y, sig, grp, n_groups, order, n_folds):
    """Contiguous-block K-fold CV (blocks in time): mean Huber loss of held-out normalised
    residuals. End blocks are left out of the score (they test extrapolation, the model is
    used to interpolate) but every block is held out of its own training set."""
    idx = np.argsort(u, kind="stable")
    folds = np.array_split(idx, n_folds)
    losses = []
    for k, test in enumerate(folds):
        if k == 0 or k == len(folds) - 1:
            continue
        train = np.setdiff1d(idx, test)
        A_tr = _design(u[train], order, grp[train], n_groups)
        if train.size < A_tr.shape[1] + 1 or any((grp[train] == g).sum() == 0 for g in np.unique(grp[test])):
            return np.inf, np.inf
        c = _irls(A_tr, y[train], sig[train])
        r = (y[test] - _design(u[test], order, grp[test], n_groups) @ c) / sig[test]
        losses.append(_huber_loss(r))
    if not losses:
        return np.inf, np.inf
    per_fold = np.array([l.mean() for l in losses])
    se = float(per_fold.std(ddof=1) / np.sqrt(len(per_fold))) if len(per_fold) > 1 else 0.0
    return float(np.concatenate(losses).mean()), se


def fit_drift(t_s, xy_nm, err_nm, good, *, group=None, max_order=5, orders=None, n_folds=10,
              n_boot=300, seed=0, t_range=None, cv_rule="1se"):
    """Fit a smooth drift track to the good centres, in acquisition time.

    Each axis gets a Legendre polynomial in t (plus a constant offset per ``group`` > 0 when
    several defects share one rigid drift), fitted by Huber IRLS with weights 1 / err^2. The
    order (0..max_order, or ``orders`` = (ox, oy) to fix it) is chosen by contiguous-block
    cross-validation with the one-standard-error rule (the smallest order whose CV loss is
    within one SE of the minimum; ``cv_rule="min"`` takes the minimum). The curve uncertainty
    is a bootstrap over the good centres (``n_boot`` resamples, generator seeded by ``seed``).
    """
    t = np.asarray(t_s, float)
    xy = np.asarray(xy_nm, float).reshape(-1, 2)
    err = np.asarray(err_nm, float)
    err = np.repeat(err[:, None], 2, axis=1) if err.ndim == 1 else err.reshape(-1, 2)
    grp = np.zeros(t.size, int) if group is None else np.asarray(group, int)
    G = int(grp.max()) + 1 if grp.size else 1
    good = (np.asarray(good, bool) & np.all(np.isfinite(xy), axis=1) & np.all(np.isfinite(err), axis=1)
            & np.isfinite(t) & np.all(err > 0, axis=1))
    fin = np.isfinite(t)
    lo, hi = t_range if t_range is not None else ((t[fin].min(), t[fin].max()) if fin.any() else (0, 1))
    t_mid, t_half = 0.5 * (lo + hi), max(0.5 * (hi - lo), 1e-9)
    u = (t - t_mid) / t_half
    n = int(good.sum())
    n_g = tuple(int((good & (grp == g)).sum()) for g in range(G))
    rng = np.random.default_rng(seed)
    chosen, coefs, boots, cvs = [], [], [], {}
    rstd = np.full((G, 2), np.nan)
    ug, gg = u[good], grp[good]
    for ax in range(2):
        yg, sg = xy[good, ax], err[good, ax]
        n_par0 = G - 1
        if n == 0:
            chosen.append(0)
            coefs.append(np.full(1 + n_par0, np.nan))
            boots.append(None)
            continue
        if orders is not None:
            o_best = int(max(0, min(orders[ax], n - 2 - n_par0)))
            cvs[ax] = {}
        else:
            kmax = int(max(0, min(max_order, n - 3 - n_par0)))
            nf = int(min(n_folds, n // 2))
            scores = {o: _cv_score(ug, yg, sg, gg, G, o, nf) for o in range(kmax + 1)} if nf >= 3 else {}
            cvs[ax] = {o: s[0] for o, s in scores.items()}
            finite = {o: s for o, s in scores.items() if np.isfinite(s[0])}
            if finite:
                o_min = min(finite, key=lambda o: finite[o][0])
                thr = finite[o_min][0] + (finite[o_min][1] if cv_rule == "1se" else 0.0)
                o_best = min(o for o, s in finite.items() if s[0] <= thr)
            else:
                o_best = int(max(0, min(1, n - 2 - n_par0)))
        A = _design(ug, o_best, gg, G)
        c = _irls(A, yg, sg)
        r = yg - A @ c
        for g in range(G):
            m = gg == g
            if m.sum() > 2:
                rstd[g, ax] = robust_std(r[m])
            elif m.any():
                rstd[g, ax] = float(np.median(sg[m]))
        bs = []
        if n > A.shape[1] and n_boot > 1:
            for _ in range(n_boot):
                k = rng.integers(0, n, n)
                if np.unique(ug[k]).size <= o_best or np.unique(gg[k]).size < len(set(gg)):
                    continue
                bs.append(_irls(A[k], yg[k], sg[k], n_iter=10))
        chosen.append(o_best)
        coefs.append(c)
        boots.append(np.array(bs) if bs else None)
    # groups without points: fall back to the pooled scatter
    for ax in range(2):
        pooled = np.nanmedian(rstd[:, ax]) if np.isfinite(rstd[:, ax]).any() else np.nan
        rstd[~np.isfinite(rstd[:, ax]), ax] = pooled
    return DriftModel(tuple(chosen), tuple(coefs), tuple(boots), float(t_mid), float(t_half),
                      rstd, good, cvs, n_g, G, 0)




def calibrate_gap_floor(t, xy, err, use, grp, model, blocks=GAP_BLOCKS):
    """Contract decision 11: per-axis rate k (nm/s) such that k * gap is the extra error of the
    drift curve at a time ``gap`` seconds from the nearest drift point. Interior blocks of
    consecutive drift points are held out, the curve is refitted at the model's orders (Huber
    IRLS, no bootstrap), and the held-out residual in excess of the white scatter is compared
    with each point's distance g to the nearest kept point: least squares of excess = k^2 g^2,
    k^2 = sum(excess * g^2) / sum(g^4) (a median is 0 whenever the white scatter dominates)."""
    t = np.asarray(t, float)
    ok = np.asarray(use, bool) & np.isfinite(t) & np.all(np.isfinite(xy), axis=1) & np.all(err > 0, axis=1)
    idx = np.where(ok)[0][np.argsort(t[ok], kind="stable")]
    u = (t - model.t_mid) / model.t_half
    k_out = np.zeros(2)
    for ax in range(2):
        rs = model.resid_std_g[:, ax]
        num = den = 0.0
        for L in blocks:
            for s0 in range(1, idx.size - L - 1, L):
                test, train = idx[s0:s0 + L], np.r_[idx[:s0], idx[s0 + L:]]
                if np.unique(grp[train]).size < np.unique(grp[idx]).size:
                    continue
                A_tr = _design(u[train], model.orders[ax], grp[train], model.n_groups)
                if train.size <= A_tr.shape[1]:
                    continue
                c = _irls(A_tr, xy[train, ax], err[train, ax], n_iter=10)
                r = xy[test, ax] - _design(u[test], model.orders[ax], grp[test], model.n_groups) @ c
                lo, hi = t[idx[s0 - 1]], t[idx[s0 + L]]
                gap = np.minimum(t[test] - lo, hi - t[test])
                exc = np.maximum(r ** 2 - rs[grp[test]] ** 2, 0.0)
                num += float(np.sum(exc * gap ** 2))
                den += float(np.sum(gap ** 4))
        k_out[ax] = float(np.sqrt(num / den)) if den > 0 else 0.0
    return k_out


# --------------------------------------------------------------------------------------
# Per-channel fit records, good-fit criteria, refits
# --------------------------------------------------------------------------------------

@dataclass
class Thresholds:
    """Good-fit and status thresholds (see docs/notes_tracking.md for the reasoning).

    Sizes are in units of blob_fit's FWHM guess (9 nm for the 86 nm scans, 4 nm for the
    10 nm zooms) or pixels, so the same values work on both scan sizes and on simulations.
    """
    sig_min: float = 5.0  # |amp| / amp_err (raw covariance error); noise frames give <~3
    fwhm_lo_frac: float = 0.15  # FWHM >= max(fwhm_lo_px * dx, fwhm_lo_frac * guess)
    fwhm_lo_px: float = 4.0
    fwhm_hi_frac: float = 1.75  # FWHM <= 1.75 * guess (forced fits cap at 2 * guess)
    err_max_frac: float = 0.15  # raw centre error <= 0.15 * guess on both axes
    tr_sigma: float = 4.0  # trace vs retrace disagreement (after the systematic offset)
    tr_floor_px: float = 3.0  # ... and larger than this many pixels
    jump_sigma: float = 4.0  # normalised 2-D distance from the drift track for "rejected"
    jump_floor_px: float = 1.5  # ... and further than this many pixels


def _gauss_rows_by_frame(rows, tid):
    out = {}
    for r in rows:
        if r["model"] == "gauss" and r["track"] == tid:
            out.setdefault(r["index"], {})[r["channel"]] = r
    return out


def _fit_record(r, source):
    if r is None:
        return None
    return {"x": r["x0"], "y": r["y0"], "xe": r["x0_err"], "ye": r["y0_err"], "amp": r["amp"],
            "amp_err": r["amp_err"], "fwhm": r["fwhm"], "at_bound": bool(r["centre_at_bound"]),
            "detected": bool(r.get("detected", False)), "source": source,
            "x_seed": r.get("x_seed", np.nan), "y_seed": r.get("y_seed", np.nan)}


def _check_fit(rec, guess, dx, th: Thresholds):
    """'' if the per-channel fit is good, else a short reason code."""
    if rec is None:
        return "fit_failed"
    if not all(np.isfinite([rec["x"], rec["y"], rec["xe"], rec["ye"], rec["amp"], rec["amp_err"]])) \
            or rec["amp_err"] <= 0:
        return "fit_failed"
    if abs(rec["amp"]) / rec["amp_err"] < th.sig_min:
        return "no_contrast"
    if rec["at_bound"]:
        return "at_bound"
    lo = max(th.fwhm_lo_px * dx, th.fwhm_lo_frac * guess)
    if not (lo <= rec["fwhm"] <= th.fwhm_hi_frac * guess):
        return "bad_fwhm"
    if max(rec["xe"], rec["ye"]) > th.err_max_frac * guess:
        return "big_err"
    return ""


def _flat_frame(scan, index, centres_xy, args):
    """blob_fit.Frame with lines flattened around discs at the given (predicted) centres."""
    bf = _blob_fit()
    f = make_frames([scan], args.channels)[0]
    f.index = index
    fwhm = args.fwhm_for(f)
    mask = bf.blob_mask(f, [tuple(c) for c in centres_xy if np.all(np.isfinite(c))],
                        args.mask_scale * fwhm)
    for ch, img in f.raw.items():
        f.flat[ch] = bf.flatten_lines(img, mask, order=args.line_order)
        f.mask[ch] = mask
        f.background[ch] = float(np.median(img[~mask])) if (~mask).any() else float(np.median(img))
    return f


def _refit(frame, ch, seed_xy, args):
    """Free-centre Gaussian fit (blob_fit.fit_blob, forced=False) around a drift-model seed."""
    bf = _blob_fit()
    r = bf.fit_blob(frame, ch, float(seed_xy[0]), float(seed_xy[1]), args, "gauss", forced=False)
    if r is None:
        return None
    r = {k: _py(v) for k, v in r.items() if k not in ("window", "popt", "perr")}
    r.update(x_seed=float(seed_xy[0]), y_seed=float(seed_xy[1]), detected=False)
    return r


# --------------------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------------------

def _track_median(t):
    h = np.array([v[:2] for v in t["hits"].values()])
    return np.median(h, axis=0)


def assign_labels(tinfo, scans, label_refs=None):
    """Map blob_fit track ids to stable defect labels. Returns ({label: tid}, unmatched tids)."""
    d = scans[0].dataset
    size = max(scans[0].fast_size_nm, scans[0].slow_size_nm)
    refs = label_refs if label_refs is not None else LABEL_REFS.get(d)
    tids = [t["tid"] for t in tinfo]
    if refs is None:
        if d in (3, 4):
            return ({"C": tinfo[0]["tid"]} if tinfo else {}), tids[1:]
        letters = "ABCDEFGH"
        return {letters[i]: t["tid"] for i, t in enumerate(tinfo[:len(letters)])}, tids[len(letters):]
    out, used = {}, set()
    for lab, ref in refs.items():
        best, bd = None, LABEL_MAX_DIST_FRAC * size
        for t in tinfo:
            if t["tid"] in used:
                continue
            dist = float(np.hypot(*(_track_median(t) - np.asarray(ref))))
            if dist < bd:
                best, bd = t["tid"], dist
        if best is not None:
            out[lab] = best
            used.add(best)
    return out, [t for t in tids if t not in used]


# --------------------------------------------------------------------------------------
# Time
# --------------------------------------------------------------------------------------

def scan_t0_s(scans):
    """Seconds from the first scan's start to each scan's start."""
    t0 = scans[0].start_time
    return np.array([(s.start_time - t0).total_seconds() for s in scans])


def t_at_row(scan, t_start_s, y_nm):
    """Acquisition time (s from dataset start) of the row containing y_nm."""
    ny = scan.shape[0]
    row = np.clip(np.asarray(y_nm, float) / scan.dy_nm - 0.5, 0, ny - 1)
    row = np.where(np.isfinite(row), row, 0.5 * (ny - 1))
    return t_start_s + scan.row_time_s(row)


# --------------------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------------------

def _combine(recs, good, chans, f, j, off):
    """Inverse-variance mean of the good channels.

    Per-channel covariance errors are inflated by ``f`` (per axis) before weighting; the
    frame jitter ``j`` (per axis, common to trace and retrace because they share the scan
    lines) is added in quadrature to the combined error. A single channel is shifted by half
    the systematic trace - retrace offset ``off`` (x, y), so that one- and two-channel centres
    refer to the same point (the channel mean).
    """
    xs, ys, wx, wy = [], [], [], []
    for ch in chans:
        if not good[ch]:
            continue
        r = recs[ch]
        s = 0.5 if ch == "trace" else -0.5
        xs.append(r["x"] - s * off[0])
        ys.append(r["y"] - s * off[1])
        wx.append(1.0 / (f[0] * r["xe"]) ** 2)
        wy.append(1.0 / (f[1] * r["ye"]) ** 2)
    if not xs:
        return np.nan, np.nan, np.nan, np.nan, 0
    wx, wy = np.array(wx), np.array(wy)
    return (float(np.sum(wx * xs) / wx.sum()), float(np.sum(wy * ys) / wy.sum()),
            float(np.sqrt(1 / wx.sum() + j[0] ** 2)), float(np.sqrt(1 / wy.sum() + j[1] ** 2)),
            len(xs))


def _tr_offset(recs_list, goods, chans):
    """Median trace - retrace (x, y) over frames with both channels good, with its SE."""
    if not ("trace" in chans and "retrace" in chans):
        return np.zeros(2), np.full(2, np.nan), 0, np.zeros((0, 2))
    d = np.array([[r["trace"]["x"] - r["retrace"]["x"], r["trace"]["y"] - r["retrace"]["y"]]
                  for r, g in zip(recs_list, goods) if g["trace"] and g["retrace"]]).reshape(-1, 2)
    if len(d) < 3:
        return np.zeros(2), np.full(2, np.nan), len(d), d
    med = np.median(d, axis=0)
    se = 1.2533 * np.array([robust_std(d[:, 0]), robust_std(d[:, 1])]) / np.sqrt(len(d))
    return med, se, len(d), d


def estimate_inflation(resid, sig, *, f_max=30.0, j_max=3.0):
    """Maximum-likelihood (f, j) for resid ~ N(0, (f * sig)^2 + j^2), with f >= 1, j >= 0.

    Points beyond 5 robust standard deviations are ignored. Grid search (log f, j). Returns
    (f, j) in (dimensionless, nm); (1, 0) when there are fewer than 4 points.
    """
    r = np.asarray(resid, float)
    s = np.asarray(sig, float)
    ok = np.isfinite(r) & np.isfinite(s) & (s > 0)
    r, s = r[ok], s[ok]
    if r.size >= 6:
        rs = robust_std(r)
        if np.isfinite(rs) and rs > 0:
            keep = np.abs(r - np.median(r)) <= 5 * rs
            r, s = r[keep], s[keep]
    if r.size < 4:
        return 1.0, 0.0
    fg = np.geomspace(1.0, f_max, 160)
    jg = np.r_[0.0, np.geomspace(1e-3, j_max, 160)]
    var = (fg[:, None, None] * s[None, None, :]) ** 2 + jg[None, :, None] ** 2
    nll = np.sum(np.log(var) + r[None, None, :] ** 2 / var, axis=2)
    a, b = np.unravel_index(np.argmin(nll), nll.shape)
    return float(fg[a]), float(jg[b])


def _track(scans, *, args_overrides=None, cache=True, thresholds=None, n_boot=300, seed=0,
           label_refs=None, time_mode="row", max_order=5, orders=None, cv_rule="1se",
           drift_mode="common", anchors=None):
    """Core of track_scans. Returns (rows with extra diagnostic keys, info dict).

    drift_mode "common": the defects of one dataset share one rigid drift curve (plus a
    constant offset per defect); "own": each defect has its own curve. ``anchors``: list of
    dicts (t_s on this dataset's clock, x_nm, y_nm, x_err_nm, y_err_nm, defect) from a partner
    dataset with the same field of view, added to the drift fit as extra good centres.
    """
    _ensure_repo_on_path()
    bf = _blob_fit()
    th = thresholds or Thresholds()
    rows, tinfo = blob_fit_rows(scans, args_overrides=args_overrides, cache=cache, return_tracks=True)
    args = make_args(scans, args_overrides)
    chans = list(args.channels)
    labels, unmatched = assign_labels(tinfo, scans, label_refs)
    n = len(scans)
    ts0 = scan_t0_s(scans)
    f0 = make_frames(scans[:1], chans)[0]
    guess = args.fwhm_for(f0)
    dx = scans[0].dx_nm
    W, H = scans[0].fast_size_nm, scans[0].slow_size_nm
    zoom = bool(bf.is_zoom(f0, guess))
    margin = (0.5 if zoom else 0.25) * guess
    hits = {t["tid"]: t["hits"] for t in tinfo}
    ring_bias = args.ring_bias
    ONE, ZERO = np.ones(2), np.zeros(2)

    def times(i, y):
        if time_mode == "row":
            return float(t_at_row(scans[i], ts0[i], y))
        if time_mode == "mid":
            return float(ts0[i] + 0.5 * scans[i].duration_s)
        if time_mode == "start":
            return float(ts0[i])
        raise ValueError(time_mode)

    recs = {lab: [{ch: None for ch in chans} for _ in range(n)] for lab in labels}
    detected = {lab: np.array([i in hits[tid] for i in range(n)]) for lab, tid in labels.items()}
    for lab, tid in labels.items():
        by_frame = _gauss_rows_by_frame(rows, tid)
        for i in range(n):
            for ch in chans:
                r = by_frame.get(i, {}).get(ch)
                if r is not None and r["detected"]:
                    recs[lab][i][ch] = _fit_record(r, "bf")

    def evaluate(lab, f, j, off):
        """Per-channel checks and the trace/retrace combination for every frame."""
        out = {k: np.full(n, np.nan) for k in ("x", "y", "xe", "ye", "trx", "sig")}
        out["good"] = np.zeros(n, bool)
        out["enh"] = np.zeros(n, bool)  # good fit whose contrast enhances |I| (own regime)
        out["nch"] = np.zeros(n, int)
        out["why"] = [""] * n
        out["goods"] = []
        for i in range(n):
            rr = recs[lab][i]
            why = {ch: _check_fit(rr[ch], guess, dx, th) for ch in chans}
            g = {ch: why[ch] == "" for ch in chans}
            sigs = [abs(rr[ch]["amp"]) / rr[ch]["amp_err"] for ch in chans
                    if rr[ch] is not None and np.isfinite(rr[ch]["amp_err"]) and rr[ch]["amp_err"] > 0]
            out["sig"][i] = max(sigs) if sigs else np.nan
            if len(chans) == 2 and all(g.values()):
                out["trx"][i] = rr["trace"]["x"] - rr["retrace"]["x"]
                d = np.array([rr["trace"]["x"] - rr["retrace"]["x"] - off[0],
                              rr["trace"]["y"] - rr["retrace"]["y"] - off[1]])
                s = f * np.array([np.hypot(rr["trace"]["xe"], rr["retrace"]["xe"]),
                                  np.hypot(rr["trace"]["ye"], rr["retrace"]["ye"])])
                if np.any((np.abs(d) > th.tr_sigma * s) & (np.abs(d) > th.tr_floor_px * dx)):
                    g = {ch: False for ch in chans}
                    why = {ch: "tr_disagree" for ch in chans}
            out["goods"].append(g)
            x, y, xe, ye, k = _combine(rr, g, chans, f, j, off)
            out["x"][i], out["y"][i], out["xe"][i], out["ye"][i], out["nch"][i] = x, y, xe, ye, k
            out["good"][i] = k > 0
            amps = [rr[ch]["amp"] for ch in chans if g[ch]]
            out["enh"][i] = bool(k > 0 and scans[i].bias_V != 0
                                 and np.sign(np.mean(amps)) == np.sign(scans[i].bias_V))
            if k == 0:
                order = ["tr_disagree", "at_bound", "bad_fwhm", "big_err", "no_contrast", "fit_failed"]
                codes = [why[ch] for ch in chans]
                out["why"][i] = min(codes, key=lambda c: order.index(c) if c in order else 99)
        return out

    def time_of(ev, model):
        t = np.empty(n)
        for i in range(n):
            y = ev["y"][i]
            if not np.isfinite(y) and model is not None:
                y = model.curve(ts0[i] + 0.5 * scans[i].duration_s)[0, 1]
                y = model.curve(times(i, y))[0, 1]
            t[i] = times(i, y)
        return t

    t_all = ts0 + 0.5 * np.array([s.duration_s for s in scans])
    t_range = (float(ts0.min()), float((ts0 + [s.duration_s for s in scans]).max()))

    anchor_list = list(anchors or [])
    gap_info = {"k": np.zeros(2), "t_use": np.array([])}
    a_t = [float(a["t_s"]) for a in anchor_list if np.isfinite(a["t_s"])]
    t_fit_range = (min([t_range[0]] + a_t), max([t_range[1]] + a_t))
    solve_sets = ([list(labels)] if drift_mode == "common" and len(labels) > 1
                  else [[lab] for lab in labels])

    def fit_joint(labs, T, EV, USE, quick=False):
        """One drift fit for the defects in ``labs`` (common curve + offset per defect),
        plus anchors from a partner dataset. Returns ({lab: model view or None}, model)."""
        n_anch = {lab: sum(a["defect"] == lab for a in anchor_list) for lab in labs}
        active = [lab for lab in labs if USE[lab].sum() + n_anch[lab] >= 3
                  or (len(labs) == 1 and USE[lab].sum() + n_anch[lab] >= 1)]
        if not active:
            return {lab: None for lab in labs}, None
        tt, xy, ee, uu, gg = [], [], [], [], []
        for g, lab in enumerate(active):
            tt.append(T[lab])
            xy.append(np.c_[EV[lab]["x"], EV[lab]["y"]])
            ee.append(np.c_[EV[lab]["xe"], EV[lab]["ye"]])
            uu.append(USE[lab])
            gg.append(np.full(n, g))
            A = [a for a in anchor_list if a["defect"] == lab]
            if A:
                tt.append(np.array([a["t_s"] for a in A]))
                xy.append(np.array([[a["x_nm"], a["y_nm"]] for a in A]))
                ee.append(np.array([[a["x_err_nm"], a["y_err_nm"]] for a in A]))
                uu.append(np.ones(len(A), bool))
                gg.append(np.full(len(A), g))
        T_, XY_, E_, U_, G_ = (np.concatenate(tt), np.vstack(xy), np.vstack(ee),
                               np.concatenate(uu), np.concatenate(gg))
        m = fit_drift(T_, XY_, E_, U_, group=G_, max_order=max_order, orders=orders,
                      n_boot=min(n_boot, 60) if quick else n_boot, seed=seed,
                      t_range=t_fit_range, cv_rule=cv_rule)
        views = {lab: None for lab in labs}
        for g, lab in enumerate(active):
            views[lab] = m.for_group(g)
        if not quick:  # decision 11: gap-error rate and the times of all drift points
            gap_info["k"] = calibrate_gap_floor(T_, XY_, E_, m.used, G_, m)
            gap_info["t_use"] = np.sort(T_[m.used])
        return views, m

    def rigid_of(EV, labs, rej=None):
        """Decision 11: enhanced fits that keep the normal pair separation (drift points)."""
        out = {lab: np.zeros(n, bool) for lab in labs}
        if len(labs) != 2:
            return out
        a, b = labs
        ra = np.zeros(n, bool) if rej is None else rej[a]
        rb = np.zeros(n, bool) if rej is None else rej[b]
        both = EV[a]["good"] & EV[b]["good"] & ~ra & ~rb
        norm = both & ~EV[a]["enh"] & ~EV[b]["enh"]
        if norm.sum() < 5:
            return out
        d = np.c_[EV[a]["x"] - EV[b]["x"], EV[a]["y"] - EV[b]["y"]]
        sep = np.median(d[norm], axis=0)
        ok = both & (np.hypot(d[:, 0] - sep[0], d[:, 1] - sep[1]) <= ANCHOR_DEV_NM)
        out[a] = ok & EV[a]["enh"]
        out[b] = ok & EV[b]["enh"]
        if not RIGID_AS_DRIFT:
            out = {lab: np.zeros(n, bool) for lab in labs}
        return out

    def classify(model, t, ev):
        if model is None:
            return np.full(n, np.nan), np.zeros(n, bool)
        cur = model.curve(t)
        ce = model.curve_err(t)
        dxy = np.c_[ev["x"], ev["y"]] - cur
        D = np.sqrt(np.sum(dxy ** 2 / (np.c_[ev["xe"], ev["ye"]] ** 2 + ce ** 2), axis=1))
        far = np.hypot(dxy[:, 0], dxy[:, 1]) > th.jump_floor_px * dx
        return D, ev["good"] & ~ev["enh"] & (D > th.jump_sigma) & far

    def solve(labs):
        """Iterate: drift fit <-> (trace-retrace offset, f, j) <-> rejections, to convergence."""
        st = {lab: dict(f=ONE.copy(), j=ZERO.copy(), off=ZERO.copy(), rej=np.zeros(n, bool))
              for lab in labs}
        views = {lab: models.get(lab) for lab in labs}
        for _ in range(12):
            EV = {lab: evaluate(lab, st[lab]["f"], st[lab]["j"], st[lab]["off"]) for lab in labs}
            T = {lab: time_of(EV[lab], views[lab]) for lab in labs}
            RIG = rigid_of(EV, labs, {lab: st[lab]["rej"] for lab in labs})
            USE = {lab: EV[lab]["good"] & (~EV[lab]["enh"] | RIG[lab]) & ~st[lab]["rej"] for lab in labs}
            views, _ = fit_joint(labs, T, EV, USE, quick=True)
            conv = True
            for lab in labs:
                m = views[lab]
                if m is None:
                    continue
                use = USE[lab]
                off_new = _tr_offset(recs[lab], EV[lab]["goods"], chans)[0]
                raw = evaluate(lab, ONE, ZERO, off_new)
                cur = m.curve(T[lab])
                fj = [estimate_inflation((np.c_[raw["x"], raw["y"]] - cur)[use, a],
                                         np.c_[raw["xe"], raw["ye"]][use, a]) for a in range(2)]
                f_new = np.array([fj[0][0], fj[1][0]])
                j_new = np.array([fj[0][1], fj[1][1]])
                _, rej_new = classify(m, T[lab], evaluate(lab, f_new, j_new, off_new))
                s = st[lab]
                conv &= bool(np.array_equal(rej_new, s["rej"]) and np.allclose(f_new, s["f"], rtol=1e-3)
                             and np.allclose(j_new, s["j"], atol=1e-4)
                             and np.allclose(off_new, s["off"], atol=1e-4))
                s.update(f=f_new, j=j_new, off=off_new, rej=rej_new)
            if conv:
                break
        EV = {lab: evaluate(lab, st[lab]["f"], st[lab]["j"], st[lab]["off"]) for lab in labs}
        T = {lab: time_of(EV[lab], views[lab]) for lab in labs}
        RIG = rigid_of(EV, labs, {lab: st[lab]["rej"] for lab in labs})
        USE = {lab: EV[lab]["good"] & (~EV[lab]["enh"] | RIG[lab]) & ~st[lab]["rej"] for lab in labs}
        views, joint = fit_joint(labs, T, EV, USE)
        out = {}
        for lab in labs:
            ev, m, s = EV[lab], views[lab], st[lab]
            t = time_of(ev, m)
            use = USE[lab]
            D, _ = classify(m, t, ev)
            off_fin, off_se, n_off, dtr = _tr_offset(recs[lab], ev["goods"], chans)
            # trace - retrace scatter -> factor for the channel-independent noise alone
            f_tr = np.full(2, np.nan)
            if len(dtr) >= 4:
                sd = np.array([[np.hypot(r["trace"]["xe"], r["retrace"]["xe"]),
                                np.hypot(r["trace"]["ye"], r["retrace"]["ye"])]
                               for r, g in zip(recs[lab], ev["goods"]) if g["trace"] and g["retrace"]])
                f_tr = np.array([robust_std((dtr[:, a] - off_fin[a]) / sd[:, a]) for a in range(2)])
            # single-factor alternative (no jitter term): robust std of normalised residuals
            f_single = np.full(2, np.nan)
            own = None
            if m is not None and use.sum() >= 4:
                raw = evaluate(lab, ONE, ZERO, s["off"])
                rr = (np.c_[raw["x"], raw["y"]] - m.curve(t)) / np.c_[raw["xe"], raw["ye"]]
                f_single = np.array([robust_std(rr[use, a]) for a in range(2)])
                # this defect's own drift model (no other defect, no anchors), for comparison
                own = fit_drift(t, np.c_[ev["x"], ev["y"]], np.c_[ev["xe"], ev["ye"]], use,
                                max_order=max_order, orders=orders, n_boot=min(n_boot, 100),
                                seed=seed, t_range=t_range, cv_rule=cv_rule)
            out[lab] = dict(ev=ev, t=t, model=m, f=s["f"], j=s["j"], off=s["off"], off_se=off_se,
                            n_off=n_off, dtr=dtr, f_tr=f_tr, f_single=f_single, rejected=s["rej"],
                            D=D, own_model=own, joint=joint, solved_with=list(labs),
                            rigid=RIG[lab], gap_k=gap_info["k"].copy(), t_use=gap_info["t_use"].copy())
        return out

    def predicted(lab, i, clamp):
        m = models.get(lab)
        if m is None or m.n_used == 0:
            return np.array([np.nan, np.nan])
        y = m.curve(t_all[i])[0, 1]
        t = times(i, y)
        if clamp is not None:
            t = float(np.clip(t, clamp[lab][0], clamp[lab][1]))
        return m.curve(t)[0]

    def refit_round(clamp):
        for i in range(n):
            need = [lab for lab in labels if not detected[lab][i]]
            if not need:
                continue
            pred = {lab: predicted(lab, i, clamp) for lab in labels}
            centres = []  # flattening mask: detected fits where available, else predictions
            for lab in labels:
                rr = recs[lab][i]
                if detected[lab][i] and any(rr[ch] is not None for ch in chans):
                    r0 = next(rr[ch] for ch in chans if rr[ch] is not None)
                    centres.append((r0["x"], r0["y"]))
                else:
                    centres.append(tuple(pred[lab]))
            frame = None
            for lab in need:
                p = pred[lab]
                if not np.all(np.isfinite(p)) or not (-margin < p[0] < W + margin
                                                      and -margin < p[1] < H + margin):
                    for ch in chans:
                        recs[lab][i][ch] = None
                    continue
                if frame is None:
                    frame = _flat_frame(scans[i], i, centres, args)
                src = "refit_dark" if scans[i].bias_note_V <= ring_bias else "refit"
                for ch in chans:
                    recs[lab][i][ch] = _fit_record(_refit(frame, ch, p, args), src)

    # pass 1: blob_fit detections only, raw errors
    models = {}
    clamp = {}
    for labs in solve_sets:
        EV = {lab: evaluate(lab, ONE, ZERO, ZERO) for lab in labs}
        T = {lab: time_of(EV[lab], None) for lab in labs}
        RIG = rigid_of(EV, labs)
        U1 = {lab: EV[lab]["good"] & (~EV[lab]["enh"] | RIG[lab]) for lab in labs}
        views, _ = fit_joint(labs, T, EV, U1, quick=True)
        for lab in labs:
            models[lab] = views[lab]
            tg = T[lab][U1[lab]]
            clamp[lab] = (tg.min(), tg.max()) if tg.size else (-np.inf, np.inf)
    # round 1: refit undetected frames around the detection-only model, clamped to its time
    # range (no polynomial extrapolation); round 2: around the full model
    final = {}
    for rnd in range(2):
        refit_round(clamp if rnd == 0 else None)
        for labs in solve_sets:
            final.update(solve(labs))
        for lab in labels:
            models[lab] = final[lab]["model"]


    out_rows = []
    for i, s in enumerate(scans):
        for lab, tid in labels.items():
            F = final[lab]
            ev, model = F["ev"], F["model"]
            srcs = {recs[lab][i][ch]["source"] for ch in chans
                    if recs[lab][i][ch] is not None and ev["goods"][i][ch]}
            fitted = bool(ev["good"][i] and not F["rejected"][i])
            if fitted:
                status = "fitted"
                src = ("refit_dark_core" if "refit_dark" in srcs else
                       "refit_free" if "refit" in srcs else "bf_detected")
                reason = src + ("" if ev["nch"][i] == len(chans) else "+one_channel")
                if ev["enh"][i]:
                    reason += "+enhanced_absI" + ("+drift_point" if F["rigid"][i] else "")
                y_use = ev["y"][i]
            else:
                status = "rejected" if ev["good"][i] else "interpolated"
                reason = "jump" if ev["good"][i] else (ev["why"][i] or "no_fit")
                y_use = model.curve(F["t"][i])[0, 1] if model is not None else np.nan
            t = times(i, y_use)  # time at the row of the centre actually used
            if model is not None:
                dxy, derr = model.predict(t)
                dxy, derr = dxy[0], derr[0]
            else:
                dxy, derr = np.full(2, np.nan), np.full(2, np.nan)
            if F["t_use"].size:  # decision 11: error floor growing with the gap to drift points
                gap = float(np.min(np.abs(F["t_use"] - t)))
                derr = np.sqrt(np.asarray(derr) ** 2 + (F["gap_k"] * gap) ** 2)
            if fitted:
                x, y, xe, ye = ev["x"][i], ev["y"][i], ev["xe"][i], ev["ye"][i]
            else:
                (x, y), (xe, ye) = dxy, derr
            if np.isfinite(x) and not (0 <= x <= W and 0 <= y <= H):
                reason += "+outside_frame"
            # amplitude / FWHM of the fit (mean over good channels, else the most significant)
            cand = [recs[lab][i][ch] for ch in chans if recs[lab][i][ch] is not None]
            gch = [recs[lab][i][ch] for ch in chans if ev["goods"][i][ch]]
            if gch:
                amp = float(np.mean([r["amp"] for r in gch]))
                fw = float(np.mean([r["fwhm"] for r in gch]))
            elif cand:
                best = max(cand, key=lambda r: abs(r["amp"]) / r["amp_err"]
                           if np.isfinite(r["amp_err"]) and r["amp_err"] > 0 else -1)
                amp, fw = float(best["amp"]), float(best["fwhm"])
            else:
                amp, fw = float("nan"), float("nan")
            out_rows.append({
                "dataset": s.dataset, "file": s.file, "acq_index": s.acq_index,
                "step_index": s.step_index, "repeat": s.repeat, "bias_V": s.bias_V,
                "defect": lab, "blob_track": int(tid), "t_s": float(t),
                "x_nm": float(x), "y_nm": float(y), "x_err_nm": float(xe), "y_err_nm": float(ye),
                "x_fit_nm": float(ev["x"][i]), "y_fit_nm": float(ev["y"][i]),
                "x_fit_err_nm": float(ev["xe"][i]), "y_fit_err_nm": float(ev["ye"][i]),
                "x_drift_nm": float(dxy[0]), "y_drift_nm": float(dxy[1]),
                "drift_err_nm": float(np.sqrt(np.mean(np.asarray(derr) ** 2))),
                "trace_minus_retrace_x_nm": float(ev["trx"][i]),
                "status": status, "reason": reason,
                # diagnostics (not written to the CSV)
                "_sig": float(ev["sig"][i]), "_D": float(F["D"][i]), "_nch": int(ev["nch"][i]),
                "_scan_down": bool(s.scan_down), "_detected": bool(detected[lab][i]),
                "_t_mid_s": float(t_all[i]), "_amp_nA": amp, "_fwhm_nm": fw,
                "_enh": bool(ev["enh"][i]), "_rigid": bool(F["rigid"][i]),
            })
    info = {"labels": labels, "unmatched_tracks": unmatched, "tracks": tinfo, "final": final,
            "anchors": anchor_list, "drift_mode": drift_mode,
            "recs": recs, "detected": detected, "guess_nm": guess, "zoom": zoom, "args": args,
            "thresholds": th, "t_start": scans[0].start_time, "ts0": ts0}
    return out_rows, info


def anchor_enhanced_to_partner(rows, pairs=None, dev_nm=None):
    """Contract decision 8, in place. For each defect L -> partner P in ``pairs``: the
    normal-regime separation (L - P) is the median over scans where both are fitted and neither
    is enhanced-|I|; an enhanced-|I| fit of L more than ``dev_nm`` from (P + separation) is
    replaced by that position, with errors from P's fit and the separation's scatter.
    Returns the list of rows changed."""
    pairs = ANCHOR_TO if pairs is None else pairs
    dev_nm = ANCHOR_DEV_NM if dev_nm is None else dev_nm
    by = {(r["file"], r["defect"]): r for r in rows}
    changed = []
    for lab, ref in pairs.items():
        both = [(by[(f, lab)], by[(f, ref)]) for (f, d) in by if d == lab and (f, ref) in by]
        norm = [(a, b) for a, b in both
                if a["status"] == "fitted" and b["status"] == "fitted"
                and not a.get("_enh", False) and not b.get("_enh", False)]
        if len(norm) < 5:
            continue
        sep = np.array([[a["x_nm"] - b["x_nm"], a["y_nm"] - b["y_nm"]] for a, b in norm])
        s0 = np.median(sep, axis=0)
        s_err = np.array([robust_std(sep[:, 0]), robust_std(sep[:, 1])])
        for a, b in both:
            if not (a["status"] == "fitted" and a.get("_enh", False) and b["status"] == "fitted"):
                continue
            ex, ey = b["x_nm"] + s0[0], b["y_nm"] + s0[1]
            if math.hypot(a["x_nm"] - ex, a["y_nm"] - ey) <= dev_nm:
                continue
            a["x_nm"], a["y_nm"] = float(ex), float(ey)
            a["x_err_nm"] = float(math.hypot(b["x_err_nm"], s_err[0]))
            a["y_err_nm"] = float(math.hypot(b["y_err_nm"], s_err[1]))
            a["reason"] += "+anchored_to_partner"
            changed.append(a)
    return changed


def track_scans(scans, **kw) -> list[dict]:
    """Centres-table rows (contract columns) for a list of Scans; works on simulated sweeps."""
    rows, _ = _track(scans, **kw)
    return [{k: r[k] for k in CENTRE_COLS} for r in rows]


def track_dataset(dataset: int, **kw) -> list[dict]:
    return track_scans(io.load_dataset(dataset), **kw)


# --------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------

_INT_COLS = {"dataset", "acq_index", "step_index", "repeat", "blob_track"}
_STR_COLS = {"file", "defect", "status", "reason"}


def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "nan" if not np.isfinite(v) else f"{v:.6g}"
    return str(v)


def write_centres(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, CENTRE_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r[k]) for k in CENTRE_COLS})


def load_centres(dataset, path=None) -> list[dict]:
    """Read results/tracking/dataset{N}_centres.csv back into typed dicts."""
    path = Path(path) if path else OUT_DIR / f"dataset{dataset}_centres.csv"
    out = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            d = {}
            for k, v in r.items():
                if k in _INT_COLS:
                    d[k] = int(v)
                elif k in _STR_COLS:
                    d[k] = v
                else:
                    d[k] = float(v) if v not in ("", None) else float("nan")
            out.append(d)
    return out


# --------------------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------------------

def _mean_se(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size < 2:
        return float("nan"), float("nan"), int(a.size)
    return float(a.mean()), float(a.std(ddof=1) / np.sqrt(a.size)), int(a.size)


def defect_summary(rows, info, lab, *, n_boot=300, seed=0):
    """Numbers for the notes: counts, drift size, error model, trace-retrace, zig-zag."""
    F = info["final"][lab]
    m = F["model"]
    R = [r for r in rows if r["defect"] == lab]
    out = {"defect": lab, "blob_track": info["labels"][lab], "n_scans": len(R)}
    for st in ("fitted", "interpolated", "rejected"):
        out[f"n_{st}"] = sum(r["status"] == st for r in R)
    reasons = {}
    for r in R:
        reasons[r["status"] + ":" + r["reason"]] = reasons.get(r["status"] + ":" + r["reason"], 0) + 1
    out["reasons"] = reasons
    out["n_detected_by_blob_fit"] = int(sum(r["_detected"] for r in R))
    if m is None:
        return out
    out["orders_xy"] = list(m.orders)
    out["cv_xy"] = {str(a): {str(o): round(v, 4) for o, v in c.items()} for a, c in m.cv.items()}
    out["resid_std_xy_nm"] = [float(v) for v in m.resid_std]
    out["f_xy"] = [float(v) for v in F["f"]]
    out["jitter_xy_nm"] = [float(v) for v in F["j"]]
    out["f_single_xy"] = [float(v) for v in F["f_single"]]
    out["f_trace_retrace_xy"] = [float(v) for v in F["f_tr"]]
    out["tr_offset_xy_nm"] = [float(v) for v in F["off"]]
    out["tr_offset_se_xy_nm"] = [float(v) for v in F["off_se"]]
    out["tr_offset_n"] = int(F["n_off"])
    for name, sel in (("pos_bias", lambda r: r["bias_V"] > 0), ("neg_bias", lambda r: r["bias_V"] < 0)):
        mu, se, k = _mean_se([r["trace_minus_retrace_x_nm"] for r in R if r["status"] == "fitted" and sel(r)])
        out[f"tr_x_{name}_nm"] = [mu, se, k]
    fx = [r for r in R if r["status"] == "fitted"]
    out["median_fit_err_xy_nm"] = [float(np.median([r["x_fit_err_nm"] for r in fx])) if fx else np.nan,
                                   float(np.median([r["y_fit_err_nm"] for r in fx])) if fx else np.nan]
    # drift size over the dataset
    t_end = max(r["_t_mid_s"] for r in R) + 10.0
    tt = np.linspace(0.0, t_end, 400)
    c = m.curve(tt)
    path = float(np.sum(np.hypot(np.diff(c[:, 0]), np.diff(c[:, 1]))))
    out["t_end_s"] = float(t_end)
    out["drift_start_xy_nm"] = [float(v) for v in c[0]]
    out["drift_end_xy_nm"] = [float(v) for v in c[-1]]
    out["drift_net_xy_nm"] = [float(v) for v in c[-1] - c[0]]
    out["drift_range_xy_nm"] = [float(np.ptp(c[:, 0])), float(np.ptp(c[:, 1]))]
    out["drift_path_nm"] = path
    out["drift_mean_speed_nm_per_min"] = path / (t_end / 60.0)
    out["drift_max_speed_nm_per_min"] = float(np.max(m.rate_nm_per_min(tt)))
    own = F.get("own_model")
    if own is not None and own.n_used:
        tg = F["t"][F["ev"]["good"] & ~F["rejected"]]
        dd = own.curve(tg) - m.curve(tg)
        out["own_minus_model_max_abs_xy_nm"] = [float(np.max(np.abs(dd[:, 0]))), float(np.max(np.abs(dd[:, 1])))]
        out["own_orders_xy"] = list(own.orders)
    out["solved_with"] = F.get("solved_with")
    if m.n_groups > 1:
        out["group_offsets_xy_nm"] = m.offsets().tolist()
    out["drift_err_median_nm"] = float(np.median([r["drift_err_nm"] for r in R]))
    out["drift_err_max_nm"] = float(np.max([r["drift_err_nm"] for r in R]))
    # zig-zag: residual (fit - drift) of fitted scans, down minus up, with row timing and with
    # frame-midpoint timing (drift refitted with the same orders on the same centres)
    zz = {}
    for mode in ("row", "mid"):
        if mode == "row":
            res = np.array([[r["x_fit_nm"] - r["x_drift_nm"], r["y_fit_nm"] - r["y_drift_nm"]] for r in fx])
        else:
            t = np.array([r["_t_mid_s"] for r in fx])
            xy = np.array([[r["x_fit_nm"], r["y_fit_nm"]] for r in fx])
            e = np.array([[r["x_fit_err_nm"], r["y_fit_err_nm"]] for r in fx])
            mm = fit_drift(t, xy, e, np.ones(len(fx), bool), orders=m.orders, n_boot=0,
                           t_range=(m.t_mid - m.t_half, m.t_mid + m.t_half))
            res = xy - mm.curve(t)
        down = np.array([r["_scan_down"] for r in fx])
        zz[mode] = {}
        for a, ax in enumerate("xy"):
            md, sd, nd = _mean_se(res[down, a])
            mu, su, nu = _mean_se(res[~down, a])
            zz[mode][ax] = {"down_minus_up_nm": md - mu, "se_nm": float(np.hypot(sd, su)),
                            "rms_resid_nm": float(np.sqrt(np.mean(res[:, a] ** 2)))}
    out["zigzag"] = zz
    # largest within-step (down -> up) change of the fitted centre, raw
    steps = {}
    for r in fx:
        steps.setdefault(r["step_index"], {})[r["repeat"]] = r
    dd = np.array([[p[1]["x_fit_nm"] - p[0]["x_fit_nm"], p[1]["y_fit_nm"] - p[0]["y_fit_nm"]]
                   for p in steps.values() if 0 in p and 1 in p])
    out["pair_up_minus_down_xy_nm"] = ([float(v) for v in dd.mean(axis=0)] if len(dd) else [np.nan, np.nan])
    out["pair_up_minus_down_n"] = int(len(dd))
    return out


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------

STATUS_STYLE = {"fitted": dict(marker="o", color="C0", ms=4, ls="none"),
                "interpolated": dict(marker="o", mfc="none", color="0.5", ms=4, ls="none"),
                "rejected": dict(marker="x", color="C3", ms=6, ls="none")}


def plot_drift(rows, info, path, title=""):
    import matplotlib.pyplot as plt
    labs = list(info["labels"])
    if not labs:
        return None
    fig, axes = plt.subplots(2 * len(labs), 2, figsize=(12, 2.6 * 2 * len(labs)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.6, 1]})
    for k, lab in enumerate(labs):
        R = [r for r in rows if r["defect"] == lab]
        F = info["final"][lab]
        m = F["model"]
        own = F.get("own_model") if len(F.get("solved_with", [lab])) > 1 or info.get("anchors") else None
        anch = [q for q in info.get("anchors", []) if q["defect"] == lab]
        tmax = max(r["_t_mid_s"] for r in R) + 10
        tmin = 0.0
        if anch:
            ta = [q["t_s"] for q in anch]
            tmin, tmax = min(tmin, min(ta) - 10), max(tmax, max(ta) + 10)
        tt = np.linspace(tmin, tmax, 700)
        for a, ax_name in enumerate("xy"):
            ax_t, ax_v = axes[2 * k + a]
            if m is not None:
                c = m.curve(tt)[:, a]
                ce = m.curve_err(tt)[:, a]
                pe = np.sqrt(ce ** 2 + m.resid_std[a] ** 2)
                ax_t.fill_between(tt / 60, c - pe, c + pe, color="C1", alpha=0.15, lw=0,
                                  label="prediction ±1σ (curve + scatter)")
                ax_t.fill_between(tt / 60, c - ce, c + ce, color="C1", alpha=0.4, lw=0,
                                  label="curve ±1σ (bootstrap)")
                lbl = f"drift (order {m.orders[a]}"
                if len(F.get("solved_with", [lab])) > 1:
                    lbl += ", common to " + "+".join(F["solved_with"])
                ax_t.plot(tt / 60, c, color="C1", lw=1.2, label=lbl + ")")
                if own is not None:
                    t_own = np.linspace(0, max(r["_t_mid_s"] for r in R) + 10, 400)
                    ax_t.plot(t_own / 60, own.curve(t_own)[:, a], "--", color="C2", lw=1,
                              label="this defect's own drift fit, no anchors")
            if anch:
                ax_t.plot([q["t_s"] / 60 for q in anch], [q[f"{ax_name}_nm"] for q in anch], "D",
                          color="0.6", ms=2.5, label="anchors (partner dataset, fitted)")
            for st, sty in STATUS_STYLE.items():
                S = [r for r in R if r["status"] == st]
                if not S:
                    continue
                key = f"{ax_name}_fit_nm" if st == "rejected" else f"{ax_name}_nm"
                ekey = f"{ax_name}_fit_err_nm" if st == "rejected" else f"{ax_name}_err_nm"
                t = np.array([r["t_s"] for r in S]) / 60
                v = np.array([r[key] for r in S])
                e = np.array([r[ekey] for r in S])
                for ax, xv in ((ax_t, t), (ax_v, np.array([r["bias_V"] for r in S]))):
                    if st == "fitted":
                        down = np.array([r["_scan_down"] for r in S])
                        for dm, mk, lbl in ((down, "v", "fitted (down scan)"), (~down, "^", "fitted (up scan)")):
                            ax.errorbar(xv[dm], v[dm], yerr=e[dm], fmt=mk, color="C0", ms=4,
                                        lw=0.7, capsize=1.5, label=lbl if ax is ax_t else None)
                    else:
                        ax.errorbar(xv, v, yerr=None if st == "interpolated" else e, **sty,
                                    label=(st if st == "interpolated" else "rejected (fit shown)")
                                    if ax is ax_t else None)
            # drift at each scan, against bias, in acquisition order
            tb = sorted(R, key=lambda r: r["acq_index"])
            ax_v.plot([r["bias_V"] for r in tb], [r[f"{ax_name}_drift_nm"] for r in tb], "-",
                      color="C1", lw=1, label=None)
            vals = [r[f"{ax_name}_nm"] for r in R if np.isfinite(r[f"{ax_name}_nm"])] + \
                [q[f"{ax_name}_nm"] for q in anch]
            if vals:
                lo, hi = np.percentile(vals, [1, 99])
                pad = max(0.6, 0.25 * (hi - lo))
                for ax in (ax_t, ax_v):
                    ax.set_ylim(lo - pad, hi + pad)
            ax_t.set_ylabel(f"{lab}: {ax_name} (nm)")
            ax_t.grid(alpha=0.3)
            ax_v.grid(alpha=0.3)
            if k == 0 and a == 0:
                ax_t.legend(fontsize=7, ncol=3, loc="best")
    axes[-1, 0].set_xlabel("acquisition time t (min from dataset start, at the defect's row)")
    axes[-1, 1].set_xlabel("bias V (V)")
    fig.suptitle(title + "  (x = fast/column, y = slow/row; orange line in the bias panels: drift "
                 "model at each scan)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_overview(scans, rows, info, path, biases=(2.0, 1.0, 0.3, -0.3, -1.0, -1.9, -2.0), title=""):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    args = info["args"]
    labs = list(info["labels"])
    chosen = []
    for b in biases:
        S = [s for s in scans if abs(s.bias_V - b) < 1e-6]
        chosen += S[:2]
    ncol = 4
    nrow = int(np.ceil(len(chosen) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.4 * nrow), squeeze=False)
    byk = {(r["acq_index"], r["defect"]): r for r in rows}
    W, H = scans[0].fast_size_nm, scans[0].slow_size_nm
    r_mark = 0.5 * info["guess_nm"]
    for ax, s in zip(axes.flat, chosen):
        cents = [(byk[(s.acq_index, lab)]["x_nm"], byk[(s.acq_index, lab)]["y_nm"]) for lab in labs]
        idx = next(i for i, t in enumerate(scans) if t.acq_index == s.acq_index)
        f = _flat_frame(s, idx, cents, args)
        img = f.flat["trace"]
        lo, hi = np.percentile(img, [1, 99])
        ax.imshow(img, origin="lower", cmap="inferno", vmin=lo, vmax=hi, extent=[0, W, 0, H])
        for lab in labs:
            r = byk[(s.acq_index, lab)]
            col = {"fitted": "#00e5ff", "interpolated": "#ffffff", "rejected": "#ff3030"}[r["status"]]
            ls = "-" if r["status"] == "fitted" else "--"
            ax.add_patch(Circle((r["x_nm"], r["y_nm"]), r_mark, fill=False, ec=col, lw=1.0, ls=ls))
            ax.plot(r["x_nm"], r["y_nm"], "+", color=col, ms=6)
            ax.text(r["x_nm"] + 0.7 * r_mark, r["y_nm"] + 0.7 * r_mark, lab, color=col, fontsize=8)
            if r["status"] == "rejected":
                ax.plot(r["x_fit_nm"], r["y_fit_nm"], "x", color=col, ms=6)
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.set_title(f"{s.file} {s.bias_V:+.1f} V {'down' if s.scan_down else 'up'}", fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(chosen):]:
        ax.axis("off")
    fig.suptitle(title + "  flattened CurrentTrace (display only); circle radius = FWHM-guess/2. "
                 "cyan solid = fitted, white dashed = interpolated, red = rejected (x = rejected fit)",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------
# Cross-dataset checks
# --------------------------------------------------------------------------------------

def _offsets_nm(scan):
    return (float(io.note_value(scan.note, "XOffset")) * 1e9,
            float(io.note_value(scan.note, "YOffset")) * 1e9)


def bias_signature(rows, lab):
    """Biases where the defect is fitted, with the sign of the Gaussian amplitude."""
    out = {}
    for r in rows:
        if r["defect"] == lab and r["status"] in ("fitted", "rejected") and np.isfinite(r["_amp_nA"]):
            out.setdefault(round(r["bias_V"], 1), []).append("dark" if r["_amp_nA"] < 0 else "bright")
    return {b: ("dark" if all(v == "dark" for v in vs) else "bright" if all(v == "bright" for v in vs)
                else "mixed") for b, vs in sorted(out.items())}


def _ranges(sig):
    """Compress {bias: label} into 'label: lo..hi' runs (biases in descending order)."""
    items = sorted(sig.items(), key=lambda kv: -kv[0])
    runs = []
    for b, lab in items:
        if runs and runs[-1][2] == lab and abs(runs[-1][1] - b - 0.1) < 1e-6:
            runs[-1][1] = b
        else:
            runs.append([b, b, lab])
    return [f"{lab} {hi:+.1f}..{lo:+.1f} V" if hi != lo else f"{lab} {hi:+.1f} V" for hi, lo, lab in runs]


def continuity(d1, d2):
    """Drift continuity from one dataset into the next (same field of view)."""
    (rows1, info1, scans1), (rows2, info2, scans2) = d1, d2
    gap = (scans2[0].start_time - scans1[0].start_time).total_seconds()
    end1 = (scans1[-1].saved_at - scans1[0].start_time).total_seconds()
    out = {"gap_s": gap - end1, "t_d2_start_in_d1_clock_s": gap}
    for lab in info1["labels"]:
        if lab not in info2["labels"]:
            continue
        m1, m2 = info1["final"][lab]["model"], info2["final"][lab]["model"]
        if m1 is None or m2 is None:
            continue
        p1, e1 = m1.predict(end1)
        p2, e2 = m2.predict(0.0)
        speed = float(m1.rate_nm_per_min(end1)[0])
        f1 = [r for r in rows1 if r["defect"] == lab and r["status"] == "fitted"][-2:]
        f2 = [r for r in rows2 if r["defect"] == lab and r["status"] == "fitted"][:2]
        out[lab] = {"d1_end_drift_xy_nm": [float(v) for v in p1[0]], "d1_end_err_xy_nm": [float(v) for v in e1[0]],
                    "d2_start_drift_xy_nm": [float(v) for v in p2[0]], "d2_start_err_xy_nm": [float(v) for v in e2[0]],
                    "jump_xy_nm": [float(v) for v in (p2[0] - p1[0])],
                    "jump_sigma": float(np.hypot(*((p2[0] - p1[0]) / np.hypot(e1[0], e2[0])))),
                    "d1_end_speed_nm_per_min": speed,
                    "expected_drift_in_gap_nm": speed * (gap - end1) / 60.0,
                    "d1_last_fits": [(r["file"], r["bias_V"], round(r["x_nm"], 3), round(r["y_nm"], 3)) for r in f1],
                    "d2_first_fits": [(r["file"], r["bias_V"], round(r["x_nm"], 3), round(r["y_nm"], 3)) for r in f2]}
    return out


def identity_of_c(results):
    """Evidence on whether the D3/D4 defect C is A or B (field offsets, drift, signature)."""
    out = {}
    if not all(d in results for d in (1, 2, 3)):
        return out
    s1, s3 = results[1][2][0], results[3][2][0]
    o1, o3 = _offsets_nm(s1), _offsets_nm(s3)
    dX, dY = o3[0] - o1[0], o3[1] - o1[1]
    W1 = s1.fast_size_nm
    W3 = s3.fast_size_nm
    rows3 = results[3][0]
    C3 = [r for r in rows3 if r["defect"] == "C" and r["status"] == "fitted"]
    cx = float(np.median([r["x_nm"] for r in C3[:10]])) if C3 else np.nan
    cy = float(np.median([r["y_nm"] for r in C3[:10]])) if C3 else np.nan
    out["offset_D3_minus_D1_nm"] = [dX, dY]
    out["C_in_D3_frame_first10_fitted_nm"] = [cx, cy]
    # A and B extrapolated linearly (common clock from D1 start) to the start of D3
    t0 = s1.start_time
    t3 = (s3.start_time - t0).total_seconds()
    out["t_D3_start_from_D1_start_s"] = t3
    ext = {}
    for lab in ("A", "B"):
        T, XY, E = [], [], []
        for d in (1, 2):
            rows, info, scans = results[d]
            tshift = (scans[0].start_time - t0).total_seconds()
            for r in rows:
                if r["defect"] == lab and r["status"] == "fitted":
                    T.append(r["t_s"] + tshift)
                    XY.append([r["x_nm"], r["y_nm"]])
                    E.append([r["x_err_nm"], r["y_err_nm"]])
        if len(T) < 4:
            continue
        T, XY, E = np.array(T), np.array(XY), np.array(E)
        m = fit_drift(T, XY, E, np.ones(len(T), bool), orders=(1, 1), n_boot=300, seed=0)
        p, e = m.predict(t3)
        ext[lab] = {"pos_at_D3_start_nm": [float(v) for v in p[0]], "err_nm": [float(v) for v in e[0]],
                    "linear_rate_nm_per_min": float(m.rate_nm_per_min(T.mean())[0]),
                    "last_fit_nm": [float(v) for v in XY[-1]]}
    out["A_B_linear_extrapolation_D1_clock"] = ext
    hyp = {}
    for sx in (1, -1):
        for sy in (1, -1):
            centre = (0.5 * W1 + sx * dX, 0.5 * W1 + sy * dY)
            cpos = (centre[0] - 0.5 * W3 + cx, centre[1] - 0.5 * W3 + cy)
            dist = {lab: float(np.hypot(cpos[0] - v["pos_at_D3_start_nm"][0], cpos[1] - v["pos_at_D3_start_nm"][1]))
                    for lab, v in ext.items()}
            hyp[f"x{'+' if sx > 0 else '-'}col_y{'+' if sy > 0 else '-'}row"] = {
                "D3_frame_centre_in_D1_nm": [float(centre[0]), float(centre[1])],
                "C_in_D1_coords_nm": [float(cpos[0]), float(cpos[1])], "dist_to_extrapolated_nm": dist}
    out["hypotheses"] = hyp
    out["signatures"] = {f"D{d}:{lab}": _ranges(bias_signature(results[d][0], lab))
                         for d in sorted(results) for lab in results[d][1]["labels"]}
    return out


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


PARTNER = {1: 2, 2: 1, 3: 4, 4: 3}


def partner_anchors(rows_partner, start_partner, start_this):
    """Fitted centres of the partner dataset as anchors on this dataset's clock."""
    dt = (start_partner - start_this).total_seconds()
    return [{"t_s": r["t_s"] + dt, "x_nm": r["x_nm"], "y_nm": r["y_nm"], "x_err_nm": r["x_err_nm"],
             "y_err_nm": r["y_err_nm"], "defect": r["defect"]}
            for r in rows_partner if r["status"] == "fitted"
            and (not r.get("_enh", False) or r.get("_rigid", False))]


def _dataset_summary(rows, info):
    return {"labels": info["labels"], "unmatched_blob_fit_tracks": info["unmatched_tracks"],
            "blob_fit_tracks": [{"tid": t["tid"], "n_hits": len(t["hits"]),
                                 "median_xy_nm": [float(v) for v in _track_median(t)]}
                                for t in info["tracks"]],
            "fwhm_guess_nm": info["guess_nm"], "zoom": info["zoom"],
            "k_sigma": info["args"].k_sigma, "max_blobs": info["args"].max_blobs,
            "thresholds": vars(info["thresholds"]),
            "defects": {lab: defect_summary(rows, info, lab) for lab in info["labels"]},
            "signatures": {lab: _ranges(bias_signature(rows, lab)) for lab in info["labels"]}}


def _pass_diff(rows_a, rows_b):
    """Status changes and centre shifts between two tracking passes of one dataset."""
    ka = {(r["acq_index"], r["defect"]): r for r in rows_a}
    out = {"status_changes": [], "max_shift_nm": 0.0}
    for r in rows_b:
        a = ka[(r["acq_index"], r["defect"])]
        if a["status"] != r["status"]:
            out["status_changes"].append((r["file"], r["defect"], r["bias_V"], a["status"], r["status"]))
        out["max_shift_nm"] = max(out["max_shift_nm"], float(np.hypot(a["x_nm"] - r["x_nm"], a["y_nm"] - r["y_nm"])))
    return out


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description="Track defect centres (wraps blob_fit.py).")
    p.add_argument("--datasets", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--no-cache", action="store_true", help="rerun blob_fit instead of using the cache")
    p.add_argument("--no-anchors", action="store_true",
                   help="publish the single-dataset pass (no partner-dataset anchors)")
    p.add_argument("--drift-mode", choices=["common", "own"], default="common")
    p.add_argument("--n-boot", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default=str(OUT_DIR))
    a = p.parse_args(argv)
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    kw = dict(cache=not a.no_cache, n_boot=a.n_boot, seed=a.seed, drift_mode=a.drift_mode)
    scans_all, passA, passB = {}, {}, {}
    # a partner's single-dataset pass is needed for the anchors even when only one dataset is
    # requested (otherwise a --datasets 1 run silently publishes un-anchored centres)
    need = sorted(set(a.datasets) | ({PARTNER[d] for d in a.datasets if d in PARTNER}
                                     if not a.no_anchors else set()))
    for d in need:
        scans_all[d] = io.load_dataset(d)
        passA[d] = _track(scans_all[d], **kw)
        print(f"pass A D{d}: " + ", ".join(f"{lab} {sum(r['status'] == 'fitted' for r in passA[d][0] if r['defect'] == lab)} fitted"
                                         for lab in passA[d][1]["labels"]), flush=True)
    summary = {"datasets": {}, "passA": {}}
    for d in a.datasets:
        summary["passA"][d] = _dataset_summary(*passA[d])
    ends = {d: (passA[d][0], passA[d][1], scans_all[d][:1] + scans_all[d][-1:]) for d in a.datasets}
    if 1 in ends and 2 in ends:
        summary["continuity_D1_D2_passA"] = continuity(ends[1], ends[2])
    if 3 in ends and 4 in ends:
        summary["continuity_D3_D4_passA"] = continuity(ends[3], ends[4])
    final = {}
    for d in a.datasets:
        q = PARTNER.get(d)
        if a.no_anchors or q not in passA:
            final[d] = passA[d]
            continue
        anch = partner_anchors(passA[q][0], scans_all[q][0].start_time, scans_all[d][0].start_time)
        passB[d] = _track(scans_all[d], anchors=anch, **kw)
        final[d] = passB[d]
        summary.setdefault("passB_vs_passA", {})[d] = _pass_diff(passA[d][0], passB[d][0])
    results = {}
    for d in a.datasets:
        rows, info = final[d]
        scans = scans_all[d]
        write_centres(rows, outdir / f"dataset{d}_centres.csv")
        alt = anchor_enhanced_to_partner([dict(r) for r in rows])  # decision 8 -> sensitivity
        if alt:
            write_centres(alt, outdir / f"dataset{d}_anchored_sensitivity.csv")
            print(f"D{d}: {len(alt)} rows in the anchored-centre sensitivity table", flush=True)
        plot_drift(rows, info, outdir / f"dataset{d}_drift.png",
                   title=f"Dataset {d}" + ("" if d not in passB else f" (drift fitted with Dataset {PARTNER[d]} anchors)"))
        plot_overview(scans, rows, info, outdir / f"dataset{d}_overview.png", title=f"Dataset {d}")
        summary["datasets"][d] = _dataset_summary(rows, info)
        summary["datasets"][d]["anchored"] = d in passB
        results[d] = (rows, info, scans[:1] + scans[-1:])
        for lab, s in summary["datasets"][d]["defects"].items():
            print(f"D{d} {lab}: fitted {s['n_fitted']}, interpolated {s['n_interpolated']}, "
                  f"rejected {s['n_rejected']}; orders {s.get('orders_xy')}, f {s.get('f_xy')}, "
                  f"jitter {s.get('jitter_xy_nm')} nm", flush=True)
    if 1 in results and 2 in results:
        summary["continuity_D1_D2"] = continuity(results[1], results[2])
    if 3 in results and 4 in results:
        summary["continuity_D3_D4"] = continuity(results[3], results[4])
    summary["identity_of_C"] = identity_of_c(results)
    (outdir / "summary.json").write_text(json.dumps(_jsonable(summary), indent=1))
    print(f"wrote {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
