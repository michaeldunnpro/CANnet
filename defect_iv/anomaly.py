"""Blind search for biases the mechanism models do not explain (Wave 3, "Finding unexplained biases").

Method (docs/notes_anomaly.md):

1. For one series (dataset, defect, channel, repeat) the D(V), S(V) points come from
   ``radial.core_current`` (primary core radius, same-row surface; the same extractor as the
   mechanism calibration), with the mechanism error model: block-16 bootstrap plus the two
   repeat-measured terms (``mechanism.repeat_excess_frac``), offset-corrected S and D
   (``mechanism.fit_offset_nA``).
2. ``mechanism.fit_series`` fits all models; the *scan model* is the selected model, or, when the
   selection is "not distinguishable", the lowest-BIC model of the reported set. Its ``V_used``
   is the scanned bias set (no S extrapolation).
3. Every window of 3-7 consecutive biases (0.2-0.6 V) inside V_used is left out, the scan
   model is refitted on the rest (parameters restricted so that S stays in its domain over the
   whole scan set, so the prediction in the window never extrapolates), and the data in the
   window are compared with the prediction:
       z_W = sum_W r / sqrt(1' C_W 1),    r = D - I0 - prediction,
   C_W = the full residual covariance of the mechanism likelihood (D errors, S errors through
   the spline, D-S covariance from the shared rows, offset error) restricted to the window,
   plus the propagated parameter covariance of the leave-out fit (2 H^-1 from the chi2
   Hessian). The series statistic is max_W |z_W|.
4. The detection threshold is the 95 % quantile of max_W |z_W| on null synthetic series
   (``simulate`` kind "null", extracted with ``mechanism.extract_case``: the same extractor and
   error model), i.e. a family-wise 5 % false-alarm rate per series over all overlapping
   windows. Checked on held-out null cases; power from the matched "ingap" cases.
5. Candidate rule (``candidate_rows``): a window must pass with the same sign in both repeats,
   trace and retrace, and both sweep directions (D1 and D2; +-0.2 V tolerance between sweeps).

Currents are signed. "enhanced" = |I| larger than the model predicts (residual has the sign of
the predicted, offset-corrected current), "reduced" = smaller |I|.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import io
from . import mechanism as me
from . import models as mdl

REPO = io.REPO
OUT_DIR = REPO / "results" / "anomaly"
CACHE_DIR = REPO / "results" / "cache" / "anomaly"
CANDIDATES_CSV = REPO / "results" / "candidate_windows.csv"
MECH_DIR = REPO / "results" / "mechanism"
BRANCHES = ("neg", "pos")  # main real-data scan: each bias branch against its own selected model (V < 0, V > 0)

N_MIN, N_MAX = 3, 7  # window length in bias points (0.2-0.6 V on the 0.1 V grid)
GRID_V = 0.1
NULL_QUANTILE = 0.95  # family-wise false-alarm rate per series = 1 - this
SWEEP_TOL_V = 0.2  # D2 (sweep up) features sit about 0.2 V lower than D1 (sweep down)
SEED = 0
CAL_CASES = (0, 200)  # null cases for the threshold (mechanism's cached trace extraction, both repeats)
HOLDOUT_CASES = (200, 300)  # held-out null cases (trace + retrace, both repeats)
INGAP_CASES = (200, 300)  # matched "ingap" cases (same defects / noise as the held-out nulls)
DEFECTS = {1: ("A", "B"), 2: ("A", "B")}
SERIES = tuple((ch, rep) for ch in io.CHANNELS for rep in (0, 1))
# contract decision 9: D2 acq 0 and 1 (-2.0 V) are an anomalous junction state; the main scan drops
# them, a sensitivity run keeps them
EXCLUDE_ACQ = {2: (0, 1)}
VARIANTS = ("main", "with_d2_acq01")

# Calibrated value (python -m defect_iv.anomaly; results/anomaly/null_calibration.json). Used
# when the calibration file is absent (tests).
Z_THRESHOLD = 4.248  # 95 % quantile of 800 null series (cases 0-199, seed 0); 90 % bootstrap 3.96-4.40

CANDIDATE_FIELDS = ["defect", "V_lo_V", "V_hi_V", "n_bias", "model", "sign", "abs_I_change", "stat",
                    "threshold", "p_global", "consistent_repeats", "consistent_channels",
                    "consistent_sweeps", "candidate", "reason"]
CANDIDATE_EXTRA = ["datasets_pass", "n_series_pass", "series_z", "sweep_shift_V", "onset_ref", "rel_onset_D1_V",
                   "rel_onset_D2_V", "peak_D1_V", "peak_D2_V", "peak_rel_onset_D1_V", "peak_rel_onset_D2_V",
                   "annulus_series_seen", "annulus_candidate", "centre_shift_check", "dI_mean_nA", "variant",
                   "branch", "candidate_strict", "n_series_exact"]


# --------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------

def bias_windows(V, n_min=N_MIN, n_max=N_MAX, step=GRID_V) -> list[tuple[int, int]]:
    """(i0, i1) index pairs (inclusive) of runs of n_min..n_max consecutive grid biases in sorted V."""
    V = np.asarray(V, float)
    out = []
    for n in range(n_min, n_max + 1):
        for i0 in range(0, len(V) - n + 1):
            i1 = i0 + n - 1
            if np.all(np.abs(np.diff(V[i0:i1 + 1]) - step) < 0.25 * step):
                out.append((i0, i1))
    return out


def scan_model(sel) -> str:
    """Selected model, or the lowest-BIC model of the indistinguishable set."""
    if sel["selected"] != "not distinguishable":
        return sel["selected"]
    cand = sel["indistinguishable"] or [sel["best"]]
    return min(cand, key=lambda m: sel["dbic"][m])


# --------------------------------------------------------------------------
# Leave-window-out fit
# --------------------------------------------------------------------------

def _theta_names(model):
    return list(mdl.PARAMS[model])


def _unpack(model, theta):
    p = dict(mdl.NEUTRAL)
    for name, v in zip(_theta_names(model), theta):
        p[name] = math.exp(v) if name == "T" else float(v)
    return p


def _pack_limits(model, lim):
    lo, hi = [], []
    for name in _theta_names(model):
        a, b = lim[name]
        if name == "T":
            a, b = math.log(a), math.log(b)
        lo.append(a), hi.append(b)
    return np.array(lo), np.array(hi)


_STEP = {"T": 0.01, "dV_V": 0.005, "alpha": 0.005}  # T in log units


def _param_cov(model, fitter, theta, lo, hi):
    """2 H^-1 of the chi2 at theta (central differences on a centre kept h inside the limits).

    Parameters squeezed by their limits (hi - lo < 2h) get zero variance. Returns (cov, centre).
    """
    names = _theta_names(model)
    k = len(names)
    if k == 0:
        return np.zeros((0, 0)), theta
    h = np.array([_STEP[n] for n in names])
    free = (hi - lo) > 2 * h
    c = theta.copy()
    c[free] = np.clip(theta[free], lo[free] + h[free], hi[free] - h[free])

    def f(t):
        p = _unpack(model, t)
        xv = p.get(fitter.xname) if fitter.xname else None
        return fitter.f(p["T"], xv)

    idx = np.nonzero(free)[0]
    H = np.zeros((k, k))
    f0 = f(c)
    for a in idx:
        ea = np.zeros(k)
        ea[a] = h[a]
        H[a, a] = (f(c + ea) - 2 * f0 + f(c - ea)) / h[a] ** 2
        for b in idx:
            if b <= a:
                continue
            eb = np.zeros(k)
            eb[b] = h[b]
            H[a, b] = H[b, a] = (f(c + ea + eb) - f(c + ea - eb) - f(c - ea + eb) + f(c - ea - eb)) / (4 * h[a] * h[b])
    cov = np.zeros((k, k))
    if idx.size:
        Hs = H[np.ix_(idx, idx)]
        w, U = np.linalg.eigh(0.5 * (Hs + Hs.T))
        w = np.maximum(w, max(float(np.max(np.abs(w))), 1e-12) * 1e-8)
        cov[np.ix_(idx, idx)] = 2.0 * (U / w) @ U.T
    return cov, c


def _pred(model, surface, V, p):
    x = mdl.s_argument(model, V, dV_V=p["dV_V"], alpha=p["alpha"])
    return p["T"] * surface(x)


class _FastFitter(me._Fitter):
    """mechanism's fitter on a coarser grid (12 x 11 instead of 41 x 31), seeded with the full-fit
    estimate and polished as usual. On 5 synthetic cases x 2 defects (every 7th window) it reached
    the same minimum as the full grid (largest chi2 excess 3e-11) at 3.6x the speed."""
    N_GRID_X, N_GRID_T = 11, 11


def loo_window(model, V, D, E, cov, surface, wmask, *, prob_all=None, param_cov=True, x_start=None) -> dict:
    """Fit ``model`` on V[~wmask] and predict D on V[wmask].

    V, D (raw, signed nA), E, cov: the scan set (already restricted to V_used). Parameter limits
    come from the whole scan set, so the prediction in the window is never extrapolated.
    Returns params, pred (window, offset-corrected), resid, C (window covariance incl. parameter
    term), z (coherent sum), chi2 (window chi2).
    """
    prob_all = prob_all or me._Problem(V, D, E, surface, cov)
    fit_idx = np.nonzero(~wmask)[0]
    prob_fit = me._Problem(V[fit_idx], D[fit_idx], E[fit_idx], surface, cov[fit_idx])
    lim, _ = me._param_limits(model, V, surface.domain_V, mdl.BOUNDS)
    ft = _FastFitter(prob_fit, model, lim)
    if ft.xname and x_start is not None and len(ft.xgrid) > 1:
        lo_x, hi_x = lim[ft.xname]
        ft.xgrid = np.unique(np.append(ft.xgrid, np.clip(float(x_start), lo_x, hi_x)))
    est, _ = ft.fit()
    p = dict(mdl.NEUTRAL)
    p.update({q: float(est[q]) for q in mdl.PARAMS[model]})
    x = mdl.s_argument(model, V, dV_V=p["dV_V"], alpha=p["alpha"])
    mu, A2, A1, sL = prob_all.terms(x)
    T = p["T"]
    C = np.diag(prob_all.vD) + T * T * A2 - T * A1
    if prob_all.s0sq > 0:
        u = T * sL - 1.0
        C = C + prob_all.s0sq * np.outer(u, u)
    w = np.nonzero(wmask)[0]
    pred = T * mu[w]
    resid = prob_all.Dc[w] - pred
    Cw = C[np.ix_(w, w)]
    if param_cov and mdl.n_params(model):
        lo, hi = _pack_limits(model, lim)
        theta = np.array([math.log(p[n]) if n == "T" else p[n] for n in _theta_names(model)])
        Sig, c = _param_cov(model, ft, theta, lo, hi)
        J = np.zeros((len(w), len(theta)))
        Vw = V[w]
        for a, n in enumerate(_theta_names(model)):
            ha = _STEP[n]
            if hi[a] - lo[a] <= 2 * ha:
                continue
            e = np.zeros(len(theta))
            e[a] = ha
            J[:, a] = (_pred(model, surface, Vw, _unpack(model, c + e))
                       - _pred(model, surface, Vw, _unpack(model, c - e))) / (2 * ha)
        Cw = Cw + J @ Sig @ J.T
    one = np.ones(len(w))
    var_sum = float(one @ Cw @ one)
    z = float(resid.sum() / math.sqrt(var_sum)) if var_sum > 0 else float("nan")
    try:
        chi2 = float(resid @ np.linalg.solve(Cw, resid))
    except np.linalg.LinAlgError:
        chi2 = float("nan")
    return {"params": p, "pred": pred, "resid": resid, "C": Cw, "z": z, "chi2": chi2}


def _prepared(series, offset, excess, max_clipped=0.05):
    """The series as ``mechanism.fit_series`` uses it: excess applied, bad biases dropped."""
    s = me.apply_excess(series, excess, offset[0]) if excess else dict(series)
    ok = (np.isfinite(s["D_nA"]) & np.isfinite(s["S_nA"]) & (s["D_err_nA"] > 0) & (s["S_err_nA"] > 0)
          & ~(s["clipped_frac"] > max_clipped) & (np.asarray(s.get("valid", 1.0)) > 0))
    return s, ok


def scan_series(series, offset, *, excess=None, model=None, branch="full", param_cov=True) -> dict:
    """Leave-window-out scan of one series (an ``extract_series``-style dict, raw signed nA).

    Returns: model (scan model), selected, indistinguishable, fit_params (full fit), V_scan,
    windows as parallel lists (lo, hi, n, z, chi2, enh (+1 enhanced |I| / -1 reduced),
    dI_mean_nA (mean residual)), max_abs_z, i_max, excess.
    """
    fits, sel, surf = me.fit_series(series, offset, excess=excess, branch=branch)
    m = model or scan_model(sel)
    s, ok = _prepared(series, offset, excess)
    Vu = np.asarray(fits[m]["V_used"], float)
    V_all = s["V"][ok]
    o = np.argsort(V_all)
    keep = np.isin(np.round(V_all[o], 6), np.round(Vu, 6))
    idx = np.nonzero(ok)[0][o][keep]
    V = s["V"][idx]
    D, E, cov = s["D_nA"][idx], s["D_err_nA"][idx], s["cov_DS_nA2"][idx]
    prob_all = me._Problem(V, D, E, surf, cov)
    xn = "dV_V" if mdl.uses(m, "dV_V") else ("alpha" if mdl.uses(m, "alpha") else None)
    x_start = fits[m]["params"][xn] if xn else None
    out = {"model": m, "selected": sel["selected"], "indistinguishable": list(sel["indistinguishable"]),
           "fit_params": {q: fits[m]["params"][q] for q in mdl.PARAMS[m]}, "V_scan": V.tolist(),
           "excess": dict(excess or {}), "lo": [], "hi": [], "n": [], "z": [], "chi2": [], "enh": [],
           "dI_mean_nA": []}
    for i0, i1 in bias_windows(V):
        wm = np.zeros(len(V), bool)
        wm[i0:i1 + 1] = True
        try:
            r = loo_window(m, V, D, E, cov, surf, wm, prob_all=prob_all, param_cov=param_cov, x_start=x_start)
            z, chi2 = r["z"], r["chi2"]
            sg = np.sign(r["pred"])
            enh = 1 if float(np.sum(r["resid"] * sg)) > 0 else -1
            dmean = float(np.mean(r["resid"]))
        except (ValueError, me.DomainError, np.linalg.LinAlgError):
            z = chi2 = dmean = float("nan")
            enh = 0
        out["lo"].append(float(V[i0])), out["hi"].append(float(V[i1])), out["n"].append(i1 - i0 + 1)
        out["z"].append(z), out["chi2"].append(chi2), out["enh"].append(enh), out["dI_mean_nA"].append(dmean)
    za = np.abs(np.asarray(out["z"], float))
    out["max_abs_z"] = float(np.nanmax(za)) if np.any(np.isfinite(za)) else float("nan")
    out["i_max"] = int(np.nanargmax(za)) if np.any(np.isfinite(za)) else -1
    return out


# --------------------------------------------------------------------------
# Passing windows and the candidate rule
# --------------------------------------------------------------------------

def passing(scan, thr) -> list[tuple[float, float, int]]:
    """(lo, hi, sign) of windows with |z| >= thr in one scan result."""
    out = []
    for lo, hi, z in zip(scan["lo"], scan["hi"], scan["z"]):
        if np.isfinite(z) and abs(z) >= thr:
            out.append((round(lo, 6), round(hi, 6), int(np.sign(z))))
    return out


def _overlaps(a_lo, a_hi, b_lo, b_hi):
    return a_lo <= b_hi + 1e-6 and b_lo <= a_hi + 1e-6


def _passing_enh(scan, thr):
    """(lo, hi, sign, enh) of passing windows; enh = +1 enhanced |I|, -1 reduced |I|."""
    return [(a, b, int(np.sign(z)), int(e)) for a, b, z, e in zip(scan["lo"], scan["hi"], scan["z"], scan["enh"])
            if np.isfinite(z) and abs(z) >= thr]


def seen_in(scan, lo, hi, sign, thr, tol=0.0, enh=None) -> int:
    """Is the window [lo, hi] reproduced in this scan?

    Matching windows: passing windows whose centre lies in [lo - tol, hi + tol]. +1: one of them has
    the same z sign (and, when ``enh`` is given, the same |I| direction); -1: windows pass there but
    only with the other sign or |I| direction; 0: nothing passes there. (Requiring the |I| direction
    matters for windows near 0 V, where the same z sign means opposite |I| changes.)"""
    hits = [(s_, e_) for (a, b, s_, e_) in _passing_enh(scan, thr) if lo - tol - 1e-6 <= 0.5 * (a + b) <= hi + tol + 1e-6]
    if any(s_ == sign and (enh is None or e_ == enh) for s_, e_ in hits):
        return 1
    return -1 if hits else 0


def window_z(scan, lo, hi) -> float:
    for a, b, z in zip(scan["lo"], scan["hi"], scan["z"]):
        if abs(a - lo) < 1e-6 and abs(b - hi) < 1e-6:
            return float(z)
    return float("nan")


def _series_name(d, ch, rep):
    return f"D{d} {ch} rep{rep}"


def surface_onsets(dataset, path=None) -> dict:
    """Surface onsets of a dataset from the auditor's table (trace, mean over repeats, raw current):
    "neg" = bias where S is halfway between S(0) and S(-1 V); "pos" = positive-side zero crossing.
    Same definitions as the physics review (docs/review_physics_wave4a.md)."""
    from . import audit  # noqa: PLC0415
    acc = {}
    for r in audit.load_surface_table(dataset, path):
        if r["channel"] != "trace":
            continue
        acc.setdefault(round(float(r["bias_V"]), 6), []).append(float(r["I_surface_raw_nA"]))
    V = np.array(sorted(acc))
    I = np.array([np.mean(acc[v]) for v in V])
    i0, i1 = I[np.argmin(np.abs(V))], I[np.argmin(np.abs(V + 1))]
    m = (V <= 0) & (V >= -1)
    v, f = V[m][::-1], ((I[m] - i0) / (i1 - i0))[::-1]  # 0 -> -1 V
    k = int(np.nonzero(f >= 0.5)[0][0])
    neg = float(np.interp(0.5, [f[k - 1], f[k]], [v[k - 1], v[k]]))
    m = V >= 0
    v, i = V[m], I[m]
    k = int(np.nonzero(i > 0)[0][0])
    pos = float(np.interp(0.0, [i[k - 1], i[k]], [v[k - 1], v[k]]))
    return {"neg": neg, "pos": pos}


def candidate_rows(defect, scans, thr, *, null_max=None, sweep_tol=SWEEP_TOL_V, annulus=None, onsets=None) -> list[dict]:
    """Every window that passed in at least one series, with the candidate verdict.

    scans: {(dataset, channel, repeat): scan_series result} for one defect (any datasets).
    Rule (seen = a passing window of the same sign overlapping the window; for a dataset where
    this exact window never passed, the window is widened by ``sweep_tol`` on each side):
      consistent_repeats  : in every dataset where it passed, some channel has it in both repeats
      consistent_channels : in every dataset where it passed, some repeat has it in trace and retrace
      consistent_sweeps   : every dataset has it in at least one series
      candidate           : seen in every series of every dataset
      candidate_strict    : the exact window passes (same sign and |I| direction) in every series, no
                            sweep tolerance (n_series_exact = number of series where it does)
    annulus: the same dict for the surface="annulus" extraction (sensitivity check), or None.
    """
    datasets = sorted({k[0] for k in scans})
    keys = {}
    for (d, ch, rep), sc in scans.items():
        for lo, hi, sg in passing(sc, thr):
            keys.setdefault((lo, hi, sg), set()).add(d)
    null_max = np.asarray(null_max if null_max is not None else [], float)
    rows = []
    for (lo, hi, sg), P in sorted(keys.items()):
        # best series: largest |z| for this exact window among the series where it passes
        best = None
        for (d, ch, rep), sc in scans.items():
            z = window_z(sc, lo, hi)
            if np.isfinite(z) and abs(z) >= thr and np.sign(z) == sg and (best is None or abs(z) > abs(best[0])):
                i = next(j for j, (a, b) in enumerate(zip(sc["lo"], sc["hi"])) if abs(a - lo) < 1e-6 and abs(b - hi) < 1e-6)
                best = (z, sc["model"], sc["enh"][i], sc["dI_mean_nA"][i])
        enh = int(best[2]) if best else None
        seen, zs, notes = {}, [], []
        shift_needed = []
        for (d, ch, rep), sc in sorted(scans.items()):
            tol = 0.0 if d in P else sweep_tol
            v = seen_in(sc, lo, hi, sg, thr, tol, enh)
            seen[(d, ch, rep)] = v
            z = window_z(sc, lo, hi)
            zs.append(f"{_series_name(d, ch, rep)}:{z:+.2f}" if np.isfinite(z) else f"{_series_name(d, ch, rep)}:nan")
            if v != 1:
                why = "opposite sign or |I| direction" if v == -1 else "not passing"
                notes.append(f"{_series_name(d, ch, rep)} {why} (z={z:+.2f})" if np.isfinite(z)
                             else f"{_series_name(d, ch, rep)} {why} (window not scanned)")
            elif d not in P:
                shift_needed.append(d)
        rep_ok = all(any(seen.get((d, ch, 0)) == 1 and seen.get((d, ch, 1)) == 1 for ch in io.CHANNELS) for d in P)
        ch_ok = all(any(seen.get((d, "trace", r)) == 1 and seen.get((d, "retrace", r)) == 1 for r in (0, 1))
                    for d in P)
        sw_ok = len(datasets) > 1 and all(any(seen[k] == 1 for k in seen if k[0] == d) for d in datasets)
        cand = all(v == 1 for v in seen.values()) and len(datasets) > 1
        wbr = "neg" if hi < 0 else ("pos" if lo > 0 else "full")
        models = sorted({_window_model(scans[k], wbr) for k in scans if k[0] in P})
        n_exact = sum(1 for sc in scans.values() if _exact_pass(sc, lo, hi, sg, thr, enh))
        strict = n_exact == len(scans) and len(datasets) > 1
        shift = ""
        if len(datasets) == 2:  # peak of D2 minus peak of D1 near this window (sweep up minus sweep down)
            c1, c2 = (_peak_centre(scans, d, lo, hi, sg, thr, sweep_tol, enh) for d in datasets)
            if np.isfinite(c1) and np.isfinite(c2):
                shift = f"D{datasets[1]}-D{datasets[0]}:{c2 - c1:+.2f}"
        reason = "candidate: same sign in both repeats, trace and retrace, and both sweeps" if cand else "; ".join(notes)
        if cand and shift:
            reason += f" (peak shift between sweeps {shift} V)"
        if len(datasets) < 2 and not cand:
            reason = (reason + "; only one sweep direction available").strip("; ")
        n_pass = sum(1 for k, sc in scans.items() if (lo, hi, sg) in set(passing(sc, thr)))
        row = {"defect": defect, "V_lo_V": lo, "V_hi_V": hi, "n_bias": int(round((hi - lo) / GRID_V)) + 1,
               "model": ";".join(models), "sign": "+" if sg > 0 else "-",
               "abs_I_change": ("enhanced" if best[2] > 0 else "reduced") if best else "",
               "stat": best[0] if best else float("nan"), "threshold": thr,
               "p_global": (1 + int(np.sum(null_max >= abs(best[0])))) / (1 + len(null_max)) if (best and len(null_max)) else float("nan"),
               "consistent_repeats": rep_ok, "consistent_channels": ch_ok, "consistent_sweeps": sw_ok,
               "candidate": cand, "reason": reason,
               "datasets_pass": ";".join(f"D{d}" for d in sorted(P)), "n_series_pass": n_pass,
               "series_z": " ".join(zs), "sweep_shift_V": shift, "dI_mean_nA": best[3] if best else float("nan"),
               "branch": wbr if any("branch_model" in sc for sc in scans.values()) else "full",
               "candidate_strict": strict, "n_series_exact": n_exact}
        if onsets:
            ref = "neg" if 0.5 * (lo + hi) <= 0 else "pos"
            row["onset_ref"] = (f"{ref} onset: " + ", ".join(f"D{d} {onsets[d][ref]:+.2f} V" for d in sorted(onsets))
                                + (" (S halfway between S(0) and S(-1 V))" if ref == "neg" else " (S zero crossing)"))
            for d in (1, 2):
                if d not in onsets:
                    continue
                o = onsets[d][ref]
                row[f"rel_onset_D{d}_V"] = f"{lo - o:+.2f}..{hi - o:+.2f}"
                pk = _peak_centre(scans, d, lo, hi, sg, thr, 0.0 if d in P else sweep_tol, enh)
                row[f"peak_D{d}_V"] = pk
                row[f"peak_rel_onset_D{d}_V"] = pk - o if np.isfinite(pk) else float("nan")
        if annulus is not None:
            n_seen = sum(1 for k, sc in annulus.items()
                         if seen_in(sc, lo, hi, sg, thr, 0.0 if k[0] in P else sweep_tol, enh) == 1)
            row["annulus_series_seen"] = f"{n_seen}/{len(annulus)}"
            row["annulus_candidate"] = n_seen == len(annulus) and len(annulus) == len(scans)
        rows.append(row)
    return rows


def _window_model(sc, branch):
    """Model that scanned windows of ``branch`` in scan sc (merged branch scans carry branch_model)."""
    bm = sc.get("branch_model")
    return bm.get(branch, "") if bm else sc["model"]


def _exact_pass(sc, lo, hi, sg, thr, enh=None) -> bool:
    """The exact window passes in scan sc with sign sg (and |I| direction enh, if given)."""
    for a, b, z, e in zip(sc["lo"], sc["hi"], sc["z"], sc["enh"]):
        if abs(a - lo) < 1e-6 and abs(b - hi) < 1e-6:
            return bool(np.isfinite(z) and abs(z) >= thr and np.sign(z) == sg and (enh is None or e == enh))
    return False


def _peak_centre(scans, d, lo, hi, sg, thr, tol, enh=None):
    """Centre (V) of the strongest matching passing window of dataset d (same sign and |I| direction,
    centre in [lo - tol, hi + tol])."""
    best = None
    for (dd, ch, rep), sc in scans.items():
        if dd != d:
            continue
        for a, b, z, e in zip(sc["lo"], sc["hi"], sc["z"], sc["enh"]):
            if (np.isfinite(z) and abs(z) >= thr and np.sign(z) == sg and (enh is None or e == enh)
                    and lo - tol - 1e-6 <= 0.5 * (a + b) <= hi + tol + 1e-6):
                if best is None or abs(z) > best[0]:
                    best = (abs(z), 0.5 * (a + b))
    return float("nan") if best is None else best[1]


def is_candidate(scans, lo, hi, sg, thr, P, sweep_tol=SWEEP_TOL_V, enh=None) -> bool:
    """The candidate test of ``candidate_rows`` for one window: seen in every series (exact in the
    datasets P where it passed, widened by sweep_tol elsewhere)."""
    return all(seen_in(sc, lo, hi, sg, thr, 0.0 if k[0] in P else sweep_tol, enh) == 1 for k, sc in scans.items())


def interpolated_biases(dataset, defect) -> set:
    from . import tracking  # noqa: PLC0415
    return {round(r["bias_V"], 6) for r in tracking.load_centres(dataset) if r["defect"] == defect
            and r["status"] != "fitted"}


def centre_shift_check(defect, rows, main_scans, thr, *, refresh=False, branches=True):
    """For candidate rows whose window (+- the sweep tolerance) contains biases with interpolated centres:
    redo the scan with those centres moved by +x_err_nm and by -x_err_nm (tracking's error, incl. the
    gap floor) and repeat the candidate test. Sets row["centre_shift_check"]."""
    shifted = {}
    for r in rows:
        if not r["candidate"]:
            r["centre_shift_check"] = ""
            continue
        lo, hi = r["V_lo_V"] - SWEEP_TOL_V, r["V_hi_V"] + SWEEP_TOL_V
        hit = [d for d in (1, 2) if any(lo - 1e-6 <= v <= hi + 1e-6 for v in interpolated_biases(d, defect))]
        if not hit:
            r["centre_shift_check"] = "not needed (fitted centres)"
            continue
        P = {int(x[1:]) for x in str(r["datasets_pass"]).split(";") if x}
        sg = 1 if r["sign"] == "+" else -1
        res = []
        for sign in (+1, -1):
            sc = dict(main_scans)
            for d in hit:
                if (d, sign) not in shifted:
                    shifted[(d, sign)] = (scan_real_branches(d, defect, shift_sign=sign, refresh=refresh)[0]
                                          if branches else scan_real(d, defect, shift_sign=sign, refresh=refresh))
                sc.update(shifted[(d, sign)])
            enh = {"enhanced": 1, "reduced": -1}.get(r["abs_I_change"])
            res.append(is_candidate(sc, r["V_lo_V"], r["V_hi_V"], sg, thr, P, enh=enh))
        r["centre_shift_check"] = ("survives" if all(res) else "fails") + \
            f" interpolated centres moved by +-x_err in {','.join(f'D{d}' for d in hit)} (+x: {res[0]}, -x: {res[1]})"
    return rows


def window_clusters(rows) -> list[dict]:
    """Merge overlapping same-sign rows of candidate_rows (one defect) into clusters, for reading.

    Each cluster: union range, number of windows, strongest |z|, how many windows are candidates,
    the |I| direction(s), the datasets where windows passed, and the most common rejection reason.
    """
    out = []
    for defect in sorted({r["defect"] for r in rows}):
        for sg, ai in (("+", "reduced"), ("+", "enhanced"), ("-", "reduced"), ("-", "enhanced")):
            rs = sorted([r for r in rows if r["defect"] == defect and r["sign"] == sg and r["abs_I_change"] == ai],
                        key=lambda r: r["V_lo_V"])
            cur = []
            for r in rs + [None]:
                if r is not None and cur and r["V_lo_V"] <= max(c["V_hi_V"] for c in cur) + 1e-6:
                    cur.append(r)
                    continue
                if cur:
                    best = max(cur, key=lambda c: abs(c["stat"]) if np.isfinite(c["stat"]) else -1)
                    cc = [c for c in cur if c["candidate"]]
                    bc = max(cc, key=lambda c: abs(c["stat"])) if cc else None
                    reasons = {}
                    for c in cur:
                        if not c["candidate"]:
                            for part in str(c["reason"]).split("; "):
                                key = part.split(" (z=")[0]
                                reasons[key] = reasons.get(key, 0) + 1
                    top = sorted(reasons.items(), key=lambda kv: -kv[1])[:4]
                    out.append({"defect": defect, "sign": sg, "V_lo_V": min(c["V_lo_V"] for c in cur),
                                "V_hi_V": max(c["V_hi_V"] for c in cur), "n_windows": len(cur),
                                "branch": ";".join(sorted({str(c.get("branch", "")) for c in cur})),
                                "n_candidates": sum(bool(c["candidate"]) for c in cur),
                                "n_candidates_strict": sum(bool(c.get("candidate_strict")) for c in cur),
                                "strict_windows": ", ".join(f"{c['V_lo_V']:+.1f}..{c['V_hi_V']:+.1f}" for c in cur
                                                            if c.get("candidate_strict")),
                                "n_candidates_annulus": sum(bool(c["candidate"]) and bool(c.get("annulus_candidate")) for c in cur),
                                "n_candidates_centre_shift_fail": sum(str(c.get("centre_shift_check", "")).startswith("fails") for c in cur),
                                "abs_I_change": ";".join(sorted({c["abs_I_change"] for c in cur})),
                                "datasets_pass": ";".join(sorted({d for c in cur for d in str(c["datasets_pass"]).split(";")})),
                                "best_window": f"{best['V_lo_V']:+.1f}..{best['V_hi_V']:+.1f}", "best_stat": best["stat"],
                                "best_n_series_pass": best["n_series_pass"],
                                "best_annulus": best.get("annulus_series_seen", ""),
                                "best_rel_onset_D1_V": best.get("rel_onset_D1_V", ""),
                                "best_rel_onset_D2_V": best.get("rel_onset_D2_V", ""),
                                "peak_rel_onset_D1_V": best.get("peak_rel_onset_D1_V", ""),
                                "peak_rel_onset_D2_V": best.get("peak_rel_onset_D2_V", ""),
                                "sweep_shift_V": best.get("sweep_shift_V", ""),
                                "best_candidate": f"{bc['V_lo_V']:+.1f}..{bc['V_hi_V']:+.1f}" if bc else "",
                                "best_candidate_stat": bc["stat"] if bc else "",
                                "best_candidate_rel_onset_D1_V": bc.get("rel_onset_D1_V", "") if bc else "",
                                "best_candidate_rel_onset_D2_V": bc.get("rel_onset_D2_V", "") if bc else "",
                                "best_candidate_series_z": bc["series_z"] if bc else "",
                                "best_candidate_annulus": bc.get("annulus_series_seen", "") if bc else "",
                                "best_candidate_centre_shift": bc.get("centre_shift_check", "") if bc else "",
                                "main_rejections": " | ".join(f"{k} x{v}" for k, v in top)})
                cur = [r] if r is not None else []
    return out


def series_candidates(scans, thr) -> list[tuple[float, float, int]]:
    """Single-sweep version for simulations: windows seen with the same sign in every series."""
    out = []
    keys = {(round(a, 6), round(b, 6), s_, e_) for sc in scans.values() for (a, b, s_, e_) in _passing_enh(sc, thr)}
    for lo, hi, sg, en in sorted(keys):
        if all(seen_in(sc, lo, hi, sg, thr, 0.0, en) == 1 for sc in scans.values()):
            out.append((lo, hi, sg))
    return sorted(set(out))


# --------------------------------------------------------------------------
# Synthetic null calibration, held-out check and power
# --------------------------------------------------------------------------

def _case_path(kind, i, seed):
    return CACHE_DIR / f"cases_{kind}" / f"case_s{seed}_{i:04d}.json"


def _load_mechanism_case(i, seed):
    """The mechanism calibration's cached extraction (trace, both repeats), read-only; None if absent."""
    p = me._cache_path(i, seed, "radial")
    if p.is_file():
        return me._from_json(json.loads(p.read_text()))
    return None


def extract_sim_case(i, seed=SEED, kind="null", channels=("trace",)) -> dict:
    """{channel: [per-defect records]} for synthetic case i, extracted exactly as the mechanism
    calibration does (``mechanism.extract_case``: radial.core_current, true core radius, 0.3 nm
    centre jitter). Cached in results/cache/anomaly/cases_{kind}/ (the null trace extraction of
    cases 0-199 is read from the mechanism cache instead)."""
    out = {}
    p = _case_path(kind, i, seed)
    cached = json.loads(p.read_text()) if p.is_file() else {}
    changed = False
    for ch in channels:
        if ch in cached:
            out[ch] = me._from_json(cached[ch])
            continue
        if kind == "null" and ch == "trace":
            recs = _load_mechanism_case(i, seed)
            if recs is not None:
                out[ch] = recs
                continue
        recs = me.extract_case(i, seed, kind=kind, channel=ch)
        cached[ch] = me._jsonable(recs)
        out[ch] = me._from_json(cached[ch])
        changed = True
    if changed:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(cached))
    return out


def ingap_truth(i, seed=SEED) -> list[dict]:
    """Per defect of ingap case i: the injected feature (None for the defect without one)."""
    from . import simulate as sim  # noqa: PLC0415
    surface, ranges = me.sim_frame()
    cfg, _ = sim.case_config(i, seed, "ingap", ranges=ranges, surface=surface)
    tr = sim.SimTruth.from_config(cfg)
    out = []
    for k, d in enumerate(cfg.defects):
        if d.in_gap is None:
            out.append(None)
            continue
        g = d.in_gap
        out.append({"centre_V": g.centre_V, "fwhm_V": g.fwhm_V, "amp_nA": g.amp_nA, "snr": g.snr,
                    "sign_mode": g.sign, "dI_sign": int(np.sign(g.dI_core(np.array(g.centre_V)))),
                    "enhances": tr.in_gap_enhances(k)})
    return out


def _compact(scan):
    keep = ("model", "selected", "indistinguishable", "fit_params", "V_scan", "excess", "lo", "hi", "n", "z",
            "chi2", "enh", "dI_mean_nA", "max_abs_z", "i_max")
    return {k: me._jsonable(scan[k]) for k in keep}


def scan_sim_case(args) -> dict:
    """Worker: extract (cached) and scan every series of synthetic case i. Cached result.

    args = (i, seed, kind, channels, only_feature[, branches]). Returns {"case", "kind", "defects": [{"defect",
    "model_true", "ring", "truth", "series": {"trace/0": scan, ...}}]}. With branches = ("neg", "pos") every
    series is scanned per branch against that branch's own selected model; the series keys are then
    "trace/0/neg" etc.
    """
    i, seed, kind, channels, only_feature = args[:5]
    branches = tuple(args[5]) if len(args) > 5 else ("full",)
    btag = "" if branches == ("full",) else "_" + "_".join(branches)
    p = CACHE_DIR / f"scan_{kind}" / f"case_s{seed}_{i:04d}_{'_'.join(channels)}{btag}.json"
    if p.is_file():
        return json.loads(p.read_text())
    ext = extract_sim_case(i, seed, kind, channels)
    truth = ingap_truth(i, seed) if kind == "ingap" else None
    res = {"case": i, "seed": seed, "kind": kind, "defects": []}
    n_def = len(ext[channels[0]])
    for k in range(n_def):
        rec0 = ext[channels[0]][k]
        tk = truth[k] if truth else None
        if only_feature and kind == "ingap" and tk is None:
            continue
        dres = {"defect": rec0["defect"], "model_true": rec0["model"], "ring": bool(rec0["ring"]),
                "truth": tk, "series": {}}
        for ch in channels:
            rec = ext[ch][k]
            s0, s1 = me._series_of(rec["r0"]), me._series_of(rec["r1"])
            off = (rec["I0_nA"], rec["I0_err_nA"])
            ex = me.repeat_excess_frac(s0, s1, off[0])
            for rep, s in ((0, s0), (1, s1)):
                for br in branches:
                    key = f"{ch}/{rep}" if br == "full" else f"{ch}/{rep}/{br}"
                    try:
                        dres["series"][key] = _compact(scan_series(s, off, excess=ex, branch=br))
                    except Exception as exc:  # noqa: BLE001  (recorded, never dropped silently)
                        dres["series"][key] = {"error": repr(exc)}
        res["defects"].append(dres)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res))
    return res


def run_sim(kind, cases, channels, *, seed=SEED, workers=6, only_feature=False, branches=("full",)) -> list[dict]:
    jobs = [(i, seed, kind, tuple(channels), only_feature, tuple(branches)) for i in range(*cases)]
    # the matrices are ~40 x 40: BLAS threads only oversubscribe the cores when workers run in parallel
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    if workers <= 1:
        return [scan_sim_case(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(scan_sim_case, jobs, chunksize=1))


def _series_maxima(results, key_filter=None):
    out = []
    for r in results:
        for d in r["defects"]:
            for key, sc in d["series"].items():
                if "error" in sc or (key_filter and not key_filter(key)):
                    continue
                out.append(sc["max_abs_z"])
    return np.asarray(out, float)


def threshold_from_null(max_stats, q=NULL_QUANTILE, *, n_boot=2000, seed=SEED) -> dict:
    """Quantile q of the per-series max |z| (the detection threshold) with a bootstrap 90 % range."""
    x = np.asarray(max_stats, float)
    x = x[np.isfinite(x)]
    thr = float(np.quantile(x, q, method="higher"))
    rng = np.random.default_rng(seed)
    b = np.array([np.quantile(rng.choice(x, x.size), q, method="higher") for _ in range(n_boot)])
    return {"threshold": thr, "q": q, "n_series": int(x.size), "boot_lo": float(np.quantile(b, 0.05)),
            "boot_hi": float(np.quantile(b, 0.95))}


def _wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    return me._wilson_lo(k, n, z), me._wilson_hi(k, n, z)


CORE_MEAN_G = 2.0 / me.HALF_MAX_SIGMA ** 2 * (1.0 - math.exp(-0.5 * me.HALF_MAX_SIGMA ** 2))  # mean g over r < r_half


def add_effective_snr(det_rows, seed=SEED):
    """snr_eff = in-gap amplitude averaged over the core (x CORE_MEAN_G = 0.72, core radius = half-contrast
    radius) / the extracted D error (trace, repeat 0, bootstrap only) at the bias nearest the feature
    centre. The simulator's nominal snr uses its own noise estimate, which is smaller than the
    extractor's conservative errors."""
    for r in det_rows:
        ext = extract_sim_case(r["case"], seed, "ingap", ("trace",))["trace"]
        rec = next(x for x in ext if x["defect"] == r["defect"])
        V = rec["r0"]["V"]
        j = int(np.argmin(np.abs(V - r["centre_V"])))
        e = float(rec["r0"]["D_err_nA"][j])
        r["D_err_at_centre_nA"] = e
        r["snr_eff"] = CORE_MEAN_G * r["amp_nA"] / e if e > 0 else float("nan")


def null_rates(results, thr) -> dict:
    """False alarms on null cases: per series, per defect (any series), per defect candidate
    (seen with the same sign in every series of that defect: both repeats, both channels)."""
    n_ser = n_ser_hit = n_def = n_def_any = n_def_cand = 0
    for r in results:
        for d in r["defects"]:
            ser = {k: v for k, v in d["series"].items() if "error" not in v}
            if not ser:
                continue
            n_def += 1
            hits = [k for k, v in ser.items() if v["max_abs_z"] >= thr]
            n_ser += len(ser)
            n_ser_hit += len(hits)
            n_def_any += bool(hits)
            n_def_cand += bool(series_candidates(ser, thr))
    out = {"threshold": thr, "n_series": n_ser, "series_false": n_ser_hit, "n_defects": n_def,
           "defects_any_series": n_def_any, "defects_candidate": n_def_cand}
    for k, (a, n) in {"series": (n_ser_hit, n_ser), "defect_any": (n_def_any, n_def),
                      "defect_candidate": (n_def_cand, n_def)}.items():
        lo, hi = _wilson(a, n)
        out[f"rate_{k}"] = a / n if n else float("nan")
        out[f"rate_{k}_lo95"], out[f"rate_{k}_hi95"] = lo, hi
    return out


def detection_table(results, thr) -> list[dict]:
    """One row per injected feature (ingap cases): truth and whether it was found.

    found_series: fraction of series with a same-sign passing window overlapping
    [centre - fwhm, centre + fwhm]; found_any / found_candidate (all series); false_elsewhere:
    a passing window that does not overlap the feature region; in_scan: the feature centre lies
    inside the scanned bias range of the series.
    """
    rows = []
    for r in results:
        for d in r["defects"]:
            t = d["truth"]
            if t is None:
                continue
            ser = {k: v for k, v in d["series"].items() if "error" not in v}
            lo_f, hi_f = t["centre_V"] - t["fwhm_V"], t["centre_V"] + t["fwhm_V"]
            sg = t["dI_sign"]
            per = [seen_in(sc, lo_f, hi_f, sg, thr) == 1 for sc in ser.values()]
            elsewhere = any(not _overlaps(a, b, lo_f, hi_f) for sc in ser.values() for (a, b, s) in passing(sc, thr))
            cands = series_candidates(ser, thr)
            in_scan = [min(sc["V_scan"]) <= t["centre_V"] <= max(sc["V_scan"]) for sc in ser.values()]
            maxz = max((abs(window_z(sc, a, b)) for sc in ser.values() for a, b in zip(sc["lo"], sc["hi"])
                        if _overlaps(a, b, lo_f, hi_f) and np.isfinite(window_z(sc, a, b))), default=float("nan"))
            rows.append({"case": r["case"], "defect": d["defect"], "model_true": d["model_true"],
                         "centre_V": t["centre_V"], "fwhm_V": t["fwhm_V"], "snr": t["snr"],
                         "amp_nA": t["amp_nA"], "sign_mode": t["sign_mode"], "enhances_absI": t["enhances"],
                         "n_series": len(ser), "found_series_frac": float(np.mean(per)) if per else float("nan"),
                         "found_any": any(per), "found_candidate": any(_overlaps(a, b, lo_f, hi_f) and s == sg for a, b, s in cands),
                         "false_elsewhere": elsewhere, "in_scan_frac": float(np.mean(in_scan)) if in_scan else float("nan"),
                         "max_abs_z_in_region": maxz})
    return rows


# --------------------------------------------------------------------------
# Real data (Datasets 1 and 2; D3/D4 have no surface reference)
# --------------------------------------------------------------------------

def _series_from_rows(rows):
    rows = sorted(rows, key=lambda t: t[0])
    g = lambda k: np.array([r[k] for _, r in rows], float)  # noqa: E731
    out = {"V": np.array([v for v, _ in rows], float), "D_nA": g("I_nA"), "D_err_nA": g("I_err_nA"),
           "S_nA": g("I_surface_nA"), "S_err_nA": g("I_surface_err_nA"), "dI_err_nA": g("dI_err_nA"),
           "n_rows": g("n_rows"), "clipped_frac": g("clipped_frac"),
           "valid": np.array([float(bool(r.get("valid", True))) for _, r in rows])}
    if all("acq_index" in r for _, r in rows):
        out["acq"] = g("acq_index")
    out["cov_DS_nA2"] = me.cov_from_errors(out["D_err_nA"], out["S_err_nA"], out["dI_err_nA"])
    return out


def drop_acq(series, acqs) -> dict:
    """The series without the points acquired at ``acqs`` (acquisition indices)."""
    if not acqs:
        return series
    if "acq" not in series:
        raise KeyError("series has no acquisition indices; re-extract with refresh=True")
    keep = ~np.isin(series["acq"].astype(int), np.asarray(acqs, int))
    return {k: (v[keep] if isinstance(v, np.ndarray) and v.shape == keep.shape else v) for k, v in series.items()}


def extract_real(dataset, defect, *, surface="same_rows", n_boot=me.N_BOOT, seed=SEED, refresh=False,
                 shift_sign=0) -> dict:
    """{(channel, repeat): series} of one real defect: radial.core_current at the primary core
    radius (core_radius.csv), tracking centres (x_nm, y_nm), the other defect excluded with the
    auditor's radius, the auditor's surface mask. surface="annulus" uses the local annulus
    (inner radius radial.ANNULUS_R_IN_NM[defect]). Cached as JSON."""
    from . import audit, radial, tracking  # noqa: PLC0415
    tag = f"_shx{shift_sign:+d}" if shift_sign else ""
    p = CACHE_DIR / "real" / f"d{dataset}_{defect}_{surface}{tag}.json"
    if p.is_file() and not refresh:
        raw = json.loads(p.read_text())
        out = {(k.split("/")[0], int(k.split("/")[1])): {kk: np.asarray(vv, float) for kk, vv in v.items()}
               for k, v in raw.items()}
        if all("acq" in v for v in out.values()):
            return out
    scans = io.load_dataset(dataset)
    cent = tracking.load_centres(dataset)
    spec = audit.mask_spec(dataset, scans)
    radii = radial._label_radii(scans, cent, spec, None)
    rc = float(radial.load_core_radius()[(dataset, defect)]["r_core_nm"])
    by = {(r["acq_index"], r["defect"]): r for r in cent}
    kw = {} if surface == "same_rows" else {"surface": "annulus", "annulus_r_in_nm": radial.ANNULUS_R_IN_NM[defect]}
    acc = {(ch, rep): [] for ch in io.CHANNELS for rep in (0, 1)}
    for s in scans:
        c = by.get((s.acq_index, defect))
        if c is None or not (np.isfinite(c["x_nm"]) and np.isfinite(c["y_nm"])):
            continue
        others = [(o["x_nm"], o["y_nm"], radii[o["defect"]]) for (a, lab), o in by.items()
                  if a == s.acq_index and lab != defect and np.isfinite(o["x_nm"])]
        x = c["x_nm"]
        if shift_sign and c.get("status") != "fitted":  # centre-uncertainty check: interpolated centres moved by x_err
            x = x + shift_sign * float(c.get("x_err_nm", 0.0) or 0.0)
        for ch in io.CHANNELS:
            r = radial.core_current(s, ch, (x, c["y_nm"]), rc, exclude=others, spec=spec,
                                    n_boot=n_boot, seed=seed, **kw)
            acc[(ch, s.repeat)].append((s.bias_V, {**r, "acq_index": s.acq_index}))
    out = {k: _series_from_rows(v) for k, v in acc.items() if v}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({f"{k[0]}/{k[1]}": me._jsonable(v) for k, v in out.items()}))
    return out


def _csv_flag_ok(flag, variant, dataset):
    flag = str(flag).strip().lower()
    if variant == "with_d2_acq01" and EXCLUDE_ACQ.get(dataset):
        return flag == "yes"
    return flag != "yes"


def branch_models_csv(dataset, defect, *, variant="main", path=None) -> dict:
    """{(channel, repeat, branch): {"model", "selected"}} from the mechanism agent's real-data fits CSV
    (results/mechanism/dataset{N}_{X}_fits.csv): rule radius, same-row surface, all centres, D2 acq 0/1
    excluded for variant "main" (includes_d2_acq01 = no / n/a) or included for "with_d2_acq01" (yes).
    model = the selected model ("yes" row); for a tie ("not distinguishable"), the lowest-BIC tie row.
    Empty dict if the CSV is missing."""
    p = Path(path) if path else MECH_DIR / f"dataset{dataset}_{defect}_fits.csv"
    if not p.is_file():
        return {}
    with open(p, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for r in rows:
        if (r.get("radius_variant", "rule") != "rule" or r.get("surface_kind", "same_rows") != "same_rows"
                or r.get("centres", "all") not in ("all", "") or not _csv_flag_ok(r.get("includes_d2_acq01", ""), variant, dataset)
                or r.get("selected") not in ("yes", "tie")):
            continue
        k = (r["channel"], int(float(r["repeat"])), r["branch"])
        bic = float(r["bic"]) if r.get("bic") not in (None, "", "nan") else float("inf")
        cur = out.get(k)
        if r["selected"] == "yes" or cur is None or (cur["selected"] != "yes" and bic < cur["bic"]):
            out[k] = {"model": r["model"], "selected": r.get("series_selected", r["model"]), "bic": bic,
                      "csv_selected": r["selected"]}
    return out


def merge_branches(per_branch) -> dict:
    """{key: merged scan} from {branch: {key: scan}}: window lists concatenated (neg first), V_scan joined,
    max_abs_z over both; ``branch_model`` / ``branch_of_window`` keep which model scanned which window."""
    out = {}
    keys = sorted(set().union(*[set(v) for v in per_branch.values()]))
    for k in keys:
        m = {"model": "", "selected": "", "indistinguishable": [], "fit_params": {}, "V_scan": [], "excess": {},
             "lo": [], "hi": [], "n": [], "z": [], "chi2": [], "enh": [], "dI_mean_nA": [], "branch_model": {},
             "branch_selected": {}, "branch_of_window": [], "model_source": {}}
        for br in BRANCHES:
            sc = per_branch.get(br, {}).get(k)
            if sc is None:
                continue
            for q in ("lo", "hi", "n", "z", "chi2", "enh", "dI_mean_nA"):
                m[q] += list(sc[q])
            m["V_scan"] += list(sc["V_scan"])
            m["branch_of_window"] += [br] * len(sc["z"])
            m["branch_model"][br] = sc["model"]
            m["branch_selected"][br] = sc["selected"]
            m["model_source"][br] = sc.get("model_source", "")
            m["excess"] = sc.get("excess", {})
            m["fit_params"][br] = sc["fit_params"]
        m["model"] = " | ".join(f"{b} {mm}" for b, mm in m["branch_model"].items())
        m["selected"] = m["model"]
        za = np.abs(np.asarray(m["z"], float))
        m["max_abs_z"] = float(np.nanmax(za)) if np.any(np.isfinite(za)) else float("nan")
        m["i_max"] = int(np.nanargmax(za)) if np.any(np.isfinite(za)) else -1
        out[k] = m
    return out


def scan_real_branches(dataset, defect, *, surface="same_rows", variant="main", refresh=False, shift_sign=0):
    """(merged, per_branch) branch scans of one real defect (see ``scan_real``)."""
    per = {br: scan_real(dataset, defect, surface=surface, variant=variant, refresh=refresh, shift_sign=shift_sign,
                         branch=br) for br in BRANCHES}
    return merge_branches(per), per


def scan_real(dataset, defect, *, surface="same_rows", variant="main", refresh=False, shift_sign=0,
              branch="full") -> dict:
    """{(dataset, channel, repeat): scan result} for one real defect, with the mechanism error model
    (repeat terms per channel from that channel's two repeats). variant "main" drops EXCLUDE_ACQ
    (contract decision 9) before the repeat terms and the fits; "with_d2_acq01" keeps them.
    branch "neg"/"pos": only that bias branch, scanned against the branch's selected model from the
    mechanism fits CSV (``branch_models_csv``, same-row surface; the annulus and centre-shift scans keep
    the same-row model so that only the reference or the centres change); our own selection is used
    only when the CSV has no row. Cached."""
    if not EXCLUDE_ACQ.get(dataset):
        variant = "main"  # nothing to exclude: both variants are the same scan
    tag = f"_shx{shift_sign:+d}" if shift_sign else ""
    btag = "" if branch == "full" else f"_{branch}"
    p = CACHE_DIR / "real" / f"scan_d{dataset}_{defect}_{surface}_{variant}{tag}{btag}.json"
    csv_models = branch_models_csv(dataset, defect, variant=variant) if branch != "full" else {}
    if p.is_file() and not refresh:
        raw = json.loads(p.read_text())
        out = {(dataset, k.split("/")[0], int(k.split("/")[1])): v for k, v in raw.items()}
        # the mechanism CSV may have been regenerated: rescan if the branch model changed
        if all(csv_models.get((k[1], k[2], branch), {}).get("model", v["model"]) == v["model"] for k, v in out.items()):
            return out
    ser = extract_real(dataset, defect, surface=surface, refresh=refresh, shift_sign=shift_sign)
    if variant == "main":
        ser = {k: drop_acq(v, EXCLUDE_ACQ.get(dataset, ())) for k, v in ser.items()}
    off = me.fit_offset_nA(dataset)
    out = {}
    for ch in io.CHANNELS:
        s0, s1 = ser[(ch, 0)], ser[(ch, 1)]
        ex = me.repeat_excess_frac(s0, s1, off[0])
        for rep, s in ((0, s0), (1, s1)):
            cm = csv_models.get((ch, rep, branch))
            res = scan_series(s, off, excess=ex, branch=branch, model=cm["model"] if cm else None)
            res = _compact(res)
            res["offset_nA"] = list(off)
            res["model_source"] = ("mechanism CSV" if cm else "own selection") if branch != "full" else "own selection"
            res["csv_selected"] = cm["selected"] if cm else ""
            out[(dataset, ch, rep)] = res
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({f"{k[1]}/{k[2]}": v for k, v in out.items()}))
    return out


def load_calibration(path=None) -> dict:
    p = Path(path) if path else OUT_DIR / "null_calibration.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def current_threshold() -> float:
    cal = load_calibration()
    return float(cal.get("threshold", Z_THRESHOLD))


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
WIDTH_COLORS = {3: "#257de0", 4: "#f47230", 5: "#00b894", 6: "#f2a600", 7: "#ee7fac"}


def _style(a):
    a.grid(True, color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)


def _union_spans(spans):
    """Merge overlapping (lo, hi) intervals."""
    out = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [tuple(x) for x in out]


def fig_window_scan(path, scans, thr, rows, *, dataset, defect, tag="main: same-row reference"):
    """Signed z of every window against its centre, one line per width, one panel per series."""
    import matplotlib.pyplot as plt  # noqa: PLC0415
    keys = [k for k in sorted(scans) if k[0] == dataset]
    fig, axs = plt.subplots(len(keys), 1, figsize=(9, 2.3 * len(keys) + 0.8), sharex=True)
    axs = np.atleast_1d(axs)
    cands = [r for r in rows if r["candidate"]]
    for a, k in zip(axs, keys):
        sc = scans[k]
        lo, hi, n, z = (np.asarray(sc[q], float) for q in ("lo", "hi", "n", "z"))
        cen = 0.5 * (lo + hi)
        a.axhline(0, color=INK2, lw=0.8)
        for s in (-1, 1):
            a.axhline(s * thr, color=INK, lw=1, ls="--")
        for sg, col, yb in (("+", "#ec4647", (0.5, 1.0)), ("-", "#257de0", (0.0, 0.5))):
            spans = [(r["V_lo_V"] - 0.05, r["V_hi_V"] + 0.05) for r in cands if r["sign"] == sg]
            for s_lo, s_hi in _union_spans(spans):
                a.axvspan(s_lo, s_hi, ymin=yb[0], ymax=yb[1], color=col, alpha=0.13, lw=0)
        wb = np.asarray(sc.get("branch_of_window", ["full"] * len(z)))
        for w in range(N_MIN, N_MAX + 1):
            m = n == w
            if not m.any():
                continue
            for j, br in enumerate(dict.fromkeys(wb[m])):  # one line per branch: no line across 0 V
                mb = m & (wb == br)
                a.plot(cen[mb], z[mb], "-", lw=1.4, color=WIDTH_COLORS[w],
                       label=f"{w} biases ({(w - 1) * GRID_V:.1f} V)" if j == 0 else None)
            pm = m & (np.abs(z) >= thr)
            a.plot(cen[pm], z[pm], "o", ms=5, color=WIDTH_COLORS[w], mec="white", mew=0.8)
        Vs = sc["V_scan"]
        if "branch_model" in sc:
            a.axvline(0, color=INK2, lw=0.8, ls=":")
            desc = "; ".join(f"{br} branch {mm}" for br, mm in sc["branch_model"].items())
            rng = ", ".join(f"{min(v):+.1f}..{max(v):+.1f}" for v in
                            ([x for x in Vs if x < 0], [x for x in Vs if x > 0]) if v)
            a.set_title(f"D{dataset} {defect} {k[1]} rep {k[2]}: {desc}; scanned {rng} V, max |z| {sc['max_abs_z']:.1f}",
                        fontsize=8.5, loc="left")
        else:
            a.set_title(f"D{dataset} {defect} {k[1]} rep {k[2]}: scan model {sc['model']} (selected: {sc['selected']}), "
                        f"scanned {min(Vs):+.1f}..{max(Vs):+.1f} V, max |z| {sc['max_abs_z']:.1f}", fontsize=8.5, loc="left")
        a.set_ylabel("z (window)")
        top = max(thr * 1.3, float(np.nanmax(np.abs(z))) * 1.08 if np.any(np.isfinite(z)) else thr)
        a.set_ylim(-top, top)
        _style(a)
    axs[0].legend(fontsize=7, ncol=5, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.38))
    axs[-1].set_xlabel("window centre bias (V);  dots: |z| >= threshold;  dashed: +-threshold "
                       f"{thr:.2f}\nbands: union of candidate windows (red upper half: z > 0, blue lower half: z < 0)", fontsize=9)
    excl = " (D2 acq 0/1 excluded)" if (dataset in EXCLUDE_ACQ and "with" not in tag) else ""
    fig.suptitle(f"Leave-window-out scan, Dataset {dataset} defect {defect}, {tag}{excl}\n"
                 "z > 0: current more positive than the model", fontsize=10, y=0.997)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_null_calibration(path, cal_max, ho_max, thr_info, ho_rates, cal_ring):
    import matplotlib.pyplot as plt  # noqa: PLC0415
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    a = axs[0]
    bins = np.linspace(0, max(np.nanmax(cal_max), np.nanmax(ho_max)) * 1.02, 50)
    a.hist(cal_max, bins=bins, histtype="stepfilled", color="#257de0", alpha=0.35,
           label=f"calibration: {len(cal_max)} null series (cases {CAL_CASES[0]}-{CAL_CASES[1] - 1}, trace)")
    a.hist(ho_max, bins=bins, histtype="step", lw=2, color="#f47230",
           label=f"held-out: {len(ho_max)} null series (cases {HOLDOUT_CASES[0]}-{HOLDOUT_CASES[1] - 1}, trace+retrace)")
    thr = thr_info["threshold"]
    a.axvline(thr, color=INK, lw=1.5, ls="--")
    a.axvspan(thr_info["boot_lo"], thr_info["boot_hi"], color=INK2, alpha=0.12, lw=0)
    a.text(thr, a.get_ylim()[1] * 0.92, f"  threshold {thr:.2f}\n  (95 % quantile;\n  grey: bootstrap 90 %)", fontsize=8,
           va="top")
    a.set_xlabel("max over windows of |z| per series")
    a.set_ylabel("series")
    a.legend(fontsize=7.5, frameon=False, loc="center right")
    _style(a)
    b = axs[1]
    labels = ["series", "defect: any series", "defect: candidate\n(all 4 series)"]
    keys = ["series", "defect_any", "defect_candidate"]
    x = np.arange(3)
    vals = [ho_rates[f"rate_{k}"] for k in keys]
    lo = [ho_rates[f"rate_{k}_lo95"] for k in keys]
    hi = [ho_rates[f"rate_{k}_hi95"] for k in keys]
    b.bar(x, vals, width=0.5, color="#f47230")
    b.errorbar(x, vals, yerr=[np.maximum(0, np.subtract(vals, lo)), np.maximum(0, np.subtract(hi, vals))], fmt="none", ecolor=INK, capsize=4)
    for xi, v, k in zip(x, vals, keys):
        n = ho_rates["n_series"] if k == "series" else ho_rates["n_defects"]
        hits = {"series": ho_rates["series_false"], "defect_any": ho_rates["defects_any_series"],
                "defect_candidate": ho_rates["defects_candidate"]}[k]
        b.text(xi, max(v, 0) + 0.006, f"{hits}/{n}", ha="center", fontsize=9)
    b.axhline(0.05, color=INK, lw=1, ls="--")
    b.text(2.35, 0.052, "5 %", fontsize=8)
    b.set_xticks(x, labels, fontsize=8.5)
    b.set_ylabel("false-alarm rate on held-out nulls (Wilson 95 %)")
    b.set_title(f"held-out null false alarms at threshold {thr:.2f}\n(calibration: {cal_ring['n_ring']} series with a "
                f"ring; 95 % quantile without them {cal_ring['thr_no_ring']:.2f})", fontsize=8.5)
    _style(b)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _rate_curve(ax, x, det_rows, edges, xlabel, title):
    for key, col, lab in (("found_any", "#257de0", "passes in >= 1 series (same sign, in the feature window)"),
                          ("found_series_frac", "#00b894", "mean fraction of the 4 series that find it"),
                          ("found_candidate", "#f47230", "candidate (same sign in all 4 series)")):
        y = np.array([float(r[key]) for r in det_rows])
        xs, ys, los, his = [], [], [], []
        for e0, e1 in zip(edges[:-1], edges[1:]):
            m = (x >= e0) & (x < e1)
            if not m.any():
                continue
            xs.append(math.sqrt(e0 * e1))
            ys.append(float(np.mean(y[m])))
            if key != "found_series_frac":
                lo_, hi_ = _wilson(int(np.sum(y[m])), int(m.sum()))
            else:
                se = float(np.std(y[m], ddof=1) / math.sqrt(m.sum())) if m.sum() > 1 else 0.0
                lo_, hi_ = max(0.0, ys[-1] - 1.96 * se), min(1.0, ys[-1] + 1.96 * se)
            los.append(max(0.0, ys[-1] - lo_)), his.append(max(0.0, hi_ - ys[-1]))
        ax.errorbar(xs, ys, yerr=[los, his], fmt="o-", color=col, lw=2, ms=6, capsize=3, label=lab)
    for e in edges:
        ax.axvline(e, color=GRID, lw=0.8)
    ax.set_xscale("log")
    from matplotlib.ticker import NullFormatter  # noqa: PLC0415
    ax.xaxis.set_minor_formatter(NullFormatter())
    ticks = [t for t in (0.3, 0.5, 1, 2, 3, 5, 10, 20, 30, 50) if edges[0] <= t <= edges[-1]]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("detection rate (Wilson 95 %)")
    ax.set_title(title, fontsize=9)
    _style(ax)


def fig_detection(path, det_rows, thr):
    import matplotlib.pyplot as plt  # noqa: PLC0415
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.9))
    snr = np.array([r["snr"] for r in det_rows])
    _rate_curve(axs[0], snr, det_rows, np.geomspace(3, 30.0001, 6),
                "nominal in-gap SNR (simulator: amplitude / its core-mean noise estimate)",
                f"matched ingap cases ({len(det_rows)} features), threshold {thr:.2f}")
    axs[0].legend(fontsize=7, frameon=False, loc="upper left")
    eff = np.array([r.get("snr_eff", np.nan) for r in det_rows])
    ok = np.isfinite(eff) & (eff > 0)
    if ok.any():
        lo = np.nanmin(eff[ok]) * 0.999
        hi = np.nanmax(eff[ok]) * 1.001
        _rate_curve(axs[1], eff, det_rows, np.geomspace(lo, hi, 7),
                    "effective SNR per bias (0.72 x amplitude / extracted D error at the centre)",
                    "same features against the extractor's own errors")
    b = axs[2]
    cen = np.array([r["centre_V"] for r in det_rows])
    found = np.array([bool(r["found_any"]) for r in det_rows])
    y = eff if ok.any() else snr
    b.scatter(cen[~found], y[~found], s=28, facecolors="white", edgecolors=INK2, label="missed")
    b.scatter(cen[found], y[found], s=28, color="#257de0", edgecolors="white", label="found (>= 1 series)")
    b.set_yscale("log")
    b.set_xlabel("feature centre bias (V)")
    b.set_ylabel("effective SNR" if ok.any() else "nominal SNR")
    b.set_title("which features are missed", fontsize=9)
    b.legend(fontsize=8, frameon=False)
    _style(b)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# CSV helpers and CLI
# --------------------------------------------------------------------------

def _fmt(v):
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.6g}"
    return v


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k, "")) for k in fields})


def load_candidates(path=None) -> list[dict]:
    p = Path(path) if path else CANDIDATES_CSV
    if not p.is_file():
        return []
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def _ring_split(results, thr_q=NULL_QUANTILE):
    ring = _series_maxima([{"defects": [d for d in r["defects"] if d["ring"]]} for r in results])
    noring = _series_maxima([{"defects": [d for d in r["defects"] if not d["ring"]]} for r in results])
    return {"n_ring": int(ring.size), "n_no_ring": int(noring.size),
            "thr_no_ring": float(np.quantile(noring, thr_q, method="higher")) if noring.size else float("nan"),
            "thr_ring_only": float(np.quantile(ring, thr_q, method="higher")) if ring.size else float("nan")}


def merge_sim_branches(results, only=None) -> list[dict]:
    """Synthetic branch-scan results with series keys "ch/rep/branch" -> merged "ch/rep" scans (both
    branches, or only branch ``only``), in the format null_rates expects."""
    out = []
    for r in results:
        defs = []
        for d in r["defects"]:
            per = {}
            for key, sc in d["series"].items():
                ch, rep, br = key.split("/")
                if "error" in sc or (only and br != only):
                    continue
                per.setdefault(br, {})[f"{ch}/{rep}"] = sc
            defs.append({**{k: v for k, v in d.items() if k != "series"}, "series": merge_branches(per) if per else {}})
        out.append({**{k: v for k, v in r.items() if k != "defects"}, "defects": defs})
    return out


def branch_null_summary(ho_br, thr) -> dict:
    """Held-out false rates of the branch scan at the full-range threshold (both branches merged per
    series, as on the real data; and each branch alone), plus the held-out 95 % quantiles."""
    both = merge_sim_branches(ho_br)
    out = {"threshold": thr, "both_branches": null_rates(both, thr),
           "holdout_quantile95_both": float(np.quantile(_series_maxima(both), 0.95, method="higher"))}
    for br in BRANCHES:
        one = merge_sim_branches(ho_br, only=br)
        out[f"{br}_only"] = null_rates(one, thr)
        out[f"holdout_quantile95_{br}"] = float(np.quantile(_series_maxima(one), 0.95, method="higher"))
    out["n_failed_branch_series"] = sum(1 for r in ho_br for d in r["defects"] for sc in d["series"].values()
                                        if "error" in sc)
    return out


def run_synthetic(workers=6, seed=SEED) -> dict:
    """Null calibration (threshold), held-out false alarms and matched-ingap power. Cached."""
    cal = run_sim("null", CAL_CASES, ("trace",), seed=seed, workers=workers)
    cal_max = _series_maxima(cal)
    thr_info = threshold_from_null(cal_max)
    thr = thr_info["threshold"]
    ho = run_sim("null", HOLDOUT_CASES, ("trace", "retrace"), seed=seed, workers=workers)
    ho_max = _series_maxima(ho)
    ho_rates = null_rates(ho, thr)
    ig = run_sim("ingap", INGAP_CASES, ("trace", "retrace"), seed=seed, workers=workers, only_feature=True)
    det = detection_table(ig, thr)
    add_effective_snr(det, seed=seed)
    # matched nulls of the feature defects (same defect, noise and drift; no feature)
    feat = {(r["case"], r["defect"]) for r in det}
    matched = [{"case": r["case"], "defects": [d for d in r["defects"] if (r["case"], d["defect"]) in feat]} for r in ho]
    matched_rates = null_rates(matched, thr)
    cal_ring = _ring_split(cal)
    # branch scan (main real-data scan): indicative held-out null from the branch scans already cached
    # (the full 100-case run takes ~1 h; not run by default)
    ho_br = [json.loads(q.read_text()) for q in sorted((CACHE_DIR / "scan_null").glob(f"case_s{seed}_*_trace_retrace_neg_pos.json"))]
    br_rates = branch_null_summary(ho_br, thr) if ho_br else {}
    if ho_br:
        br_rates["n_cases"] = len(ho_br)
        br_rates["note"] = "indicative: only the cached held-out cases (partial run); threshold not recalibrated"
    n_err = sum(1 for res in (cal, ho, ig) for r in res for d in r["defects"] for s in d["series"].values() if "error" in s)
    summary = {**thr_info, "statistic": "max over windows (3-7 biases) of |sum r| / sqrt(1' C 1), leave-window-out",
               "seed": seed, "calibration_cases": list(CAL_CASES), "holdout_cases": list(HOLDOUT_CASES),
               "ingap_cases": list(INGAP_CASES), "holdout": ho_rates, "matched_null_of_features": matched_rates,
               "ring_split": cal_ring, "n_failed_series": n_err,
               "holdout_quantile95": float(np.quantile(ho_max, 0.95, method="higher")),
               "power": _power_summary(det), "holdout_branch_scan": br_rates}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "null_calibration.json").write_text(json.dumps(summary, indent=1))
    write_csv(OUT_DIR / "null_series_max.csv",
              [{"set": nm, "case": r["case"], "defect": d["defect"], "series": k, "model_true": d["model_true"],
                "ring": d["ring"], "scan_model": s.get("model", ""), "max_abs_z": s.get("max_abs_z", float("nan")),
                "error": s.get("error", "")}
               for nm, res in (("calibration", cal), ("holdout", ho)) for r in res for d in r["defects"]
               for k, s in d["series"].items()],
              ["set", "case", "defect", "series", "model_true", "ring", "scan_model", "max_abs_z", "error"])
    write_csv(OUT_DIR / "detection_ingap.csv", det, list(det[0].keys()) if det else ["case"])
    fig_null_calibration(OUT_DIR / "null_calibration.png", cal_max, ho_max, thr_info, ho_rates, cal_ring)
    fig_detection(OUT_DIR / "detection_rate.png", det, thr)
    return summary


def _power_summary(det):
    out = []
    edges = [3, 5, 10, 20, 30.0001]
    snr = np.array([r["snr"] for r in det])
    for e0, e1 in zip(edges[:-1], edges[1:]):
        m = (snr >= e0) & (snr < e1)
        sub = [r for r, k in zip(det, m) if k]
        if not sub:
            continue
        out.append({"snr_lo": e0, "snr_hi": round(e1), "n": len(sub),
                    "found_any": sum(r["found_any"] for r in sub),
                    "found_candidate": sum(r["found_candidate"] for r in sub),
                    "mean_series_frac": float(np.mean([r["found_series_frac"] for r in sub])),
                    "false_elsewhere": sum(r["false_elsewhere"] for r in sub)})
    return out


def _series_table(defect, sources):
    """One row per (variant, surface, branch, dataset, channel, repeat) scan."""
    rows = []
    for (variant, sk, br), src in sources.items():
        for k, sc in sorted(src.items()):
            if not sc["z"]:
                continue
            rows.append({"variant": variant, "surface": sk, "branch": br, "dataset": k[0], "defect": defect,
                         "channel": k[1], "repeat": k[2], "scan_model": sc["model"],
                         "model_source": sc.get("model_source", ""), "csv_series_selected": sc.get("csv_selected", ""),
                         "own_selected": sc["selected"], "indistinguishable": ";".join(sc["indistinguishable"]),
                         **{f"fit_{p}": v for p, v in sc["fit_params"].items()},
                         "V_scan_lo": min(sc["V_scan"]), "V_scan_hi": max(sc["V_scan"]), "n_bias": len(sc["V_scan"]),
                         "n_windows": len(sc["z"]), "max_abs_z": sc["max_abs_z"],
                         "window_max": f"{sc['lo'][sc['i_max']]:+.1f}..{sc['hi'][sc['i_max']]:+.1f}",
                         "z_at_max": sc["z"][sc["i_max"]], "f_pos": sc["excess"].get("pos"),
                         "f_neg": sc["excess"].get("neg"), "g_pos": sc["excess"].get("g_pos"),
                         "g_neg": sc["excess"].get("g_neg")})
    return rows


def run_real(thr, null_max, *, refresh=False) -> list[dict]:
    """Window scans of D1/D2 A and B, candidate tables and figures.

    Main: each bias branch (V < 0, V > 0) scanned against its own selected model (mechanism CSV),
    same-row surface, D2 acq 0/1 dropped (decision 9), with the annulus and centre-shift checks.
    Sensitivities: the same with D2 acq 0/1 kept (candidate_windows_with_d2_acq01.csv), and the earlier
    full-range scan against the full-branch model (candidate_windows_full_range.csv; no model fits the
    full range, so its windows mostly trace that misfit).
    """
    onsets = {d: surface_onsets(d) for d in (1, 2)}
    rows, rows_with, rows_full, series_rows = [], [], [], []
    for defect in ("A", "B"):
        merged, per = {}, {}
        for variant, sk in (("main", "same_rows"), ("main", "annulus"), ("with_d2_acq01", "same_rows")):
            merged[(variant, sk)] = {}
            for d in (1, 2):
                mg, pb = scan_real_branches(d, defect, surface=sk, variant=variant, refresh=refresh)
                merged[(variant, sk)].update(mg)
                for br, sc in pb.items():
                    per.setdefault((variant, sk, br), {}).update(sc)
        full = {}
        for d in (1, 2):
            full.update(scan_real(d, defect, refresh=refresh))
        per[("main", "same_rows", "full (sensitivity)")] = full
        main_scans, ann = merged[("main", "same_rows")], merged[("main", "annulus")]
        rr = candidate_rows(defect, main_scans, thr, null_max=null_max, annulus=ann, onsets=onsets)
        centre_shift_check(defect, rr, main_scans, thr, refresh=refresh)
        for r in rr:
            r["variant"] = "main: branch scan (D2 acq 0/1 excluded)"
        rows += rr
        rw = candidate_rows(defect, merged[("with_d2_acq01", "same_rows")], thr, null_max=null_max, onsets=onsets)
        for r in rw:
            r["variant"] = "branch scan with D2 acq 0/1"
        rows_with += rw
        rf = candidate_rows(defect, full, thr, null_max=null_max, onsets=onsets)
        for r in rf:
            r["variant"] = "full range -2..+2 V (sensitivity; model misfit)"
        rows_full += rf
        ra = candidate_rows(defect, ann, thr, null_max=null_max, onsets=onsets)
        for d in (1, 2):
            fig_window_scan(OUT_DIR / f"window_scan_d{d}_{defect}.png", main_scans, thr, rr, dataset=d, defect=defect,
                            tag="main: branch scan, same-row reference")
            fig_window_scan(OUT_DIR / f"window_scan_d{d}_{defect}_annulus.png", ann, thr, ra, dataset=d,
                            defect=defect, tag="branch scan, annulus reference")
            fig_window_scan(OUT_DIR / f"window_scan_d{d}_{defect}_full_range.png", full, thr, rf, dataset=d,
                            defect=defect, tag="full-range scan (sensitivity; no model fits -2..+2 V)")
        fig_window_scan(OUT_DIR / "window_scan_d2_{}_with_acq01.png".format(defect),
                        merged[("with_d2_acq01", "same_rows")], thr, rw, dataset=2, defect=defect,
                        tag="branch scan with D2 acq 0/1")
        series_rows += _series_table(defect, per)
    fields = CANDIDATE_FIELDS + CANDIDATE_EXTRA
    write_csv(CANDIDATES_CSV, rows, fields)
    write_csv(OUT_DIR / "candidate_windows_with_d2_acq01.csv", rows_with, fields)
    write_csv(OUT_DIR / "candidate_windows_full_range.csv", rows_full, fields)
    for name, rr_ in (("candidate_clusters.csv", rows), ("candidate_clusters_with_d2_acq01.csv", rows_with),
                      ("candidate_clusters_full_range.csv", rows_full)):
        cl = window_clusters(rr_)
        write_csv(OUT_DIR / name, cl, list(cl[0].keys()) if cl else ["defect"])
    write_csv(OUT_DIR / "series_scans.csv", series_rows, list(dict.fromkeys(k for r in series_rows for k in r)))
    (OUT_DIR / "surface_onsets.json").write_text(json.dumps({f"D{d}": o for d, o in onsets.items()}, indent=1))
    return rows


def main(argv=None):
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description="Leave-window-out anomaly scan (synthetic calibration + D1/D2).")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-real", action="store_true", help="synthetic calibration only")
    ap.add_argument("--refresh-real", action="store_true", help="re-extract the real series (else cached)")
    args = ap.parse_args(argv)
    t0 = time.time()
    summ = run_synthetic(workers=args.workers, seed=args.seed)
    thr = summ["threshold"]
    print(f"threshold {thr:.3f} from {summ['n_series']} null series; held-out series false-alarm "
          f"{summ['holdout']['rate_series']:.3f}, defect-any {summ['holdout']['rate_defect_any']:.3f}, "
          f"defect-candidate {summ['holdout']['rate_defect_candidate']:.3f}  ({time.time() - t0:.0f} s)")
    if args.no_real:
        return 0
    cal = run_sim("null", CAL_CASES, ("trace",), seed=args.seed, workers=args.workers)
    rows = run_real(thr, _series_maxima(cal), refresh=args.refresh_real)
    print(f"{len(rows)} windows passed in >= 1 series; candidates: {sum(r['candidate'] for r in rows)}  "
          f"({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
