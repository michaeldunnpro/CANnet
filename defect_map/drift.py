"""Which spots are the same defect, and how the sample drifted under the tip.

Model (fitted separately for x and y, robustly):

    observed spot position = p_k + d(t) + s * down + noise

    p_k   fixed position of defect k in sample coordinates (it never moves)
    d(t)  drift of the sample relative to the scan window at time t, one value
          per frame, shared by every defect; d(first frame) = 0
    s     constant offset between down- and up-scanned frames (piezo hysteresis)

d(t) is a smoothing spline: the fit penalises lam * (d'')^2 on the frame-time grid,
so frames where no defect is visible (e.g. the -0.7..-1.5 V plateau) get a smooth
interpolation. lam is picked by cross-validation that holds out whole bias levels
(both frames of a bias in one sweep), i.e. exactly the situation of a contrast-less
gap. Huber weights make single bad detections harmless.

Why spots below DRIFT_VMIN are left out of the drift fit: at -1.5..-2 V the
defects look like a dark core with a bright ring, and the U-Net region of defect
A sits 3.3 nm to +x of its centre in BOTH sweeps (measured with the drift fitted
from the other biases). Bias-dependent appearance shifts that both defects share
cannot be told apart from drift from two opposite sweeps alone, so the drift is
fitted where the appearance is simple and those shifts are reported instead
(apparent offsets, visible_regions.csv).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

DRIFT_VMIN = -1.45  # V: spots at lower bias are not used to fit the drift
LAM_GRID = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)  # (nm/min^2)^-2 smoothing candidates
HUBER = 2.0  # residuals beyond 2 robust sd get down-weighted


# --------------------------------------------------------------------------
# Which detections belong to which defect
# --------------------------------------------------------------------------

def _cluster(xy, gate):
    """Greedy clustering: each point joins the nearest cluster centre within gate."""
    centres, members = [], []
    for i, p in enumerate(xy):
        if centres:
            d = np.hypot(*(np.array(centres) - p).T)
            j = int(np.argmin(d))
            if d[j] < gate:
                members[j].append(i)
                centres[j] = np.median(xy[members[j]], axis=0)
                continue
        centres.append(p.copy())
        members.append([i])
    return np.array(centres), members


def _best_shift(ref, other, gate, span=15.0, step=0.25):
    """Translation that best maps cluster centres `other` onto `ref` (robust nearest match)."""
    best = (np.inf, np.zeros(2))
    for tx in np.arange(-span, span + 1e-9, step):
        for ty in np.arange(-span, span + 1e-9, step):
            moved = other + (tx, ty)
            d = np.min(np.hypot(*(moved[:, None, :] - ref[None, :, :]).transpose(2, 0, 1)), axis=1)
            cost = np.sum(np.minimum(d, gate) ** 2)
            if cost < best[0] - 1e-9:
                best = (cost, np.array([tx, ty]))
    return best[1]


def identify_defects(spots: pd.DataFrame, gate=6.0, min_frames=10):
    """Label every spot with a defect id ("A", "B", ...) or "" (not a persistent defect).

    A defect is a cluster of detections seen in at least `min_frames` frames of a
    dataset. Clusters of different datasets are linked after the translation that
    best overlays the two constellations (the drift between the datasets).
    Returns (labels per spot, dict id -> rough sample position).
    """
    spots = spots.reset_index(drop=True)
    labels = np.array([""] * len(spots), dtype=object)
    per_ds = {}
    for ds, g in spots.groupby("dataset", sort=False):
        order = g.sort_values("max_prob", ascending=False).index.values
        centres, members = _cluster(g.loc[order, ["x", "y"]].values, gate)
        keep = [j for j, m in enumerate(members) if spots.loc[order[m], "fi"].nunique() >= min_frames]
        per_ds[ds] = (centres[keep], [order[members[j]] for j in keep])
    names = list(per_ds)
    ref_c = per_ds[names[0]][0]
    linked = {}  # (dataset, cluster index) -> global index
    globals_ = [c.copy() for c in ref_c]
    for j in range(len(ref_c)):
        linked[(names[0], j)] = j
    for ds in names[1:]:
        cen = per_ds[ds][0]
        if len(cen) == 0:
            continue
        shift = _best_shift(np.array(globals_), cen, gate) if globals_ else np.zeros(2)
        for j, c in enumerate(cen):
            d = np.hypot(*(np.array(globals_) - (c + shift)).T) if globals_ else np.array([np.inf])
            if d.size and d.min() < gate:
                linked[(ds, j)] = int(np.argmin(d))
            else:
                globals_.append(c + shift)
                linked[(ds, j)] = len(globals_) - 1
    # name by position in the first dataset's frame: top to bottom, then left to right
    order = sorted(range(len(globals_)), key=lambda i: (round(globals_[i][1] / 10), globals_[i][0]))
    letter = {g: chr(ord("A") + r) for r, g in enumerate(order)}
    for (ds, j), g in linked.items():
        labels[per_ds[ds][1][j]] = letter[g]
    # one spot per defect and frame: keep the one closest to the cluster's median
    spots = spots.assign(defect=labels)
    for (fi, k), g in spots[spots.defect != ""].groupby(["fi", "defect"]):
        if len(g) > 1:
            med = spots.loc[spots.defect == k, ["x", "y"]].median().values
            far = g.index[np.argsort(np.hypot(g.x - med[0], g.y - med[1]).values)[1:]]
            labels[far] = ""
    return labels, {letter[g]: globals_[g] for g in range(len(globals_))}


# --------------------------------------------------------------------------
# Drift fit
# --------------------------------------------------------------------------

def _second_diff(t):
    """Second-derivative operator on an irregular grid (rows = interior points)."""
    n = len(t)
    rows, cols, vals = [], [], []
    for i in range(1, n - 1):
        h1, h2 = t[i] - t[i - 1], t[i + 1] - t[i]
        h1, h2 = max(h1, 1e-3), max(h2, 1e-3)
        rows += [i - 1] * 3
        cols += [i - 1, i, i + 1]
        vals += [2 / (h1 * (h1 + h2)), -2 / (h1 * h2), 2 / (h2 * (h1 + h2))]
    return sparse.csr_matrix((vals, (rows, cols)), shape=(max(n - 2, 0), n))


def fit_drift(obs: pd.DataFrame, t_min, defects, lam, weights=None, huber=HUBER, n_iter=6):
    """Penalised robust fit of p_k + d(t) + s*down to the spot positions in `obs`
    (columns fi, defect, x, y, down). Returns dict d (nF x 2), p (K x 2), s (2,),
    res (n x 2) and w (n x 2, final robust weights)."""
    t_min = np.asarray(t_min, float)
    nF, K = len(t_min), len(defects)
    kid = {k: i for i, k in enumerate(defects)}
    n = len(obs)
    nP = nF + K + 1
    r = np.arange(n)
    A = sparse.csr_matrix((np.r_[np.ones(n), np.ones(n), obs.down.values.astype(float)],
                           (np.r_[r, r, r], np.r_[obs.fi.values, nF + np.array([kid[k] for k in obs.defect]),
                                                  np.full(n, nP - 1)])), shape=(n, nP))
    Dd = _second_diff(t_min)
    Pd = sparse.hstack([Dd, sparse.csr_matrix((Dd.shape[0], nP - nF))]).tocsr()
    gauge = sparse.csr_matrix(([1.0], ([0], [0])), shape=(1, nP))
    w0 = np.ones(n) if weights is None else np.asarray(weights, float)
    out = {}
    for c in ("x", "y"):
        y = obs[c].values
        w = w0.copy()
        for _ in range(n_iter if huber else 1):
            M = (A.T @ sparse.diags(w) @ A + lam * (Pd.T @ Pd) + 1e6 * (gauge.T @ gauge)
                 + sparse.diags(np.r_[np.zeros(nF), np.full(nP - nF, 1e-9)])).tocsc()
            beta = spsolve(M, A.T @ (w * y))
            res = y - A @ beta
            if huber:
                used = w0 > 0
                sd = 1.4826 * np.median(np.abs(res[used])) if used.any() else 1.0
                cut = huber * max(sd, 1e-6)
                w = w0 * np.where(np.abs(res) <= cut, 1.0, cut / np.maximum(np.abs(res), 1e-12))
        out[c] = (beta, res, w)
    bx, by = out["x"][0], out["y"][0]
    return dict(d=np.c_[bx[:nF], by[:nF]], p=np.c_[bx[nF:nF + K], by[nF:nF + K]], s=np.array([bx[-1], by[-1]]),
                res=np.c_[out["x"][1], out["y"][1]], w=np.c_[out["x"][2], out["y"][2]])


def block_cv(obs, t_min, defects, lam, nfold=6, seeds=(0, 1, 2, 3), huber_c=1.0):
    """Huber loss (c = 1 nm) of held-out spots when whole (dataset, bias) groups are left out."""
    grp = obs.dataset.astype(str) + "_" + obs.bias.round(2).astype(str)
    ug = grp.unique()
    losses, meds = [], []
    for seed in seeds:
        fold = dict(zip(ug, np.random.default_rng(seed).permutation(len(ug)) % nfold))
        f = grp.map(fold).values
        err = []
        for k in range(nfold):
            r = fit_drift(obs, t_min, defects, lam, weights=(f != k).astype(float))
            err.append(r["res"][f == k])
        e = np.hypot(*np.concatenate(err).T)
        losses.append(np.mean(np.where(e <= huber_c, 0.5 * e ** 2, huber_c * (e - 0.5 * huber_c))))
        meds.append(np.median(e))
    return float(np.mean(losses)), float(np.mean(meds))


def bootstrap(obs, t_min, defects, lam, n_boot=200, seed=0):
    """Standard deviation of d(t) (nF x 2) over frame-resampling bootstrap fits."""
    rng = np.random.default_rng(seed)
    fr = np.unique(obs.fi)
    ds = []
    for _ in range(n_boot):
        cnt = pd.Series(rng.choice(fr, len(fr))).value_counts()
        ds.append(fit_drift(obs, t_min, defects, lam, weights=obs.fi.map(cnt).fillna(0).values)["d"])
    return np.std(ds, axis=0)


def estimate(spots: pd.DataFrame, t_min, vmin=DRIFT_VMIN, lam=None, n_boot=200, log=print):
    """Full drift estimate from labelled spots (column `defect`).

    Returns dict with d, sd, s, p (dict id -> sample position), lam, cv (table),
    used (boolean per spot), res (per spot, all spots incl. unused), defects.
    """
    lab = spots[spots.defect != ""].copy()
    defects = sorted(lab.defect.unique())
    use = lab.bias.values > vmin if vmin is not None else np.ones(len(lab), bool)
    obs = lab[use].reset_index(drop=True)
    cv = None
    if lam is None:
        rows = [(lam_, *block_cv(obs, t_min, defects, lam_)) for lam_ in LAM_GRID]
        cv = pd.DataFrame(rows, columns=["lam", "cv_huber_loss", "cv_median_err_nm"])
        lam = float(cv.lam[cv.cv_huber_loss.idxmin()])
        log("drift smoothing by held-out-bias cross-validation:\n" + cv.round(4).to_string(index=False))
    fit = fit_drift(obs, t_min, defects, lam)
    sd = bootstrap(obs, t_min, defects, lam, n_boot=n_boot) if n_boot else np.zeros_like(fit["d"])
    # residuals of every labelled spot (also those left out), relative to p_k + d + s*down
    pk = dict(zip(defects, fit["p"]))
    pred = np.array([pk[k] + fit["d"][fi] + fit["s"] * dn for k, fi, dn in zip(lab.defect, lab.fi, lab.down)])
    res_all = lab[["x", "y"]].values - pred
    return dict(d=fit["d"], sd=sd, s=fit["s"], p=pk, lam=lam, cv=cv, defects=defects,
                spot_index=lab.index.values, used=use, res_all=res_all,
                res_sd=1.4826 * np.median(np.abs(fit["res"]), axis=0), n_used=len(obs))
