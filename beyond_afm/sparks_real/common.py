"""Real Ca2+ spark movies from Dotti et al. 2024 (Cell Calcium 121:102893; data: Zenodo record
10391727, code: github.com/dottipr/sparks_project). 43 confocal x-y-t movies of mouse ventricular
cardiomyocytes (Fluo-4), 64 x 512 px at 0.2 um, 6.8 ms per frame, hand-labelled: class masks
(1 spark, 2 wave, 3 puff, 4 undefined = ignored) and event instance masks.

Their split: test = movies 05 10 15 20 25 32 34 40 45; train = the other 34. We hold out 4 of the
34 as our validation movies: they report while training and pick each detector's operating cut.

Everything here works on Z = (F - F0) / sigma: F0 a slowly varying per-pixel baseline (30th
percentile of 64-frame blocks, interpolated in time: below the waves that fill up to half of some
movies), sigma each pixel's noise from frame-to-frame differences (MAD / sqrt 2, blind to slow
waves), so a value is a local rise in units of that pixel's noise (shot noise grows with brightness).
"""
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "beyond_afm" / "data" / "sparks_dotti"
OUT = REPO / "out" / "beyond_afm" / "sparks_real"
TEST = ["05", "10", "15", "20", "25", "32", "34", "40", "45"]
ALL = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14", "15", "16", "17", "18",
       "19", "20", "21", "22", "23", "24", "25", "27", "28", "29", "30", "32", "33", "34", "35", "36", "38", "39",
       "40", "41", "42", "43", "44", "45", "46"]
TRAIN_ALL = [s for s in ALL if s not in TEST]
VAL = ["06", "16", "28", "42"]
TRAIN = [s for s in TRAIN_ALL if s not in VAL]

# matched smoothing for a spark (about 10 frames x 10 px at half maximum) and the marking window
SMOOTH = (1.5, 2.0, 2.0)
NMS = (7, 9, 9)
TOL = (3, 5, 5)  # a point counts as on an event if the event is within +-1 frame, +-2 px


def load(sid):
    import tifffile
    F = tifffile.imread(DATA / f"{sid}_video.tif").astype(np.float32)
    cls = tifffile.imread(DATA / f"{sid}_class_label.tif").astype(np.uint8)
    ev = tifffile.imread(DATA / f"{sid}_event_label.tif").astype(np.int32)
    return F, cls, ev


def zscore(F, block=64):
    """-> Z (float32): rise over a slow per-pixel baseline, in units of the pixel's noise."""
    T = len(F)
    nb = max(1, T // block)
    edges = np.linspace(0, T, nb + 1).astype(int)
    meds = np.stack([np.percentile(F[a:b], 30, axis=0) for a, b in zip(edges[:-1], edges[1:])])
    cen = (edges[:-1] + edges[1:]) / 2
    t = np.arange(T)
    i1 = np.clip(np.searchsorted(cen, t), 1, max(1, nb - 1))
    i0 = i1 - 1
    if nb == 1:
        F0 = np.broadcast_to(meds[0], F.shape)
    else:
        w = np.clip((t - cen[i0]) / (cen[i1] - cen[i0]), 0, 1)[:, None, None]  # clamp: flat beyond the ends
        F0 = meds[i0] * (1 - w) + meds[i1] * w
    F0 = ndimage.gaussian_filter(F0, (0, 1, 1))
    R = F - F0
    dF = np.diff(F[:: max(1, T // 800)][:801], axis=0) if T > 2 else R
    sig = 1.4826 * np.median(np.abs(dF), 0) / np.sqrt(2)
    sig = np.maximum(ndimage.gaussian_filter(sig, 3), 1e-3)
    return (R / sig).astype(np.float32)


def smooth(Z, s=SMOOTH):
    return ndimage.gaussian_filter(Z, s).astype(np.float32)


def dog(Z, s=SMOOTH, big=(3.0, 8.0, 8.0)):
    """Matched smoothing minus a broad background (suppresses waves and slow rises)."""
    return (ndimage.gaussian_filter(Z, s) - ndimage.gaussian_filter(Z, big)).astype(np.float32)


def peaks3d(S, floor, size=NMS):
    pk = (S == ndimage.maximum_filter(S, size)) & (S > floor)
    t, y, x = np.nonzero(pk)
    return np.c_[t, y, x, S[t, y, x]]


def gt_sparks(cls, ev):
    """Instance ids of the sparks and the label volumes used for matching points."""
    sp = np.where(cls == 1, ev, 0)
    ids = np.unique(sp)
    ids = ids[ids > 0]
    sp_d = ndimage.grey_dilation(sp, size=TOL)
    other_d = ndimage.binary_dilation((cls == 2) | (cls == 3), np.ones(TOL, bool))
    ign_d = ndimage.binary_dilation(cls == 4, np.ones(TOL, bool))
    return ids, sp_d, other_d, ign_d


def match_points(det, gt):
    """det (N, 4+) t, y, x, score; gt from gt_sparks. One-to-one, strongest first: a point on an
    unclaimed spark is a hit; a second point on a claimed spark, a point on a wave or puff, or on
    nothing labelled is false; points on undefined (ignored) regions are dropped.
    -> rows (score, hit 0/1) of the kept points, number of sparks, per-spark best score."""
    ids, sp_d, other_d, ign_d = gt
    det = det[np.argsort(-det[:, 3])] if len(det) else det
    claimed = {}
    rows = []
    for t, y, x, s in det[:, :4]:
        t, y, x = int(t), int(y), int(x)
        k = sp_d[t, y, x]
        if k > 0:
            if k in claimed:
                rows.append((s, 0))
            else:
                claimed[k] = s
                rows.append((s, 1))
        elif ign_d[t, y, x]:
            continue
        else:
            rows.append((s, 0))
    best = np.array([claimed.get(k, -np.inf) for k in ids])
    return np.array(rows, float).reshape(-1, 2), len(ids), best


def pr_curve(rows, n_gt):
    """rows pooled over movies -> DataFrame cut, precision, recall, f1 (one row per distinct score)."""
    import pandas as pd
    if not len(rows):
        return pd.DataFrame(columns=["cut", "precision", "recall", "f1", "n_det"])
    o = np.argsort(-rows[:, 0])
    s, h = rows[o, 0], rows[o, 1]
    tp = np.cumsum(h)
    n = np.arange(1, len(h) + 1)
    last = np.r_[s[1:] != s[:-1], True]
    prec, rec = tp / n, tp / max(n_gt, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return pd.DataFrame(dict(cut=s[last], precision=prec[last], recall=rec[last], f1=f1[last], n_det=n[last]))


def summarize(pr, name):
    """Best F1 point, and precision at recall 0.5 / 0.6 / 0.7 / 0.8."""
    out = dict(method=name)
    if not len(pr):
        return out
    b = pr.loc[pr.f1.idxmax()]
    out.update(best_f1=b.f1, precision_at_best=b.precision, recall_at_best=b.recall, cut_at_best=b.cut)
    for r in (0.5, 0.6, 0.7, 0.8):
        ok = pr[pr.recall >= r]
        out[f"precision@recall{r}"] = ok.precision.max() if len(ok) else 0.0
    out["max_recall"] = pr.recall.max()
    return out
