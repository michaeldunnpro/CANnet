"""Shared pieces: loading pairs, folds that hold out whole regions, scores."""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PAIRS = REPO / "beyond_afm" / "data" / "magnetogram_pairs"
OUT = REPO / "out" / "beyond_afm" / "solar_magnetograms"
SCALE = 0.3  # percent of I; maps are learned as asinh(V / SCALE)
N_FOLDS = 6
STRONG = 1.0  # percent of I: "strong field" for the yes/no scores (about 10 noise sigma on the full-resolution Fe I hours)


def to_y(v):
    return np.arcsinh(v / SCALE)


def from_y(y):
    return np.sinh(y) * SCALE


def hours():
    """The 22 hours of the test."""
    return sorted(h for f in folds() for h in f) if (OUT / "folds.json").exists() else sorted(
        q.stem for q in PAIRS.glob("*.npz") if not q.stem.startswith(("sp_", "r10_mar04", "r10_jan09")))


def extra_hours():
    """Training-only hours that have been built (extra_hours.py)."""
    f = HERE / "hours_extra.json"
    reg = json.loads(f.read_text()) if f.exists() else {}
    names = [h for h, c in reg.items() if not c.get("skip") and not c.get("test")] + ["r10_mar04", "r10_jan09"]
    return sorted(h for h in names if (PAIRS / f"{h}.npz").exists())


def sp_tests():
    """[(hour, fold of the nets that never saw its region)] of the test against SP maps (active_hours.py --test). A region that no
    net saw at all gets a fold by turns; all six would do."""
    f = HERE / "hours_extra.json"
    reg = json.loads(f.read_text()) if f.exists() else {}
    names = sorted(h for h, c in reg.items() if c.get("test") and not c.get("skip") and (PAIRS / f"{h}.npz").exists())
    fold = {meta(h)["group"]: o for o, f in enumerate(folds()) for h in f}
    new = sorted({meta(h)["group"] for h in names} - set(fold))
    fold.update({g: i % N_FOLDS for i, g in enumerate(new)})
    return [(h, fold[meta(h)["group"]]) for h in names]


def extra_tests():
    """(hour, fold) of the extra hours whose region is held out by a fold: unseen by that fold's nets."""
    fold = {meta(h)["group"]: o for o, f in enumerate(folds()) for h in f}
    return [(h, fold[meta(h)["group"]]) for h in extra_hours() if meta(h)["group"] in fold]


def meta(h):
    with np.load(PAIRS / f"{h}.npz") as z:
        return json.loads(str(z["meta"]))


def cal_factor(h):
    """What the hour's V is multiplied by to be on the common scale, that of the spectro-polarimeter (sp_scale.py)."""
    if h.startswith("sp_"):  # pairs.py has already put these on that scale
        return 1.0
    return json.loads((HERE / "scale.json").read_text())["hours"][h]["factor"]


def gauss():
    """Mx/cm2 of line-of-sight flux density per percent of V/I on that common scale."""
    return json.loads((HERE / "scale.json").read_text())["gauss_per_percent"]


def load(h, cal=True):
    """One hour's pairs; V on the common scale unless cal is False (as it was in the first pass)."""
    with np.load(PAIRS / f"{h}.npz") as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    d["g"], d["v"] = d["g"].astype(np.float32), d["v"].astype(np.float32) * (cal_factor(h) if cal else 1)
    return d


def folds():
    """Greedy split of the groups (a sunspot region with all its days, or one quiet day) into N_FOLDS
    folds with similar numbers of hours. Saved once, so every model sees the same split."""
    f = OUT / "folds.json"
    if f.exists():
        return json.loads(f.read_text())
    by = {}
    for h in hours():
        by.setdefault(meta(h)["group"], []).append(h)
    F = [[] for _ in range(N_FOLDS)]
    for g in sorted(by, key=lambda g: (-len(by[g]), g)):
        min(F, key=len).extend(by[g])
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(F, indent=1))
    return F


def smooth_ok(a, ok, s):
    if s == 0:
        return a
    w = ndimage.gaussian_filter(ok.astype(np.float32), s)
    return ndimage.gaussian_filter(np.where(ok, a, 0), s) / np.maximum(w, 1e-3)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def average_precision(s, y):
    o = np.argsort(-s, kind="stable")
    y = y[o].astype(np.float64)
    if y.sum() == 0:
        return np.nan
    return float((np.cumsum(y) / np.arange(1, len(y) + 1) * y).sum() / y.sum())


def score_frame(p, v, ok, spot, vnext=None):
    """p: predicted |V| (percent of I), v: measured signed V. Everything outside sunspots unless the name says _all."""
    m = ok & ~spot
    a = np.abs(v)
    r = dict(r_px=corr(to_y(p)[m], to_y(a)[m]), r_px_all=corr(to_y(p)[ok], to_y(a)[ok]))
    for nm, s in (("r_05", 0.5 / 0.107 / 2.355), ("r_1", 1.0 / 0.107 / 2.355), ("r_3", 3.0 / 0.107 / 2.355)):
        r[nm] = corr(to_y(smooth_ok(p, ok, s))[m], to_y(smooth_ok(a, ok, s))[m])  # smoothed to that FWHM (arcsec)
    t = a[m] >= STRONG
    r["strong"] = float(t.mean())
    q = p[m] >= STRONG
    r["false_strong"] = float((q & ~t).mean())  # share of the field wrongly painted strong
    k = int(t.sum())
    if k >= 200:  # fields with no strong magnetism have no yes/no score  # as many pixels as the truth has, taken from the top of the prediction: share that is right
        r["ap"] = average_precision(p[m], t)
        r["dice"] = float(2 * (q & t).sum() / max(1, q.sum() + t.sum()))
        r["top"] = float(t[np.argpartition(-p[m], k - 1)[:k]].mean())
    r["flux_ratio"] = float(p[m].mean() / a[m].mean())
    ps, vs = (smooth_ok(q, ok, 1.0 / 0.107 / 2.355) for q in (p, a))  # 1 arcsec
    k = m & (ps >= np.percentile(ps[m], 95))
    r["strong_ratio"] = float(ps[k].sum() / vs[k].sum())  # predicted / measured where the prediction is strongest
    r["mae"] = float(np.abs(ps[m] - vs[m]).mean())
    return r
