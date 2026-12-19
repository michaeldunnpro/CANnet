"""Score a domain's U-Net (+ classifier) against classical LoG detectors on unseen synthetic
tiles with known spot positions. Same scoring as colloids/synth_eval.py: one-to-one matching
within max(1.5, SIGMA) native px, spots and detections near the tile edge left out, every
method a curve of recall against false detections per tile.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from proto import REPO, log_detect, to_native

sys.path[:0] = [str(REPO / "unet"), str(REPO / "reject")]
import config as C  # noqa: E402
from cascade import CROP, load_clf, load_net, low, score  # noqa: E402
from data import prepare  # noqa: E402
from halo_eval import predict  # noqa: E402
from predict import hysteresis  # noqa: E402

BINS = [(0, 4), (4, 8), (8, 16), (16, 1e9)]
MIN_AREA = max(1, C.MIN_AREA_PX // 4)


def _log_noise(im, s, q):
    r = -ndimage.gaussian_laplace(np.asarray(im, float), s) * s ** 2
    return 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9


# How a classical user would set the threshold: one global value (""), in units of each tile's
# noise ("/noise"), or relative to the tile's brightest spots ("/top", 90th percentile of peaks)
NORMS = {"": lambda im, s, q: 1.0,
         "/noise": _log_noise,
         "/top": lambda im, s, q: (np.percentile(q[:, 2], 90) if len(q) else 1.0) + 1e-9}


def load_val(d):
    d = Path(d)
    z = [np.load(f) for f in sorted(d.glob("shard_*.npz"))]
    X = np.stack([[prepare(f, 2) for f in st] for q in z for st in q["stacks"]]).astype(np.float32)
    base = {k[5:]: np.concatenate([q[k] for q in z]) for k in z[0].files if k.startswith("base_")}
    meta = [json.loads(line) for line in open(d / "meta.jsonl")]
    return X, base, meta


def unet_points(X, P, up, seed_thr, clf=None):
    """Regions -> rows (image, y, x native, U-Net peak, classifier score)."""
    h = CROP // 2
    rows, crops = [], []
    for i, (x, p) in enumerate(zip(X, P)):
        lab = hysteresis(p, seed_thr, low(seed_thr), MIN_AREA)
        n = lab.max()
        if not n:
            continue
        ids = np.arange(1, n + 1)
        com = ndimage.center_of_mass(p * (lab > 0), lab, ids)
        geo = ndimage.center_of_mass(np.ones_like(p), lab, ids)
        pk = ndimage.maximum(p, lab, ids)
        xp = np.pad(x, ((0, 0), (h, h), (h, h)), mode="reflect")
        pp, lp = np.pad(p, h), np.pad(lab, h)
        for k, (r, c), (gr, gc), m in zip(ids, com, geo, pk):
            y, xx = to_native(r, c, up)
            rows.append([i, y, xx, m])
            if clf is not None:
                gr, gc = int(round(gr)) + h, int(round(gc)) + h
                sl = (slice(gr - h, gr + h), slice(gc - h, gc + h))
                crops.append(np.concatenate([xp[(slice(None),) + sl], pp[sl][None], (lp[sl] == k)[None]]).astype(np.float32))
    df = pd.DataFrame(rows, columns=["frame", "y", "x", "p_unet"])
    if clf is not None:
        df["p_clf"] = score(clf, np.stack(crops)) if crops else []
    return df


def match(det, meta, col, tile, edge, r_match):
    rows, gts = [], []
    ins = lambda y, x: (y >= edge) & (y < tile - edge) & (x >= edge) & (x < tile - edge)  # noqa: E731
    for i, m in enumerate(meta):
        g = np.array([(s["y"], s["x"], s["depth"]) for s in m["spots"]]).reshape(-1, 3)
        g = g[ins(g[:, 0], g[:, 1])]
        d = det[det.frame == i]
        d = d[ins(d.y.values, d.x.values)]
        sc = d[col].values
        hit = np.zeros(len(d), bool)
        err = np.full(len(d), np.nan)
        got = np.full(len(g), -np.inf)
        if len(d) and len(g):
            D = cdist(d[["y", "x"]].values, g[:, :2])
            r, c = linear_sum_assignment(np.where(D <= r_match, D - 10 * (sc[:, None] - sc.min()) / (np.ptp(sc) + 1e-9), 1e6))
            ok = D[r, c] <= r_match
            hit[r[ok]] = True
            err[r[ok]] = D[r[ok], c[ok]]
            got[c[ok]] = sc[r[ok]]
        rows += list(zip(sc, hit, err))
        gts += list(zip(g[:, 2], got))
    return np.array(rows, float).reshape(-1, 3), np.array(gts, float).reshape(-1, 2)


def curve(rows, gts, n_img, cuts):
    out = []
    for t in cuts:
        keep = rows[:, 0] >= t
        tp = keep & (rows[:, 1] == 1)
        r = dict(cut=float(t), false_per_img=float((keep & (rows[:, 1] == 0)).sum() / n_img),
                 recall=float((gts[:, 1] >= t).mean()) if len(gts) else np.nan,
                 loc_err_px=float(np.nanmean(rows[tp, 2])) if tp.any() else np.nan)
        for lo, hi in BINS:
            s = (gts[:, 0] >= lo) & (gts[:, 0] < hi)
            r[f"recall_depth_{lo:g}-{hi:g}" if hi < 1e9 else f"recall_depth_{lo:g}+"] = \
                float((gts[s, 1] >= t).mean()) if s.any() else np.nan
        out.append(r)
    return out


def evaluate(dom, core, clf_path, val, out_csv):
    X, base, meta = load_val(val)
    n = len(X)
    r_match = max(1.5, dom.SIGMA)
    edge = max(4, int(2 * dom.SIGMA))
    net, _ = load_net(core, 0)
    clf, _ = load_clf(clf_path)
    import torch
    with torch.no_grad():
        P = predict(net, X)
    res = []
    du = unet_points(X, P, dom.UP, 0.2)
    ru, gu = match(du, meta, "p_unet", dom.TILE, edge, r_match)
    res += [dict(method="U-Net alone", **r) for r in curve(ru, gu, n, np.round(np.arange(0.2, 0.991, 0.01), 2))]
    dc = unet_points(X, P, dom.UP, 0.3, clf)
    rc, gc = match(dc, meta, "p_clf", dom.TILE, edge, r_match)
    res += [dict(method="U-Net + classifier", **r) for r in curve(rc, gc, n, np.round(np.arange(0.01, 0.991, 0.01), 2))]
    for name, imgs in base.items():
        for f in (0.8, 1.0, 1.5):  # LoG scale around the expected spot size; keep all three
            s = dom.SIGMA * f
            dets = [log_detect(im, s) for im in imgs]
            for norm in NORMS:
                rows = [np.c_[np.full(len(q), i), q[:, :2], q[:, 2] / NORMS[norm](im, s, q)]
                        for i, (q, im) in enumerate(zip(dets, imgs))]
                dl = pd.DataFrame(np.concatenate(rows), columns=["frame", "y", "x", "score"])
                rl, gl = match(dl, meta, "score", dom.TILE, edge, r_match)
                cuts = np.unique(np.quantile(dl.score, np.linspace(0, 0.998, 150)))
                res += [dict(method=f"LoG{norm} on {name}, sigma {s:.1f}", **r) for r in curve(rl, gl, n, cuts)]
    df = pd.DataFrame(res)
    df.to_csv(out_csv, index=False)
    print(f"{n} tiles, {len(gu)} spots away from the edges ({np.mean(gu[:, 0] < 8):.0%} with depth < 8); wrote {out_csv}")
    return df


def best_rows(df, fps=(1.0, 0.5, 0.25, 0.1)):
    """Best recall of each method at each false-per-tile budget. The LoG detectors are pooled per
    input image: at every budget the best of their 3 scales x 3 threshold rules counts (an upper
    bound for a hand-tuned classical detector)."""
    df = df.copy()
    df["family"] = df.method.str.replace(r", sigma .*", "", regex=True).str.replace(r"LoG/?\w* on", "best LoG on", regex=True)
    out = []
    for fam, g in df.groupby("family", sort=False):
        row = dict(method=fam)
        for fp in fps:
            ok = g[g.false_per_img <= fp].sort_values("recall")
            row[f"recall@{fp}"] = ok.recall.iloc[-1] if len(ok) else np.nan
            row[f"faint4-8@{fp}"] = ok["recall_depth_4-8"].iloc[-1] if len(ok) else np.nan
            row[f"loc@{fp}"] = ok.loc_err_px.iloc[-1] if len(ok) else np.nan
            row[f"variant@{fp}"] = ok.method.iloc[-1] if len(ok) else ""
        out.append(row)
    return pd.DataFrame(out)
