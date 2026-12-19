"""Score the pipeline and trackpy on synthetic colloid tiles with known particle positions.

    python beyond_afm/colloids/synth_eval.py --core <weights.pt> --clf <clf.pt> [--val <shard dir>]

Every method gives a ranked list of detections (U-Net: region peak probability; cascade:
classifier score; trackpy: integrated brightness "mass", at diameters 5, 7 and 11 px), so each is a curve of recall against
false detections per image. A detection is true if it lies within 1.5 native px of a particle
(one-to-one matching); particles and detections within 6 px of the tile edge are left out.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from common import OUT
from pipeline import trackpy_detect, unet_detect

EDGE, TILE, R_MATCH = 6, 64, 1.5
BINS = [(0, 4), (4, 8), (8, 16), (16, 1e9)]


def load_val(d):
    d = Path(d)
    z = [np.load(f) for f in sorted(d.glob("shard_*.npz"))]
    stacks = np.concatenate([q["stacks"] for q in z])
    native = np.concatenate([q["native"] for q in z])
    meta = [json.loads(line) for line in open(d / "meta.jsonl")]
    return stacks, native, meta


def inside(y, x):
    return (y >= EDGE) & (y < TILE - EDGE) & (x >= EDGE) & (x < TILE - EDGE)


def match(det, meta, score_col):
    """-> per-detection (score, is_true, err) and per-particle (depth, best score of its match)."""
    rows, gts = [], []
    for i, m in enumerate(meta):
        g = np.array([(s["y"], s["x"], s["depth"]) for s in m["spots"]]).reshape(-1, 3)
        g = g[inside(g[:, 0], g[:, 1])]
        d = det[det.frame == i]
        d = d[inside(d.y.values, d.x.values)]
        sc = d[score_col].values
        hit = np.zeros(len(d), bool)
        err = np.full(len(d), np.nan)
        got = np.full(len(g), -np.inf)
        if len(d) and len(g):
            D = cdist(d[["y", "x"]].values, g[:, :2])
            # one-to-one, higher score first: assignment on distance, then drop far pairs
            r, c = linear_sum_assignment(np.where(D <= R_MATCH, D - 10 * sc[:, None] / (sc.max() + 1e-9), 1e6))
            ok = D[r, c] <= R_MATCH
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
        r = dict(cut=t, false_per_img=float((keep & (rows[:, 1] == 0)).sum() / n_img),
                 recall=float((gts[:, 1] >= t).mean()),
                 loc_err_px=float(np.nanmean(rows[keep & (rows[:, 1] == 1), 2])) if (keep & (rows[:, 1] == 1)).any() else np.nan)
        for lo, hi in BINS:
            s = (gts[:, 0] >= lo) & (gts[:, 0] < hi)
            r[f"recall_depth_{lo:g}-{hi:g}" if hi < 1e9 else f"recall_depth_{lo:g}+"] = float((gts[s, 1] >= t).mean())
        out.append(r)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--core", required=True)
    p.add_argument("--clf", required=True)
    p.add_argument("--val", default=str(OUT / "synthetic" / "clf_val"))
    p.add_argument("--out", default=str(OUT / "synth_eval.csv"))
    a = p.parse_args(argv)
    from data import prepare  # noqa: E402  (unet/ is on sys.path via pipeline)
    stacks, native, meta = load_val(a.val)
    X = np.stack([[prepare(f, 2) for f in st] for st in stacks]).astype(np.float32)
    n = len(X)
    rows = []
    det_u, _ = unet_detect(X, a.core, a.clf, seed_thr=0.2)
    ru, gu = match(det_u, meta, "p_unet")
    for r in curve(ru, gu, n, np.round(np.arange(0.2, 0.991, 0.01), 2)):
        rows.append(dict(method="U-Net alone", **r))
    det_c, _ = unet_detect(X, a.core, a.clf, seed_thr=0.3)
    rc, gc = match(det_c, meta, "p_clf")
    for r in curve(rc, gc, n, np.round(np.arange(0.02, 0.991, 0.01), 2)):
        rows.append(dict(method="U-Net + classifier", **r))
    for dia in (5, 7, 11):  # 11 is the trackpy walkthrough's setting for this video
        det_t = trackpy_detect(native, diameter=dia, minmass=0.1, invert=False)  # synthetic: bright particles
        rt, gt = match(det_t, meta, "mass")
        cuts = np.unique(np.quantile(det_t["mass"], np.linspace(0, 0.995, 120)))
        for r in curve(rt, gt, n, cuts):
            rows.append(dict(method=f"trackpy d={dia}", **r))
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{n} tiles, {len(gu)} particles away from the edges; wrote {a.out}")
    for m, g in df.groupby("method", sort=False):
        line = [m]
        for fp in (0.5, 0.25, 0.1):
            ok = g[g.false_per_img <= fp]
            line.append(f"recall@{fp}fp {ok.recall.max():.3f} (depth<4: {ok['recall_depth_0-4'].max():.2f})"
                        if len(ok) else f"recall@{fp}fp never")
        print("  " + " | ".join(line))
    return 0


if __name__ == "__main__":
    sys.exit(main())
