"""Predicted |V| maps drawn by the spot pipeline alone.

The solar spot pipeline (LoG candidates, the hand + neighbour features of decide_more.py, boosted trees, the
header's mu) is kept as it is, but the trees learn how STRONG the field under a candidate is instead of
whether it is magnetic. Every candidate is then painted as a round blob of its predicted strength.

    python beyond_afm/solar_magnetograms/spot_maps.py feats
    python beyond_afm/solar_magnetograms/spot_maps.py run      # outer folds + the cross-fitted maps the U-Net uses
"""
import argparse
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solar_bright_points")]
import common as C  # noqa: E402
import decide_more as DM  # noqa: E402
import magnetic_rescore as MR  # noqa: E402

TOP = 1500     # candidates per 1024 x 1024 G px (55 x 55 arcsec)
SIGS = (2.0, 3.0, 4.0, 5.5, 7.5)


def feats(h):
    d = C.load(h)
    X, Y, L, F, P = [], [], [], [], []
    for i in range(len(d["g"])):
        g = d["g"][i] * 1000
        # the whole image outside sunspots, whether or not V covers it: a map must not show where V was taken
        inside = np.zeros(g[1].shape, bool)
        inside[8:-8, 8:-8] = True
        inside &= ~np.kron(d["spot"], np.ones((2, 2), bool))
        pts = MR.candidates(g[1], inside, int(TOP * inside.mean() * inside.size / 1024 ** 2))
        z = dict(crops=(MR.crops_at(g, pts) - 1000) / 100, pts=pts, frame=np.full(len(pts), i))
        A = DM.hand_features(z)
        A = np.concatenate([A.values, DM.context(z, A).values], 1)
        vm = ndimage.maximum_filter(np.abs(d["v"][i]), size=3)
        yi, xi = pts[:, 0].astype(int) // 2, pts[:, 1].astype(int) // 2
        L.append(d["ok"][i][yi, xi])  # only candidates with V under them can teach
        X.append(np.concatenate([A, np.full((len(A), 1), d["meta"]["mu"]), np.full((len(A), 1), d["meta"]["nad"])], 1))
        Y.append(C.to_y(vm[yi, xi]))
        F.append(z["frame"]), P.append(pts[:, :2] / 2 - 0.25)
    out = dict(X=np.concatenate(X).astype(np.float32), y=np.concatenate(Y), lab=np.concatenate(L), frame=np.concatenate(F),
               pts=np.concatenate(P), shape=d["v"].shape[1:], n=len(d["g"]))
    (C.OUT / "spots").mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(C.OUT / "spots" / f"{h}.pkl", "wb"))
    print(f"{h}: {len(out['y'])} candidates", flush=True)


def fit(hs, D, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    k = {h: D[h]["lab"] for h in hs}
    w = np.concatenate([np.full(k[h].sum(), 1e4 / k[h].sum()) for h in hs])  # every hour weighs the same
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                      early_stopping=False, random_state=seed)
    return m.fit(np.concatenate([D[h]["X"][k[h]] for h in hs]), np.concatenate([D[h]["y"][k[h]] for h in hs]), sample_weight=w)


def paint(d, y, sig, r=20):
    """Max over blobs of predicted strength (|V| in percent of I)."""
    out = np.zeros((d["n"], *d["shape"]), np.float32)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    amp = np.maximum(C.from_y(y), 0)
    for (py, px), a, f in zip(d["pts"], amp, d["frame"]):
        iy, ix = int(round(py)), int(round(px))
        if not (r <= iy < d["shape"][0] - r and r <= ix < d["shape"][1] - r):
            continue
        w = out[f, iy - r:iy + r + 1, ix - r:ix + r + 1]
        np.maximum(w, a * np.exp(-((yy + iy - py) ** 2 + (xx + ix - px) ** 2) / (2 * sig * sig)), out=w)
    return out


def best_sig(hs, D, pred):
    """Blob width with the highest mean pixel correlation on training hours (cross-fitted predictions)."""
    acc = np.zeros(len(SIGS))
    for h in hs:
        d = C.load(h)
        m = d["ok"][0] & ~d["spot"]
        one = dict(D[h], n=1)
        k = D[h]["frame"] == 0
        one.update(pts=D[h]["pts"][k], frame=D[h]["frame"][k])
        for j, s in enumerate(SIGS):
            acc[j] += C.corr(C.to_y(paint(one, pred[h][k], s)[0])[m], C.to_y(np.abs(d["v"][0]))[m])
    return SIGS[int(np.argmax(acc))]


def outer(o):
    F = C.folds()
    D = {h: pickle.load(open(C.OUT / "spots" / f"{h}.pkl", "rb")) for f in F for h in f}
    tr = [j for j in range(len(F)) if j != o]
    pred = {}
    for j in tr:  # cross-fitted: a training hour's map never comes from trees that saw its region
        m = fit([h for q in tr if q != j for h in F[q]], D)
        pred.update({h: m.predict(D[h]["X"]) for h in F[j]})
    s = best_sig([h for q in tr for h in F[q]], D, pred)
    m = fit([h for q in tr for h in F[q]], D)
    pred.update({h: m.predict(D[h]["X"]) for h in F[o]})
    out = C.OUT / "spots" / f"outer{o}"
    out.mkdir(exist_ok=True)
    for h, y in pred.items():
        np.save(out / f"{h}.npy", paint(D[h], y, s).astype(np.float16))
    print(f"outer {o}: held out {F[o]}, blob sigma {s}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["feats", "run"])
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    with Pool(a.jobs) as pool:
        if a.cmd == "feats":
            pool.map(feats, C.hours(), chunksize=1)
        else:
            pool.map(outer, range(len(C.folds())), chunksize=1)


if __name__ == "__main__":
    main()
