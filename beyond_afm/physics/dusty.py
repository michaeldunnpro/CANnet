"""Dusty plasma: follow each mark along a smooth path before deciding (README idea 5).

A dust particle keeps its velocity from frame to frame (200 per second; Newton's law with little drag)
and moves with its neighbours; noise does neither. For every mark of camera 1 the flow of the bright particles
around it predicts where it was and will be; the best response near the prediction is collected over
+-K frames, updating the velocity as it goes. Learned on columns < 1024 of frames 4905 4917 4932 4945,
scored on columns >= 1032 of frames 4910 4925 4940 by the stereo check (three other cameras agree
within 1 px), as in dusty_real/real_eval.py.

    python dusty.py marks [--jobs 3]
    python dusty.py score
    python dusty.py real      # do unconfirmed marks persist along smooth paths?
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "dusty_real")]
from stereo import CAMS, OUT as DOUT, ROWS, calib_corrected, candidates, load, project, rays, support  # noqa: E402

SET = "may2023"
FIT, TEST = (4905, 4917, 4932, 4945), (4910, 4925, 4940)
K = 4
OD = DOUT / "physics"


def in_view(cal, pts, rows, margin=5):
    """As dusty_real/real_eval.py (whose import needs torch): the line of sight at the cloud's mid-depth
    lands inside every other camera's image."""
    C, d = rays(cal[1], pts[:, 1], pts[:, 0])
    X = C + (sum(cal["depth"]) / 2 / (d @ cal[1]["R"][2]))[:, None] * d
    ok = np.ones(len(pts), bool)
    for c in CAMS[1:]:
        u, v = project(cal[c], X)
        ok &= (u > margin) & (u < 2056 - margin) & (v > rows[0] + margin) & (v < rows[1] - margin)
    return ok


def logmap(f):
    img = load(SET, 1, f)
    r = -ndimage.gaussian_laplace(img, 1.0)
    a, b = ROWS[SET]
    s = 1.4826 * np.median(np.abs(r[a:b] - np.median(r[a:b]))) + 1e-6
    return (r / s).astype(np.float32)


def flow(P, Q, iters=6):
    """Displacement P -> Q (bright marks of consecutive frames): nearest partner of the predicted place,
    prediction = median displacement of the 12 nearest marks."""
    d = np.zeros((len(P), 2))
    tq, tp = cKDTree(Q[:, :2]), cKDTree(P[:, :2])
    nb = tp.query(P[:, :2], k=13)[1]
    for i in range(iters):
        dist, j = tq.query(P[:, :2] + d)
        raw = Q[np.minimum(j, len(Q) - 1), :2] - P[:, :2]
        raw[dist > max(4 - i, 2)] = np.nan
        with np.errstate(all="ignore"):
            d = np.nan_to_num(np.nanmedian(raw[nb], 1))
    return d, np.nanmedian(np.hypot(*(raw - d).T)), np.isfinite(raw[:, 0]).mean()


def follow(M, P, V, sgn, rad=1.5):
    """Greedy path: at each step the best response within rad px of the predicted place (3 x 3 x ... grid of
    half pixels), less a cost for leaving it. -> responses (n, K), jumps (n, K)."""
    g = np.arange(-rad, rad + 0.1, 0.5)
    oy, ox = np.meshgrid(g, g, indexing="ij")
    oy, ox = oy.ravel(), ox.ravel()
    pos, vel = P.copy(), V.copy()
    R, J = [], []
    for m in M:
        c = pos + sgn * vel
        s = ndimage.map_coordinates(m, [c[:, :1] + oy, c[:, 1:] + ox], order=1, mode="nearest")
        cost = s - 0.5 * (oy ** 2 + ox ** 2)
        j = cost.argmax(1)
        n = np.arange(len(j))
        off = np.c_[oy[j], ox[j]]
        R.append(s[n, j])
        J.append(np.hypot(*off.T))
        pos = c + off
        w = (0.3 * np.clip(s[n, j] / 6, 0, 1))[:, None]
        vel = vel + sgn * w * off
    return np.stack(R, 1), np.stack(J, 1)


def one(f):
    t0 = time.time()
    M = {k: logmap(f + k) for k in range(-K, K + 1)}
    C = {k: candidates(load(SET, 1, f + k), floor=5.0 if k else 2.0) for k in (-1, 0, 1)}
    a, b = ROWS[SET]
    P = C[0]
    P = P[(P[:, 0] >= a + 8) & (P[:, 0] < b - 8)]
    br = P[np.argsort(-P[:, 2])[:6000]]
    dp, ep, sp = flow(br, C[1])
    dm, em, sm = flow(br, C[-1])
    v = (dp - dm) / 2
    nb = cKDTree(br[:, :2]).query(P[:, :2], k=9)[1]
    V = np.median(v[nb], 1)
    Rf, Jf = follow([M[k] for k in range(1, K + 1)], P[:, :2], V, 1)
    Rb, Jb = follow([M[-k] for k in range(1, K + 1)], P[:, :2], V, -1)
    # the same search somewhere else: what noise and neighbours give
    Q = P[:, :2] + np.array([5.0, 6.0])
    Cf, _ = follow([M[k] for k in range(1, K + 1)], Q, V, 1)
    Cb, _ = follow([M[-k] for k in range(1, K + 1)], Q, V, -1)
    st = np.stack([ndimage.map_coordinates(M[k], P[:, :2].T, order=1) for k in range(-K, K + 1) if k], 1)
    cal = calib_corrected(SET)
    trees = {c: cKDTree(candidates(load(SET, c, f))[:, :2]) for c in CAMS[1:]}
    sup, _ = support(cal, 1, P, trees, cal["depth"], 1.0, step=0.02)
    np.savez(OD / f"{f}.npz", P=P, V=V, Rf=Rf, Jf=Jf, Rb=Rb, Jb=Jb, Cf=Cf, Cb=Cb, st=st, sup=sup, ok=in_view(cal, P, ROWS[SET]))
    return (f"{f}: {len(P)} marks, flow {np.hypot(*V.T).mean():.2f} px/frame, scatter about it {ep:.2f} px, bright marks with a "
            f"partner {sp:.2f}; confirmed {np.mean(sup == 3):.3f} ({time.time() - t0:.0f} s)")


def feats(z, which):
    r0 = np.log(np.maximum(z["P"][:, 2], 0.5))[:, None]

    def lg(x):
        return np.log(np.maximum(x, 0.5))
    if which == "one frame":
        return r0
    if which == "same pixel, +-4 frames":
        return np.c_[r0, lg(np.sort(z["st"], 1))]
    if which == "path moved 8 px (control)":
        return np.c_[r0, lg(z["Cf"]), lg(z["Cb"])]
    k = 1 if "+-1" in which else 2 if "+-2" in which else K
    F, B, Jf, Jb = z["Rf"][:, :k], z["Rb"][:, :k], z["Jf"][:, :k], z["Jb"][:, :k]
    A = np.sort(np.c_[F, B], 1)
    return np.c_[r0, lg(F), lg(B), Jf, Jb, lg(A.mean(1)), lg(A[:, 0]), lg(np.median(A, 1))]


def cmd_score(a):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    D = {f: dict(np.load(OD / f"{f}.npz")) for f in FIT + TEST}
    names = ["one frame", "same pixel, +-4 frames", "path moved 8 px (control)", "path, +-1 frame", "path, +-2 frames", "path, +-4 frames"]
    S = {}
    for nm in names:
        for mk in ("lr", "gb"):
            X, y = [], []
            for f in FIT:
                z = D[f]
                k = z["ok"] & (z["P"][:, 1] < 1024) & (z["sup"] != 2)
                X.append(feats(z, nm)[k])
                y.append(z["sup"][k] == 3)
            X, y = np.concatenate(X), np.concatenate(y)
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0)) if mk == "lr" else \
                HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
            m.fit(X, y)
            S[nm, mk] = {f: m.predict_proba(feats(D[f], nm))[:, 1] for f in TEST}
    rng = np.random.default_rng(0)
    base, rows = None, []
    KS = (2000, 4000, 6000, 8000)
    for key in [("plain LoG", "")] + list(S):
        per = []  # per image block of 128 x 125 px: confirmed among the top k
        auc = []
        for f in TEST:
            z = D[f]
            k = z["ok"] & (z["P"][:, 1] >= 1032)
            s = z["P"][k, 2] if key[0] == "plain LoG" else S[key][f][k]
            c = z["sup"][k] == 3
            blk = (z["P"][k, 0] - ROWS[SET][0]).astype(int) // 125 * 8 + (z["P"][k, 1] - 1032).astype(int) // 128
            o = np.argsort(-s, kind="stable")
            auc.append(roc_auc_score(c, s))
            per.append([np.stack([np.bincount(blk[o[:n]], c[o[:n]], 64), np.bincount(blk[o[:n]], minlength=64)]) for n in KS])
        per = np.concatenate([np.array(p).transpose(2, 0, 1) for p in per])  # (blocks, ks, 2)
        val = per[:, :, 0].sum(0) / per[:, :, 1].sum(0)
        if base is None:
            base = per
        W = rng.multinomial(len(per), np.ones(len(per)) / len(per), 4000)
        d = np.einsum("bi,ik->bk", W, per[:, :, 0]) / np.einsum("bi,ik->bk", W, per[:, :, 1]) - \
            np.einsum("bi,ik->bk", W, base[:, :, 0]) / np.einsum("bi,ik->bk", W, base[:, :, 1])
        lo, hi = np.percentile(d, [2.5, 97.5], 0)
        print(f"{key[0]:28s}{key[1]:3s} AUC {np.mean(auc):.4f}  " + "  ".join(
            f"@{n} {v:.3f} [{l:+.3f},{h:+.3f}]" for n, v, l, h in zip(KS, val, lo, hi)), flush=True)
        rows.append([key[0], key[1], np.mean(auc), *val, *lo, *hi])
    import pandas as pd
    pd.DataFrame(rows, columns=["marks", "model", "auc"] + [f"{q}@{n}" for q in ("confirmed", "lo", "hi") for n in KS]).to_csv(OD / "scores.csv", index=False)


def cmd_real(a):
    """Are the marks that the other cameras do not confirm particles all the same? A mark persists if at
    least 7 of the 8 other frames respond above 3 x noise along its path (no light of the scored frame is
    used). Compared at equal rank with confirmed marks and with the same search started 8 px away; static =
    persists without moving (a hot pixel or dirt would)."""
    import pandas as pd
    A = []
    for f in TEST:
        z = np.load(OD / f"{f}.npz")
        k = z["ok"] & (z["P"][:, 1] >= 1032)
        r = np.argsort(np.argsort(-z["P"][k, 2]))
        lo2 = [np.sort(np.c_[x, y][k], 1)[:, 1] > 3 for x, y in ((z["Rf"], z["Rb"]), (z["Cf"], z["Cb"]))]
        sp = np.hypot(*z["V"][k].T)
        A.append(np.c_[r, z["sup"][k], *lo2, np.sort(z["st"][k], 1)[:, 1] > 3, sp, np.c_[z["Jf"], z["Jb"]][k].mean(1)])
    A = np.concatenate(A)
    rows = []
    for lo, hi in ((0, 2000), (2000, 4000), (4000, 5000), (5000, 6000), (6000, 8000)):
        m = (A[:, 0] >= lo) & (A[:, 0] < hi)
        c, u = m & (A[:, 1] == 3), m & (A[:, 1] < 3)
        rows.append(dict(rank=f"{lo}-{hi}", confirmed=c.sum() / m.sum(), persist_confirmed=A[c, 2].mean(), persist_unconfirmed=A[u, 2].mean(),
                         persist_elsewhere=A[m, 3].mean(), persist_all=A[m, 2].mean(), static_unconfirmed=A[u, 4].mean(),
                         jump_confirmed=A[c, 6].mean(), jump_unconfirmed=A[u, 6].mean(), n_unconfirmed=u.sum()))
    d = pd.DataFrame(rows)
    d.to_csv(OD / "persist.csv", index=False)
    print(d.round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["marks", "score", "real"])
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    OD.mkdir(parents=True, exist_ok=True)
    if a.cmd == "real":
        return cmd_real(a)
    if a.cmd == "score":
        return cmd_score(a)
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        for m in pool.imap_unordered(one, FIT + TEST):
            print(m, flush=True)


if __name__ == "__main__":
    main()
