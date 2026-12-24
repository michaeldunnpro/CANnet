"""Ideas 2 and 3 of the crossover on the data that count.

    python beyond_afm/crossover/real.py dusty       # strength nets against yes/no nets and LoG on the real stereo images
    python beyond_afm/crossover/real.py oof         # stereo-taught CNN scores for the trees' training marks, by the other two frames
    python beyond_afm/crossover/real.py trees       # dusty plasma: trees over hand features, neighbours, CNN scores, place
    python beyond_afm/crossover/real.py afm         # strength nets on the AFM frames
    python beyond_afm/crossover/real.py colloids    # strength nets on the synthetic colloid tiles

Dusty plasma score: share of the top 4,000 marks per right half frame of camera 1 (frames 4910, 4925, 4940) that the three other
cameras confirm at one depth within 1 px (dusty_real/stereo.py). Intervals: bootstrap over 10 bands of rows in each frame. The trees
learn from the left half (columns < 1024) of the frames 4903, 4917, 4932 and 4947; the test frames' bands were looked at in earlier rounds.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "archstudy"), str(HERE.parent / "dusty_real")]
import common as A  # noqa: E402
from strength import OUT, TMP  # noqa: E402

S = "may2023"
TEST, LEARN = (4910, 4925, 4940), (4903, 4917, 4932, 4947)
BANDS, KS = 10, (1000, 2000, 4000, 6000)


def peaks(domain, maps, floor):
    rows = []
    for i, h in enumerate(maps):
        y, x = np.nonzero((h == ndimage.maximum_filter(h, 3)) & (h > floor))
        if len(y):
            rows.append(np.c_[np.full(len(y), i), A.native_pts(domain, np.c_[A.subpixel(h, y, x)]), h[y, x]])
    return pd.DataFrame(np.concatenate(rows), columns=["frame", "y", "x", "score"])


def cross_nets(domain):
    """name -> list of nets (one per training run)."""
    from model import load_model
    out = {}
    for mode in ("yesno", "strength"):
        f = sorted(OUT.glob(f"net_{domain}_{mode}_s*.pt"))
        if f:
            out[mode] = [load_model(p)[0] for p in f]
    return out


def maps_by_run(nets, X):
    """{name s0, name s1, name average}: maps."""
    from tiles import net_maps
    out = {}
    for mode, L in nets.items():
        M = [net_maps(n, X) for n in L]
        for k, m in enumerate(M):
            out[f"{mode} s{k}"] = m
        if len(M) > 1:
            out[f"{mode}, runs averaged"] = np.mean(M, 0)
    return out


# ---------------------------------------------------------------- dusty plasma

class Stereo:
    """The other cameras' evidence for one frame."""

    def __init__(self, f):
        import real_eval as R
        import stereo as T
        self.R, self.T = R, T
        self.cal = T.calib_corrected(S)
        self.trees = {c: cKDTree(T.candidates(T.load(S, c, f))[:, :2]) for c in T.CAMS[1:]}

    def usable(self, d, right):
        R = self.R
        R0, R1 = self.T.ROWS[S]
        ok = R.in_view(self.cal, d, (R0, R1)) & (d[:, 0] >= R0 + R.MARGIN) & (d[:, 0] < R1 - R.MARGIN)
        return ok & ((d[:, 1] >= R.HALF_COL + 4) if right else (d[:, 1] < R.HALF_COL - 4))

    def views(self, d):
        return self.T.support(self.cal, 1, d, self.trees, self.cal.get("depth", self.R.DEPTH), self.R.EPS, step=0.02)[0]


def share(D, W, k):
    """D: per frame (score-ordered confirmed flags, bands), W: (frames, bands) weights -> confirmed share of the top k per frame."""
    a = b = 0
    for (c, band), w in zip(D, W):
        ww = w[band]
        use = np.minimum(np.cumsum(ww), k)
        use = np.diff(np.r_[0, use])
        a, b = a + (use * c).sum(), b + use.sum()
    return a / b


def stereo_table(dets, base, f, n_boot=1000):
    """dets: {method: {frame: (n, 3) y, x, score}} -> table with paired bootstrap against `base`."""
    from stereo import ROWS
    R0, R1 = ROWS[S]
    st = {f_: Stereo(f_) for f_ in TEST}
    prep = {}
    for m, by in dets.items():
        L = []
        for f_ in TEST:
            d = by[f_][st[f_].usable(by[f_], True)]
            d = d[np.argsort(-d[:, 2], kind="stable")][:2 * max(KS)]
            L.append(((st[f_].views(d) == 3).astype(float), ((d[:, 0] - R0) * BANDS // (R1 - R0)).astype(int).clip(0, BANDS - 1)))
        prep[m] = L
        print(m, " ".join(f"{share(L, np.ones((3, BANDS)), k):.3f}" for k in KS), flush=True)
    rng = np.random.default_rng(0)
    W = rng.multinomial(BANDS, np.ones(BANDS) / BANDS, size=(n_boot, len(TEST))).astype(float)
    B = {m: np.array([share(L, w, 4000) for w in W]) for m, L in prep.items()}
    rows = []
    for m, L in prep.items():
        r = dict(method=m, **{f"k{k}": share(L, np.ones((3, BANDS)), k) for k in KS})
        for b in base:
            r[f"lo vs {b}"], r[f"hi vs {b}"] = np.percentile(B[m] - B[b], [2.5, 97.5])
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(f, index=False)
    print(t.round(3).to_string(), flush=True)
    return t


def saved(names):
    import real_eval as R
    Z = {f: np.load(R.OUT / "dets" / S / f"frame{f}.npz") for f in TEST}
    return {n: {f: Z[f][k].astype(float) for f in TEST} for n, k in names.items()}


OLD = {"LoG": "LoG (sigma x0.8)", "heat8 (in-sheet particles only)": "heatmap U-Net heat8", "CNN taught by stereo": "LoG + CNN stereo-taught cnn8",
       "LoG + CNN": "LoG + CNN reg8ctx", "trackpy": "trackpy (d=5, by mass)"}


def cmd_dusty(a):
    import real_eval as R
    D = saved(OLD)
    nets = cross_nets("dusty_plasma")
    for f in TEST:
        X, org = R.tile_stack(S, 1, f)
        fl = ((org[:, 0].min(), org[:, 0].max()), (org[:, 1].min(), org[:, 1].max()))
        for m, H in maps_by_run(nets, X).items():
            d = peaks("dusty_plasma", H, 0.2 if m.startswith("strength") else -6.0)
            D.setdefault(m, {})[f] = R.to_image(d, org, fl)
        print(f, flush=True)
    np.save(TMP / "dusty_real_dets.npy", D, allow_pickle=True)
    stereo_table(D, ["LoG", "yesno, runs averaged"], OUT / "dusty_strength.csv")


def stereo_marks(f):
    import real_eval as R
    z = np.load(R.OUT / "stereo_cands" / S / f"frame{f}.npz")
    return z["crops"], z["pts"].astype(float), z["label"]


def test_marks(f):
    import real_eval as R
    p = TMP / f"dusty_marks_{f}.npz"
    if not p.exists():
        c, pts, _, _ = R.mark_cands(S, f)
        np.savez(p, crops=c, pts=pts)
    z = np.load(p)
    return z["crops"], z["pts"].astype(float)


def train_stereo_cnn(frames, seed, epochs=8):
    """real_eval.cmd_stereo_train's decider on the left halves of `frames`."""
    import torch
    from archstudy import dihedral
    from cascade import SpotClassifier
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    x, y = [], []
    for f in frames:
        c, p, lab = stereo_marks(f)
        k = (lab >= 0) & (p[:, 1] < 1024)
        x.append(c[k])
        y.append(lab[k])
    x, y = torch.from_numpy(np.concatenate(x)), torch.from_numpy(np.concatenate(y).astype(np.float32))
    net = SpotClassifier(5, 8)
    pos = float(y.mean())
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (len(x) // 256))
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x) - 255, 256):
            idx = perm[i:i + 256]
            loss = lossf(net(dihedral(x[idx].float(), int(torch.randint(0, 8, (1,), generator=g)))), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    return net


def cmd_oof(a):
    import torch
    from archstudy import predict_crops
    torch.set_num_threads(1)
    halves = (LEARN[:2], LEARN[2:])
    out = {}
    for k in (0, 1):
        for seed in (0, 1):
            net = train_stereo_cnn(halves[k], seed)
            for f in halves[1 - k] + TEST:
                c = stereo_marks(f)[0] if f in LEARN else test_marks(f)[0]
                out.setdefault(f, []).append(predict_crops(net, c, False)[0])
            print("half", k, "seed", seed, flush=True)
    np.savez(OUT / "dusty_stereo_oof.npz", **{str(f): np.mean(v, 0).astype(np.float32) for f, v in out.items()})


def features(f, crops, pts):
    """Hand features of marks (image px), by group. Cached per frame."""
    cache = TMP / f"dusty_features_{f}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    import stereo as T
    from archstudy import predict_crops, load_spotnet
    ids = T.frame_ids(S)
    i = ids.index(f)
    im = [T.load(S, 1, ids[j]) for j in (i - 1, i, i + 1)]
    R0, R1 = T.ROWS[S]
    y, x = np.clip(np.round(pts[:, 0]).astype(int), R0, R1 - 1), np.clip(np.round(pts[:, 1]).astype(int), 0, 2055)
    q = im[1]
    G = dict(mark={}, frames={}, near={}, place={}, nets={})
    noise = {}
    for s in (0.6, 0.8, 1.0, 1.3, 1.8, 2.5):
        r = -ndimage.gaussian_laplace(q, s) * s * s
        noise[s] = 1.4826 * np.median(np.abs(r[R0:R1] - np.median(r[R0:R1])))
        G["mark"][f"log{s}"] = ndimage.maximum_filter(r, 3)[y, x] / noise[s]
    G["mark"]["prop"] = pts[:, 2]
    m3, m9 = ndimage.uniform_filter(q, 3), ndimage.uniform_filter(q, 9)
    G["mark"]["peak"], G["mark"]["contrast"] = ndimage.maximum_filter(q, 3)[y, x], (m3 - m9)[y, x]
    G["mark"]["sd9"] = np.sqrt(np.maximum(ndimage.uniform_filter(q * q, 9) - m9 ** 2, 0))[y, x]
    gy, gx = ndimage.gaussian_filter(q, 1, (2, 0)), ndimage.gaussian_filter(q, 1, (0, 2))
    gxy = ndimage.gaussian_filter(q, 1, (1, 1))
    G["mark"]["round"] = ((gy * gx - gxy ** 2) / ((gy + gx) ** 2 + 1e-6))[y, x]
    for k, name in ((0, "prev"), (2, "next")):
        r = -ndimage.gaussian_laplace(im[k], 0.8) * 0.64
        for w in (3, 7):
            G["frames"][f"{name}{w}"] = ndimage.maximum_filter(r, w)[y, x] / noise[0.8]
    t = cKDTree(pts[:, :2])
    d, j = t.query(pts[:, :2], k=5)
    s = G["mark"]["log0.8"]
    for k in (1, 2, 4):
        G["near"][f"d{k}"], G["near"][f"s{k}"] = d[:, k], s[j[:, k]]
    for r in (15, 40):
        G["near"][f"n{r}"] = np.array([len(v) for v in t.query_ball_point(pts[:, :2], r)])
    lab = ndimage.gaussian_filter(q, 15)
    G["place"] = dict(row=pts[:, 0], bg=lab[y, x], bgsd=np.sqrt(np.maximum(ndimage.gaussian_filter(q * q, 15) - lab ** 2, 0))[y, x])
    net, _, _ = load_spotnet(A.out_dir("dusty_plasma") / "clf_reg8ctx.pt")
    p = predict_crops(net, crops, True)[0]
    G["nets"]["synthetic"] = p if p.ndim == 1 else p[:, 0]
    G["nets"]["stereo"] = np.load(OUT / "dusty_stereo_oof.npz")[str(f)]
    t = pd.concat({g: pd.DataFrame(v) for g, v in G.items()}, axis=1).astype(np.float32)
    t.to_pickle(cache)
    return t


GROUPS = {"trees: hand features": ["mark"], "+ frames before and after": ["mark", "frames"], "+ neighbouring marks": ["mark", "frames", "near"],
          "+ nets' scores": ["mark", "frames", "near", "nets"], "+ place and background": ["mark", "frames", "near", "nets", "place"],
          "without the nets": ["mark", "frames", "near", "place"]}


def cmd_trees(a):
    from sklearn.ensemble import ExtraTreesClassifier
    Xs, ys = [], []
    for f in LEARN:
        c, p, lab = stereo_marks(f)
        X = features(f, c, p)
        k = (lab >= 0) & (p[:, 1] < 1024)
        Xs.append(X[k])
        ys.append(lab[k])
    X, y = pd.concat(Xs), np.concatenate(ys)
    te = {f: test_marks(f) for f in TEST}
    F = {f: features(f, *te[f]) for f in TEST}
    D = saved({k: OLD[k] for k in ("LoG", "CNN taught by stereo")})
    D["CNN taught by stereo, 4 half-trained runs averaged"] = {f: np.c_[te[f][1][:, :2], F[f][("nets", "stereo")]] for f in TEST}
    D["LoG, on the trees' marks"] = {f: np.c_[te[f][1][:, :2], F[f][("mark", "log0.8")]] for f in TEST}
    for name, g in GROUPS.items():
        for s in range(2):
            m = ExtraTreesClassifier(300, min_samples_leaf=10, max_features=0.3, random_state=s, n_jobs=a.jobs).fit(X[g].values, y)
            for f in TEST:
                D.setdefault(name, {}).setdefault(f, np.c_[te[f][1][:, :2], np.zeros(len(F[f]))])[:, 2] += m.predict_proba(F[f][g].values)[:, 1] / 2
        print(name, X[g].shape, flush=True)
    stereo_table(D, ["LoG", "CNN taught by stereo"], OUT / "dusty_trees.csv")


# ---------------------------------------------------------------- AFM and colloids

def cmd_afm(a):
    import afm
    from data import prepare_stack
    T = afm.load_table(True)  # strict: a hit lies within 3 net px of the defect's place in neighbouring frames
    nets = cross_nets("cafm")
    rows = []
    for d in (2, 1):
        F, t = afm.frames(d), T[T.data == d].reset_index(drop=True)
        n = len(F)
        X = np.stack([prepare_stack([F[min(max(i + 2 * k, 0), n - 1)]["flat"] for k in (-1, 0, 1)], 2) for i in range(n)])
        sc = {"U-Net of the repo": t.unet_here.values}
        for m, H in maps_by_run(nets, X.astype(np.float32)).items():
            v = np.zeros(len(t))
            for i, g in t.groupby("frame"):
                y, x = (np.clip(np.round(g[c].values).astype(int), 0, 127) for c in "yx")
                v[g.index] = afm.near_max(H[i], y, x, 4)
            sc[m] = v
        for m, v in sc.items():
            f = afm.found(t, v)
            r = dict(test=f"D{d}", method=m, **{f"at{k}": q for k, q in zip(afm.FPS, f)}, mean=f[-1])
            for b in ("U-Net of the repo", "yesno, runs averaged"):
                r[f"lo vs {b}"], r[f"hi vs {b}"] = afm.boot(t, v, sc[b])
            rows.append(r)
            print({k: (round(q, 1) if isinstance(q, float) else q) for k, q in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "afm_strength.csv", index=False)


def cmd_colloids(a):
    from archstudy import merge_points
    from common import best_at, cached_set, score_points
    from model import load_model
    from tiles import net_maps
    X, meta = cached_set("colloids", "clf_val")
    X = np.asarray(X, np.float32)
    M = {"heat8": net_maps(load_model(A.out_dir("colloids") / "heat_heat8.pt")[0], X), **maps_by_run(cross_nets("colloids"), X)}
    rows = []
    for m, H in M.items():
        d = peaks("colloids", H, 0.2 if m.startswith("strength") else -6.0)
        for how, q in (("", d), (", merged 3 px", merge_points(d, 3))):
            b = best_at(score_points("colloids", q, meta, "score"))
            rows.append(dict(method=m + how, **{f"r{k}": b[f"recall@{k}"] for k in (1.0, 0.5, 0.25, 0.1)}, **{f"loc{k}": b[f"loc@{k}"] for k in (0.25,)}))
            print({k: (round(q, 3) if isinstance(q, float) else q) for k, q in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "colloid_strength.csv", index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["dusty", "oof", "trees", "afm", "colloids"])
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    {"dusty": cmd_dusty, "oof": cmd_oof, "trees": cmd_trees, "afm": cmd_afm, "colloids": cmd_colloids}[a.cmd](a)


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
