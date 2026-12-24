"""Ideas 3, 4 and 5 of the crossover on the real AFM frames: trees that weigh the nets' scores, the neighbouring bias frames and
the bias; the height, deflection and retrace images recorded with every current image as extra evidence; and a Monte Carlo
that decides a mark together with the marks at the same place in the neighbouring bias frames.

    python beyond_afm/crossover/afm.py table          # one row per |LoG| mark of the 81 single frames of Dataset 1 and the 82 of Dataset 2
    python beyond_afm/crossover/afm.py trees          # learn on one data set's frames, test on the other's

Truth: two known defects per frame (162 and 164 sightings; some biases show no contrast at all, so that many cannot be reached).
A mark is a hit within 20 px of a defect (one per defect), else a false mark. The nets behind the scores were trained on
synthetic images that hold spots cut from Datasets 1 and 3, so Dataset 2 is the clean test and Dataset 1 the weaker one.
Score: defects found when at most 1, 2, 4, 8 and 16 false marks are allowed in all frames together, and their mean.
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "archstudy")]
import cafm_backport as B  # noqa: E402  (puts unet/, reject/ and synthetic/ on the path)
from strength import OUT, TMP  # noqa: E402

RADIUS = 20  # px at full resolution, as unet/halo_eval.py
FPS = (1, 2, 4, 8, 16)
SIG = B.SIGMAS
EXTRA = {"height": 0, "deflection": 2, "zsensor": 4}  # trace channels of the .ibw files (retrace: the next one)


def synth_common():
    """synthetic/common.py (its name clashes with archstudy/common.py)."""
    import importlib.util
    if "synth_common" not in sys.modules:
        s = importlib.util.spec_from_file_location("synth_common", REPO / "synthetic" / "common.py")
        m = importlib.util.module_from_spec(s)
        sys.modules["synth_common"] = m
        s.loader.exec_module(m)
    return sys.modules["synth_common"]


def frames(d):
    """The single frames of a data set by bias: flattened current (trace + retrace), and trace, retrace, height ... line-flattened."""
    f = TMP / f"afm_frames_D{d}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    from igor2 import binarywave
    cm = synth_common()
    paths = {p.stem: p for p in cm._ibw_paths(str(d))[1]}
    out = []
    for im in cm.load_images([d], average=False):
        flat, _, mask = cm.flatten_and_detect(im, cm.default_fwhm_nm(im))
        w = np.asarray(binarywave.load(str(paths[im.frames[0]]))["wave"]["wData"], float)
        it = dict(name=im.name, bias=im.bias, flat=flat.astype(np.float32), level=float(np.median(im.raw)))
        for k, img in dict(trace=im.trace, retrace=im.retrace).items():
            it[k] = cm.flatten_lines(img, mask).astype(np.float32)
        for k, c in EXTRA.items():  # both scan directions; a plane first, then line offsets, blind to where the spots are
            for q, name in ((c, k), (c + 1, k + "_re")):
                it[name] = cm.flatten_lines(cm.subtract_plane(w[:, :, q].T)).astype(np.float32)
        out.append(it)
    out.sort(key=lambda it: (it["bias"], it["name"]))
    TMP.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out


def log_stack(x):
    """Signed scale-normalised LoG responses (bright = positive) in units of their own robust noise."""
    R = np.stack([-ndimage.gaussian_laplace(x.astype(np.float32), s) * s ** 2 for s in SIG])
    return R / (1.4826 * np.median(np.abs(R - np.median(R, (1, 2), keepdims=True)), (1, 2), keepdims=True) + 1e-9)


def near_max(M, y, x, r):
    """Max of map M within r px of each point."""
    k = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
    return ndimage.maximum_filter(M, footprint=k)[y, x]


def rows_of(d, i, F, X, P, clfs, defects):
    from archstudy import predict_crops
    from common import crops_at
    q = B.log_marks(X[i][1])
    y, x = (np.clip(np.round(q[:, k]).astype(int), 0, 127) for k in (0, 1))
    s = np.searchsorted(SIG, q[:, 3])
    t = dict(data=d, frame=i, y=q[:, 0], x=q[:, 1], strength=q[:, 2], sigma=q[:, 3], rank=np.arange(len(q)),
             rel=q[:, 2] / q[0, 2], bias=F[i]["bias"], absbias=abs(F[i]["bias"]), level=F[i]["level"])
    # the three bias frames the nets see
    for c, name in enumerate(("prev", "here", "next")):
        R = log_stack(X[i][c])
        t[f"log_{name}"] = R[s, y, x]
        t[f"alog_{name}"] = np.array([np.abs(R[:, a, b]).max() for a, b in zip(y, x)])
        if c == 1:
            for k in range(len(SIG)):
                t[f"log_s{k}"] = R[k, y, x]
    crop = crops_at(X[i][1:2], q, 12)[:, 0]
    rr = np.hypot(*(np.mgrid[-12:12, -12:12]))
    core, ring = rr < 4, (rr >= 8) & (rr < 12)
    t["contrast"] = crop[:, core].mean(1) - crop[:, ring].mean(1)
    t["ring_sd"] = crop[:, ring].std(1)
    gy, gx = np.gradient(ndimage.gaussian_filter(crop, (0, 1, 1)), axis=(1, 2))
    t["streak"] = np.log((gy ** 2).mean((1, 2)) / (gx ** 2).mean((1, 2)))  # scan-line streaks: large
    t["border"] = np.minimum.reduce([q[:, 0], q[:, 1], 127 - q[:, 0], 127 - q[:, 1]])
    # the nets' scores
    for k, p in enumerate(P):
        t[f"unet_{('prev', 'here', 'next')[k]}"] = near_max(p, y, x, 4)
    mc = B.mark_crops(X[i], q)
    pc = crops_at(P[1][None], q, B.HALF, odd=True).astype(np.float16)
    for name, net in clfs.items():
        n = net.config["in_ch"]
        z = B.with_prob(mc, pc, n - 1) if name.endswith("prob") else mc[:, :n]
        p = np.clip(predict_crops(net, z, False)[0], 1e-6, 1 - 1e-6)
        t[name] = np.log(p / (1 - p))
    # the other images of the same place: LoG at the mark's scale and at the best scale within 3 px (the images are offset by up to 1 px)
    from data import bin_image
    cur = ndimage.gaussian_filter(bin_image(F[i]["flat"], 2), 1.0)
    for name in ("retrace", "trace", *EXTRA, *(k + "_re" for k in EXTRA)):
        im = bin_image(F[i][name], 2)
        R = log_stack(im)
        t[f"x_{name}_log"] = R[s, y, x]
        t[f"x_{name}_abs"] = near_max(np.abs(R).max(0), y, x, 3)
        a = crops_at(np.stack([cur, ndimage.gaussian_filter(im, 1.0)]), q, 8).reshape(len(q), 2, -1)
        a = a - a.mean(2, keepdims=True)
        t[f"x_{name}_corr"] = (a[:, 0] * a[:, 1]).sum(1) / (np.sqrt((a ** 2).sum(2)).prod(1) + 1e-12)
    t = pd.DataFrame(t)
    full = (q[:, :2] + 0.5) * 2 - 0.5
    near = np.stack([np.hypot(*(full - np.array(df)).T) < RADIUS for df in defects], 1)
    t["defect"] = np.where(near.any(1), near.argmax(1), -1)
    t["label"] = B.real_labels([q], defects, RADIUS)[0]
    return t


def cmd_table(a):
    import torch
    from cascade import load_clf, load_net
    from halo_eval import predict, real_cache
    from data import prepare_stack
    torch.set_num_threads(a.threads)
    defects = real_cache(REPO / "out" / "train" / "real_cache.pkl")["defects"]
    core, _ = load_net(B.CORE, 0)
    clfs = {n: load_clf(B.OUT / f"clf_{n}.pt")[0] for n in ("cnn8ctx", "cnn8ctxprob")}
    T = []
    for d in (1, 2):
        F = frames(d)
        n = len(F)
        X = np.stack([prepare_stack([F[min(max(i + 2 * k, 0), n - 1)]["flat"] for k in (-1, 0, 1)], 2) for i in range(n)])
        P = predict(core, X)
        for i in range(n):
            T.append(rows_of(d, i, F, X, [P[max(i - 2, 0)], P[i], P[min(i + 2, n - 1)]], clfs, defects[f"D{d}"]))
        print(f"D{d}: {n} frames, {sum(len(t) for t in T[-n:])} marks, defects marked "
              f"{sum(t[t.defect >= 0].defect.nunique() for t in T[-n:])} of {2 * n}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(T, ignore_index=True).to_pickle(OUT / "afm_table.pkl")


# ---------------------------------------------------------------- trees

HAND = ["strength", "sigma", "rank", "rel", "log_here", "alog_here", *(f"log_s{k}" for k in range(5)), "contrast", "ring_sd", "streak", "border"]
NEIGH = ["log_prev", "alog_prev", "log_next", "alog_next"]
NET = ["unet_here", "cnn8ctx", "cnn8ctxprob"]
NETN = ["unet_prev", "unet_next"]
HEAD = ["bias", "absbias", "level"]
RETR = [f"x_{n}_{k}" for n in ("retrace", "trace") for k in ("log", "abs", "corr")]
TOPO = [f"x_{n}_{k}" for n in ("height", "deflection", "zsensor", "height_re", "deflection_re", "zsensor_re") for k in ("log", "abs", "corr")]
SETS = {
    "trees: hand features": HAND,
    "+ neighbouring biases": HAND + NEIGH,
    "+ nets' scores": HAND + NEIGH + NET + NETN,
    "+ bias": HAND + NEIGH + NET + NETN + HEAD,
    "+ trace against retrace": HAND + NEIGH + NET + NETN + HEAD + RETR,
    "+ height, deflection": HAND + NEIGH + NET + NETN + HEAD + RETR + TOPO,
    "height, deflection alone": TOPO,
}


PLACE = 3.0  # net px (6 px at full resolution)


def load_table(strict):
    """The table; strict: a hit must lie within 3 net px of where the defect is in the neighbouring frames, instead of within 10 net px
    of its catalogue place. With 40 marks per frame a noise mark lies within 10 net px of a defect about every second time.
    Place in a frame: median over the 10 nearest other frames in which LoG + CNN + U-Net map finds the defect by itself (over the cut that
    lets 4 false marks through). Marks further than that are false marks, also for training, except where the program itself draws a spot
    (U-Net probability >= 0.5, defect -2): from -2 to -1.6 V the defects are rings whose marks sit up to 9 net px off. Those are neither hits
    nor false marks. This exception came last: without it the ring marks counted as false and the gain of deciding together was overstated."""
    T = pd.read_pickle(OUT / "afm_table.pkl")
    if not strict:
        return T
    out = []
    for d in (1, 2):
        t = T[T.data == d].reset_index(drop=True)
        s = t.cnn8ctxprob
        sure = t[(s > np.sort(s[t.defect < 0])[::-1][4]) & (t.defect >= 0)]
        sure = sure.sort_values("cnn8ctxprob").groupby(["frame", "defect"]).last().reset_index()
        far = np.full(len(t), np.inf)
        for (f, k), g in t[t.defect >= 0].groupby(["frame", "defect"]):
            q = sure[(sure.defect == k) & (sure.frame != f)]
            q = q.iloc[np.argsort(np.abs(q.frame.values - f), kind="stable")[:10]]
            far[g.index] = np.hypot(g.y - q.y.median(), g.x - q.x.median())
        drawn = (t.defect.values >= 0) & (far > PLACE) & (t.unet_here.values >= 0)
        t["defect"] = np.where(far <= PLACE, t.defect, np.where(drawn, -2, -1))
        best = pd.Series(far)[far <= PLACE].groupby([t.frame[far <= PLACE], t.defect[far <= PLACE]]).idxmin()
        t["label"] = np.where((far <= PLACE) | drawn, -1, 0)
        t.loc[best.values, "label"] = 1
        print(f"D{d}: defects marked within {PLACE:g} net px of their place: {len(best)}; {drawn.sum()} ring marks left out", flush=True)
        out.append(t)
    return pd.concat(out, ignore_index=True)


def fit_predict(tr, te, cols, seeds=5):
    from sklearn.ensemble import ExtraTreesClassifier
    k = tr.label.values >= 0
    p = 0
    for s in range(seeds):
        m = ExtraTreesClassifier(400, min_samples_leaf=3, max_features=0.3, class_weight="balanced", random_state=s, n_jobs=1)
        p = p + m.fit(tr.loc[k, cols], tr.label[k]).predict_proba(te[cols])[:, 1] / seeds
    return p


def found(t, score, w=None):
    """Defects found when 1, 2, 4, 8, 16 false marks are allowed over all frames (w: how often each frame counts)."""
    n = int(t.frame.max()) + 1
    w = np.ones(n) if w is None else w
    f, df = t.frame.values, t.defect.values
    hit = pd.Series(score[df >= 0]).groupby([f[df >= 0], df[df >= 0]]).max()
    hs, hw = hit.values, w[hit.index.get_level_values(0).values]
    fs, fw = score[df == -1], w[f[df == -1]]
    o = np.argsort(-fs)
    c = np.cumsum(fw[o])
    out = []
    for fp in FPS:
        j = np.searchsorted(c, fp, side="right")  # the first false mark over the budget sets the cut
        cut = fs[o][j] if j < len(fs) else -np.inf
        out.append(float(hw[hs > cut].sum()))
    return out + [float(np.mean(out))]


def boot(t, a, b, n=2000):
    """Paired bootstrap over biases (both frames of a bias together): mean found(a) - mean found(b)."""
    rng = np.random.default_rng(0)
    b_of = t.groupby("frame").bias.first().round(3).values
    u, inv = np.unique(b_of, return_inverse=True)
    d = []
    for _ in range(n):
        w = rng.multinomial(len(u), np.ones(len(u)) / len(u))[inv].astype(float)
        d.append(found(t, a, w)[-1] - found(t, b, w)[-1])
    return np.percentile(d, [2.5, 97.5])


def cmd_trees(a):
    T = load_table(a.strict)
    res, S = [], {}
    for train, test in ((1, 2), (2, 1)):
        tr, te = (T[T.data == d].reset_index(drop=True) for d in (train, test))
        sc = {"U-Net alone": te.unet_here.values, "LoG + CNN": te.cnn8ctx.values, "LoG + CNN + U-Net map": te.cnn8ctxprob.values}
        for name, cols in SETS.items():
            sc[name] = fit_predict(tr, te, cols)
        base = sc["LoG + CNN + U-Net map"]
        for name, s in sc.items():
            lo, hi = boot(te, s, base)
            r = found(te, s)
            res.append(dict(test=f"D{test}", method=name, **{f"at{fp}": v for fp, v in zip(FPS, r)}, mean=r[-1], lo=lo, hi=hi))
            print(f"test D{test}  {name:28s}" + " ".join(f"{v:5.0f}" for v in r[:-1]) + f"  mean {r[-1]:6.1f}  against LoG + CNN + U-Net map [{lo:+.1f}, {hi:+.1f}]", flush=True)
        S[test] = sc
    pd.DataFrame(res).to_csv(OUT / f"afm_trees{a.strict * '_strict'}.csv", index=False)
    pickle.dump(S, open(OUT / f"afm_scores{a.strict * '_strict'}.pkl", "wb"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["table", "trees"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--strict", action="store_true", help="trees: hits within 3 net px of the defect's place in the neighbouring frames")
    a = p.parse_args(argv)
    {"table": cmd_table, "trees": cmd_trees}[a.cmd](a)


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
