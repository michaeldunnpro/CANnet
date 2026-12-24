"""Settings and tests of the AFM program's --joint option (unet/joint.py), on the images and U-Net maps the program itself makes.

    python beyond_afm/crossover/program.py maps            # the program's flattened images and maps, Datasets 1 and 2, per bias and per frame
    python beyond_afm/crossover/program.py cross           # learn on one data set, test on the other
    python beyond_afm/crossover/program.py save            # learn on both and write unet/weights/joint_sweep.json

Truth as in afm.py --strict: two defects per image, a mark is on a defect if it lies within 3 binned px of where the U-Net finds the
defect in the ten nearest other images (over the cut that lets 4 false marks through). Marks within 10 binned px but not within 3 count as
false, unless the program already draws a spot there (U-Net probability >= 0.5): those are left out. From -2 to -1.6 V the spots turn into rings and
sit up to 9 binned px off, so the program's own spots there are neither hits nor false marks. (Rule made after seeing the first run.)
"""
import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "unet"), str(REPO / "synthetic")]
import joint as J  # noqa: E402  (unet/joint.py)

TMP, OUT = Path("/dev/shm/crossover"), REPO / "out" / "beyond_afm" / "crossover"
FPS = (0, 1, 2, 4, 8)
RADIUS, PLACE = 10.0, 3.0  # binned px
RS, GS = (0.05, 0.1, 0.2, 0.35, 0.5, 1.0, 1.5, 2.0), (0.0, 0.5, 1.0)


def cmd_maps(a):
    import common as cm
    import predict as P
    from data import prepare
    net, meta, _ = P.load_model(None, "cpu")
    halo, _, _ = P.load_model(P.C.BUNDLED_HALO_NPZ, "cpu")
    for avg in (True, False):
        for d in (1, 2):
            f = TMP / f"program_D{d}_{'bias' if avg else 'frame'}.pkl"
            if f.exists():
                continue
            ims = cm.load_images([d], average=avg)
            nb = P.sweep_neighbours(ims, 3)
            flat = {id(i): cm.flatten_and_detect(i, cm.default_fwhm_nm(i))[0] for i in ims}
            out = []
            for i in ims:
                s = [flat[id(j)] for j in nb[id(i)]]
                p, h = (P.run_model(n, flat[id(i)], 2, "cpu", True, None, s) for n in (net, halo))
                out.append(dict(name=i.name, bias=i.bias, dx=i.dx, x=prepare(flat[id(i)], 2), prob=p.astype(np.float32), halo=h.astype(np.float32)))
            f.write_bytes(pickle.dumps(out))
            print(f.name, len(out), "images", flush=True)


def table(d, how):
    """All marks of one data set with their numbers and strict labels."""
    items = pickle.loads((TMP / f"program_D{d}_{how}.pkl").read_bytes())
    defects = np.array(pickle.loads((REPO / "out/train/real_cache.pkl").read_bytes())["defects"][f"D{d}"]) / 2 - 0.25  # binned px
    items.sort(key=lambda i: (i["bias"], i["name"]))
    T = []
    for k, it in enumerate(items):
        yx, F = J.find_marks(it["x"], it["prob"][::2, ::2])
        T.append(pd.DataFrame(np.c_[yx, F], columns=["y", "x", *J.FEATURES]).assign(image=k, bias=it["bias"]))
    t = pd.concat(T, ignore_index=True)
    dist = np.hypot(t.y.values[:, None] - defects[:, 0], t.x.values[:, None] - defects[:, 1])
    near = np.where(dist.min(1) < RADIUS, dist.argmin(1), -1)
    s = t.unet.values
    sure = t.assign(d=near)[(near >= 0) & (s > np.sort(s[near < 0])[::-1][4])].sort_values("unet").groupby(["image", "d"]).last().reset_index()
    far = np.full(len(t), np.inf)
    for (f, k), g in t[near >= 0].groupby(["image", near[near >= 0]]):
        q = sure[(sure.d == k) & (sure.image != f)]
        q = q.iloc[np.argsort(np.abs(q.image.values - f), kind="stable")[:10]]
        far[g.index] = np.hypot(g.y - q.y.median(), g.x - q.x.median())
    drawn = (near >= 0) & (far > PLACE) & (t.unet.values >= 0)
    t["defect"] = np.where(far <= PLACE, near, np.where(drawn, -2, -1))
    t["label"] = np.where((far <= PLACE) | drawn, -1, 0)
    best = pd.Series(far)[far <= PLACE].groupby([t.image[far <= PLACE], t.defect[far <= PLACE]]).idxmin()
    t.loc[best.values, "label"] = 1
    return t


def pairs(t):
    return J.Pairs(t[["y", "x"]].values, t.bias.values, t.image.values, np.exp(t.strength.values))


def fit(F, y):
    from sklearn.linear_model import LogisticRegression
    k = y >= 0
    m, s = F[k].mean(0), F[k].std(0)
    c = LogisticRegression(max_iter=5000).fit((F[k] - m) / s, y[k])
    return dict(mean=m.tolist(), sd=s.tolist(), coef=c.coef_[0].tolist(), intercept=float(c.intercept_[0]))


def held_out(t):
    """Own scores on the training images: held out by blocks of eight biases."""
    F, y = t[list(J.FEATURES)].values, t.label.values
    blk = (np.round(t.bias.values * 10).astype(int) + 20) // 8
    s = np.zeros(len(t))
    for b in np.unique(blk):
        s[blk == b] = J.own_logit(F[blk == b], fit(F[blk != b], y[blk != b]))
    return s


def learn(ts):
    """Settings from one or more data sets."""
    from sklearn.metrics import average_precision_score as ap
    F, y = np.concatenate([t[list(J.FEATURES)].values for t in ts]), np.concatenate([t.label.values for t in ts])
    q = fit(F, y)
    G = [pairs(t) for t in ts]
    s = [held_out(t) for t in ts]
    N = [g.table(t.label.values) for g, t in zip(G, ts)]
    psi = np.mean(N, 0)
    val = {(0, 0): np.mean([ap(t.label[t.label >= 0], v[t.label >= 0]) for t, v in zip(ts, s)])}
    for r in RS:
        for g in GS:
            v = [p.sample(u, psi, r, g) for p, u in zip(G, s)]
            val[r, g] = np.mean([ap(t.label[t.label >= 0], z[t.label >= 0]) for t, z in zip(ts, v)])
    r, g = max(val, key=val.get)
    q.update(features=list(J.FEATURES), psi=psi.round(3).tolist(), r=r, g=g)
    print(f"  own scores {val[0, 0]:.4f}, joint r {r} g {g}: {val[r, g]:.4f}")
    return q


def found(t, s, w=None):
    n = int(t.image.max()) + 1
    w = np.ones(n) if w is None else w
    im, df = t.image.values, t.defect.values
    h = pd.Series(s[df >= 0]).groupby([im[df >= 0], df[df >= 0]]).max()
    hw = w[h.index.get_level_values(0).values]
    o = np.argsort(-s[df == -1])
    fs, c = s[df == -1][o], np.cumsum(w[im[df == -1]][o])
    f = [float(hw[h.values > (fs[j] if j < len(fs) else -np.inf)].sum()) for j in (np.searchsorted(c, k, side="right") for k in FPS)]
    return f + [float(np.mean(f[1:]))]


def boot(t, a, b, n=1000):
    rng = np.random.default_rng(0)
    u, inv = np.unique(t.groupby("image").bias.first().round(3).values, return_inverse=True)
    D = [found(t, a, w)[-1] - found(t, b, w)[-1] for w in rng.multinomial(len(u), np.ones(len(u)) / len(u), size=n)[:, inv].astype(float)]
    return np.percentile(D, [2.5, 97.5])


def cmd_cross(a):
    rows = []
    Q = {tr: learn([table(tr, h) for h in ("bias", "frame")]) for tr in (1, 2)}  # one setting for both kinds of image
    for how in ("bias", "frame"):
        T = {d: table(d, how) for d in (1, 2)}
        for tr, te in ((1, 2), (2, 1)):
            t = T[te]
            print(f"{how}: learned on Dataset {tr}, tested on Dataset {te} ({t.image.nunique()} images, defects marked {(t.label == 1).sum()})")
            q = Q[tr]
            own = J.own_logit(t[list(J.FEATURES)].values, q)
            S = {"U-Net alone": t.unet.values, "own score": own, "joint": pairs(t).sample(own, np.array(q["psi"]), q["r"], q["g"])}
            for n, s in S.items():
                f = found(t, s)
                lo, hi = boot(t, s, S["U-Net alone"])
                lo2, hi2 = boot(t, s, own)
                at = s > J.CUT if n == "joint" else None
                e = "" if at is None else (f"  at the cut: {t[at & (t.defect >= 0)].groupby(['image', 'defect']).ngroups} found, {(at & (t.defect == -1)).sum()} false")
                rows.append(dict(images=how, test=f"D{te}", method=n, **{f"at{k}": v for k, v in zip(FPS, f)}, mean=f[-1], lo_unet=lo, hi_unet=hi, lo_own=lo2, hi_own=hi2))
                print(f"  {n:12s}" + " ".join(f"{v:4.0f}" for v in f[:-1]) + f"  mean {f[-1]:.1f}  vs U-Net [{lo:+.1f}, {hi:+.1f}]  vs own [{lo2:+.1f}, {hi2:+.1f}]" + e, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "program_cross.csv", index=False)


def cmd_save(a):
    """--train 1 or 2 with --out: settings from one data set, for the end-to-end test on the other."""
    q = learn([table(d, h) for d in a.train for h in ("bias", "frame")])
    q.update(learned_from=f"Datasets {' and '.join(map(str, a.train))}, per bias and per frame", px_nm=[pickle.loads((TMP / f"program_D{d}_bias.pkl").read_bytes())[0]["dx"] for d in (1, 2)])
    Path(a.out).write_text(json.dumps(q))
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["maps", "cross", "save"])
    p.add_argument("--train", type=int, nargs="+", default=[1, 2])
    p.add_argument("--out", default=str(J.SETTINGS))
    a = p.parse_args()
    {"maps": cmd_maps, "cross": cmd_cross, "save": cmd_save}[a.cmd](a)
