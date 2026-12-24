"""Ideas 1 and 6 of the crossover, on the colloids. The nets normalise their features over whatever they are shown
(GroupNorm): 64 x 64 px in training, but the whole 640 x 424 px frame in the video. The magnetogram nets got better, without
retraining, by predicting in overlapping tiles of the training size.

    python beyond_afm/crossover/tiles.py synth [--nets ...]    # 192 x 192 px synthetic frames with known particles, new seed
    python beyond_afm/crossover/tiles.py spacing               # the neighbour frames replaced by ones further away
    python beyond_afm/crossover/tiles.py gaps                  # after spacing: nets trained at mixed spacing against their twins
    python beyond_afm/crossover/tiles.py realgaps --nets varied_s0 varied_s1 yesno_s0 yesno_s1 --frames 24   # the same question on the real video
    python beyond_afm/crossover/tiles.py video [--nets ...]    # the real video: tracks and diffusion

whole       one pass over the frame (as the video was run)
tiles       overlapping 64 x 64 px tiles, half a tile apart, logits blended with a triangular window; input scaled per frame
own tiles   the same, each tile's input scaled by its own median and noise, as the training tiles were
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "archstudy")]
import common as A  # noqa: E402
from archstudy import merge_points  # noqa: E402
from strength import OUT, TMP  # noqa: E402

COL = HERE.parent / "colloids"
BIG = 192


def colloid(name):
    """A module of beyond_afm/colloids (their `common` clashes with archstudy's)."""
    keep = sys.modules.get("common")
    out = {}
    for m in ("common", name):
        s = importlib.util.spec_from_file_location(f"colloid_{m}", COL / f"{m}.py")
        out[m] = importlib.util.module_from_spec(s)
        if m == "common":
            sys.modules["common"] = out[m]
        s.loader.exec_module(out[m])
    sys.modules["common"] = keep
    return out[name]


class Wide:
    """A random generator whose Poisson counts (particles, blurs) grow with the frame's area."""

    def __init__(self, seed):
        self.r = np.random.default_rng(seed)

    def __getattr__(self, k):
        return getattr(self.r, k)

    def poisson(self, lam):
        return self.r.poisson(np.asarray(lam) * (BIG / 64) ** 2)


def big_frames(n, seed=77, step=1.0):
    """n frames of 192 x 192 native px (net grid, unscaled): (n, 3, 384, 384), and the particles. step: how much further
    the particles move between the three frames than in training."""
    f = TMP / f"colloid_big_{n}_{seed}_{step:g}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return z["X"], list(z["meta"])
    ms = colloid("make_synthetic")
    ms.TILE = BIG
    v = ms.load_frames()
    bg = ndimage.gaussian_filter(np.median(255 - v, 0), 5)
    bg = (bg - np.median(bg)).astype(np.float32)
    X, M = [], []
    for i in range(n):
        rng = Wide([seed, i])
        if step != 1:
            u = rng.r.uniform
            rng.uniform = lambda a=0.0, b=1.0, size=None: u(a, b, size) * (step if (a, b) == (0.3, 0.9) else 1)
        fr, _, meta, _ = ms.make_one(bg, rng)
        X.append(np.stack(fr))
        M.append(meta)
    X = np.stack(X).astype(np.float32)
    TMP.mkdir(parents=True, exist_ok=True)
    np.savez(f, X=X, meta=np.array(M, dtype=object))
    return X, M


def _varied_shard(job):
    k, n = job
    ms = colloid("make_synthetic")
    v = ms.load_frames()
    bg = ndimage.gaussian_filter(np.median(255 - v, 0), 5)
    bg = (bg - np.median(bg)).astype(np.float32)
    X, M = [], []

    class R:
        def __init__(self, r, step):
            self.r, self.step = r, step

        def __getattr__(self, q):
            return getattr(self.r, q)

        def uniform(self, a=0.0, b=1.0, size=None):
            return self.r.uniform(a, b, size) * (self.step if (a, b) == (0.3, 0.9) else 1)
    for i in range(n):
        r = np.random.default_rng([770, k, i])
        fr, _, meta, _ = ms.make_one(bg, R(r, np.exp(r.uniform(0, np.log(2.83)))))
        X.append(np.stack(fr))
        M.append(np.array([(s["y"], s["x"], s["depth"]) for s in meta["spots"]], np.float32).reshape(-1, 3))
    return scaled(np.stack(X).astype(np.float32)).astype(np.float16), M


def varied_tiles(n=2000):
    """Idea 6, training side: n tiles as the colloid generator makes them, but the particles' steps between frames are 1 to 2.83
    times longer (log-uniform per tile), as if the neighbour frames were 1 to 8 frames away."""
    f = TMP / f"colloid_varied_{n}.npz"
    if not f.exists():
        X, M = zip(*(_varied_shard((k, 250)) for k in range(n // 250)))
        np.savez(f, X=np.concatenate(X), M=np.array([m for q in M for m in q] + [None], dtype=object))
    z = np.load(f, allow_pickle=True)
    return z["X"], list(z["M"])[:-1]


def scaled(x):
    """prepare() of unet/data.py without the binning, over the last two axes."""
    from data import robust_std
    out = np.empty_like(x)
    for k in np.ndindex(x.shape[:-2]):
        q = x[k] - np.median(x[k])
        out[k] = q / (robust_std(q - ndimage.gaussian_filter(q, 1.0)) or 1.0)
    return out


def net_maps(net, X, batch=32):
    """archstudy.heat_maps (4 flips) in bfloat16."""
    import torch
    net.eval()
    out = []
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch]))
            z = sum(net(xb.flip(d) if d else xb).float().flip(d) if d else net(xb).float() for d in ((), (-1,), (-2,), (-1, -2))) / 4
            out.append(z[:, 0].numpy())
    return np.concatenate(out)


def predict(net, x, how, T=128):
    """x: (3, H, W) unscaled net grid -> logit map."""
    H, W = x.shape[1:]
    if how == "whole":
        ph, pw = -H % 16, -W % 16
        return net_maps(net, np.pad(scaled(x), ((0, 0), (0, ph), (0, pw)), mode="reflect")[None])[0, :H, :W]
    s = T // 2
    ys, xs = (sorted({*range(0, n - T, s), n - T}) for n in (H, W))
    z = scaled(x) if how == "tiles" else x
    B = np.stack([z[:, a:a + T, b:b + T] for a in ys for b in xs])
    P = net_maps(net, scaled(B) if how == "own tiles" else B)
    w = 1 - np.abs(np.arange(T) - (T - 1) / 2) / (T / 2)
    w = np.outer(w, w) + 1e-6
    S, N = np.zeros((H, W)), np.zeros((H, W))
    for p, (a, b) in zip(P, ((a, b) for a in ys for b in xs)):
        S[a:a + T, b:b + T] += p * w
        N[a:a + T, b:b + T] += w
    return (S / N).astype(np.float32)


def points(m, f, floor):
    pk = (m == ndimage.maximum_filter(m, 3)) & (m > floor)
    y, x = np.nonzero(pk)
    yy, xx = A.subpixel(m, y, x)
    g = (BIG - 1) / (2 * BIG - 1) if m.shape[0] == 2 * BIG else 0.5  # colloids were enlarged with aligned corners
    return pd.DataFrame(dict(frame=f, y=yy * g, x=xx * g, score=m[y, x]))


def nets(names):
    from model import load_model
    D = A.out_dir("colloids")
    out = {}
    for n in names:
        out[n] = load_model(D / f"heat_{n}.pt" if n == "heat8" else OUT / f"net_colloids_{n}.pt")[0]
    return out


def recall(det, meta, fps=(1.0, 0.5, 0.25, 0.1)):
    """Per frame counts at every cut, so that frames can be resampled. -> function(weights) -> recall at each false rate."""
    from evaluate import match
    D = A.DOMAINS["colloids"]
    R, G = [], []
    for i in range(len(meta)):
        r, g = match(det[det.frame == i].assign(frame=0), [meta[i]], "score", BIG, D["edge"], D["r_match"])
        r, g = np.asarray(r, float), np.asarray(g, float)
        R.append(np.c_[r[:, :2], np.full(len(r), i)])
        G.append(np.c_[g[:, :2], np.full(len(g), i)])
    R, G = np.concatenate(R), np.concatenate(G)
    return R, G


def cmd_synth(a):
    import torch
    torch.set_num_threads(a.threads)
    X, meta = big_frames(a.n)
    rows = []
    for n, net in nets(a.nets).items():
        floor = 0.3 if n.startswith("strength") else -4.0
        for how in ("whole", "tiles", "own tiles"):
            det = pd.concat([points(predict(net, x, how), i, floor) for i, x in enumerate(X)], ignore_index=True)
            det.to_pickle(TMP / f"synth_{n}_{how.replace(' ', '')}.pkl")
            rows.append((n, how, det))
            print(n, how, len(det), flush=True)
    score_table(rows, meta, OUT / f"tiles_synth{a.tag}.csv")


def curve_at(R, G, w, area):
    """R rows (score, hit, frame), G rows (depth, best score, frame) -> recall at 1, 0.5, 0.25, 0.1 false per 64 x 64 px."""
    o = np.argsort(-R[:, 0])
    s, h, wf = R[o, 0], R[o, 1], w[R[o, 2].astype(int)]
    fp = np.cumsum(wf * (h == 0)) / (w.sum() * area)
    gw = w[G[:, 2].astype(int)]
    out = []
    for b in (1.0, 0.5, 0.25, 0.1):
        j = np.searchsorted(fp, b, side="right")
        cut = s[j] if j < len(s) else -np.inf
        out.append((gw * (G[:, 1] > cut)).sum() / gw.sum())
    return np.array(out)


def score_table(rows, meta, f, n_boot=1000):
    area = (BIG / 64) ** 2
    rng = np.random.default_rng(0)
    W = rng.multinomial(len(meta), np.ones(len(meta)) / len(meta), size=n_boot).astype(float)
    got, base = [], {}
    for n, how, det in rows:
        R, G = recall(det, meta)
        c = curve_at(R, G, np.ones(len(meta)), area)
        b = np.stack([curve_at(R, G, w, area) for w in W])
        base.setdefault(n, b)
        lo, hi = np.percentile(b - base[n], [2.5, 97.5], axis=0)
        got.append(dict(net=n, how=how, **{f"r{k}": v for k, v in zip((1, .5, .25, .1), c)}, **{f"lo{k}": v for k, v in zip((1, .5, .25, .1), lo)},
                        **{f"hi{k}": v for k, v in zip((1, .5, .25, .1), hi)}))
        print(f"{n:12s} {how:10s} " + " ".join(f"{v:.3f}" for v in c) + "   against the first row: " +
              " ".join(f"[{p:+.3f}, {q:+.3f}]" for p, q in zip(lo, hi)), flush=True)
    pd.DataFrame(got).to_csv(f, index=False)


def cmd_spacing(a):
    """Idea 6. Synthetic: the particles take larger steps. The nets learned from steps of 0.3 to 0.9 px a frame."""
    import torch
    torch.set_num_threads(a.threads)
    rows = []
    for step in a.steps:  # Brownian steps grow with the square root of the spacing: 1, 2, 4, 8 frames
        X, meta = big_frames(a.n, step=step)
        for n, net in nets(a.nets).items():
            floor = 0.3 if n.startswith("strength") else -4.0
            det = pd.concat([points(predict(net, x, "own tiles"), i, floor) for i, x in enumerate(X)], ignore_index=True)
            runs = [(f"{step ** 2:.0f} frames apart", det)]
            if step == 1:  # the same for every spacing
                runs.append(("centre frame three times", pd.concat([points(predict(net, x[[1, 1, 1]], "own tiles"), i, floor) for i, x in enumerate(X)],
                                                                   ignore_index=True)))
            for how, d in runs:
                R, G = recall(d, meta)
                np.savez(TMP / f"rg_{n}_{'still' if 'three' in how else round(step ** 2)}.npz", R=R, G=G)
                c = curve_at(R, G, np.ones(len(meta)), (BIG / 64) ** 2)
                rows.append(dict(net=n, spacing=round(step ** 2), how=how, r1=c[0], r05=c[1], r025=c[2], r01=c[3]))
                print(n, how, step, np.round(c, 3), flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"spacing_synth{a.tag}.csv", index=False)


def cmd_gaps(a):
    """Two nets' recall differences with intervals, runs averaged, from what `spacing` left in TMP: mixed-spacing training against the twin."""
    rng = np.random.default_rng(0)
    area, rows = (BIG / 64) ** 2, []
    W = np.vstack([np.ones(a.n), rng.multinomial(a.n, np.ones(a.n) / a.n, size=1000)]).astype(float)
    for gap in (1, 2, 4, 8, "still"):
        C = {}
        for m in ("varied", "yesno"):
            runs = []
            for s in (0, 1):
                z = np.load(TMP / f"rg_{m}_s{s}_{gap}.npz")
                R, G = z["R"], z["G"]
                R = R[np.argsort(-R[:, 0])]
                far = np.searchsorted(np.cumsum(R[:, 1] == 0), 4 * a.n * area)  # marks beyond 4 false per tile never set a cut
                R = R[:far]
                runs.append([curve_at(R, G, w, area) for w in W])
            C[m] = np.mean(runs, 0)
        D = C["varied"] - C["yesno"]
        lo, hi = np.percentile(D[1:], [2.5, 97.5], axis=0)
        for k, b in enumerate((1.0, 0.5, 0.25, 0.1)):
            rows.append(dict(gap=gap, false=b, varied=C["varied"][0, k], yesno=C["yesno"][0, k], diff=D[0, k], lo=lo[k], hi=hi[k]))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "spacing_gaps.csv", index=False)
    print(t.round(3).to_string())


def cmd_realgaps(a):
    """The real video, neighbour frames 1 to 8 frames away. No truth: the reference is the peaks that the four nets' mean map (two trained at
    mixed spacing, two twins) shows with the frames next door, and a net is asked for as many marks as the reference holds. Printed: the share
    of the reference it finds (within 2 px). `--frames` frames spread over the video; `--nets` makes the maps (parts can run side by side)."""
    import torch
    from scipy.spatial import cKDTree
    torch.set_num_threads(a.threads)
    colc = colloid("common")
    F = colc.load_frames()
    ts = np.linspace(16, len(F) - 17, a.frames).round().astype(int)
    gaps, names = (1, 2, 4, 8, 0), ("varied_s0", "varied_s1", "yesno_s0", "yesno_s1")
    D = {}
    for n, net in nets(a.nets).items():
        f = TMP / f"realgaps_{n}.npz"
        if not f.exists():
            np.savez(f, maps=np.stack([np.stack([predict(net, np.stack([colc.to_net(255 - F[t + k * g]) for k in (-1, 0, 1)]), "whole") for g in gaps])
                                       for t in ts]).astype(np.float16))
        print(n, "maps ready", flush=True)
    if not all((TMP / f"realgaps_{n}.npz").exists() for n in names):
        return
    M = {n: np.load(TMP / f"realgaps_{n}.npz")["maps"].astype(np.float32) for n in names}
    ref = [merge_points(points(np.mean([M[n][i, 0] for n in names], 0), 0, 0.0), 3) for i in range(len(ts))]
    hit = {}
    for n in names:
        for j, g in enumerate(gaps):
            d = merge_points(pd.concat([points(M[n][i, j], i, -6.0) for i in range(len(ts))], ignore_index=True), 3)
            d = d.nlargest(sum(map(len, ref)), "score")
            h = []
            for i, r in enumerate(ref):
                q = d[d.frame == i]
                h.append((cKDTree(q[["y", "x"]]).query(r[["y", "x"]])[0] < 2).sum() if len(q) else 0)
            hit[n, g] = np.array(h, float)
    N = np.array([len(r) for r in ref], float)
    W = np.vstack([np.ones(len(ts)), np.random.default_rng(0).multinomial(len(ts), np.ones(len(ts)) / len(ts), size=1000)])
    rows = []
    for g in gaps:
        c = {m: (W @ (hit[f"{m}_s0", g] + hit[f"{m}_s1", g])) / 2 / (W @ N) for m in ("varied", "yesno")}
        d = c["varied"] - c["yesno"]
        rows.append(dict(gap=g or "centre frame three times", varied=c["varied"][0], yesno=c["yesno"][0], diff=d[0], lo=np.percentile(d[1:], 2.5), hi=np.percentile(d[1:], 97.5)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "spacing_real.csv", index=False)
    print(f"{len(ts)} frames, {N.sum():.0f} reference marks\n" + t.round(3).to_string())


def cmd_video(a):
    """The real video. Every net and mode at its own cut: 0.25 false per 64 x 64 px on the synthetic frames (tiles.py synth)."""
    import torch
    torch.set_num_threads(a.threads)
    colc, rv = colloid("common"), None
    keep = sys.modules["common"]
    sys.modules["common"] = colc
    s = importlib.util.spec_from_file_location("run_video", COL / "run_video.py")
    rv = importlib.util.module_from_spec(s)
    s.loader.exec_module(rv)
    sys.modules["common"] = keep
    from colloid_video import hysteresis
    F = np.stack([colc.to_net(255 - f) for f in colc.load_frames()[:a.frames]])
    _, meta = big_frames(a.n)
    rows = []
    for n, net in nets(a.nets).items():
        strong = n.startswith("strength")
        for how in ("whole", "own tiles"):
            R, G = recall(pd.read_pickle(TMP / f"synth_{n}_{how.replace(' ', '')}.pkl"), meta)
            fs = np.sort(R[R[:, 1] == 0, 0])[::-1]
            area = len(meta) * (BIG / 64) ** 2
            hi, lo = fs[int(0.25 * area)], fs[min(int(2 * area), len(fs) - 1)]
            f = TMP / f"video_{n}_{how.replace(' ', '')}.pkl"
            if not f.exists():
                T = len(F)
                pd.concat([points(predict(net, F[[max(t - 1, 0), t, min(t + 1, T - 1)]], how), t, 0.3 if strong else -4.0)
                           for t in range(T)], ignore_index=True).to_pickle(f)
            d = pd.read_pickle(f)
            for name, q in (("strict", d[d.score > hi]), ("hysteresis", hysteresis(merge_points(d[d.score > lo].reset_index(drop=True), 3), hi, "score"))):
                r, _, _ = rv.track(q, f"{n}, {how}, {name}")
                rows.append(r)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"video{a.tag}.csv", index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["synth", "spacing", "gaps", "realgaps", "video"])
    p.add_argument("--nets", nargs="+", default=["heat8"])
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--steps", type=float, nargs="+", default=[1.0, 1.41, 2.0, 2.83], help="spacing: how much further the particles move")
    p.add_argument("--tag", default="")
    a = p.parse_args(argv)
    {"synth": cmd_synth, "spacing": cmd_spacing, "gaps": cmd_gaps, "realgaps": cmd_realgaps, "video": cmd_video}[a.cmd](a)


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
