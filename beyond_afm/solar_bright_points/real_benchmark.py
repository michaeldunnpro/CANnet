"""Real-data benchmark: do the detections land on magnetic flux? (Hinode, 1 March 2007, 10 UT)

    python beyond_afm/solar_bright_points/real_benchmark.py \
        --net "Gaussian paste=out/beyond_afm/solar_real/unet/weights.pt:out/beyond_afm/solar_real/clf/clf_cnn8.pt" ...

Magnetic bright points are compact G-band brightenings on strong magnetic flux. Every detector sees
only the G-band frames (t - 1 min, t, t + 1 min for the nets); the truth comes from the Fe I 6302
Stokes V map taken ~8 s from each G-band frame (magnetograms.py). The main training hours have
Na I D1 maps instead; only the optional 27 Feb hour (magnetic_sets.py / magnetic_rescore.py) is Fe I 6302.

Scored area: quiet Sun (sunspot and its margin left out) that the narrower V map covers, ~27 % of
each frame. Every detector ranks its detections (LoG response, top-hat brightness, U-Net peak or
classifier score) and gives its k best per frame, k = 10 ... 200, so all are compared at the same count:

- precision: share of detections with |V| >= T within 2 px (V is smoother than G band);
- recall: share of reference bright points found within 3 px. Reference = every compact G-band
  brightening (white top-hat > 60, <= 80 px, the rule real_backgrounds.py uses) whose |V| >= T.

T is in units of the V noise (magnetograms.py); 10 is the default, 5 and 20 are also written.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "prototype"), str(HERE.parent), str(HERE)]
from proto import log_detect, to_grid  # noqa: E402
from real_backgrounds import DATA, DT_TARGET, G_TOPHAT, MAX_AREA, load_set  # noqa: E402

OUT = REPO / "out" / "beyond_afm" / "solar_real" / "benchmark"
K = [10, 20, 30, 50, 75, 100, 150, 200]
TS = [5.0, 10.0, 20.0]
UP = 2
R_MATCH = 3.0
DISK = np.hypot(*np.mgrid[-3:4, -3:4]) <= 3


def tophat(g):
    return g - ndimage.grey_opening(g, footprint=DISK)


def load(role="test", x_range=(0.0, 1.0)):
    G, _, qm, times, _ = load_set(role, with_shifts=True)
    W = qm.shape[1]
    qm = qm.copy()
    qm[:, :int(x_range[0] * W)] = False
    qm[:, int(x_range[1] * W):] = False
    V = np.abs(np.load(DATA / role / "v_on_g.npz")["v"].astype(np.float32))
    k = max(1, int(round(DT_TARGET / np.median(np.diff(times)))))
    frames = list(range(k, len(G) - k))
    masks = {t: ndimage.binary_erosion(qm & np.isfinite(V[t]), iterations=8) for t in frames}
    vmax = {t: ndimage.grey_dilation(np.nan_to_num(V[t]), footprint=np.hypot(*np.mgrid[-2:3, -2:3]) <= 2) for t in frames}
    return G, k, frames, masks, vmax


def reference(G, frames, masks, vmax, T):
    """Compact G-band brightenings on |V| >= T: frame -> (n, 2) centroids."""
    ref = {}
    for t in frames:
        th = tophat(G[t])
        comp, n = ndimage.label(th > G_TOPHAT)
        ids = np.arange(1, n + 1)
        area = ndimage.sum(np.ones_like(th), comp, ids)
        vm = ndimage.maximum(vmax[t], comp, ids)
        com = np.array(ndimage.center_of_mass(th, comp, ids)).reshape(-1, 2)
        keep = (area <= MAX_AREA) & (vm >= T)
        c = com[keep]
        inside = masks[t][np.clip(c[:, 0].round().astype(int), 0, G[t].shape[0] - 1),
                          np.clip(c[:, 1].round().astype(int), 0, G[t].shape[1] - 1)] if len(c) else np.zeros(0, bool)
        ref[t] = c[inside]
    return ref


# ---------------------------------------------------------------- detectors: frame -> (n, 3) y, x, score
def det_log(G, frames, k, sigma, top=False):
    out = {}
    for t in frames:
        if not top:
            out[t] = log_detect(G[t], sigma)
            continue
        q = []
        for r in range(0, G[t].shape[0] - 63, 64):
            for c in range(0, G[t].shape[1] - 63, 64):
                d = log_detect(G[t][r:r + 64, c:c + 64], sigma)
                if len(d):
                    d[:, 2] /= np.percentile(d[:, 2], 90) + 1e-9
                    d[:, 0] += r
                    d[:, 1] += c
                    q.append(d)
        out[t] = np.concatenate(q)
    return out


def det_tophat(G, frames, k):
    out = {}
    for t in frames:
        th = ndimage.gaussian_filter(tophat(G[t]), 0.7)
        pk = (th == ndimage.maximum_filter(th, 5)) & (th > 0)
        y, x = np.nonzero(pk)
        out[t] = np.c_[y, x, th[y, x]]
    return out


def det_random(G, frames, k, masks, lanes=False):
    rng = np.random.default_rng(0)
    out = {}
    for t in frames:
        m = masks[t]
        if lanes:
            m = m & (ndimage.gaussian_filter(G[t], 1.0) < ndimage.gaussian_filter(G[t], 6.0) - 30)
        y, x = np.nonzero(m)
        i = rng.choice(len(y), 400, replace=False)
        out[t] = np.c_[y[i], x[i], rng.random(400)]
    return out


def det_unet(G, frames, k, core, clf_path=None, seed_thr=0.2, box=None):
    """U-Net regions (seed seed_thr) ranked by peak probability, or by the classifier's score.
    box = (r0, r1, c0, c1): run only on that part of the frames (the scored area plus a margin)."""
    import torch
    from evaluate import load_clf, load_net, predict, prepare, unet_points
    net, _ = load_net(core, 0)
    clf = load_clf(clf_path)[0] if clf_path else None
    r0, r1, c0, c1 = box or (0, G[0].shape[0], 0, G[0].shape[1])
    out = {}
    for t in frames:
        X = np.stack([prepare(to_grid(G[q][r0:r1, c0:c1], UP), 1) for q in (t - k, t, t + k)])[None].astype(np.float32)
        with torch.no_grad():
            P = predict(net, X, batch=1)
        d = unet_points(X, P, UP, seed_thr, clf)
        s = d.p_clf.values if clf is not None else d.p_unet.values
        out[t] = np.c_[d.y.values + r0, d.x.values + c0, s]
    return out


def scored_box(masks, margin=48):
    m = np.any(np.stack(list(masks.values())), axis=0)
    r, c = np.nonzero(m)
    H, W = m.shape
    q = lambda v: int(v) // 16 * 16  # noqa: E731  (the U-Net wants sizes divisible by 16)
    r0, c0 = max(0, q(r.min() - margin)), max(0, q(c.min() - margin))
    r1, c1 = min(H, r0 + q(r.max() + margin - r0 + 15)), min(W, c0 + q(c.max() + margin - c0 + 15))
    return r0, r1, c0, c1


# ---------------------------------------------------------------- scoring
def score(dets, frames, masks, vmax, refs):
    rows = []
    sel = {}
    for t in frames:
        d = dets[t]
        if not len(d):
            sel[t] = d
            continue
        yi, xi = d[:, 0].round().astype(int), d[:, 1].round().astype(int)
        ok = (yi >= 0) & (yi < masks[t].shape[0]) & (xi >= 0) & (xi < masks[t].shape[1])
        d, yi, xi = d[ok], yi[ok], xi[ok]
        d = d[masks[t][yi, xi]]
        sel[t] = d[np.argsort(-d[:, 2])]
    from scipy.spatial import cKDTree
    for kk in K:
        for T, ref in refs.items():
            hit, n, found, nref = 0, 0, 0, 0
            for t in frames:
                d = sel[t][:kk]
                if len(d):
                    hit += int((vmax[t][d[:, 0].round().astype(int), d[:, 1].round().astype(int)] >= T).sum())
                    n += len(d)
                r = ref[t]
                nref += len(r)
                if len(r) and len(d):
                    found += int((cKDTree(d[:, :2]).query(r)[0] <= R_MATCH).sum())
            rows.append(dict(k=kk, T=T, n_per_frame=n / len(frames), precision=hit / max(n, 1),
                             recall=found / max(nref, 1), ref_per_frame=nref / len(frames)))
    return pd.DataFrame(rows)


def figure(df, T, path, title="Hinode 2007-03-01 10 UT"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df[df["T"] == T]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, g in d.groupby("method", sort=False):
        kw = dict(lw=2.2) if not name.startswith(("LoG", "top-hat", "random")) else dict(lw=1, ls="--")
        if name.startswith("random"):
            kw = dict(lw=1, ls=":", color="grey")
        ax[0].plot(g.n_per_frame, g.precision, marker="o", ms=3, label=name, **kw)
        ax[1].plot(g.n_per_frame, g.recall, marker="o", ms=3, label=name, **kw)
    ax[0].set(xlabel="detections per frame (scored area)", ylabel=f"share on |V| >= {T:g} sigma", title="precision")
    ax[1].set(xlabel="detections per frame (scored area)", ylabel="share of reference bright points found",
              title=f"recall ({d.ref_per_frame.iloc[0]:.0f} reference points per frame)")
    ax[1].legend(fontsize=7, loc="lower right")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(f"{title}: G-band detections vs the Stokes V map")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--net", action="append", default=[], help="name=weights.pt[:clf.pt]")
    p.add_argument("--seed-thr", type=float, default=0.2)
    p.add_argument("--out", default=None, help="default out/beyond_afm/solar_real/benchmark[_<role>]")
    p.add_argument("--role", default="test", help="test (1 March, Fe I 6302), test2 (2 March, Fe I 6302) or clf (2007-09-10 13 UT, Na I D1)")
    p.add_argument("--x-range", type=float, nargs=2, default=(0.0, 1.0),
                   help="share of the frame width scored (clf: 0.5 1, the half no U-Net saw)")
    p.add_argument("--no-classical", action="store_true", help="only the nets (classical rows are cached)")
    a = p.parse_args(argv)
    out = Path(a.out or (str(OUT) + ("" if a.role == "test" else f"_{a.role}")))
    out.mkdir(parents=True, exist_ok=True)
    G, k, frames, masks, vmax = load(a.role, tuple(a.x_range))
    refs = {T: reference(G, frames, masks, vmax, T) for T in TS}
    print(f"{len(frames)} frames, scored area {np.mean([m.mean() for m in masks.values()]):.2f} of a frame; reference "
          + ", ".join(f"T={T:g}: {np.mean([len(r) for r in refs[T].values()]):.0f}/frame" for T in TS), flush=True)
    res = []
    cache = out / "classical.csv"
    if not a.no_classical or not cache.exists():
        dets = {"random quiet points": det_random(G, frames, k, masks),
                "random lane points": det_random(G, frames, k, masks, lanes=True),
                "top-hat brightness": det_tophat(G, frames, k)}
        for s in (1.0, 1.5, 2.0):
            dets[f"LoG sigma {s:g}"] = det_log(G, frames, k, s)
            dets[f"LoG sigma {s:g} /top"] = det_log(G, frames, k, s, top=True)
        cl = pd.concat([score(d, frames, masks, vmax, refs).assign(method=n) for n, d in dets.items()])
        cl.to_csv(cache, index=False)
    res.append(pd.read_csv(cache))
    for spec in a.net:
        name, rest = spec.split("=", 1)
        core, _, clf = rest.partition(":")
        print(f"  {name}", flush=True)
        dets = det_unet(G, frames, k, REPO / core, (REPO / clf) if clf else None, a.seed_thr, scored_box(masks))
        s = score(dets, frames, masks, vmax, refs).assign(method=name)
        s.to_csv(out / f"net_{name.replace(' ', '_').replace('/', '_')}.csv", index=False)
        res.append(s)
    for f in sorted(out.glob("net_*.csv")):  # earlier nets stay in the table and figure
        if not any(f.name == f"net_{s.split('=')[0].replace(' ', '_').replace('/', '_')}.csv" for s in a.net):
            res.append(pd.read_csv(f))
    df = pd.concat(res, ignore_index=True)
    df.to_csv(out / "benchmark.csv", index=False)
    for T in TS:
        figure(df, T, out / f"benchmark_T{T:g}.png", f"Hinode, role {a.role}")
    pd.set_option("display.width", 220)
    for T in TS:
        d = df[(df["T"] == T) & df.k.isin([30, 75, 150])]
        print(f"\nT = {T:g}")
        print(d.pivot_table(index="method", columns="k", values=["precision", "recall"], sort=False).round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
