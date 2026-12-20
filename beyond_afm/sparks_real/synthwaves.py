"""Synthetic calcium waves pasted into real wave-free training movies (round 7, 2026-12-20).

The 43 movies hold 37 waves, so the wave decider, its cut and its merges learn from about 30 examples.
On the Sun, training on real backgrounds with synthetic bright points pasted in worked; this is the same
recipe for waves. A travelling front with the measured speeds, extents and amplitudes of the real waves
(synthwaves.py stats; out/.../synthwaves/wavestats.csv) is added to the raw movie as a rise over each
pixel's resting level F0, with shot noise at the movie's own gain, then the movie goes through the
whole candidate pipeline (z-score, DoG marks, the fold CNN that never saw the source movie, basins,
cores, propagation, pairs, F0 features). Each synthetic movie is named <source>w and belongs to its
source movie's folds: it trains only where the source is a training movie and is never scored.

Model of one wave (parameters drawn per wave, from the real waves' ranges):
  arrival   t_a(y, x) = t0 + |(x, y) - (x0, y0)| / v, one-way or both ways along the cell, up to Lx px
  rise      dF/F0 = A * fade * (1 - exp(-tau / tr)) * exp(-tau / td) / peak, tau = t - t_a > 0;
            A set so the wave's median smoothed z-score inside its mask matches the real waves' (p50 1.3)
  fade      the last quarter of the run fades out; the cell mask (F0 above its 10th percentile) bounds it
  label     wave where dF/F0 >= 0.2 of the local amplitude and no real event is labelled there

    python beyond_afm/sparks_real/synthwaves.py stats
    python beyond_afm/sparks_real/synthwaves.py make --jobs 2
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import events as ev  # noqa: E402
import pipeline as pl  # noqa: E402
from common import ALL, OUT, TEST, TRAIN, VAL, load, zscore  # noqa: E402

SW = OUT / "synthwaves"
SYN = {}  # synthetic sid -> (F, cls, ev, Z) held in memory by the process that builds it


def wave_free():
    import tifffile
    return [s for s in ALL if s not in TEST and not (tifffile.imread(common.DATA / f"{s}_class_label.tif") == 2).any()]


def synth_ids():
    """Synthetic movies that have been built (events/<sid>.npz with the site features)."""
    return sorted(p.stem for p in ev.EV.glob("*w.npz") if (ev.EV / f"{p.stem}_site.npy").exists())


def source(sid):
    return sid[:-1]


def cmd_stats(a):
    """Size, speed and amplitude of every labelled wave."""
    import pandas as pd
    rows = []
    for sid in ALL:
        F, cls, evl = load(sid)
        if not (cls == 2).any():
            continue
        T, H, W = F.shape
        F0 = np.percentile(F[::4], 30, axis=0)
        for i in np.unique(evl[cls == 2]):
            m = (evl == i) & (cls == 2)
            if m.sum() < 50:
                continue
            t, y, x = np.nonzero(m)
            arr = np.full((H, W), np.inf)
            np.minimum.at(arr, (y, x), t)
            yy, xx = np.nonzero(np.isfinite(arr))
            at = arr[yy, xx]
            P = np.c_[yy, xx] - [yy.mean(), xx.mean()]
            d = P @ np.linalg.svd(P, full_matrices=False)[2][0]
            A = np.c_[d, np.ones_like(d)]
            coef = np.linalg.lstsq(A, at, rcond=None)[0]
            r2 = 1 - np.var(at - A @ coef) / max(np.var(at), 1e-9)
            dff = F[m] / F0[y, x] - 1
            pdur = np.bincount(y * W + x, minlength=H * W)[yy * W + xx]
            rows.append(dict(sid=sid, eid=int(i), dur=int(np.ptp(t) + 1), yext=int(np.ptp(yy) + 1), xext=int(np.ptp(xx) + 1),
                             speed=abs(1 / coef[0]) if abs(coef[0]) > 1e-6 else np.inf, r2=r2,
                             dff50=float(np.percentile(dff, 50)), dff90=float(np.percentile(dff, 90)), pix_dur=float(np.median(pdur))))
    d = pd.DataFrame(rows)
    SW.mkdir(parents=True, exist_ok=True)
    d.to_csv(SW / "wavestats.csv", index=False)
    print(d.describe().round(3).to_string())


def shot_gain(F, F0):
    """Variance of F around its baseline per unit F0 (shot noise ~ gain * F0), robust to events."""
    R = F[::2] - F0[None]
    R = R - np.median(R, axis=0)[None]
    var = (1.4826 * np.median(np.abs(R), axis=0)) ** 2  # robust (MAD) noise variance, events ignored
    ok = F0 > np.percentile(F0, 20)
    return float(np.median(var[ok] / np.maximum(F0[ok], 1e-3)))


S_TARGET = (np.log(1.3), 0.39)  # median smoothed Z inside real wave masks: p10 0.87, p50 1.29, p90 2.36


def paste(F, cls, evl, rng, n_waves, S0=None):
    """Adds n_waves synthetic waves to copies of F, cls, ev. Each wave's amplitude is set so that the
    median of the smoothed z-scored movie inside its mask matches a draw from the real waves'
    (S0 = the source movie's smoothed Z; one calibration pass with unit amplitude). -> F, cls, ev, waves."""
    F, cls, evl = F.copy(), cls.copy(), evl.copy()
    T, H, W = F.shape
    F0 = ndimage.gaussian_filter(np.percentile(F[::4], 30, axis=0), 1)
    cell = (F0 > np.percentile(F0, 10)).astype(np.float32)
    g = shot_gain(F, F0)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    nid = int(evl.max()) + 1
    waves, busy, shapes = [], [], []
    for _ in range(n_waves):
        for _try in range(50):
            v = float(np.clip(np.exp(rng.normal(np.log(1.9), 0.4)), 0.7, 4.0))  # px per frame
            Lx = float(rng.uniform(60, 320))
            both = bool(rng.random() < 0.5)
            x0 = float(rng.uniform(0, W)) if both else float(rng.choice([rng.uniform(0, W / 3), rng.uniform(2 * W / 3, W)]))
            sgn = 1.0 if x0 < W / 2 else -1.0
            y0 = float(rng.uniform(8, H - 8))
            tr, td = float(rng.uniform(5, 15)), float(rng.uniform(15, 45))
            span = Lx / v + 4 * td + tr
            if span > T - 30:
                continue
            t0 = float(rng.uniform(10, T - span - 10))
            if all(t0 > b + 20 or t0 + span < a - 20 for a, b in busy):
                break
        else:
            break
        busy.append((t0, t0 + span))
        dist = np.hypot(xx - x0, yy - y0)
        if not both:
            dist = np.where((xx - x0) * sgn >= -abs(yy - y0), dist, np.inf)
        fade = np.clip((Lx - dist) / (0.25 * Lx), 0, 1) * cell
        amp = fade * (1 + 0.15 * ndimage.gaussian_filter(rng.normal(size=(H, W)), 4) / 0.1).clip(0.5, 1.5)
        ta = t0 + dist / v
        tpk = tr * np.log1p(td / tr)
        hmax = (1 - np.exp(-tpk / tr)) * np.exp(-tpk / td)
        a0, a1 = int(t0), min(T, int(np.ceil(t0 + span)))
        tau = np.arange(a0, a1, dtype=np.float32)[:, None, None] - ta[None]
        h = np.where(tau > 0, (1 - np.exp(-np.maximum(tau, 0) / tr)) * np.exp(-np.maximum(tau, 0) / td) / hmax, 0)
        dff = (amp[None] * h).astype(np.float32)  # unit amplitude
        lab = (dff >= 0.2 * np.maximum(amp[None], 1e-6)) & (amp[None] > 0.05) & (cls[a0:a1] == 0)
        shapes.append((a0, a1, dff, lab))
        waves.append(dict(eid=nid, v=v, Lx=Lx, both=both, x0=x0, y0=y0, tr=tr, td=td, t0=t0, gain=g))
        nid += 1
    if not shapes:
        return F, cls, evl, waves
    # calibration: unit amplitude, no noise
    F1 = F.copy()
    for a0, a1, dff, lab in shapes:
        F1[a0:a1] += F0[None] * dff
    S1 = common.smooth(zscore(F1).astype(np.float32))
    del F1
    if S0 is None:
        S0 = common.smooth(zscore(F).astype(np.float32))
    for w, (a0, a1, dff, lab) in zip(waves, shapes):
        inc = float(np.median((S1[a0:a1] - S0[a0:a1])[lab])) if lab.any() else 1.0
        base = float(np.median(S0[a0:a1][lab])) if lab.any() else 0.0
        target = float(np.clip(np.exp(rng.normal(*S_TARGET)), 0.8, 3.0))
        A = max(target - base, 0.15) / max(inc, 1e-3)
        add = F0[None] * dff * A
        F[a0:a1] += add + rng.normal(size=add.shape).astype(np.float32) * np.sqrt(g * np.maximum(add, 0))
        cls[a0:a1][lab] = 2
        evl[a0:a1][lab] = w["eid"]
        tt = np.nonzero(lab.any((1, 2)))[0]
        xs = np.nonzero(lab.any((0, 1)))[0]
        w.update(A=float(A), S_target=target, S_base=base, unit_inc=inc,
                 box=[int(a0 + tt.min()), int(a0 + tt.max()), int(xs.min()), int(xs.max())] if len(tt) else None,
                 voxels=int(lab.sum()))
    return F, cls, evl, waves


def _load(sid):
    return SYN[sid][:3] if sid in SYN else common.load(sid)


def _zof(sid, _orig=pl.Zof):
    return SYN[sid][3] if sid in SYN else _orig(sid)


ev.load = _load  # the event pipeline reads movies through these two names
ev.pl.Zof = _zof


def fold_net(src):
    """The fold CNN that never saw the source movie (score set 0 for validation movies)."""
    return f"cnn16mw_f{TRAIN.index(src) % 3}" if src in TRAIN else "cnn16mw_f0"


def make_one(src):
    import torch
    torch.set_num_threads(1)
    sid = src + "w"
    if (ev.EV / f"{sid}_site.npy").exists():
        return sid, "cached"
    t0 = time.time()
    F, cls, evl = common.load(src)
    rng = np.random.default_rng(7000 + int(src))
    F2, cls2, ev2, waves = paste(F, cls, evl, rng, 2 if len(F) >= 800 else 1,
                                 S0=common.smooth(np.asarray(pl.Zof(src), np.float32)))
    Z = zscore(F2).astype(np.float16)
    SYN[sid] = (F2, cls2, ev2, Z)
    pts, _ = pl.marks(Z)
    np.savez(OUT / "allmarks" / f"{sid}.npz", pts=pts.astype(np.float32))
    name = fold_net(src)
    net = pl.load_any_clf(OUT / "models" / f"clf_{name}.pt")
    Zf = np.asarray(Z, np.float32)
    L = np.zeros((1, len(pts), 4), np.float32)
    for i0 in range(0, len(pts), 3000):
        q = pts[i0:i0 + 3000]
        x = np.concatenate([pl.crops3d(Z, q), pl.crops_wide(Zf, q)], 1)
        L[0, i0:i0 + len(q)] = np.log(pl.multi_scores(net, x) + 1e-6)
    np.savez(OUT / "fold_logits" / f"{sid}.npz", logp=L, nets=np.array([name]))
    msgs = [ev.build_one(sid)[1], ev.core_one(sid)[1], ev.prop_one(sid)[1], ev.pairs_one(sid)[1]]
    e = ev.load_ev(sid, raw=True)
    keep = np.zeros(len(e["peaks"]), bool)  # the basins near a synthetic wave; the rest repeat the source movie
    for w in waves:
        if w["box"] is None:
            continue
        a, b, x0, x1 = w["box"]
        t, y, x = e["peaks"].T
        keep |= (t >= a - 15) & (t <= b + 15) & (x >= x0 - 20) & (x <= x1 + 20)
    e["syn_keep"] = keep
    np.savez(ev.EV / f"{sid}.npz", **e)
    ev.site_one(sid)
    SW.mkdir(parents=True, exist_ok=True)
    json.dump(dict(source=src, waves=waves, net=name, keep=int(keep.sum()), candidates=len(keep)),
              open(SW / f"{sid}.json", "w"), indent=1)
    del SYN[sid]
    return sid, f"{len(waves)} waves, {len(pts)} marks, {int(keep.sum())}/{len(keep)} candidates kept; " + "; ".join(msgs) + f" ({time.time() - t0:.0f} s)"


def cmd_make(a):
    srcs = a.ids or wave_free()
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.jobs) as pool:
            for sid, msg in pool.imap_unordered(make_one, srcs):
                print(sid, msg, flush=True)
    else:
        for s in srcs:
            print(*make_one(s), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["stats", "make"])
    p.add_argument("--ids", nargs="*", help="make: source movies (default: every wave-free training movie)")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args(argv)
    {"stats": cmd_stats, "make": cmd_make}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
