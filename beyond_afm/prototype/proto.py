"""Shared code for the synthetic-only prototypes (dusty plasma, calcium sparks, solar bright points).

A domain is a module with
    NAME, TILE (native px), UP (native px -> U-Net grid), SIGMA (typical spot sigma, native px)
    make_one(rng) -> dict(frames=[3 native float images, frames t-1, t, t+1],
                          spots=[dict(y, x, sy, sx, th, amp)]  (in-focus/real spots of frame t),
                          noise=pixel noise of frame t,
                          baselines={name: native image a classical detector should look at})
Labels are the half-max regions of the spots' Gaussian profiles on the U-Net grid (as for AFM),
and depth = amp / noise. Shards are written in synthetic/make_synthetic.py's format, so
unet/train.py and reject/cascade.py read them unchanged.
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE.parent)]


def domain(name):
    return importlib.import_module(f"{name}.synth")


def out_dir(name):
    return REPO / "out" / "beyond_afm" / name


def to_grid(img, up):
    """Native -> U-Net grid, pixel centres aligned (net px i <-> native (i + 0.5) / up - 0.5)."""
    if up == 1:
        return np.asarray(img, np.float32)
    return ndimage.zoom(np.asarray(img, np.float32), up, order=1, grid_mode=True, mode="nearest")


def to_native(r, c, up):
    return (r + 0.5) / up - 0.5, (c + 0.5) / up - 0.5


def gauss(yy, xx, s):
    c, si = np.cos(s["th"]), np.sin(s["th"])
    u = (yy - s["y"]) * c + (xx - s["x"]) * si
    v = -(yy - s["y"]) * si + (xx - s["x"]) * c
    return np.exp(-0.5 * ((u / s["sy"]) ** 2 + (v / s["sx"]) ** 2))


def render_labels(spots, tile, up):
    n = tile * up
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    yy, xx = to_native(yy, xx, up)
    lab = np.zeros((n, n), np.int16)
    best = np.zeros((n, n), np.float32)
    keep, k = [], 0
    for s in spots:
        g = gauss(yy, xx, s)
        reg = (g >= 0.5) & (g * s["amp"] > best)
        if not reg.any():
            continue
        k += 1
        best[reg] = (g * s["amp"])[reg]
        lab[reg] = k
        keep.append((k, s))
    present = set(np.unique(lab).tolist())
    return lab, [(k, s) for k, s in keep if k in present]


def gaussian_spot(shape, y, x, sy, sx, th=0.0):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    return gauss(yy, xx, dict(y=y, x=x, sy=sy, sx=sx, th=th))


def add_spot(img, amp, y, x, sy, sx, th=0.0):
    """img += amp * Gaussian, rendered only within 4.5 sigma (in place; returns img)."""
    r = 4.5 * max(sy, sx)
    y0, y1 = max(0, int(y - r)), min(img.shape[0], int(y + r) + 2)
    x0, x1 = max(0, int(x - r)), min(img.shape[1], int(x + r) + 2)
    if y0 >= y1 or x0 >= x1:
        return img
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] += amp * gauss(yy, xx, dict(y=y, x=x, sy=sy, sx=sx, th=th))
    return img


def _one_shard(args):
    name, n0, n1, seed, shard_k, out = args
    dom = domain(name)
    rng = np.random.default_rng([seed, shard_k])
    rep = np.ones((2, 2), np.float32)
    lines = []
    if True:
        imgs, labs, stacks, base = [], [], [], {}
        for _ in range(n0, n1):
            ex = dom.make_one(rng)
            st = np.stack([np.kron(to_grid(f, dom.UP), rep) for f in ex["frames"]]).astype(np.float32)
            lab, spots = render_labels(ex["spots"], dom.TILE, dom.UP)
            stacks.append(st)
            imgs.append(st[1])
            labs.append(np.kron(lab, np.ones((2, 2), np.int16)))
            for k, v in ex["baselines"].items():
                base.setdefault(k, []).append(np.asarray(v, np.float32))
            lines.append(json.dumps(dict(noise=float(ex["noise"]), spots=[
                dict(label=j, depth=float(s["amp"] / ex["noise"]), y=float(s["y"]), x=float(s["x"]))
                for j, s in spots])) + "\n")
        np.savez_compressed(Path(out) / f"shard_{shard_k:03d}.npz", images=np.stack(imgs), labels=np.stack(labs),
                            stacks=np.stack(stacks), **{f"base_{q}": np.stack(v) for q, v in base.items()})
    return lines


def write_shards(name, n, seed, out, shard=250, workers=4):
    """n synthetic examples of domain `name` in shards of `shard`, built in parallel processes."""
    from concurrent.futures import ProcessPoolExecutor
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(name, s0, min(n, s0 + shard), seed, s0 // shard, str(out)) for s0 in range(0, n, shard)]
    with ProcessPoolExecutor(workers) as ex:
        lines = list(ex.map(_one_shard, jobs))
    with open(out / "meta.jsonl", "w") as f:
        for ls in lines:
            f.writelines(ls)
    print(f"Wrote {n} images to {out}")


def log_detect(img, sigma):
    """Classical blob detector: scale-normalised Laplacian of Gaussian, local maxima, ranked by
    response. -> (N, 3) array of y, x, score (native px)."""
    r = -ndimage.gaussian_laplace(np.asarray(img, float), sigma) * sigma ** 2
    w = int(2 * sigma) * 2 + 1
    pk = (r == ndimage.maximum_filter(r, w)) & (r > 0)
    y, x = np.nonzero(pk)
    return np.c_[y, x, r[y, x]]
