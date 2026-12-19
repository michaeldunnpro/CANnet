"""Synthetic training data for the colloid video, in the shard format of
synthetic/make_synthetic.py (so unet/train.py and reject/cascade.py read it unchanged).

Each example is three consecutive frames (t-1, t, t+1; the AFM pipeline's three biases)
of a 64 x 64 native-px tile:

- background: a crop of the video's smoothed temporal median (illumination), plus random
  distractors that are NOT labelled: static streaks (like the fibre in the real video) and
  out-of-focus particles (wide, faint, sometimes ring-shaped);
- particles: anisotropic Gaussians, sigma and brightness drawn around what trackpy measures on
  the real frames (FWHM ~3.8 px, peak 3-26 grey levels), moving by Brownian steps between frames;
- noise: white noise, lightly smoothed, then a JPEG round trip (quality 75-95), as the real
  frames carry 8 x 8 block-compression artefacts.

Labels are the half-max region of every in-focus particle (on the net grid), as for the AFM spots.
Depth (for the "faint" score) = peak / noise.
"""
import argparse
import json
import sys

import numpy as np
from scipy import ndimage

from common import OUT, UP, load_frames, to_stored

TILE = 64


def gauss(yy, xx, y, x, sy, sx, th):
    c, s = np.cos(th), np.sin(th)
    u = (yy - y) * c + (xx - x) * s
    v = -(yy - y) * s + (xx - x) * c
    return np.exp(-0.5 * ((u / sy) ** 2 + (v / sx) ** 2))


def streak(yy, xx, rng):
    """A long thin static line (fibre / scratch), not a particle."""
    y0, x0 = rng.uniform(0, TILE, 2)
    th = rng.uniform(0, np.pi)
    d = np.abs(-(yy - y0) * np.sin(th) + (xx - x0) * np.cos(th))
    return rng.uniform(3, 12) * np.exp(-0.5 * (d / rng.uniform(0.8, 3.0)) ** 2)


def jpeg(img, q, offset=140.0):
    """Round-trip through 8-bit JPEG at quality q, as the real frames were compressed."""
    import io
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.clip(img + offset, 0, 255).round().astype(np.uint8)).save(b, "JPEG", quality=q)
    return np.asarray(Image.open(io.BytesIO(b.getvalue())), np.float32) - offset


def make_one(bg_src, rng):
    H, W = bg_src.shape
    r0, c0 = rng.integers(0, H - TILE), rng.integers(0, W - TILE)
    bg = bg_src[r0:r0 + TILE, c0:c0 + TILE].copy()
    if rng.random() < 0.5:
        bg = bg[:, ::-1]
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32)
    # static distractors
    stat = np.zeros((TILE, TILE), np.float32)
    if rng.random() < 0.25:
        stat += streak(yy, xx, rng)
    for _ in range(rng.poisson(rng.uniform(3, 14))):  # out-of-focus particles (slowly moving: static here)
        y, x = rng.uniform(-4, TILE + 4, 2)
        s = rng.uniform(2.5, 4.5)
        a = rng.uniform(1.0, 5.0)
        g = a * gauss(yy, xx, y, x, s, s, 0)
        if rng.random() < 0.4:  # bright core, dark ring (defocus)
            g = g - 0.6 * a * gauss(yy, xx, y, x, 1.8 * s, 1.8 * s, 0)
        stat += g
    # particles
    n = rng.poisson(rng.uniform(3, 14))
    sig_n = rng.uniform(0.9, 2.2)
    noise_sd = sig_n * 0.47  # after the 0.6 px smoothing below
    parts = []
    for _ in range(n):
        y, x = rng.uniform(-3, TILE + 3, 2)
        s = rng.uniform(1.1, 1.8)
        e = rng.uniform(1.0, 1.25)
        # brightness: half of them log-uniform over the real range, half near the detection limit
        a = np.exp(rng.uniform(np.log(3), np.log(28))) if rng.random() < 0.6 else rng.uniform(1.5, 5) * noise_sd * 2
        step = rng.uniform(0.3, 0.9)
        parts.append(dict(y=y, x=x, sy=s * e, sx=s / e, th=rng.uniform(0, np.pi), a=a, step=step))
    q = int(rng.integers(75, 96))  # the real video is block-compressed (8 x 8 JPEG/MPEG blocks)
    frames, native = [], []
    yy2, xx2 = (np.mgrid[0:TILE * UP, 0:TILE * UP].astype(np.float32) + 0.5) / UP - 0.5
    lab = np.zeros((TILE * UP, TILE * UP), np.int16)
    best = np.zeros_like(lab, dtype=np.float32)
    spots = []
    for t in (-1, 0, 1):
        img = bg + stat
        for p in parts:
            dy, dx = rng.normal(0, p["step"], 2) if t else (0.0, 0.0)  # Brownian step from the centre frame
            y, x = p["y"] + dy, p["x"] + dx
            a = p["a"] * (rng.uniform(0.85, 1.15) if t else 1.0)
            img = img + a * gauss(yy, xx, y, x, p["sy"], p["sx"], p["th"])
        img = img + ndimage.gaussian_filter(rng.normal(0, sig_n, img.shape), 0.6)
        img = jpeg(img, q)
        native.append(img.astype(np.float32))
        frames.append(ndimage.zoom(img.astype(np.float32), UP, order=1))
    k = 0
    for p in parts:  # labels on the centre frame, at the net grid
        g = gauss(yy2, xx2, p["y"], p["x"], p["sy"], p["sx"], p["th"])
        reg = (g >= 0.5) & (g * p["a"] > best)
        if not reg.any():
            continue
        k += 1
        best[reg] = (g * p["a"])[reg]
        lab[reg] = k
        spots.append(dict(label=k, depth=float(p["a"] / noise_sd), y=float(p["y"]), x=float(p["x"])))
    # drop labels that lost every pixel to brighter neighbours
    present = set(np.unique(lab)) - {0}
    spots = [s for s in spots if s["label"] in present]
    return frames, lab, dict(spots=spots, noise=float(noise_sd)), native[1]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", type=int, default=250)
    p.add_argument("--out", default=str(OUT / "synthetic" / "train"))
    p.add_argument("--preview", action="store_true")
    a = p.parse_args(argv)
    from pathlib import Path
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = load_frames()
    bg_src = ndimage.gaussian_filter(np.median(255 - frames, 0), 5)
    bg_src = (bg_src - np.median(bg_src)).astype(np.float32)
    rng = np.random.default_rng(a.seed)
    meta_f = open(out / "meta.jsonl", "w")
    for s0 in range(0, a.n, a.shard):
        imgs, labs, stacks, natives = [], [], [], []
        for i in range(s0, min(a.n, s0 + a.shard)):
            fr, lab, meta, nat = make_one(bg_src, rng)
            natives.append(nat)
            st = np.stack([to_stored(f) for f in fr]).astype(np.float32)
            stacks.append(st)
            imgs.append(st[1])
            labs.append(to_stored(lab))
            meta_f.write(json.dumps(meta) + "\n")
        np.savez_compressed(out / f"shard_{s0 // a.shard:03d}.npz", images=np.stack(imgs),
                            labels=np.stack(labs), stacks=np.stack(stacks),
                            native=np.stack(natives))  # centre frame at native px (for trackpy)
    meta_f.close()
    print(f"Wrote {a.n} images to {out}")
    if a.preview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        z = np.load(out / "shard_000.npz")
        fig, ax = plt.subplots(2, 6, figsize=(15, 5.4))
        for j in range(6):
            ax[0, j].imshow(z["images"][j], cmap="gray")
            ax[1, j].imshow(z["images"][j], cmap="gray")
            ax[1, j].contour(z["labels"][j] > 0, [0.5], colors="r", linewidths=0.6)
        for x in ax.flat:
            x.axis("off")
        fig.tight_layout()
        fig.savefig(out / "preview.png", dpi=90)
    return 0


if __name__ == "__main__":
    sys.exit(main())
