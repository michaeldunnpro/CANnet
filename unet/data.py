"""Data loading, the shared input normalisation, and batching with augmentation.

`prepare` is applied identically to synthetic training images and to real
images at prediction time, so the network always sees the same kind of input:
an image block-averaged by `bin`, median-subtracted and divided by its own
pixel-scale noise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage


def robust_std(a):
    a = np.asarray(a, float).ravel()
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def bin_image(img, b):
    if b == 1:
        return img
    H, W = (img.shape[0] // b) * b, (img.shape[1] // b) * b
    return img[:H, :W].reshape(H // b, b, W // b, b).mean(axis=(1, 3))


def prepare(img, b=2):
    """Bin, subtract the median, divide by the pixel-scale (high-pass) noise."""
    x = bin_image(np.asarray(img, float), b)
    x = x - np.median(x)
    noise = robust_std(x - ndimage.gaussian_filter(x, 1.0)) or (robust_std(x) or 1.0)
    return (x / noise).astype(np.float32)


def bin_labels(lab, b=2):
    """Binary mask at the binned resolution: spot if at least half the block is spot."""
    return (bin_image((lab > 0).astype(float), b) >= 0.5).astype(np.float32)


def pad_to_multiple(x, m):
    """Reflect-pad the last two axes up to a multiple of m; returns (padded, (H, W))."""
    H, W = x.shape[-2:]
    ph, pw = (-H) % m, (-W) % m
    if ph or pw:
        pad = [(0, 0)] * (x.ndim - 2) + [(0, ph), (0, pw)]
        x = np.pad(x, pad, mode="reflect")
    return x, (H, W)


def load_shards(dirs, b=2, limit=None):
    """Load every shard_*.npz under the given folders -> X (N,1,h,w), Y (N,1,h,w)."""
    xs, ys = [], []
    for d in dirs:
        files = sorted(Path(d).glob("shard_*.npz"))
        if not files:
            raise FileNotFoundError(f"no shard_*.npz in {d}; run synthetic/make_synthetic.py")
        for f in files:
            z = np.load(f)
            for img, lab in zip(z["images"], z["labels"]):
                xs.append(prepare(img, b))
                ys.append(bin_labels(lab, b))
                if limit and len(xs) >= limit:
                    return np.stack(xs)[:, None], np.stack(ys)[:, None]
    return np.stack(xs)[:, None], np.stack(ys)[:, None]


def batches(X, Y, batch, rng, augment=True):
    """Shuffled mini-batches. Augmentation: random horizontal and vertical flips
    (no transposes or 90 degree rotations: the scan-line streaks are horizontal)."""
    order = rng.permutation(len(X))
    for i in range(0, len(order) - batch + 1, batch):
        idx = order[i:i + batch]
        x, y = X[idx].copy(), Y[idx].copy()
        if augment:
            for j in range(len(idx)):
                if rng.random() < 0.5:
                    x[j], y[j] = x[j][..., ::-1], y[j][..., ::-1]
                if rng.random() < 0.5:
                    x[j], y[j] = x[j][..., ::-1, :], y[j][..., ::-1, :]
        yield x, y
