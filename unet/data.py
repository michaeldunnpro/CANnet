"""Synthetic shards -> tensors, faint-spot oversampling, augmentation, and
object-level evaluation (recall by spot depth), plus the input normalisation
(prepare: bin, subtract the median, divide by the pixel-scale noise).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

try:  # training needs PyTorch; numpy-only prediction does not
    import torch
except ImportError:  # pragma: no cover
    torch = None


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


def prepare_pair(img, diff, b=2):
    """Two-channel input: prepare(img) and the Trace - Retrace half-difference,
    binned and divided by the same noise scale as the image (so a streak that
    is in only one scan direction looks equally strong in both channels)."""
    x = bin_image(np.asarray(img, float), b)
    x = x - np.median(x)
    noise = robust_std(x - ndimage.gaussian_filter(x, 1.0)) or (robust_std(x) or 1.0)
    d = bin_image(np.asarray(diff, float), b)
    d = d - np.median(d, axis=1, keepdims=True)
    return np.stack([x / noise, d / noise]).astype(np.float32)


def flip(x, dims):
    """Flip a (..., C, H, W) array or tensor along dims (-1, -2); a horizontal
    flip swaps Trace and Retrace, so the difference channel (index 1) changes sign."""
    if not dims:
        return x
    if torch is not None and isinstance(x, torch.Tensor):
        y = torch.flip(x, dims)
        if -1 in dims and x.shape[-3] == 2:
            y = torch.cat([y[..., :1, :, :], -y[..., 1:, :, :]], -3)
        return y
    y = np.flip(x, dims)
    if -1 in dims and x.shape[-3] == 2:
        y = np.concatenate([y[..., :1, :, :], -y[..., 1:, :, :]], -3)
    return y


def prepare_stack(frames, b=2):
    """Sweep input: each frame (neighbouring biases, centre in the middle) prepared on its own."""
    return np.stack([prepare(f, b) for f in frames]).astype(np.float32)


def load_shards(dirs, b=2, limit=None, two_channel=False, sweep=False, target="core"):
    """-> X (N,C,h,w) float32 (C = 2 with two_channel: image and Trace - Retrace
    difference), Y (N,1,h,w) float32 binary, inst (N,h,w) int instance labels at
    the binned resolution, depths: list of {label: depth} per image.
    target: "core" learns the half-max regions (the shards' labels), "halo" the
    wider halo regions (the shards' halos, make_synthetic.py --halo-level)."""
    if target not in ("core", "halo"):
        raise ValueError(f"target must be core or halo, not {target!r}")
    xs, ys, insts, depths, ws = [], [], [], [], []
    for d in dirs:
        d = Path(d)
        files = sorted(d.glob("shard_*.npz"))
        if not files:
            raise FileNotFoundError(f"no shard_*.npz in {d}; run synthetic/make_synthetic.py")
        meta = [json.loads(l) for l in open(d / "meta.jsonl")] if (d / "meta.jsonl").exists() else []
        k = 0
        for f in files:
            z = np.load(f)
            if two_channel and "diffs" not in z.files:
                raise ValueError(f"{f} has no Trace - Retrace diffs; regenerate with the current "
                                 "sort_spots.py and make_synthetic.py")
            if sweep and "stacks" not in z.files:
                raise ValueError(f"{f} has no bias-sweep stacks; make it with make_synthetic.py --sweep 3")
            if target == "halo" and "halos" not in z.files:
                raise ValueError(f"{f} has no halo labels; remake it with the current make_synthetic.py "
                                 "(python afm.py train --force-data)")
            stacks = z["stacks"] if sweep else None
            diffs = z["diffs"] if two_channel else [None] * len(z["images"])
            ignores = z["ignore"] if "ignore" in z.files else [None] * len(z["images"])
            labels = z["halos"] if target == "halo" else z["labels"]
            for n_img, (img, lab, dif, ign) in enumerate(zip(z["images"], labels, diffs, ignores)):
                ws.append(np.ones(1, np.float32) if ign is None else
                          (bin_image(ign.astype(float), b) < 0.5).astype(np.float32))
                if sweep:
                    xs.append(prepare_stack(stacks[n_img], b))
                else:
                    xs.append(prepare_pair(img, dif, b) if two_channel else prepare(img, b)[None])
                ys.append(bin_labels(lab, b))
                insts.append(lab[b // 2::b, b // 2::b][:xs[-1].shape[-2], :xs[-1].shape[-1]].astype(np.int16))
                spots = meta[k]["spots"] if k < len(meta) else []
                depths.append({s["label"]: s["depth"] for s in spots})
                k += 1
                if limit and len(xs) >= limit:
                    return _stack(xs, ys, insts, depths, ws)
    return _stack(xs, ys, insts, depths, ws)


LAST_WEIGHTS = None  # pixel weights of the last load_shards call (None: all ones)


def _stack(xs, ys, insts, depths, ws):
    """Also sets LAST_WEIGHTS (N,1,h,w) when any shard had an ignore mask."""
    global LAST_WEIGHTS
    Y = np.stack(ys)[:, None]
    LAST_WEIGHTS = None
    if any(w.ndim == 2 for w in ws):
        LAST_WEIGHTS = np.stack([np.broadcast_to(w, Y.shape[-2:]) if w.ndim == 1 else w for w in ws])[:, None]
        LAST_WEIGHTS = np.ascontiguousarray(LAST_WEIGHTS, dtype=np.float32)
    return (np.stack(xs), Y, np.stack(insts), depths)


def sample_weights(depths, faint_depth, factor):
    """Images that contain at least one faint spot are drawn `factor` times as often."""
    w = np.ones(len(depths))
    for i, d in enumerate(depths):
        if any(v < faint_depth for v in d.values()):
            w[i] = factor
    return w


def add_spot_texture(x, y, rng, amp=(0.3, 1.0)):
    """Textured-spot augmentation: adds a zero-mean pattern inside the true spots
    (a softened mask of the label y), the same in every frame of the stack, so a
    spot gets dips inside it, as the atomic lattice or patchy contrast of a
    close-up scan gives, while its label stays one region. Half the time the
    pattern is a hexagonal lattice (period 3-6 px at the binned resolution), else
    smooth random patches (Gaussian-filtered noise, sigma 1.5-4 px); it is scaled
    to unit std and then to amp (drawn from the range) x the spot's contrast."""
    from scipy import ndimage
    m = np.asarray(y)[0] > 0.5
    if not m.any():
        return x
    h, w = m.shape
    c = x[x.shape[0] // 2]
    contrast = abs(float(np.median(c[m]) - np.median(c[~m]))) if (~m).any() else 1.0
    if rng.random() < 0.5:
        period, th = rng.uniform(3, 6), rng.uniform(0, np.pi / 3)
        yy, xx = np.mgrid[:h, :w]
        t = sum(np.cos(2 * np.pi / period * (xx * np.cos(th + j * np.pi / 3) + yy * np.sin(th + j * np.pi / 3))
                       + rng.uniform(0, 2 * np.pi)) for j in range(3))
    else:
        t = ndimage.gaussian_filter(rng.normal(size=(h, w)), rng.uniform(1.5, 4))
    t = (t - t.mean()) / (t.std() + 1e-9)
    soft = ndimage.gaussian_filter(m.astype(np.float32), 1.0)
    return (x + rng.uniform(*amp) * contrast * t * soft).astype(np.float32)


class SpotDataset(torch.utils.data.Dataset if torch is not None else object):
    """Flips (never transposes: scan lines are horizontal) and optional extra
    noise, which makes every spot fainter relative to the background while
    keeping its label, teaching the network to call fainter spots."""

    def __init__(self, X, Y, augment=True, noise_prob=0.0, noise_max=0.0, seed=0, W=None,
                 texture_prob=0.0, texture_amp=(0.3, 1.0)):
        self.X, self.Y = X, Y
        self.texture_prob, self.texture_amp = texture_prob, texture_amp
        self.W = W if W is not None else np.ones((len(X), 1, 1, 1), np.float32)
        self.augment = augment
        self.noise_prob, self.noise_max = noise_prob, noise_max
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x, y, w = self.X[i], self.Y[i], self.W[i]
        if self.augment:
            if self.rng.random() < 0.5:
                x, y, w = flip(x, (-1,)), y[..., ::-1], w[..., ::-1]
            if self.rng.random() < 0.5:
                x, y, w = x[..., ::-1, :], y[..., ::-1, :], w[..., ::-1, :]
            if self.texture_prob > 0 and self.rng.random() < self.texture_prob:
                x = add_spot_texture(x, y, self.rng, self.texture_amp)
            if self.noise_max > 0 and self.rng.random() < self.noise_prob:
                s = self.rng.uniform(0, self.noise_max)
                # independent noise in every channel (the two scans' noise is independent too)
                x = x + self.rng.normal(0, s, x.shape).astype(np.float32)
                if self.rng.random() < 0.5:  # extra scan-line offsets too
                    x = x + self.rng.normal(0, s, (x.shape[0], x.shape[-2], 1)).astype(np.float32)
                x = (x / np.sqrt(1 + s * s)).astype(np.float32)  # keep unit pixel noise, as prepare() would
        w = np.broadcast_to(w, y.shape)
        return (torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y)),
                torch.from_numpy(np.ascontiguousarray(w)))


def object_recall(prob, inst, depths, thr=0.5, cover=0.3,
                  bins=(0, 1.5, 2, 3, 4, 6, 10, 1e9)):
    """Per-spot detection: a spot counts as found if at least `cover` of its pixels
    exceed thr. Returns found/total per depth bin and false-positive regions."""
    found = np.zeros(len(bins) - 1)
    total = np.zeros(len(bins) - 1)
    fp = 0
    for p, lab, dep in zip(prob, inst, depths):
        pred = p > thr
        for k, depth in dep.items():
            m = lab == k
            if m.sum() < 2:
                continue
            j = np.searchsorted(bins, depth, side="right") - 1
            total[j] += 1
            found[j] += pred[m].mean() >= cover
        comp, n = ndimage.label(pred)
        if n:
            hit = ndimage.maximum(lab > 0, comp, index=np.arange(1, n + 1))
            fp += int((np.asarray(hit) == 0).sum())
    return dict(bins=list(bins), found=found, total=total, false_regions=fp)
