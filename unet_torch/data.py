"""Synthetic shards -> tensors, faint-spot oversampling, augmentation, and
object-level evaluation (recall by spot depth).

Input normalisation is the very same function as in the numpy version
(unet/data.py: prepare), loaded from there so the two cannot drift apart.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

_REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("unet_np_data", _REPO / "unet" / "data.py")
np_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(np_data)
prepare = np_data.prepare
bin_labels = np_data.bin_labels
pad_to_multiple = np_data.pad_to_multiple


def prepare_pair(img, diff, b=2):
    """Two-channel input: prepare(img) and the Trace - Retrace half-difference,
    binned and divided by the same noise scale as the image (so a streak that
    is in only one scan direction looks equally strong in both channels)."""
    x = np_data.bin_image(np.asarray(img, float), b)
    x = x - np.median(x)
    noise = np_data.robust_std(x - ndimage.gaussian_filter(x, 1.0)) or (np_data.robust_std(x) or 1.0)
    d = np_data.bin_image(np.asarray(diff, float), b)
    d = d - np.median(d, axis=1, keepdims=True)
    return np.stack([x / noise, d / noise]).astype(np.float32)


def flip(x, dims):
    """Flip a (..., C, H, W) array or tensor along dims (-1, -2); a horizontal
    flip swaps Trace and Retrace, so the difference channel (index 1) changes sign."""
    if not dims:
        return x
    if isinstance(x, torch.Tensor):
        y = torch.flip(x, dims)
        if -1 in dims and x.shape[-3] == 2:
            y = torch.cat([y[..., :1, :, :], -y[..., 1:, :, :]], -3)
        return y
    y = np.flip(x, dims)
    if -1 in dims and x.shape[-3] == 2:
        y = np.concatenate([y[..., :1, :, :], -y[..., 1:, :, :]], -3)
    return y


def load_shards(dirs, b=2, limit=None, two_channel=False):
    """-> X (N,C,h,w) float32 (C = 2 with two_channel: image and Trace - Retrace
    difference), Y (N,1,h,w) float32 binary, inst (N,h,w) int instance labels at
    the binned resolution, depths: list of {label: depth} per image."""
    xs, ys, insts, depths = [], [], [], []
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
            diffs = z["diffs"] if two_channel else [None] * len(z["images"])
            for img, lab, dif in zip(z["images"], z["labels"], diffs):
                xs.append(prepare_pair(img, dif, b) if two_channel else prepare(img, b)[None])
                ys.append(bin_labels(lab, b))
                insts.append(lab[b // 2::b, b // 2::b][:xs[-1].shape[-2], :xs[-1].shape[-1]].astype(np.int16))
                spots = meta[k]["spots"] if k < len(meta) else []
                depths.append({s["label"]: s["depth"] for s in spots})
                k += 1
                if limit and len(xs) >= limit:
                    return _stack(xs, ys, insts, depths)
    return _stack(xs, ys, insts, depths)


def _stack(xs, ys, insts, depths):
    return (np.stack(xs), np.stack(ys)[:, None], np.stack(insts), depths)


def sample_weights(depths, faint_depth, factor):
    """Images that contain at least one faint spot are drawn `factor` times as often."""
    w = np.ones(len(depths))
    for i, d in enumerate(depths):
        if any(v < faint_depth for v in d.values()):
            w[i] = factor
    return w


class SpotDataset(torch.utils.data.Dataset):
    """Flips (never transposes: scan lines are horizontal) and optional extra
    noise, which makes every spot fainter relative to the background while
    keeping its label, teaching the network to call fainter spots."""

    def __init__(self, X, Y, augment=True, noise_prob=0.0, noise_max=0.0, seed=0):
        self.X, self.Y = X, Y
        self.augment = augment
        self.noise_prob, self.noise_max = noise_prob, noise_max
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x, y = self.X[i], self.Y[i]
        if self.augment:
            if self.rng.random() < 0.5:
                x, y = flip(x, (-1,)), y[..., ::-1]
            if self.rng.random() < 0.5:
                x, y = x[..., ::-1, :], y[..., ::-1, :]
            if self.noise_max > 0 and self.rng.random() < self.noise_prob:
                s = self.rng.uniform(0, self.noise_max)
                # independent noise in every channel (the two scans' noise is independent too)
                x = x + self.rng.normal(0, s, x.shape).astype(np.float32)
                if self.rng.random() < 0.5:  # extra scan-line offsets too
                    x = x + self.rng.normal(0, s, (x.shape[0], x.shape[-2], 1)).astype(np.float32)
                x = (x / np.sqrt(1 + s * s)).astype(np.float32)  # keep unit pixel noise, as prepare() would
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))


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
