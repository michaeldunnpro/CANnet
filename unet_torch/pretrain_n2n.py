#!/usr/bin/env python3
"""Self-supervised pre-training on the real scans with Noise2Noise
(Lehtinen et al. 2018, arXiv:1803.04189).

Trace and Retrace of one frame are two independent noisy measurements of the
same current map, so a network trained to predict Retrace from Trace (and the
reverse) with a mean-squared error learns to denoise without any labels. Its
encoder then knows what real spots, streaks and lattice look like, and
train.py --init-encoder copies those weights into the segmentation network
before it sees the synthetic data.

Only D1, D3 and D4 are used by default, so D2 stays fully held out.

    python unet_torch/pretrain_n2n.py --out runs/n2n
    python unet_torch/train.py --init-encoder runs/n2n/weights.pt ...
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO / "synthetic"))
import config as C  # noqa: E402
from archs import build, save_model  # noqa: E402
from data import np_data  # noqa: E402  (unet/data.py)
bin_image, robust_std = np_data.bin_image, np_data.robust_std
from scipy import ndimage  # noqa: E402


def frames(sources, b):
    import common as cm
    pairs = []
    for src in sources:
        for img in cm.load_images([src], average=False):
            t = cm.flatten(np.asarray(img.trace, float))
            r = cm.flatten(np.asarray(img.retrace, float))
            t, r = bin_image(t, b), bin_image(r, b)
            med = np.median(0.5 * (t + r))
            # scale: pixel noise of one scan, so inputs look like prepare() output
            noise = robust_std(t - ndimage.gaussian_filter(t, 1.0)) or 1.0
            pairs.append(((t - med) / noise, (r - med) / noise))
    return np.array([p[0] for p in pairs], np.float32), np.array([p[1] for p in pairs], np.float32)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", default=["1", "3", "4"])
    p.add_argument("--arch", default="unet")
    p.add_argument("--base", type=int, default=C.BASE_CHANNELS)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default=str(REPO / "runs" / "n2n"))
    a = p.parse_args(argv)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    T, R = frames(a.sources, C.BIN)
    n_val = max(4, len(T) // 10)
    perm = rng.permutation(len(T))
    va, tr = perm[:n_val], perm[n_val:]
    print(f"{len(T)} frames ({len(tr)} train, {len(va)} validation), {T.shape[1:]} px")
    net = build(a.arch, in_ch=1, out_ch=1, base=a.base, depth=C.DEPTH, groups=C.GROUPS, seed=0)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (2 * len(tr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = 2 ** C.DEPTH
    H, W = (T.shape[1] // m) * m, (T.shape[2] // m) * m
    start = time.time()
    for ep in range(a.epochs):
        net.train()
        # both directions: Trace -> Retrace and Retrace -> Trace
        src = np.concatenate([T[tr], R[tr]])
        tgt = np.concatenate([R[tr], T[tr]])
        order = rng.permutation(len(src))
        tl = 0.0
        for i in range(0, len(order) - a.batch + 1, a.batch):
            idx = order[i:i + a.batch]
            x, y = src[idx, :H, :W].copy(), tgt[idx, :H, :W].copy()
            if rng.random() < 0.5:
                x, y = x[..., ::-1], y[..., ::-1]
            if rng.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            x = torch.from_numpy(np.ascontiguousarray(x))[:, None]
            y = torch.from_numpy(np.ascontiguousarray(y))[:, None]
            loss = torch.nn.functional.mse_loss(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item()
        net.eval()
        with torch.no_grad():
            x = torch.from_numpy(T[va, :H, :W])[:, None]
            y = torch.from_numpy(R[va, :H, :W])[:, None]
            vl = torch.nn.functional.mse_loss(net(x), y).item()
            # identity baseline: predicting Retrace by Trace itself
            ident = torch.nn.functional.mse_loss(x, y).item()
        print(f"epoch {ep + 1}: train {tl / max(1, len(order) // a.batch):.4f}  val {vl:.4f} "
              f"(identity {ident:.4f})  {(time.time() - start) / 60:.1f} min", flush=True)
    save_model(net, out / "weights.pt", pretext="noise2noise", sources=a.sources, bin=C.BIN)
    print(f"saved {out / 'weights.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
