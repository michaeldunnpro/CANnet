#!/usr/bin/env python3
"""Train the numpy U-Net on the synthetic spot images.

    python synthetic/make_synthetic.py --n 2000 --exclude D2 --out synthetic_output/train
    python synthetic/make_synthetic.py --n 200 --include D2 --seed 1 --out synthetic_output/val
    python unet/train.py --epochs 12

Inputs are binned by --bin (default 2: 256 -> 128 px, which halves the compute
and doubles the receptive field in physical units) and normalised by
data.prepare. The best epoch by validation pixel Dice is saved to
<out>/weights.npz (the latest epoch to <out>/last.npz), together with
everything predict.py needs to reproduce the preprocessing. <out>/log.csv and <out>/curves.png track training.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import batches, load_shards  # noqa: E402
from losses import bce_dice, dice_score, sigmoid  # noqa: E402
from model import UNet  # noqa: E402
from optim import AdamW, clip_grad_norm, lr_at  # noqa: E402

REPO = HERE.parent


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", nargs="+", default=[str(REPO / "synthetic_output" / "train")],
                   help="folders of synthetic shards for training")
    p.add_argument("--val", nargs="*", default=None,
                   help="folders for validation (default: synthetic_output/val if it exists, "
                        "else the last 10%% of the training images)")
    p.add_argument("--out", default=str(REPO / "unet_output" / "run"))
    p.add_argument("--bin", type=int, default=2, help="block-average factor applied to the inputs")
    p.add_argument("--limit", type=int, default=None, help="use at most this many training images")
    g = p.add_argument_group("model")
    g.add_argument("--base", type=int, default=16, help="channels at the first level")
    g.add_argument("--depth", type=int, default=4, help="number of 2x down-samplings")
    g.add_argument("--groups", type=int, default=8, help="GroupNorm groups (= channels: instance norm)")
    g = p.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, default=12)
    g.add_argument("--batch", type=int, default=8)
    g.add_argument("--lr", type=float, default=2e-3)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--warmup", type=float, default=0.5, help="warm-up length in epochs")
    g.add_argument("--clip", type=float, default=12.0, help="global gradient-norm clip (nnU-Net: 12)")
    g.add_argument("--max-minutes", type=float, default=None, help="stop after this much wall time")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def evaluate(net, X, Y, batch=8):
    losses, dices, inter, tot = [], [], 0.0, 0.0
    for i in range(0, len(X), batch):
        z = net.forward(X[i:i + batch], train=False)
        y = Y[i:i + batch]
        losses.append(bce_dice(z, y)[0] * len(y))
        p = sigmoid(z)
        for pj, yj in zip(p, y):
            dices.append(dice_score(pj, yj))
        a, b = p > 0.5, y > 0.5
        inter += (a & b).sum()
        tot += a.sum() + b.sum()
    return dict(loss=sum(losses) / len(X), dice_mean=float(np.mean(dices)),
                dice_pixels=float(2 * inter / max(tot, 1)))


def plot_curves(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(ep, [r["train_loss"] for r in rows], "o-", label="train")
    ax[0].plot(ep, [r["val_loss"] for r in rows], "o-", label="validation")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("BCE + Dice loss")
    ax[0].legend(frameon=False)
    ax[1].plot(ep, [r["val_dice_pixels"] for r in rows], "o-", label="pixel Dice")
    ax[1].plot(ep, [r["val_dice_mean"] for r in rows], "o-", label="mean per-image Dice")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("validation Dice")
    ax[1].set_ylim(0, 1)
    ax[1].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    X, Y = load_shards(args.train, args.bin, args.limit)
    val_dirs = args.val
    if val_dirs is None and (REPO / "synthetic_output" / "val").is_dir():
        val_dirs = [str(REPO / "synthetic_output" / "val")]
    if val_dirs:
        Xv, Yv = load_shards(val_dirs, args.bin)
    else:
        n_val = max(1, len(X) // 10)
        X, Xv, Y, Yv = X[:-n_val], X[-n_val:], Y[:-n_val], Y[-n_val:]
    print(f"train {X.shape}, validation {Xv.shape}, spot pixel fraction {Y.mean():.3f} "
          f"(loaded in {time.time() - t0:.0f} s)")

    net = UNet(1, 1, args.base, args.depth, args.groups, args.seed)
    print(f"U-Net base {args.base}, depth {args.depth}: {net.n_params():,} parameters")
    params = list(net.parameters())
    opt = AdamW(params, args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(X) // args.batch
    total = steps_per_epoch * args.epochs
    warm = int(args.warmup * steps_per_epoch)

    rows, best, step = [], -1.0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        tl, n = 0.0, 0
        for x, y in batches(X, Y, args.batch, rng):
            z = net.forward(x, train=True)
            loss, dz = bce_dice(z, y)
            net.backward(dz.astype(np.float32))
            gnorm = clip_grad_norm(params, args.clip)
            opt.step(lr_at(step, total, args.lr, warm))
            step += 1
            tl += loss
            n += 1
            if n % 25 == 0:
                print(f"  epoch {epoch} step {n}/{steps_per_epoch} loss {tl / n:.4f} "
                      f"|g| {gnorm:.2f} ({(time.time() - start) / 60:.1f} min)", flush=True)
        ev = evaluate(net, Xv, Yv)
        row = dict(epoch=epoch, train_loss=tl / max(n, 1), val_loss=ev["loss"],
                   val_dice_pixels=ev["dice_pixels"], val_dice_mean=ev["dice_mean"],
                   lr=lr_at(step, total, args.lr, warm), minutes=(time.time() - start) / 60)
        rows.append(row)
        print(f"epoch {epoch}: train {row['train_loss']:.4f}  val {ev['loss']:.4f}  "
              f"val Dice {ev['dice_pixels']:.3f} (per image {ev['dice_mean']:.3f})  "
              f"{row['minutes']:.1f} min", flush=True)
        net.save(out / "last.npz", bin=args.bin, epoch=epoch, val=ev, args=vars(args))
        if ev["dice_pixels"] > best:
            best = ev["dice_pixels"]
            net.save(out / "weights.npz", bin=args.bin, epoch=epoch, val=ev,
                     train_dirs=args.train, val_dirs=val_dirs, args=vars(args))
            print(f"  saved {out / 'weights.npz'} (best so far)")
        with open(out / "log.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        plot_curves(rows, out / "curves.png")
        if args.max_minutes and (time.time() - start) / 60 > args.max_minutes:
            print("time limit reached")
            break
    (out / "summary.json").write_text(json.dumps(dict(best_val_dice=best, epochs=len(rows),
                                                      params=net.n_params(), args=vars(args)), indent=1))
    print(f"best validation pixel Dice {best:.3f}; weights in {out / 'weights.npz'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
