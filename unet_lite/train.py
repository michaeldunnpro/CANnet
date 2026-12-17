#!/usr/bin/env python3
"""Fast training for the compact sweep U-Nets (no false-spot penalty).

Reads the same synthetic 3-frame stacks and the same input normalisation as
unet/ (unet/data.py), so results are directly comparable with the baseline.

Differences from unet/train.py, all aimed at training speed:
  * loss = BCE (spot pixels x2) + soft Dice only; the false-spot penalty is gone
  * the training set lives in one tensor and each batch is sliced and flipped
    in one go (no per-image Python Dataset / DataLoader)
  * optional random crops (--crop 64: a quarter of the pixels per image)
  * --sched onecycle (Smith & Topin, super-convergence) or cosine (the baseline)
  * per-epoch timing of the training steps alone (evaluation timed separately)

    python unet_lite/train.py --widths 8,16,32,64,128 --epochs 10 --out out/train/lite/runs/w8
    python unet_lite/train.py --conv ds --decoder add --up bilinear --sched onecycle --lr 6e-3
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO / "unet"))
from model import build, count_macs, count_params, save_model  # noqa: E402
from data import load_shards, object_recall  # noqa: E402  (unet/data.py: same preparation as the baseline)
from config import get_device  # noqa: E402  (unet/config.py: auto -> cuda, mps, cpu)

DATA = REPO / "out" / "train" / "lite"
FAINT_DEPTH = 4.0
POS_WEIGHT = 2.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # model
    p.add_argument("--widths", default="16,32,64,128,256", help="channels per level (depth = count - 1)")
    p.add_argument("--conv", default="dense", choices=["dense", "ds", "ghost"])
    p.add_argument("--n-conv", type=int, default=2, help="convolutions per block")
    p.add_argument("--norm", default="group", choices=["group", "batch", "none"])
    p.add_argument("--decoder", default="concat", choices=["concat", "add", "half"])
    p.add_argument("--up", default="transpose", choices=["transpose", "bilinear"])
    # training
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3, help="peak learning rate")
    p.add_argument("--sched", default="cosine", choices=["cosine", "onecycle"])
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--crop", type=int, default=0, help="train on random crops of this size (0 = whole images)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto (CUDA, then Apple MPS, then CPU), cpu, mps or cuda")
    p.add_argument("--threads", type=int, default=0, help="torch threads (0 = PyTorch default)")
    p.add_argument("--channels-last", action="store_true",
                   help="NHWC memory layout (faster convolutions on CPU; same results up to rounding)")
    p.add_argument("--eval-every", type=int, default=1, help="evaluate every n epochs (and always at the end)")
    p.add_argument("--train", nargs="+", default=[str(DATA / "train_sweep")])
    p.add_argument("--val", nargs="+", default=[str(DATA / "val_sweep")])
    p.add_argument("--limit", type=int, default=None, help="use at most this many training images")
    p.add_argument("--out", default=str(DATA / "runs" / "run"))
    return p.parse_args(argv)


# --------------------------------------------------------------------------
# Loss: BCE + soft Dice (as unet/losses.py "bce_dice", without the false-spot term)
# --------------------------------------------------------------------------

def bce_dice(z, y, pos_weight=POS_WEIGHT):
    bce = F.binary_cross_entropy_with_logits(z, y, pos_weight=torch.tensor(pos_weight, dtype=z.dtype, device=z.device))
    p = torch.sigmoid(z)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + dice


# --------------------------------------------------------------------------
# Batches straight from one in-memory tensor
# --------------------------------------------------------------------------

class Batches:
    """Shuffled batches with random horizontal / vertical flips (never transposes:
    scan lines are horizontal) and optional random crops, done on whole batches."""

    def __init__(self, X, Y, batch, crop=0, seed=0):
        self.X, self.Y = torch.from_numpy(X), torch.from_numpy(Y)
        self.batch, self.crop = batch, crop
        self.g = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.X) // self.batch

    def __iter__(self):
        order = torch.randperm(len(self.X), generator=self.g)
        H, W = self.X.shape[-2:]
        for i in range(len(self)):
            idx = order[i * self.batch:(i + 1) * self.batch]
            x, y = self.X[idx], self.Y[idx]
            if self.crop:
                c = self.crop
                r = torch.randint(0, H - c + 1, (len(idx),), generator=self.g)
                q = torch.randint(0, W - c + 1, (len(idx),), generator=self.g)
                x = torch.stack([x[k, :, r[k]:r[k] + c, q[k]:q[k] + c] for k in range(len(idx))])
                y = torch.stack([y[k, :, r[k]:r[k] + c, q[k]:q[k] + c] for k in range(len(idx))])
            fh = torch.rand(len(idx), generator=self.g) < 0.5
            fv = torch.rand(len(idx), generator=self.g) < 0.5
            x = torch.where(fh[:, None, None, None], x.flip(-1), x)
            y = torch.where(fh[:, None, None, None], y.flip(-1), y)
            x = torch.where(fv[:, None, None, None], x.flip(-2), x)
            y = torch.where(fv[:, None, None, None], y.flip(-2), y)
            yield x.contiguous(), y.contiguous()


def lr_lambda(kind, total, warmup):
    if kind == "onecycle":  # linear warm-up over 30 %, cosine down to 1/1000 (OneCycleLR shape)
        up = max(1, int(0.3 * total))

        def f(step):
            if step < up:
                return 0.04 + 0.96 * step / up
            t = min(1.0, (step - up) / max(1, total - up))
            return 1e-3 + (1 - 1e-3) * 0.5 * (1 + math.cos(math.pi * t))
        return f

    def f(step):  # the baseline: linear warm-up for one epoch, cosine down to 1 %
        if step < warmup:
            return (step + 1) / warmup
        t = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))
    return f


@torch.no_grad()
def evaluate(net, X, Y, inst, depths, batch=50, device="cpu"):
    net.eval()
    probs, loss = [], 0.0
    for i in range(0, len(X), batch):
        x, y = torch.from_numpy(X[i:i + batch]).to(device), torch.from_numpy(Y[i:i + batch]).to(device)
        z = net(x)
        loss += float(bce_dice(z, y)) * len(x)
        probs.append(torch.sigmoid(z)[:, 0].cpu().numpy())
    net.train()
    p = np.concatenate(probs)
    a, b = p > 0.5, Y[:, 0] > 0.5
    rec = object_recall(p, inst, depths)
    faint = rec["bins"].index(FAINT_DEPTH)
    return dict(loss=loss / len(X), dice=float(2 * (a & b).sum() / max(1, a.sum() + b.sum())),
                recall=float(rec["found"].sum() / max(1, rec["total"].sum())),
                faint_recall=float(rec["found"][:faint].sum() / max(1, rec["total"][:faint].sum())),
                false_regions_per_image=rec["false_regions"] / len(X))


def main(argv=None):
    a = parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    device = get_device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    X, Y, _, _ = load_shards(a.train, 2, a.limit, sweep=True)
    Xv, Yv, instv, depv = load_shards(a.val, 2, sweep=True)
    net = build(in_ch=X.shape[1], out_ch=1, widths=a.widths, conv=a.conv, n_conv=a.n_conv, norm=a.norm,
                decoder=a.decoder, up=a.up, seed=a.seed)
    n_par, macs = count_params(net), count_macs(net, (1, X.shape[1], 128, 128))
    print(f"train {X.shape}, validation {Xv.shape}; {n_par:,} parameters, {macs / 1e6:.0f} M MACs per 128 px image; "
          f"{device}, {torch.get_num_threads()} threads", flush=True)
    fmt = torch.channels_last if a.channels_last else torch.contiguous_format
    net = net.to(device).to(memory_format=fmt)
    batches = Batches(X, Y, a.batch, a.crop, a.seed)
    decay = [p for p in net.parameters() if p.ndim == 4]
    other = [p for p in net.parameters() if p.ndim != 4]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": other, "weight_decay": 0.0}], lr=a.lr)
    total = len(batches) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.sched, total, len(batches)))
    meta0 = dict(bin=2, sweep=True, args=vars(a), params=n_par, macs=macs)
    rows, best, t_train = [], -float("inf"), 0.0
    for epoch in range(1, a.epochs + 1):
        t0 = time.perf_counter()
        tl = 0.0
        for x, y in batches:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = bce_dice(net(x.contiguous(memory_format=fmt)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 12.0)
            opt.step()
            sched.step()
            tl += loss.item()
        dt = time.perf_counter() - t0
        t_train += dt
        row = dict(epoch=epoch, train_loss=tl / len(batches), epoch_s=dt, train_s=t_train)
        if epoch % a.eval_every == 0 or epoch == a.epochs:
            t1 = time.perf_counter()
            ev = evaluate(net, Xv, Yv, instv, depv, device=device)
            row.update({f"val_{k}": v for k, v in ev.items()}, eval_s=time.perf_counter() - t1)
            print(f"epoch {epoch}: train {row['train_loss']:.4f}  val {ev['loss']:.4f}  Dice {ev['dice']:.3f}  "
                  f"recall {ev['recall']:.3f} (faint {ev['faint_recall']:.3f})  false/img "
                  f"{ev['false_regions_per_image']:.2f}  {dt:.1f} s/epoch, {t_train / 60:.1f} min training", flush=True)
            meta = dict(meta0, epoch=epoch, train_s=t_train, val=ev)
            save_model(net, out / "last.pt", **meta)
            score = ev["dice"] - (10 if ev["false_regions_per_image"] > 0.5 else 0)
            if score > best:
                best = score
                save_model(net, out / "weights.pt", **meta)
        rows.append(row)
        with open(out / "log.csv", "w", newline="") as fh:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            wr = csv.DictWriter(fh, keys, restval="")
            wr.writeheader()
            wr.writerows(rows)
    (out / "summary.json").write_text(json.dumps(dict(params=n_par, macs=macs, train_s=t_train, epochs=a.epochs,
                                                      args=vars(a), final=rows[-1]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
