#!/usr/bin/env python3
"""Train the neighbouring-bias ("sweep") U-Net: each input is a stack of the
frames at bias - 0.1 V, bias and bias + 0.1 V (config.SWEEP_K = 3), made by
make_synthetic.py --sweep 3. Settings live in config.py; flags override them.

    python afm.py train                               # data + training, from the repo root
    python unet/train.py                         # data already made
    python unet/train.py --device mps --epochs 40 --seed 1 --out out/train/sweep_s1

At start it prints "N input channel(s)": 3 means the sweep model. The best
epoch (config.SELECT_BY, among epochs with at most config.MAX_FALSE_REGIONS
false regions per validation image) is saved to <out>/weights.pt, the latest
to <out>/last.pt; <out>/log.csv and <out>/curves.png track training, and
<out>/false_marks.csv flags every false region on the validation set at every
epoch (image, position, size, probability, distance to the nearest true spot).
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402
from data import SpotDataset, load_shards, object_recall, sample_weights  # noqa: E402
from model import ARCHS, build, load_model, save_model  # noqa: E402
from losses import LOSSES, make_loss  # noqa: E402
from model import load_numpy_weights  # noqa: E402


def parse_args(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if "--sensitive" in argv:  # apply config.SENSITIVE before the defaults are read
        for k, v in C.SENSITIVE.items():
            setattr(C, k, v)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sensitive", action="store_true",
                   help="use config.SENSITIVE: Tversky loss, faint oversampling, noise augmentation, "
                        "checkpoint by faint-spot recall")
    p.add_argument("--device", default=None, help=f"cuda / mps / cpu / auto (config: {C.DEVICE})")
    p.add_argument("--epochs", type=int, default=C.EPOCHS)
    p.add_argument("--batch", type=int, default=C.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=C.LR, help="peak learning rate")
    p.add_argument("--sched", default=C.LR_SCHEDULE, choices=["onecycle", "cosine"],
                   help="learning-rate schedule (config.LR_SCHEDULE); cosine was the default before 2026-12-17, with --lr 2e-3")
    p.add_argument("--loss", default=C.LOSS, choices=LOSSES)
    p.add_argument("--fp-weight", type=float, default=C.FP_WEIGHT,
                   help="weight of the false-spot penalty (peak probability per tile away from true spots); 0 = off")
    p.add_argument("--fp-window", type=int, default=C.FP_WINDOW, help="tile size of the false-spot penalty, in input px")
    p.add_argument("--target", default=C.TARGET, choices=["core", "halo", "both"],
                   help="what to segment: core = half-max regions (the spot model), halo = the wider "
                        "regions out to make_synthetic.py --halo-level (the halo model used by "
                        "predict.py --halo-weights to reject false spots and to keep spot tails out "
                        "of the background current), both = one joint net with two output "
                        "channels (0 core, 1 halo) sharing one encoder and decoder")
    p.add_argument("--arch", default="unet", choices=list(ARCHS), help="architecture (only the plain U-Net, model.py)")
    p.add_argument("--base", type=int, default=C.BASE_CHANNELS, help="channels of the first level")
    p.add_argument("--seed", type=int, default=C.SEED)
    p.add_argument("--two-channel", action="store_true",
                   help="input the image and the Trace - Retrace difference (needs shards with diffs)")
    p.add_argument("--init-encoder", default=None,
                   help="copy matching weights (e.g. a pretext model from pretrain_n2n.py) before training")
    p.add_argument("--faint-oversample", type=float, default=C.FAINT_OVERSAMPLE)
    p.add_argument("--noise-prob", type=float, default=C.NOISE_AUG_PROB)
    p.add_argument("--select-by", default=C.SELECT_BY, choices=["dice", "faint_recall"])
    p.add_argument("--train", nargs="+", default=[str(d) for d in C.TRAIN_DIRS])
    p.add_argument("--val", nargs="*", default=[str(d) for d in C.VAL_DIRS])
    p.add_argument("--out", default=str(C.OUT_DIR))
    p.add_argument("--limit", type=int, default=None, help="use at most this many training images")
    p.add_argument("--init", default=None, help="start from weights (.pt, or numpy-format .npz)")
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--sweep-k", type=int, default=C.SWEEP_K,
                   help="frames per input stack; must match make_synthetic.py --sweep")
    args = p.parse_args(argv)
    args.sweep = True  # this folder only trains the neighbouring-bias model
    if args.two_channel:
        p.error("--two-channel is not available for the sweep model")
    return args


def lr_lambda(total, warmup, kind="cosine"):
    if kind == "onecycle":  # one-cycle (Smith & Topin 2019): linear warm-up over 30 %, cosine down to 1/1000
        up = max(1, int(0.3 * total))

        def g(step):
            if step < up:
                return 0.04 + 0.96 * step / up
            t = min(1.0, (step - up) / max(1, total - up))
            return 1e-3 + (1 - 1e-3) * 0.5 * (1 + math.cos(math.pi * t))
        return g

    def f(step):  # linear warm-up for `warmup` steps, cosine down to 1 %
        if step < warmup:
            return (step + 1) / warmup
        t = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))
    return f


@torch.no_grad()
def evaluate(net, X, Y, inst, depths, device, loss_fn, batch=32):
    net.eval()
    probs, losses = [], []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i:i + batch]).to(device)
        y = torch.from_numpy(Y[i:i + batch]).to(device)
        z = net(x)
        losses.append(float(loss_fn(z, y)) * len(x))
        probs.append(torch.sigmoid(z).float().cpu().numpy())
    P = np.concatenate(probs)
    p = P[:, 0]
    a, b = p > 0.5, Y[:, 0] > 0.5
    dice = float(2 * (a & b).sum() / max(1, a.sum() + b.sum()))
    extra = {}
    if P.shape[1] > 1:  # joint model: channel 1 is the halo
        ah, bh = P[:, 1] > 0.5, Y[:, 1] > 0.5
        extra["halo_dice"] = float(2 * (ah & bh).sum() / max(1, ah.sum() + bh.sum()))
    rec = object_recall(p, inst, depths)
    faint = rec["bins"].index(C.FAINT_DEPTH) if C.FAINT_DEPTH in rec["bins"] else 5
    fr = rec["found"][:faint].sum() / max(1, rec["total"][:faint].sum())
    return dict(loss=sum(losses) / len(X), dice=dice, faint_recall=float(fr),
                recall=float(rec["found"].sum() / max(1, rec["total"].sum())),
                false_regions_per_image=rec["false_regions"] / len(X), by_depth=rec, **extra)


def fmt_depth(rec):
    b = rec["bins"]
    out = []
    for j in range(len(b) - 1):
        if rec["total"][j]:
            hi = "+" if b[j + 1] > 1e8 else f"-{b[j + 1]:g}"
            out.append(f"{b[j]:g}{hi}: {rec['found'][j] / rec['total'][j]:.2f}")
    return "  ".join(out)


def plot_curves(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(ep, [r["train_loss"] for r in rows], "o-", ms=3, label="train")
    ax[0].plot(ep, [r["val_loss"] for r in rows], "o-", ms=3, label="validation")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("loss")
    ax[0].legend(frameon=False)
    ax[1].plot(ep, [r["val_dice"] for r in rows], "o-", ms=3, label="pixel Dice")
    ax[1].plot(ep, [r["val_recall"] for r in rows], "o-", ms=3, label="spot recall")
    ax[1].plot(ep, [r["val_faint_recall"] for r in rows], "o-", ms=3, label=f"recall, depth < {C.FAINT_DEPTH:g}")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylim(0, 1)
    ax[1].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    C.setup_threads()
    device = C.get_device(args.device)
    torch.manual_seed(args.seed)
    print(f"device: {device}")
    print(f"target: {args.target} ({dict(core='half-max cores', halo='halos', both='cores (channel 0) and halos (channel 1), one net')[args.target]})")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, Y, inst, depths = load_shards(args.train, C.BIN, args.limit, args.two_channel, args.sweep, args.target)
    if X.shape[1] != args.sweep_k:
        sys.exit(f"training data has {X.shape[1]} frames per stack, but --sweep-k is {args.sweep_k}")
    import data as _data
    W = _data.LAST_WEIGHTS
    if args.val:
        Xv, Yv, instv, depv = load_shards(args.val, C.BIN, two_channel=args.two_channel, sweep=args.sweep,
                                          target=args.target)
    else:
        n = max(1, len(X) // 10)
        X, Xv, Y, Yv = X[:-n], X[-n:], Y[:-n], Y[-n:]
        inst, instv, depths, depv = inst[:-n], inst[-n:], depths[:-n], depths[-n:]
    print(f"train {X.shape}, validation {Xv.shape}")

    ds = SpotDataset(X, Y, True, args.noise_prob, C.NOISE_AUG_MAX, args.seed, W)
    w = sample_weights(depths, C.FAINT_DEPTH, args.faint_oversample)
    sampler = torch.utils.data.WeightedRandomSampler(torch.from_numpy(w), len(ds), replacement=True,
                                                     generator=torch.Generator().manual_seed(args.seed))
    dl = torch.utils.data.DataLoader(ds, args.batch, sampler=sampler, num_workers=C.NUM_WORKERS,
                                     drop_last=True, pin_memory=device.type == "cuda")
    n_faint = sum(any(v < C.FAINT_DEPTH for v in d.values()) for d in depths)
    print(f"{n_faint} of {len(w)} training images contain a faint spot "
          f"(depth < {C.FAINT_DEPTH:g}); drawn {args.faint_oversample:g}x as often")

    out_ch = Y.shape[1]  # 2 for --target both
    if args.init and args.init.endswith(".npz"):
        net, _ = load_numpy_weights(args.init)
    elif args.init:
        net, _ = load_model(args.init)
    else:
        net = build(args.arch, in_ch=X.shape[1], out_ch=out_ch, base=args.base, depth=C.DEPTH, groups=C.GROUPS,
                    seed=args.seed)
    if args.init_encoder:
        src = torch.load(args.init_encoder, map_location="cpu", weights_only=False)["state_dict"]
        own = net.state_dict()
        same = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape and not k.startswith("head")}
        own.update(same)
        net.load_state_dict(own)
        print(f"initialised {len(same)} of {len(own)} tensors from {args.init_encoder}")
    net.to(device)
    print(f"{net.config.get('arch', 'unet')}: {sum(p.numel() for p in net.parameters()):,} parameters, "
          f"{X.shape[1]} input channel(s)")
    loss_fn = make_loss(args.loss, C.TVERSKY_ALPHA, C.TVERSKY_BETA, C.POS_WEIGHT, args.fp_weight, args.fp_window)
    if out_ch > 1:  # joint model: the same loss on every output channel, summed (Dice per channel)
        one = loss_fn

        def loss_fn(z, y, w=None):
            return sum(one(z[:, c:c + 1], y[:, c:c + 1], w) if w is not None else one(z[:, c:c + 1], y[:, c:c + 1])
                       for c in range(z.shape[1]))
    print(f"loss {args.loss} + {args.fp_weight:g} x false-spot penalty, faint oversampling {args.faint_oversample:g}x, noise augmentation p={args.noise_prob:g}, "
          f"checkpoint by {args.select_by}; {args.sched} schedule, peak lr {args.lr:g}")
    decay = [p for n, p in net.named_parameters() if p.ndim == 4]
    no_decay = [p for n, p in net.named_parameters() if p.ndim != 4]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": C.WEIGHT_DECAY},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    total = len(dl) * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, int(C.WARMUP_EPOCHS * len(dl)), args.sched))
    use_amp = C.AMP and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rows, best, start = [], -float("inf"), time.time()
    for epoch in range(1, args.epochs + 1):
        net.train()
        tl, n = 0.0, 0
        for x, y, w in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True) if W is not None else None
            with torch.autocast(device.type, enabled=use_amp):
                loss = loss_fn(net(x), y, w) if w is not None else loss_fn(net(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), C.GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
            n += 1
        ev = evaluate(net, Xv, Yv, instv, depv, device, loss_fn)
        row = dict(epoch=epoch, train_loss=tl / max(1, n), val_loss=ev["loss"], val_dice=ev["dice"],
                   val_recall=ev["recall"], val_faint_recall=ev["faint_recall"],
                   false_regions_per_image=ev["false_regions_per_image"],
                   **({"val_halo_dice": ev["halo_dice"]} if "halo_dice" in ev else {}),
                   minutes=(time.time() - start) / 60)
        rows.append(row)
        print(f"epoch {epoch}: train {row['train_loss']:.4f}  val {ev['loss']:.4f}  Dice {ev['dice']:.3f}  "
              f"recall {ev['recall']:.3f} (faint {ev['faint_recall']:.3f})  "
              f"false regions/img {ev['false_regions_per_image']:.2f}  "
              + (f"halo Dice {ev['halo_dice']:.3f}  " if "halo_dice" in ev else "")
              + f"{row['minutes']:.1f} min\n"
              f"    recall by depth: {fmt_depth(ev['by_depth'])}", flush=True)
        # flag every false mark on the synthetic validation set (all epochs, for later study)
        marks = ev["by_depth"].pop("false_marks")
        with open(out / "false_marks.csv", "w" if epoch == 1 else "a", newline="") as fh:
            keys = ["epoch", "image", "row", "col", "area_px", "max_prob", "mean_prob", "dist_to_spot_px"]
            wr = csv.DictWriter(fh, keys)
            if epoch == 1:
                wr.writeheader()
            wr.writerows(dict(epoch=epoch, **m) for m in marks)
        meta = dict(bin=C.BIN, epoch=epoch, val={k: v for k, v in ev.items() if k != "by_depth"},
                    loss=args.loss, fp_weight=args.fp_weight, sched=args.sched, lr=args.lr, train_dirs=args.train, val_dirs=args.val, two_channel=args.two_channel,
                    sweep=args.sweep, target=args.target)
        save_model(net, out / "last.pt", **meta)
        score = ev["faint_recall"] if args.select_by == "faint_recall" else ev["dice"]
        if ev["false_regions_per_image"] > C.MAX_FALSE_REGIONS:
            score -= 10  # only epochs with few false regions compete on recall
        if score > best:
            best = score
            save_model(net, out / "weights.pt", **meta)
            print(f"    saved {out / 'weights.pt'} ({args.select_by} {score:.3f})")
        with open(out / "log.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        plot_curves(rows, out / "curves.png")
        if args.max_minutes and (time.time() - start) / 60 > args.max_minutes:
            print("time limit reached")
            break
    (out / "summary.json").write_text(json.dumps(dict(best=best, select_by=args.select_by, epochs=len(rows)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
