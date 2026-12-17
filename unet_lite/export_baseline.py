#!/usr/bin/env python3
"""Turn a unet_lite checkpoint into the checkpoint format of unet/ so that the
existing prediction path (numpy backend included) can use it:

    python unet_lite/export_baseline.py out/train/lite/runs/C_w8_s0/last.pt out/train/lite/w8.pt
    python unet/export_numpy.py out/train/lite/w8.pt --check      # -> out/train/lite/w8.npz
    WEIGHTS=out/train/lite/w8.npz ./afm.sh run 2

Only models built from the baseline's parts convert: dense convolutions, two per
block, GroupNorm, concatenated skips, transposed-convolution upsampling and
channels doubling per level (any first width, any depth). The narrower and
shallower winners of the comparison (widths 8-128, depth 3 or 4) are such models.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import load_model, parse_widths  # noqa: E402


def to_baseline(net):
    c = net.config
    widths = parse_widths(c["widths"])
    base, depth = widths[0], len(widths) - 1
    plain = (c["conv"] == "dense" and c["n_conv"] == 2 and c["norm"] == "group" and c["decoder"] == "concat"
             and c["up"] == "transpose" and widths == [base * 2 ** d for d in range(depth + 1)])
    if not plain:
        raise SystemExit(f"{c} is not built from the baseline's parts; it cannot run in unet/")
    pos = {"0.0": "0", "0.1": "1", "1.0": "3", "1.1": "4"}
    sd = {}
    for k, v in net.state_dict().items():
        p = k.split(".")
        if p[0] in ("enc", "dec"):
            k = ".".join(p[:2] + [pos[".".join(p[2:4])]] + p[4:])
        elif p[0] == "bottleneck":
            k = ".".join(p[:1] + [pos[".".join(p[1:3])]] + p[3:])
        elif p[0] == "up":
            k = ".".join(p[:2] + p[3:])  # drop ".op"
        sd[k] = v
    config = dict(in_ch=c["in_ch"], out_ch=c["out_ch"], base=base, depth=depth, groups=c["groups"], seed=c["seed"],
                  arch="unet")
    return config, sd


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights")
    p.add_argument("out")
    a = p.parse_args(argv)
    net, meta = load_model(a.weights)
    config, sd = to_baseline(net)
    meta = dict(meta, bin=meta.get("bin", 2), sweep=True, fp_weight=0.0, loss="bce_dice", source=str(a.weights))
    torch.save(dict(config=config, state_dict=sd, meta=meta), a.out)
    print(f"wrote {a.out}: unet/ U-Net, base {config['base']}, depth {config['depth']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
