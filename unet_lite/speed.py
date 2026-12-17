#!/usr/bin/env python3
"""Time one training step (forward + backward + AdamW) of each model variant on
random data, so speed is compared on the same machine and thread count without
the noise of data loading or other jobs.

    python unet_lite/speed.py --threads 4 --out out/train/lite/speed_4t.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import build, count_macs, count_params  # noqa: E402

VARIANTS = {
    "baseline": dict(),
    "w8": dict(widths="8,16,32,64,128"),
    "w4": dict(widths="4,8,16,32,64"),
    "w2": dict(widths="2,4,8,16,32"),
    "w8_d3": dict(widths="8,16,32,64"),
    "w16_d3": dict(widths="16,32,64,128"),
    "const16": dict(widths="16,16,16,16,16"),
    "const8": dict(widths="8,8,8,8,8"),
    "ds": dict(conv="ds"),
    "ghost": dict(conv="ghost"),
    "w8_ds": dict(widths="8,16,32,64,128", conv="ds"),
    "w8_ghost": dict(widths="8,16,32,64,128", conv="ghost"),
    "w8_n1": dict(widths="8,16,32,64,128", n_conv=1),
    "w8_add_bil": dict(widths="8,16,32,64,128", decoder="add", up="bilinear"),
    "w8_bn": dict(widths="8,16,32,64,128", norm="batch"),
    "w8_nonorm": dict(widths="8,16,32,64,128", norm="none"),
    "half16": dict(widths="16,16,16,16,16", decoder="half"),
    "half16_ghost": dict(widths="16,16,16,16,16", decoder="half", conv="ghost"),
    "half8": dict(widths="8,8,8,8,8", decoder="half"),
}


def time_step(net, batch, size, reps, channels_last=False):
    x = torch.randn(batch, 3, size, size)
    y = (torch.rand(batch, 1, size, size) > 0.95).float()
    if channels_last:
        net = net.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(3):  # warm-up
        loss = lossf(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        loss = lossf(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        t.append(time.perf_counter() - t0)
    t.sort()
    return t[len(t) // 2]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--extra", action="store_true", help="also time 64 px crops and channels-last memory")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    rows = []
    for name, cfg in VARIANTS.items():
        if a.only and name not in a.only:
            continue
        net = build(in_ch=3, seed=0, **cfg)
        row = dict(variant=name, params=count_params(net), mmacs=round(count_macs(net) / 1e6, 1), threads=a.threads,
                   ms_step=round(1e3 * time_step(net, a.batch, a.size, a.reps), 1))
        if a.extra:
            row["ms_step_crop64"] = round(1e3 * time_step(build(in_ch=3, seed=0, **cfg), a.batch, 64, a.reps), 1)
            row["ms_step_chlast"] = round(1e3 * time_step(build(in_ch=3, seed=0, **cfg), a.batch, a.size, a.reps,
                                                          channels_last=True), 1)
        rows.append(row)
        print(row, flush=True)
    if a.out:
        with open(a.out, "w", newline="") as fh:
            wr = csv.DictWriter(fh, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
