#!/usr/bin/env python3
"""Export PyTorch U-Net weights (.pt) to the numpy format (.npz) used by
numpy_unet.py, so predictions run without PyTorch.

    python unet/export_numpy.py                                  # bundled weights
    python unet/export_numpy.py out/train/unet_k3_fp10_s0/weights.pt
    python unet/export_numpy.py weights.pt --check               # also compare both outputs

Writes <name>.npz next to the .pt file (or --out). python afm.py train runs this
after training, so a trained run has both weights.pt and weights.npz.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402
import numpy_unet as nu  # noqa: E402


def export(pt_path, out=None):
    import torch
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    out = Path(out) if out else Path(pt_path).with_suffix(".npz")
    sd = {k: v.detach().cpu().numpy() for k, v in ck["state_dict"].items()}
    nu.save_npz(out, sd, ck["config"], ck.get("meta", {}))
    return out


def check(pt_path, npz_path, size=128, seed=0):
    """Max difference between the PyTorch and numpy logits on random input."""
    import torch
    from model import load_model
    net, _ = load_model(str(pt_path))
    net.eval()
    nnet = nu.NumpyUNet.load(npz_path)
    x = np.random.default_rng(seed).normal(size=(2, net.config["in_ch"], size, size)).astype(np.float32)
    with torch.no_grad():
        ref = net(torch.from_numpy(x)).numpy()
    got = nnet(x)
    return float(np.abs(ref - got).max()), float(np.abs(ref).max())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", nargs="?", default=str(C.BUNDLED_WEIGHTS), help=".pt file")
    p.add_argument("--out", default=None, help="output .npz (default: next to the .pt)")
    p.add_argument("--check", action="store_true", help="compare PyTorch and numpy outputs")
    args = p.parse_args(argv)
    out = export(args.weights, args.out)
    print(f"Wrote {out}")
    if args.check:
        diff, scale = check(args.weights, out)
        print(f"max |torch - numpy| logit difference on random input: {diff:.2e} (logits up to {scale:.1f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
