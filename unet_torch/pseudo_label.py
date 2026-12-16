#!/usr/bin/env python3
"""Self-training data: pseudo-label the real sweeps with a trained teacher
(ELIT-style, Ghosh et al. 2021), keeping only labels that are consistent with
the fixed defect positions, and write them as shards train.py can mix in.

    python unet_torch/pseudo_label.py --teacher runs/epochs40/weights.pt+runs/epochs40_seed1/weights.pt
    python unet_torch/train.py --train synthetic_output/train2 synthetic_output/pseudo ...

For every source (default D1, D3, D4; D2 stays held out):
  1. The teacher (flip-averaged; "a.pt+b.pt" averages several) predicts on the
     averaged image at each bias; hysteresis --high / --low gives regions.
  2. Consistency: a region is kept only if regions lie within --radius px of
     it in at least --min-support of the --window neighbouring biases on each
     side. Defects do not move (only drift slowly), so an isolated region is
     most likely false.
  3. Ignore masks: where the neighbours agree on a spot but this bias has no
     kept region (a faint spot the teacher missed), and around every dropped
     region, the loss is switched off instead of teaching "no spot here".
  4. Inputs: the averaged image and each single frame at that bias, all with
     the label of the averaged image. Single frames are noisier, so the
     student learns to find the spot from less signal (the label comes from
     the cleaner average, as in Noise2Noise-style supervision).

Output: shard_000.npz (images, labels, ignore) and a preview.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO / "synthetic"))
import benchmark as B  # noqa: E402
from data import prepare  # noqa: E402


def predict_full(net, flat, b):
    p = B.predict(net, prepare(flat, b)[None, None])[0]
    p = ndimage.zoom(p, b, order=1)
    full = np.zeros(flat.shape, np.float32)
    hh, ww = min(p.shape[0], full.shape[0]), min(p.shape[1], full.shape[1])
    full[:hh, :ww] = p[:hh, :ww]
    return full


def main(argv=None):
    import common as cm
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", required=True, help="weights; a.pt+b.pt for an ensemble")
    p.add_argument("--sources", nargs="+", default=["1", "3", "4"])
    p.add_argument("--high", type=float, default=0.6)
    p.add_argument("--low", type=float, default=0.35)
    p.add_argument("--min-area", type=int, default=20)
    p.add_argument("--radius", type=float, default=None, help="consistency radius in px (default 0.08 x size)")
    p.add_argument("--window", type=int, default=3, help="neighbouring biases on each side")
    p.add_argument("--min-support", type=int, default=2)
    p.add_argument("--no-frames", action="store_true", help="only the averaged images, no single frames")
    p.add_argument("--out", default=str(REPO / "synthetic_output" / "pseudo"))
    a = p.parse_args(argv)
    net, meta = B.load_any(a.teacher)
    b = meta.get("bin", 2)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    imgs, labs, igns, previews = [], [], [], []
    for src in a.sources:
        avg = cm.load_images([src])
        frames = [] if a.no_frames else cm.load_images([src], average=False)
        avg.sort(key=lambda im: im.bias)
        regs, flats = [], []
        for im in avg:
            flat, _, _ = cm.flatten_and_detect(im, cm.default_fwhm_nm(im))
            flats.append(flat)
            regs.append(B.hysteresis(predict_full(net, flat, b), a.high, a.low, a.min_area))
        H = flats[0].shape[0]
        R = a.radius or 0.08 * H
        cents = [ndimage.center_of_mass(l > 0, l, np.arange(1, l.max() + 1)) if l.max() else [] for l in regs]
        kept_n = drop_n = miss_n = 0
        for i, im in enumerate(avg):
            nb = [j for j in range(i - a.window, i + a.window + 1) if j != i and 0 <= j < len(avg)]
            lab = np.zeros(regs[i].shape, np.uint8)
            ign = np.zeros(regs[i].shape, bool)
            k = 0
            for r, c in enumerate(cents[i]):
                support = sum(any(np.hypot(c[0] - d[0], c[1] - d[1]) < R for d in cents[j]) for j in nb)
                reg = regs[i] == r + 1
                if support >= a.min_support:
                    k += 1
                    lab[reg] = k
                    kept_n += 1
                else:
                    ign |= ndimage.binary_dilation(reg, iterations=3)
                    drop_n += 1
            # neighbours agree on a spot that this bias lacks -> ignore there
            pts = [d for j in nb for d in cents[j]]
            for d in pts:
                close = [e for e in pts if np.hypot(e[0] - d[0], e[1] - d[1]) < R]
                if len(close) >= a.min_support + 1 and not any(
                        np.hypot(c[0] - d[0], c[1] - d[1]) < R for c in cents[i]):
                    ign |= cm.disk(lab.shape, d[0], d[1], R)
                    miss_n += 1
            ign &= lab == 0
            inputs = [flats[i]]
            for fr in frames:
                if abs(fr.bias - im.bias) < 0.051 and fr.shape == im.shape:
                    fl, _, _ = cm.flatten_and_detect(fr, cm.default_fwhm_nm(fr))
                    inputs.append(fl)
            for x in inputs:
                imgs.append(x.astype(np.float32))
                labs.append(lab)
                igns.append(ign.astype(np.uint8))
            if i % 8 == 0:
                previews.append((im.name, flats[i], lab, ign))
        print(f"D{src}: {len(avg)} biases, kept {kept_n} regions, dropped {drop_n}, "
              f"ignore patches for {miss_n} missed neighbour spots; {len(imgs)} images so far", flush=True)
    np.savez_compressed(out / "shard_000.npz", images=np.stack(imgs), labels=np.stack(labs), ignore=np.stack(igns))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(previews)
    fig, axs = plt.subplots(int(np.ceil(n / 6)), 6, figsize=(13, 2.3 * np.ceil(n / 6)), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, (name, flat, lab, ign) in zip(axs.flat, previews):
        lo, hi = np.percentile(flat, [1, 99])
        ax.imshow(flat, cmap="magma", vmin=lo, vmax=hi)
        if lab.any():
            ax.contour(lab > 0, [0.5], colors="c", linewidths=1)
        if ign.any():
            ax.contour(ign, [0.5], colors="w", linestyles=":", linewidths=1)
        ax.set_title(name, fontsize=8)
    fig.suptitle("pseudo-labels (cyan) and ignored areas (white dotted)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "preview.png", dpi=90)
    print(f"wrote {len(imgs)} images to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
