#!/usr/bin/env python3
"""Run the PyTorch U-Net on real .ibw images and show the spots it finds.

    python unet_torch/predict.py 1 --bias 1.0
    python unet_torch/predict.py 2 --threshold 0.4 --threshold-low 0.2   # more sensitive
    python unet_torch/predict.py 2 --sensitive        # the sensitivity-tuned weights
    python unet_torch/predict.py 3 --bin 4                               # 10 nm zooms
    python unet_torch/predict.py 1 --weights unet/weights/unet_spots_v1.npz   # the numpy model

Same preprocessing, outputs and comparison with the classical half-max borders
as unet/predict.py (see there), plus two sensitivity aids from config.py:

  * flip test-time augmentation: the probability is averaged over the four
    horizontal / vertical flips, which steadies faint, noisy spots;
  * hysteresis thresholding: a spot needs one pixel above --threshold and then
    covers every connected pixel above --threshold-low, so faint spots keep
    their full extent instead of breaking into fragments.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO / "synthetic"))
import config as C  # noqa: E402
from archs import load_model as load_arch  # noqa: E402
from data import flip, pad_to_multiple, prepare, prepare_pair, prepare_stack  # noqa: E402
from model import load_numpy_weights  # noqa: E402

import common as cm  # noqa: E402
import sort_spots as ss  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", help="dataset numbers (1-4), folders of .ibw files, or .ibw files")
    p.add_argument("--weights", default=None,
                   help="a .pt from train.py or a numpy .npz from unet/ (default: config.WEIGHTS, "
                        "else the bundled weights)")
    p.add_argument("--sensitive", action="store_true",
                   help="use the bundled sensitivity-tuned weights (finds more faint spots, larger regions)")
    p.add_argument("--device", default=None, help=f"cuda / mps / cpu / auto (config: {C.DEVICE})")
    p.add_argument("--bias", type=float, nargs="*", default=None, help="only these biases (V)")
    p.add_argument("--per-frame", action="store_true", help="one image per frame instead of per bias")
    p.add_argument("--bin", type=int, default=None, help="input binning (default: as trained)")
    p.add_argument("--threshold", type=float, default=C.THRESHOLD)
    p.add_argument("--threshold-low", type=float, default=C.THRESHOLD_LOW)
    p.add_argument("--no-tta", action="store_true", help="skip the flip averaging")
    p.add_argument("--min-area-px", type=int, default=C.MIN_AREA_PX)
    p.add_argument("--no-compare", action="store_true", help="skip the classical half-max comparison")
    p.add_argument("--tip-radius-nm", type=float, default=None,
                   help="tip contact radius; if given, the current density (A/cm^2) is reported as the "
                        "region's mean current over the contact area pi r^2")
    p.add_argument("--max-figures", type=int, default=12)
    p.add_argument("--out", default=str(REPO / "unet_output" / "torch_predictions"))
    p.add_argument("--show", action="store_true")
    return p.parse_args(argv)


def load_model(path, device, sensitive=False):
    if path is None and sensitive:
        path = C.BUNDLED_SENSITIVE
    if path is None:
        path = C.WEIGHTS if Path(C.WEIGHTS).exists() else C.BUNDLED_WEIGHTS
    path = str(path)
    if path.endswith(".npz"):
        net, meta = load_numpy_weights(path)
    else:
        net, meta = load_arch(path)
    return net.to(device).eval(), meta, path


@torch.no_grad()
def run_model(net, flat, b, device, tta=True, diff=None, stack=None):
    """diff: half the Trace - Retrace difference, for two-channel models.
    stack: flattened frames at neighbouring biases (centre in the middle), for sweep models."""
    if stack is not None:
        x = prepare_stack(stack, b)
    else:
        x = prepare_pair(flat, diff, b) if net.config["in_ch"] == 2 else prepare(flat, b)[None]
    xp, (h, w) = pad_to_multiple(x[None], 2 ** net.config["depth"])
    t = torch.from_numpy(np.ascontiguousarray(xp)).to(device)
    flips = [(), (-1,), (-2,), (-2, -1)] if tta else [()]
    prob = 0
    for f in flips:
        z = net(flip(t, f))
        prob = prob + (torch.flip(z, f) if f else z).sigmoid()
    prob = (prob / len(flips))[0, 0, :h, :w].float().cpu().numpy()
    if b > 1:
        prob = ndimage.zoom(prob, b, order=1)
    full = np.zeros(flat.shape, np.float32)
    hh, ww = min(prob.shape[0], flat.shape[0]), min(prob.shape[1], flat.shape[1])
    full[:hh, :ww] = prob[:hh, :ww]
    if hh < flat.shape[0]:
        full[hh:] = full[hh - 1]
    if ww < flat.shape[1]:
        full[:, ww:] = full[:, ww - 1:ww]
    return full


def hysteresis(prob, high, low, min_area):
    """Connected regions above `low` that reach `high` somewhere and are big enough."""
    lab, n = ndimage.label(prob > min(low, high))
    if n == 0:
        return lab
    idx = np.arange(1, n + 1)
    peak = np.asarray(ndimage.maximum(prob, lab, idx))
    size = np.asarray(ndimage.sum(np.ones_like(prob), lab, idx))
    keep = np.zeros(n + 1, bool)
    keep[1:] = (peak >= high) & (size >= min_area)
    out, _ = ndimage.label(keep[lab])
    return out


def classical(img, flat, dets, fwhm, sargs):
    out = []
    for det in dets:
        m, hm, reg = ss.measure(img, flat, det, dets, fwhm, sargs)
        if reg is not None:
            out.append((m, reg))
    return out


def draw_overlay(ax, img, flat, lab, refs, title):
    ext = [0, flat.shape[1] * img.dx, flat.shape[0] * img.dy, 0]
    lo, hi = np.percentile(flat, [1, 99])
    ax.imshow(flat, cmap="magma", vmin=lo, vmax=hi, extent=ext)
    X = (np.arange(flat.shape[1]) + 0.5) * img.dx
    Y = (np.arange(flat.shape[0]) + 0.5) * img.dy
    for m, reg in refs:
        ax.contour(X, Y, reg, [0.5], colors="lime" if m["good"] else "r",
                   linestyles="--" if m["good"] else ":", linewidths=1.0)
    for k in range(1, lab.max() + 1):
        ax.contour(X, Y, lab == k, [0.5], colors="c", linewidths=1.2)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def figure(img, flat, prob, lab, refs, path, show):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    ext = [0, flat.shape[1] * img.dx, flat.shape[0] * img.dy, 0]
    lo, hi = np.percentile(flat, [1, 99])
    im0 = axs[0].imshow(flat, cmap="magma", vmin=lo, vmax=hi, extent=ext)
    axs[0].set_title(f"{img.name}: flattened current (nA)")
    axs[0].set_xlabel("x (nm)")
    axs[0].set_ylabel("y (nm)")
    fig.colorbar(im0, ax=axs[0], fraction=0.046)
    im1 = axs[1].imshow(prob, cmap="viridis", vmin=0, vmax=1, extent=ext)
    axs[1].set_title("U-Net spot probability")
    axs[1].set_xlabel("x (nm)")
    fig.colorbar(im1, ax=axs[1], fraction=0.046)
    draw_overlay(axs[2], img, flat, lab, refs, "U-Net (cyan) vs half-max\n(green dashed: good, red dotted: bad)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    if not show:
        plt.close(fig)


def sweep_neighbours(images, k):
    """For sweep models: map each image to the k images of the same source at the
    neighbouring biases (0.1 V steps; the same frame of the pair in per-frame mode),
    centre in the middle. At the ends of the sweep the end image is repeated."""
    out, half = {}, k // 2
    by_src = {}
    for im in images:
        by_src.setdefault(im.source, []).append(im)
    for ims in by_src.values():
        ims = sorted(ims, key=lambda im: (round(im.bias, 2), im.name))
        biases = sorted({round(im.bias, 2) for im in ims})
        g = max(1, round(len(ims) / len(biases)))  # images per bias
        for i, im in enumerate(ims):
            out[id(im)] = [ims[min(max(i + d * g, i % g), len(ims) - g + i % g)]
                           for d in range(-half, half + 1)]
    return out


def region_current(img, reg, lab, tip_radius_nm=None, ring=(3, 8)):
    """Current read-off for one predicted region (all currents in nA).

    mean_current_nA   mean of the averaged current map over the region
    unc_repeat_nA     standard error from the repeats: every Trace and Retrace map
                      that was averaged (4 per bias, 2 per frame), std of the
                      per-scan region means / sqrt(n). Catches drift between scans.
    unc_noise_nA      noise of a mean over this region's shape: the region is moved
                      to 64 random places on the half Trace - Retrace difference map
                      (spots cancel, noise and scan-line streaks stay) and the spread
                      of those means is taken. Catches correlated noise that 2-4
                      repeats cannot estimate.
    unc_stat_nA       the larger of the two
    unc_border_nA     how much the mean moves if the border moves by 1 px: half the
                      difference between the 1-px-dilated and 1-px-eroded regions
    unc_total_nA      the two added in quadrature
    std_in_region_nA  pixel spread inside the region (how uneven the spot is, not an error)
    background_nA     mean in a ring 3-8 px outside the region, other spots excluded
    contrast_nA       region mean minus background, with its own uncertainty
    current_density_A_cm2  mean current / (pi r_tip^2), only with tip_radius_nm
    """
    scans = img.scans or [img.raw]
    others = ndimage.binary_dilation((lab > 0) & ~reg, iterations=2)
    bg = (ndimage.binary_dilation(reg, iterations=ring[1]) & ~ndimage.binary_dilation(reg, iterations=ring[0])
          & ~others)
    raw = img.raw
    mean = float(raw[reg].mean())
    n = len(scans)
    per_scan = np.array([s[reg].mean() for s in scans])
    repeat = float(per_scan.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    noise = 0.0
    if img.trace is not None and img.retrace is not None:
        d = 0.5 * (np.asarray(img.trace, float) - np.asarray(img.retrace, float))
        rng = np.random.default_rng(0)
        sh = rng.integers(0, d.shape, size=(64, 2))
        noise = cm.robust_std([d[np.roll(reg, tuple(v), (0, 1))].mean() for v in sh])
    stat = max(repeat, noise)
    grown = ndimage.binary_dilation(reg) & ~others
    shrunk = ndimage.binary_erosion(reg)
    border = 0.5 * abs(float(raw[grown].mean()) - float(raw[shrunk].mean())) if shrunk.any() else float("nan")
    out = dict(mean_current_nA=mean, unc_repeat_nA=repeat, unc_noise_nA=noise, unc_stat_nA=stat, unc_border_nA=border,
               unc_total_nA=float(np.hypot(stat, border)) if np.isfinite(border) else stat,
               std_in_region_nA=float(raw[reg].std()), n_scans=n,
               background_nA="", contrast_nA="", unc_contrast_nA="", current_density_A_cm2="",
               unc_density_A_cm2="")
    if bg.sum() >= 10:
        b = float(raw[bg].mean())
        per_c = np.array([s[reg].mean() - s[bg].mean() for s in scans])
        cs = max(float(per_c.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0, noise)
        out.update(background_nA=b, contrast_nA=mean - b,
                   unc_contrast_nA=float(np.hypot(cs, border)) if np.isfinite(border) else cs)
    if tip_radius_nm:
        area_cm2 = np.pi * (tip_radius_nm * 1e-7) ** 2
        out.update(current_density_A_cm2=mean * 1e-9 / area_cm2,
                   unc_density_A_cm2=out["unc_total_nA"] * 1e-9 / area_cm2)
    return out


def main(argv=None):
    args = parse_args(argv)
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C.setup_threads()
    device = C.get_device(args.device)
    net, meta, wpath = load_model(args.weights, device, args.sensitive)
    b = args.bin or meta.get("bin", C.BIN)
    print(f"Loaded {wpath} on {device} (epoch {meta.get('epoch')}), input bin {b}, "
          f"thresholds {args.threshold}/{args.threshold_low}, flip TTA {'off' if args.no_tta else 'on'}")
    sargs = ss.parse_args(["x"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images = cm.load_images(args.sources, average=not args.per_frame)
    sweep = bool(meta.get("sweep"))
    neighbours = sweep_neighbours(images, net.config["in_ch"]) if sweep else {}
    flat_cache = {}

    def flat_of(im):
        if id(im) not in flat_cache:
            flat_cache[id(im)] = cm.flatten_and_detect(im, cm.default_fwhm_nm(im))
        return flat_cache[id(im)]

    if args.bias:
        images = [im for im in images if any(abs(im.bias - v) < 0.051 for v in args.bias)]
    if not images:
        sys.exit("No images match")
    rows, per_src, ious = [], {}, []
    for n_img, img in enumerate(images):
        fwhm = cm.default_fwhm_nm(img)
        flat, dets, _ = flat_of(img)
        diff = ss.trace_retrace_diff(img) if net.config["in_ch"] == 2 and not sweep else None
        stack = [flat_of(im)[0] for im in neighbours[id(img)]] if sweep else None
        prob = run_model(net, flat, b, device, not args.no_tta, diff, stack)
        if not sweep:
            flat_cache.pop(id(img), None)
        lab = hysteresis(prob, args.threshold, args.threshold_low, args.min_area_px)
        refs = [] if args.no_compare else classical(img, flat, dets, fwhm, sargs)
        med = np.median(flat)
        start = len(rows)
        for k in range(1, lab.max() + 1):
            reg = lab == k
            yy, xx = np.nonzero(reg)
            row = dict(image=img.name, source=img.source, bias=img.bias, spot=k,
                       area_nm2=reg.sum() * img.dx * img.dy,
                       eq_diam_nm=2 * np.sqrt(reg.sum() / np.pi) * img.dx,
                       x_nm=(xx.mean() + 0.5) * img.dx, y_nm=(yy.mean() + 0.5) * img.dy,
                       polarity="bright" if flat[reg].mean() > med else "dark",
                       max_prob=float(prob[reg].max()), mean_prob=float(prob[reg].mean()),
                       touches_edge=bool(reg[0].any() or reg[-1].any() or reg[:, 0].any() or reg[:, -1].any()),
                       halfmax_good="", iou_halfmax="")
            row.update(region_current(img, reg, lab, args.tip_radius_nm))
            best = max(refs, key=lambda mr: cm.iou(reg, mr[1]), default=None)
            if best is not None and cm.iou(reg, best[1]) > 0:
                row["halfmax_good"] = best[0]["good"]
                row["iou_halfmax"] = round(cm.iou(reg, best[1]), 3)
            rows.append(row)
        for m, reg in refs:
            if m["good"]:
                ks = np.unique(lab[reg])
                ks = ks[ks > 0]
                ious.append(max([cm.iou(lab == k, reg) for k in ks], default=0.0))
        sizes = ", ".join(f"{r['eq_diam_nm']:.1f}" for r in rows[start:])
        currents = ", ".join(f"{r['mean_current_nA']:.3f} ± {r['unc_total_nA']:.3f}" for r in rows[start:])
        print(f"  {img.name}: {lab.max()} spot(s)"
              + (f", sizes {sizes} nm, mean current {currents} nA" if sizes else ""))
        if n_img < args.max_figures:
            figure(img, flat, prob, lab, refs, out / f"{img.name}.png", args.show)
        per_src.setdefault(img.source, []).append((img, flat, lab, refs))

    if len(images) > 1:
        for src, items in per_src.items():
            ncol = min(9, len(items))
            nrow = int(np.ceil(len(items) / ncol))
            fig, axs = plt.subplots(nrow, ncol, figsize=(2.0 * ncol, 2.1 * nrow + 0.4), squeeze=False)
            for ax in axs.flat:
                ax.axis("off")
            for ax, (img, flat, lab, refs) in zip(axs.flat, items):
                draw_overlay(ax, img, flat, lab, refs, img.name)
            fig.suptitle(f"{src}: U-Net (cyan) vs half-max (green dashed good, red dotted bad)")
            fig.tight_layout()
            fig.savefig(out / f"overview_{src}.png", dpi=90)
            plt.close(fig)

    with open(out / "spots.csv", "w", newline="") as fh:
        keys = ["image", "source", "bias", "spot", "area_nm2", "eq_diam_nm", "x_nm", "y_nm", "polarity",
                "max_prob", "mean_prob", "touches_edge", "halfmax_good", "iou_halfmax",
                "mean_current_nA", "unc_repeat_nA", "unc_noise_nA", "unc_stat_nA", "unc_border_nA", "unc_total_nA", "std_in_region_nA",
                "n_scans", "background_nA", "contrast_nA", "unc_contrast_nA",
                "current_density_A_cm2", "unc_density_A_cm2"]
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    n_unmatched = sum(1 for r in rows if r["iou_halfmax"] == "")
    print(f"{len(rows)} predicted spots in {len(images)} image(s), {n_unmatched} without a classical match")
    if ious:
        print(f"IoU with the half-max region of {len(ious)} good classical spots: "
              f"median {np.median(ious):.3f}, mean {np.mean(ious):.3f}, missed {sum(i == 0 for i in ious)}")
    print(f"Wrote {out}")
    if args.show:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
