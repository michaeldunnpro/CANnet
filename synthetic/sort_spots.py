#!/usr/bin/env python3
"""Sort detected current spots into "good" and "bad" for synthetic-data generation.

A spot is good when its half-max border is well defined: it is strong enough,
the border is closed and stays near the spot, it is not cut by the frame edge,
it is roughly convex, the border position is insensitive to the noise, Trace
and Retrace agree, it has no strong opposite-sign ring, and no other spot
crowds it. Every criterion is a command-line option; the defaults are GUESSes
tuned on datasets 1-4 and should be checked against the contact sheets.

Outputs (in --out, default out/train/synthetic/library):
  spots.csv                 one row per spot: metrics, good/bad and the reasons
  spots/<id>.npz            spot cut-out, sign-corrected, baseline-subtracted and
                            divided by the depth (peak = 1): `patch` (unsmoothed),
                            `template` (smoothed, used for pasting), `mask`
                            (half-max region) and metadata
  backgrounds/<name>.npz    flattened images with every spot masked and
                            in-painted, to paste synthetic spots onto
  sheet_good.png, sheet_bad.png   contact sheets of the cut-outs with their borders
  overview_<source>.png     every image of a source with good (green) and bad
                            (red) borders

Examples:
  python synthetic/sort_spots.py 1 2 3 4
  python synthetic/sort_spots.py "datasets/training/Dataset 1" --per-frame --min-snr 10
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", help="dataset numbers (1-4), folders of .ibw files, or .ibw files")
    p.add_argument("--out", default=str(cm.REPO / "out" / "train" / "synthetic" / "library"))
    p.add_argument("--per-frame", action="store_true",
                   help="treat every frame separately instead of averaging all frames at one bias")
    p.add_argument("--fwhm-nm", type=float, default=None,
                   help="expected spot FWHM (default: gaussian_fit's rule, min(9 nm, 0.4 x scan size))")
    p.add_argument("--k-sigma", type=float, default=None,
                   help="detection threshold in smoothed-noise units (default 5, or 2.5 for zooms)")
    g = p.add_argument_group("good/bad criteria (all GUESSes)")
    g.add_argument("--min-snr", type=float, default=8.0,
                   help="min depth / smoothed-image noise")
    g.add_argument("--max-border-sd", type=float, default=0.15,
                   help="max border position uncertainty (noise / gradient), as a fraction of the "
                        "equivalent radius")
    g.add_argument("--min-solidity", type=float, default=0.85, help="min area / convex-hull area")
    g.add_argument("--max-extent", type=float, default=1.6,
                   help="max distance of any border pixel from the peak, in units of the FWHM guess "
                        "(larger means the half-max region leaks into the background)")
    g.add_argument("--min-diameter-px", type=float, default=6.0, help="min equivalent diameter in pixels")
    g.add_argument("--min-tr-iou", type=float, default=0.6,
                   help="min IoU of the half-max regions found in Trace and Retrace separately")
    g.add_argument("--max-ring", type=float, default=0.3,
                   help="max opposite-sign ring amplitude, as a fraction of the depth")
    g.add_argument("--min-separation", type=float, default=1.5,
                   help="min distance to another spot, in units of the FWHM guess")
    p.add_argument("--max-bg-masked", type=float, default=0.3,
                   help="images with more than this fraction masked are not used as backgrounds")
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args(argv)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def border_sd_px(hm: cm.HalfMax):
    """Median positional uncertainty of the border, in pixels: noise / |gradient|."""
    gy, gx = np.gradient(hm.signed)
    g = np.hypot(gx, gy)[cm.boundary(hm.region)]
    g = g[g > 0]
    if g.size == 0:
        return np.inf
    return float(np.median(hm.noise / g))


def ring_fraction(hm: cm.HalfMax, eq_r_px):
    """Strongest opposite-sign signal in an annulus 1-2.5 equivalent radii out."""
    rr, cc = np.ogrid[:hm.signed.shape[0], :hm.signed.shape[1]]
    d = np.hypot(rr - hm.peak_rc[0], cc - hm.peak_rc[1])
    ann = (d > eq_r_px) & (d < 2.5 * eq_r_px)
    if not ann.any():
        return 0.0
    return float(max(0.0, -np.percentile(hm.signed[ann], 2)) / hm.depth)


def measure(img: cm.Image, flat, det: cm.Detection, dets, fwhm, args):
    shape = img.shape
    others = np.zeros(shape, bool)
    for o in dets:
        if o is not det:
            others |= cm.disk(shape, o.r, o.c, fwhm / img.dx)
    hm = cm.halfmax(flat, img, det.r, det.c, det.polarity, fwhm, others)
    m = dict(image=img.name, source=img.source, bias=img.bias, polarity=det.polarity,
             row=det.r, col=det.c, dx_nm=img.dx, detect_snr=det.peak_snr)
    reasons = []
    if hm is None:
        m.update(good=False, reasons="no_baseline_or_depth")
        return m, None, None
    reg = hm.region
    area = int(reg.sum())
    eq_r = np.sqrt(area / np.pi)
    pr, pc = hm.peak_rc
    bpts = np.argwhere(cm.boundary(reg))
    extent = float(np.max(np.hypot(bpts[:, 0] - pr, bpts[:, 1] - pc))) * img.dx if len(bpts) else 0.0
    touches_edge = bool(reg[0].any() or reg[-1].any() or reg[:, 0].any() or reg[:, -1].any())
    sd = border_sd_px(hm)
    sol = cm.solidity(reg)
    ring = ring_fraction(hm, eq_r)
    # Trace / Retrace consistency, each flattened with the same mask.
    tr_iou = np.nan
    if img.trace is not None and img.retrace is not None:
        mask = others | cm.disk(shape, det.r, det.c, fwhm / img.dx)
        regs = []
        for raw in (img.trace, img.retrace):
            sub = cm.Image(img.name, img.source, img.bias, img.dx, img.dy, raw)
            h = cm.halfmax(cm.flatten(raw, mask), sub, pr, pc, det.polarity, fwhm, others)
            regs.append(h.region if h is not None else np.zeros(shape, bool))
        tr_iou = cm.iou(*regs)
    sep = min([np.hypot(o.r - det.r, o.c - det.c) * img.dx for o in dets if o is not det] or [np.inf])
    yy, xx = np.nonzero(reg)
    if area >= 5:
        cov = np.cov(np.vstack([xx, yy]))
        ev = np.sort(np.linalg.eigvalsh(cov))
        aspect = float(np.sqrt(ev[1] / max(ev[0], 1e-9)))
    else:
        aspect = np.nan
    snr = hm.depth / hm.noise
    m.update(depth_nA=hm.depth, baseline_nA=hm.baseline, noise_nA=hm.noise, noise_px_nA=hm.noise_px,
             snr=snr, area_nm2=area * img.dx * img.dy, eq_diam_nm=2 * eq_r * img.dx, eq_diam_px=2 * eq_r,
             extent_fwhm=extent / fwhm, border_sd_rel=sd / eq_r if eq_r else np.inf,
             solidity=sol, aspect=aspect, ring=ring, tr_iou=tr_iou,
             separation_fwhm=sep / fwhm, touches_edge=touches_edge,
             centroid_row=float(yy.mean()), centroid_col=float(xx.mean()))

    if snr < args.min_snr:
        reasons.append("weak")
    if touches_edge:
        reasons.append("edge")
    if extent / fwhm > args.max_extent:
        reasons.append("leaks")
    if 2 * eq_r < args.min_diameter_px:
        reasons.append("tiny")
    if sd / max(eq_r, 1e-9) > args.max_border_sd:
        reasons.append("fuzzy_border")
    if sol < args.min_solidity:
        reasons.append("irregular")
    if np.isfinite(tr_iou) and tr_iou < args.min_tr_iou:
        reasons.append("trace_retrace_disagree")
    if ring > args.max_ring:
        reasons.append("ring")
    if sep / fwhm < args.min_separation:
        reasons.append("crowded")
    m.update(good=not reasons, reasons=";".join(reasons))
    return m, hm, reg


def cutout(hm: cm.HalfMax, flat, polarity, baseline, depth, reg, eq_r_px):
    """Square cut-out around the spot: residual / depth (spot = +1 at its peak)."""
    pr, pc = hm.peak_rc
    bpts = np.argwhere(cm.boundary(reg))
    rmax = np.max(np.hypot(bpts[:, 0] - pr, bpts[:, 1] - pc)) if len(bpts) else eq_r_px
    half = int(np.ceil(max(2.2 * rmax, 2.5 * eq_r_px)))
    r0, r1 = max(0, pr - half), min(flat.shape[0], pr + half + 1)
    c0, c1 = max(0, pc - half), min(flat.shape[1], pc + half + 1)
    resid = polarity * (flat[r0:r1, c0:c1] - baseline) / depth
    smooth = hm.signed[r0:r1, c0:c1] / depth
    return (resid.astype(np.float32), smooth.astype(np.float32), reg[r0:r1, c0:c1].copy(),
            (pr - r0, pc - c0))


def spot_disk(img, m, reg, args):
    """Generous disk around a spot: 1.5 x the FWHM guess or 1.5 x its half-max extent."""
    r = 1.5 * img.fwhm / img.dx
    if reg is not None and reg.any():
        r = max(r, 1.5 * np.max(np.hypot(*(np.argwhere(reg) - [m["row"], m["col"]]).T)))
    return cm.disk(img.shape, m["row"], m["col"], r)


def inpaint_rows(img, mask, rng):
    """Fill masked pixels so the patch is hard to spot.

    Low frequencies: row-by-row linear interpolation of a smoothed image
    (keeps each scan line's offset). High frequencies: the same row's own
    high-pass texture, copied from an unmasked stretch further along the line
    (keeps the line-to-line streak statistics).
    """
    low = ndimage.gaussian_filter(img, 3)
    hp = img - low
    out = img.copy()
    cols = np.arange(img.shape[1])
    fill_all = np.median(low[~mask]) if (~mask).any() else 0.0
    for j in range(img.shape[0]):
        m = mask[j]
        if not m.any():
            continue
        good = np.flatnonzero(~m)
        if good.size < 2:
            out[j] = fill_all + hp[j]
            continue
        base = np.interp(cols[m], good, low[j, ~m])
        # Texture: shift the row until the masked pixels land on unmasked ones.
        tex = None
        for _ in range(20):
            sh = rng.integers(1, img.shape[1])
            src = (cols[m] + sh) % img.shape[1]
            if not m[src].any():
                tex = hp[j, src]
                break
        if tex is None:
            tex = rng.choice(hp[j, good], m.sum())
        out[j, m] = base + tex
    return out


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def trace_retrace_diff(img):
    """(Trace - Retrace) / 2 with each line's median removed (nA)."""
    d = 0.5 * (np.asarray(img.trace, float) - np.asarray(img.retrace, float))
    return d - np.median(d, axis=1, keepdims=True)


def plot_sheet(entries, path, title, ncol=10):
    import matplotlib.pyplot as plt
    if not entries:
        return
    n = len(entries)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(1.6 * ncol, 1.75 * nrow + 0.4), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, (m, patch, mask) in zip(axs.flat, entries):
        ax.imshow(patch, cmap="magma", vmin=-0.3, vmax=1.1)
        if mask.any():
            ax.contour(mask, [0.5], colors="c", linewidths=0.8)
        lab = m["reasons"] if m["reasons"] else f"snr {m['snr']:.0f}"
        ax.set_title(f"{m['image']}\n{lab}", fontsize=6)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_overview(items, path, title, ncol=9):
    import matplotlib.pyplot as plt
    n = len(items)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(1.9 * ncol, 2.0 * nrow + 0.4), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, (img, flat, spots) in zip(axs.flat, items):
        lo, hi = np.percentile(flat, [1, 99])
        ax.imshow(flat, cmap="magma", vmin=lo, vmax=hi)
        for m, reg in spots:
            if reg is None:
                ax.plot(m["col"], m["row"], "x", color="r", ms=4)
            else:
                ax.contour(reg, [0.5], colors="lime" if m["good"] else "r", linewidths=0.8)
        ax.set_title(img.name, fontsize=7)
    fig.suptitle(title + "   (green: good, red: bad)")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# --------------------------------------------------------------------------

def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    (out / "spots").mkdir(parents=True, exist_ok=True)
    (out / "backgrounds").mkdir(parents=True, exist_ok=True)
    for old in list((out / "spots").glob("*.npz")) + list((out / "backgrounds").glob("*.npz")):
        old.unlink()  # a previous run's library would otherwise mix in
    rng = np.random.default_rng(0)
    images = cm.load_images(args.sources, average=not args.per_frame)
    print(f"{len(images)} images from {', '.join(map(str, args.sources))}")

    rows, sheet_good, sheet_bad, by_source = [], [], [], {}
    n_bg = 0
    for img in images:
        fwhm = args.fwhm_nm or cm.default_fwhm_nm(img)
        flat, dets, mask = cm.flatten_and_detect(img, fwhm, args.k_sigma)
        spots = []
        for i, det in enumerate(dets):
            m, hm, reg = measure(img, flat, det, dets, fwhm, args)
            m["spot_id"] = f"{img.name}_s{i}"
            rows.append(m)
            spots.append((m, reg))
            if reg is None:
                continue
            patch, smooth, pmask, ctr = cutout(hm, flat, det.polarity, hm.baseline, hm.depth, reg,
                                       m["eq_diam_px"] / 2)
            np.savez_compressed(out / "spots" / f"{m['spot_id']}.npz", patch=patch, template=smooth, mask=pmask,
                                centre=np.array(ctr), good=m["good"],
                                depth_over_noise_px=hm.depth / hm.noise_px, dx_nm=img.dx,
                                bias=img.bias, polarity=det.polarity, source=img.source)
            (sheet_good if m["good"] else sheet_bad).append((m, smooth, pmask))
        by_source.setdefault(img.source, []).append((img, flat, spots))
        img.fwhm = fwhm


    # Backgrounds: mask every spot seen anywhere in the same source (spots sit
    # at fixed places in a sweep, and a faint one is often missed in a single
    # image), plus each image's own detections, then in-paint.
    for src, items in by_source.items():
        smask = np.zeros(items[0][0].shape, bool)
        for img, _, spots in items:
            if img.shape != smask.shape:
                smask = None
                break
            for m, reg in spots:
                smask |= spot_disk(img, m, reg, args)
        for img, flat, spots in items:
            bmask = np.zeros(img.shape, bool) if smask is None else smask.copy()
            for m, reg in spots:
                bmask |= spot_disk(img, m, reg, args)
            if bmask.mean() > args.max_bg_masked:
                continue
            bg = inpaint_rows(flat, bmask, rng)
            hp = bg - ndimage.gaussian_filter(bg, 2)
            # Half the Trace - Retrace difference: the two scans' independent noise
            # (streaks that hit only one scan direction show up here) with the
            # spots cancelled. Used for two-channel (average, difference) inputs.
            diff = trace_retrace_diff(img)
            np.savez_compressed(out / "backgrounds" / f"{img.name}.npz", image=bg.astype(np.float32),
                                diff=diff.astype(np.float32),
                                noise_px=cm.robust_std(hp), masked_fraction=bmask.mean(),
                                dx_nm=img.dx, bias=img.bias, source=img.source)
            n_bg += 1

    keys = ["spot_id", "image", "source", "bias", "good", "reasons", "polarity", "row", "col",
            "centroid_row", "centroid_col", "dx_nm", "detect_snr", "snr", "depth_nA", "baseline_nA",
            "noise_nA", "noise_px_nA", "area_nm2", "eq_diam_nm", "eq_diam_px", "extent_fwhm",
            "border_sd_rel", "solidity", "aspect", "ring", "tr_iou", "separation_fwhm", "touches_edge"]
    with open(out / "spots.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        for m in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in m.items()})

    n_good = sum(m["good"] for m in rows)
    print(f"{len(rows)} spots: {n_good} good, {len(rows) - n_good} bad; {n_bg} backgrounds")
    reasons = {}
    for m in rows:
        for r in filter(None, m["reasons"].split(";")):
            reasons[r] = reasons.get(r, 0) + 1
    if reasons:
        print("  bad because: " + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])))
    for src, items in by_source.items():
        g = sum(m["good"] for _, _, sp in items for m, _ in sp)
        b = sum(not m["good"] for _, _, sp in items for m, _ in sp)
        print(f"  {src}: {len(items)} images, {g} good, {b} bad")

    if not args.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        plot_sheet(sheet_good, out / "sheet_good.png", f"Good spots ({len(sheet_good)})")
        plot_sheet(sheet_bad, out / "sheet_bad.png", f"Bad spots ({len(sheet_bad)})")
        for src, items in by_source.items():
            plot_overview(items, out / f"overview_{src}.png", src)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
