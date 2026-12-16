#!/usr/bin/env python3
"""Generate a synthetic training set of current spots with known half-max masks.

Input is the library written by ``sort_spots.py``: the "good" real spot
cut-outs and the spot-free (masked and in-painted) real backgrounds. Each
synthetic image is

    a real background (random crop and flips; never transposed, because the
    scan-line streaks run along the fast axis)
  + optional extra scan-line offsets, streak bursts and white noise
  + 1-4 spots, each either
        * a real good spot, rescaled, rotated and slightly stretched, or
        * a parametric spot: an ellipse with 2-, 3- and 4-fold boundary
          ripples and a super-Gaussian profile, optionally with an
          opposite-sign ring,
    pasted with a random depth (in units of the background pixel noise) and
    polarity (dark or bright),

and its label is the half-max region of each spot's noise-free profile, the
same border definition used to sort the real spots. Images are stored in
units of the background pixel noise, so all biases and both scan sizes share
one intensity scale.

Outputs (in --out, default synthetic_output/train):
  shard_000.npz ...   images float32 (N, H, W); labels uint8 (N, H, W) with
                      0 = background and 1..k = spot instance; diffs
                      float32 (N, H, W), half the Trace - Retrace
                      difference of the background (no spots), when the
                      library has it
  meta.jsonl          one line per image: background, every spot's kind,
                      source spot, size, depth, polarity, centre
  preview.png         a grid of examples with their label borders

Examples:
  python synthetic/make_synthetic.py --n 2000
  python synthetic/make_synthetic.py --n 500 --exclude D3,D4 --out synthetic_output/val
  python synthetic/make_synthetic.py --n 1000 --real-fraction 0 --size 128
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--library", default=str(cm.REPO / "synthetic_output" / "library"),
                   help="folder written by sort_spots.py")
    p.add_argument("--out", default=str(cm.REPO / "synthetic_output" / "train"))
    p.add_argument("--n", type=int, default=1000, help="number of images")
    p.add_argument("--size", type=int, default=256, help="image size in pixels (square)")
    p.add_argument("--shard", type=int, default=500, help="images per .npz shard")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--include", default=None,
                   help="comma-separated sources (e.g. D1,D2) to take spots and backgrounds from")
    p.add_argument("--exclude", default=None,
                   help="comma-separated sources to leave out (hold them out for validation)")
    p.add_argument("--use-bad", action="store_true", help="also paste spots the sorter marked bad")
    g = p.add_argument_group("spots")
    g.add_argument("--min-spots", type=int, default=1)
    g.add_argument("--max-spots", type=int, default=4)
    g.add_argument("--real-fraction", type=float, default=0.5,
                   help="fraction of spots copied from real good spots (rest parametric)")
    g.add_argument("--min-diam", type=float, default=None,
                   help="min half-max equivalent diameter in px (default: 0.7 x smallest good spot, >= 8)")
    g.add_argument("--max-diam", type=float, default=None,
                   help="max diameter in px (default: 1.3 x largest good spot, <= 0.45 x size)")
    g.add_argument("--min-depth", type=float, default=1.0,
                   help="min spot depth in units of the background pixel noise (GUESS: 1, "
                        "fainter than any good real spot, so the model sees the hard cases)")
    g.add_argument("--max-depth", type=float, default=None,
                   help="max depth in pixel-noise units (default: 1.2 x the strongest good spot)")
    g.add_argument("--faint-fraction", type=float, default=0.0,
                   help="fraction of spots whose depth is drawn from [--min-depth, --faint-max] "
                        "instead of the full range (more faint examples for sensitivity)")
    g.add_argument("--faint-max", type=float, default=4.0, help="upper depth of the faint range")
    g.add_argument("--polarity", choices=["random", "dark", "bright"], default="random")
    g.add_argument("--edge-fraction", type=float, default=0.15,
                   help="fraction of spots allowed to be cut by the image edge")
    g.add_argument("--ring-fraction", type=float, default=0.1,
                   help="fraction of parametric spots with an opposite-sign ring")
    g = p.add_argument_group("extra noise")
    g.add_argument("--line-noise", type=float, default=1.0,
                   help="max std of extra per-line offsets, in pixel-noise units (0 = off)")
    g.add_argument("--white-noise", type=float, default=1.0,
                   help="max std of extra white noise, in pixel-noise units (0 = off)")
    p.add_argument("--no-preview", action="store_true")
    return p.parse_args(argv)


# --------------------------------------------------------------------------
# Library
# --------------------------------------------------------------------------

def _pick_sources(src, args):
    inc = set(args.include.split(",")) if args.include else None
    exc = set(args.exclude.split(",")) if args.exclude else set()
    return (inc is None or src in inc) and src not in exc


def load_library(args):
    lib = Path(args.library)
    if not (lib / "spots").is_dir():
        sys.exit(f"No library in {lib}; run sort_spots.py first")
    spots, bgs = [], []
    for f in sorted((lib / "spots").glob("*.npz")):
        d = np.load(f)
        if not _pick_sources(str(d["source"]), args) or not (bool(d["good"]) or args.use_bad):
            continue
        mask = d["mask"]
        spots.append(dict(id=f.stem, template=d["template"].astype(float), mask=mask,
                          centre=tuple(d["centre"]), diam=2 * np.sqrt(mask.sum() / np.pi),
                          depth=float(d["depth_over_noise_px"]), source=str(d["source"])))
    for f in sorted((lib / "backgrounds").glob("*.npz")):
        d = np.load(f)
        if not _pick_sources(str(d["source"]), args):
            continue
        img = d["image"].astype(float)
        noise = float(d["noise_px"]) or cm.robust_std(img) or 1.0
        diff = d["diff"].astype(float) / noise if "diff" in d.files else None
        bgs.append(dict(id=f.stem, image=(img - np.median(img)) / noise, diff=diff, source=str(d["source"])))
    if not bgs:
        sys.exit("No backgrounds left after --include/--exclude")
    return spots, bgs


# --------------------------------------------------------------------------
# Spot rendering (each returns a noise-free profile with peak 1 and its mask)
# --------------------------------------------------------------------------

def _taper(shape, centre, r_full):
    """1 within r_full of the centre, cosine roll-off to 0 at the patch edge."""
    rr, cc = np.ogrid[:shape[0], :shape[1]]
    d = np.hypot(rr - centre[0], cc - centre[1])
    r_end = min(centre[0], centre[1], shape[0] - 1 - centre[0], shape[1] - 1 - centre[1])
    r_end = max(r_end, r_full + 1)
    t = np.clip((d - r_full) / (r_end - r_full), 0, 1)
    return 0.5 * (1 + np.cos(np.pi * t))


def render_real(spot, diam, rng):
    t = spot["template"]
    m = spot["mask"]
    c = np.array(spot["centre"], float)
    pts = np.argwhere(m)
    rmax = np.max(np.hypot(*(pts - c).T)) if len(pts) else spot["diam"] / 2
    t = t * _taper(t.shape, c, 1.4 * rmax)
    scale = diam / spot["diam"]
    theta = rng.uniform(0, 2 * np.pi)
    aspect = np.exp(rng.uniform(-0.15, 0.15))
    if rng.random() < 0.5:  # mirror image
        t, m = t[:, ::-1], m[:, ::-1]
        c = np.array([c[0], t.shape[1] - 1 - c[1]])
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    fwd = rot @ np.diag([scale * aspect, scale / aspect])  # input offset -> output offset
    inv = np.linalg.inv(fwd)
    half = int(np.ceil(max(t.shape) / 2 * scale * max(aspect, 1 / aspect) * 1.45)) + 2
    shape = (2 * half + 1, 2 * half + 1)
    co = np.array([half, half], float)
    off = c - inv @ co
    prof = ndimage.affine_transform(t, inv, off, output_shape=shape, order=1, cval=0.0)
    mask = ndimage.affine_transform(m.astype(float), inv, off, output_shape=shape, order=1, cval=0.0) > 0.5
    mask = ndimage.binary_fill_holes(mask)
    # Keep only the component at the centre.
    lab, n = ndimage.label(mask)
    if n > 1 and lab[half, half]:
        mask = lab == lab[half, half]
    pk = prof[mask].max() if mask.any() else 1.0
    info = dict(kind="real", spot=spot["id"], scale=round(float(scale), 3),
                angle_deg=round(float(np.degrees(theta)), 1), aspect=round(float(aspect), 3))
    return prof / pk, mask, info


def render_parametric(diam, rng, ring_fraction):
    R0 = diam / 2
    aspect = np.exp(rng.uniform(-0.3, 0.3))
    theta = rng.uniform(0, np.pi)
    p_exp = rng.uniform(1.5, 3.5)  # 2 = Gaussian, larger = flatter top, sharper edge
    harm = [(k, rng.uniform(0, 0.08), rng.uniform(0, 2 * np.pi)) for k in (2, 3, 4)]
    ring = None
    if rng.random() < ring_fraction:
        ring = (rng.uniform(0.15, 0.45), rng.uniform(1.4, 2.2), rng.uniform(0.25, 0.6))
    reach = 2.6 if ring is None else ring[1] + 2 * ring[2]
    half = int(np.ceil(R0 * max(aspect, 1 / aspect) * 1.3 * reach)) + 2
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    xr = xx * np.cos(theta) + yy * np.sin(theta)
    yr = -xx * np.sin(theta) + yy * np.cos(theta)
    phi = np.arctan2(yr, xr)
    rr = np.hypot(xr / aspect, yr * aspect) / R0
    rad = 1 + sum(a * np.cos(k * (phi - ph)) for k, a, ph in harm)
    reff = rr / rad
    prof = 2.0 ** (-reff ** p_exp)  # = 0.5 exactly on the nominal border
    if ring is not None:
        a, r_ring, w = ring
        prof = prof - a * np.exp(-((reff - r_ring) / w) ** 2)
    pk = prof[half, half]
    prof = prof / pk
    lab, _ = ndimage.label(prof > 0.5)
    mask = ndimage.binary_fill_holes(lab == lab[half, half])
    info = dict(kind="parametric", aspect=round(float(aspect), 3), angle_deg=round(float(np.degrees(theta)), 1),
                profile_exponent=round(float(p_exp), 2),
                ripples=[round(float(a), 3) for _, a, _ in harm],
                ring=None if ring is None else [round(float(v), 3) for v in ring])
    return prof, mask, info


# --------------------------------------------------------------------------
# Image assembly
# --------------------------------------------------------------------------

def background(bgs, size, rng, args, rng_diff=None):
    """-> (image, diff or None, background id, extra-noise info). The diff
    channel (half the Trace - Retrace difference) gets the same crop and flips,
    plus the Trace/Retrace-independent part of the extra noise, drawn from
    rng_diff so that the images themselves do not depend on it. A horizontal
    flip swaps the scan directions, so it also negates the diff."""
    bg = bgs[rng.integers(len(bgs))]
    img = bg["image"]
    diff = bg.get("diff")
    if img.shape[0] < size or img.shape[1] < size:
        py, px = max(0, size - img.shape[0]), max(0, size - img.shape[1])
        img = np.pad(img, ((0, py), (0, px)), mode="reflect")
        if diff is not None:
            diff = np.pad(diff, ((0, py), (0, px)), mode="reflect")
    r0 = rng.integers(img.shape[0] - size + 1)
    c0 = rng.integers(img.shape[1] - size + 1)
    img = img[r0:r0 + size, c0:c0 + size].copy()
    if diff is not None:
        diff = diff[r0:r0 + size, c0:c0 + size].copy()
    if rng.random() < 0.5:
        img = img[:, ::-1]
        if diff is not None:
            diff = -diff[:, ::-1]
    if rng.random() < 0.5:
        img = img[::-1]
        if diff is not None:
            diff = diff[::-1]
    rd = rng_diff if rng_diff is not None else np.random.default_rng(0)
    extra = {}
    if args.line_noise > 0 and rng.random() < 0.5:
        s = rng.uniform(0, args.line_noise)
        offs = rng.normal(0, s, size)
        burst = np.zeros(size)
        n_burst = rng.poisson(2)  # a few lines with large jumps, as in the worst real frames
        for _ in range(n_burst):
            j = rng.integers(size)
            k = rng.integers(1, 6)
            burst[j:j + k] += rng.normal(0, 4 * max(s, 0.3))
        img = img + (offs + burst)[:, None]
        if diff is not None:
            # independent per-line offsets in the two scans; a burst hits one scan only
            diff = diff + (rd.normal(0, s, size) + rd.choice([-1, 1]) * burst)[:, None]
        extra["line_noise"] = round(float(s), 3)
        extra["streak_bursts"] = int(n_burst)
    if args.white_noise > 0 and rng.random() < 0.3:
        s = rng.uniform(0, args.white_noise)
        img = img + rng.normal(0, s, img.shape)
        if diff is not None:
            diff = diff + rd.normal(0, s, img.shape)
        extra["white_noise"] = round(float(s), 3)
    if diff is not None:
        diff = np.ascontiguousarray(diff)
    return np.ascontiguousarray(img), diff, bg["id"], extra


def place(canvas, labels, prof, mask, amp, k, rng, edge_ok, max_tries=60):
    """Paste amp * prof with its mask somewhere free; returns the centre or None."""
    H, W = canvas.shape
    h = prof.shape[0] // 2
    pts = np.argwhere(mask)
    r_mask = np.max(np.hypot(*(pts - h).T)) if len(pts) else 1.0
    occupied = ndimage.binary_dilation(labels > 0, iterations=max(2, int(0.5 * r_mask)))
    for _ in range(max_tries):
        if edge_ok:
            r, c = rng.integers(-int(0.5 * r_mask), H + int(0.5 * r_mask), 2)
        else:
            lo = int(np.ceil(r_mask)) + 2
            if H - lo <= lo:
                return None
            r, c = rng.integers(lo, H - lo, 2)
        # Overlap of the patch with the canvas.
        r0, r1 = r - h, r + h + 1
        c0, c1 = c - h, c + h + 1
        cr0, cr1, cc0, cc1 = max(r0, 0), min(r1, H), max(c0, 0), min(c1, W)
        if cr0 >= cr1 or cc0 >= cc1:
            continue
        sub = (slice(cr0 - r0, cr1 - r0), slice(cc0 - c0, cc1 - c0))
        m = mask[sub]
        if m.sum() < 0.3 * mask.sum():  # mostly outside the frame
            continue
        if (occupied[cr0:cr1, cc0:cc1] & m).any():
            continue
        canvas[cr0:cr1, cc0:cc1] += amp * prof[sub]
        lab = labels[cr0:cr1, cc0:cc1]
        lab[m & (lab == 0)] = k
        return int(r), int(c), bool(m.sum() < mask.sum())
    return None


def make_one(i, spots, bgs, args, rng, diam_rng, depth_rng, rng_diff=None):
    size = args.size
    img, diff, bg_id, extra = background(bgs, size, rng, args, rng_diff)
    canvas = np.zeros_like(img)
    labels = np.zeros(img.shape, np.uint8)
    n = rng.integers(args.min_spots, args.max_spots + 1)
    meta = dict(index=i, background=bg_id, **extra, spots=[])
    k = 0
    for _ in range(n):
        diam = float(np.exp(rng.uniform(*np.log(diam_rng))))
        if spots and rng.random() < args.real_fraction:
            prof, mask, info = render_real(spots[rng.integers(len(spots))], diam, rng)
        else:
            prof, mask, info = render_parametric(diam, rng, args.ring_fraction)
        if not mask.any():
            continue
        lo_hi = depth_rng
        if rng.random() < args.faint_fraction:
            lo_hi = (depth_rng[0], max(depth_rng[0] * 1.01, args.faint_max))
        depth = float(np.exp(rng.uniform(*np.log(lo_hi))))
        pol = {"dark": -1, "bright": 1}.get(args.polarity, int(rng.choice([-1, 1])))
        got = place(canvas, labels, prof, mask, pol * depth, k + 1, rng, rng.random() < args.edge_fraction)
        if got is None:
            continue
        k += 1
        r, c, cut = got
        meta["spots"].append(dict(label=k, row=r, col=c, cut_by_edge=cut, eq_diam_px=round(diam, 2),
                                  depth=round(depth, 3), polarity=pol, **info))
    return (img + canvas).astype(np.float32), labels, meta, (None if diff is None else diff.astype(np.float32))


def plot_preview(images, labels, path, n=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = min(n, len(images))
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, 2 * ncol, figsize=(2.2 * 2 * ncol, 2.3 * nrow), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for j in range(n):
        a1, a2 = axs.flat[2 * j], axs.flat[2 * j + 1]
        lo, hi = np.percentile(images[j], [1, 99])
        a1.imshow(images[j], cmap="magma", vmin=lo, vmax=hi)
        a1.set_title(f"#{j}", fontsize=8)
        a2.imshow(images[j], cmap="magma", vmin=lo, vmax=hi)
        for k in range(1, labels[j].max() + 1):
            a2.contour(labels[j] == k, [0.5], colors="c", linewidths=0.8)
        a2.set_title("half-max labels", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    rng_diff = np.random.default_rng(args.seed + 1_000_003)
    spots, bgs = load_library(args)
    print(f"{len(spots)} spots and {len(bgs)} backgrounds in the library "
          f"(sources: {', '.join(sorted({s['source'] for s in spots} | {b['source'] for b in bgs}))})")
    if not spots and args.real_fraction > 0:
        print("  no good spots: using parametric spots only")
    diams = [s["diam"] for s in spots] or [20.0, 40.0]
    depths = [s["depth"] for s in spots] or [10.0]
    dmin = args.min_diam or max(8.0, 0.7 * min(diams))
    dmax = args.max_diam or min(0.45 * args.size, 1.3 * max(diams))
    dmax = max(dmax, dmin * 1.01)
    depth_rng = (args.min_depth, args.max_depth or 1.2 * max(depths))
    print(f"  diameters {dmin:.1f}-{dmax:.1f} px, depths {depth_rng[0]:.1f}-{depth_rng[1]:.1f} x pixel noise")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_f = open(out / "meta.jsonl", "w")
    preview = None
    for s0 in range(0, args.n, args.shard):
        imgs, labs, diffs = [], [], []
        for i in range(s0, min(args.n, s0 + args.shard)):
            img, lab, meta, diff = make_one(i, spots, bgs, args, rng, (dmin, dmax), depth_rng, rng_diff)
            imgs.append(img)
            labs.append(lab)
            diffs.append(diff)
            meta_f.write(json.dumps(meta) + "\n")
        extra = {} if any(d is None for d in diffs) else dict(diffs=np.stack(diffs))
        np.savez_compressed(out / f"shard_{s0 // args.shard:03d}.npz", images=np.stack(imgs),
                            labels=np.stack(labs), **extra)
        if preview is None:
            preview = (imgs, labs)
        print(f"  wrote shard {s0 // args.shard} ({len(imgs)} images)")
    meta_f.close()
    if not args.no_preview and preview:
        plot_preview(*preview, out / "preview.png")
    print(f"Wrote {args.n} images to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
