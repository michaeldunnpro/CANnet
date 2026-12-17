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

With --zoom-fraction, that fraction of the images is made like a close-up
scan instead (the 10 nm zooms of Datasets 3 and 4): one spot of 0.25-1.3 times
the frame width, often cut by the frame edges, with long tails, in a raw-like
frame (real background, scan-line offsets, a tilted plane) that is then
flattened with the same code as a real zoom (common.flatten_and_detect). That
flattening eats into the spot's tails and makes it look smaller; the labels
stay the half-max region of the clean spot, so the model learns the spot's
real extent. The other images are the same as without zoom images.

Outputs (in --out, default out/train/synthetic/train):
  shard_000.npz ...   images float32 (N, H, W); labels uint8 (N, H, W) with
                      0 = background and 1..k = spot instance (half-max core);
                      halos uint8 (N, H, W), the same instances out to
                      --halo-level (default 10 %) of each spot's peak; diffs
                      float32 (N, H, W), half the Trace - Retrace
                      difference of the background (no spots), when the
                      library has it
  meta.jsonl          one line per image: background, every spot's kind,
                      source spot, size, depth, polarity, centre
  preview.png         a grid of examples with their label borders

Examples:
  python synthetic/make_synthetic.py --n 2000
  python synthetic/make_synthetic.py --n 500 --exclude D3,D4 --out out/train/synthetic/val
  python synthetic/make_synthetic.py --n 1000 --real-fraction 0 --size 128
  python synthetic/make_synthetic.py --n 500 --exclude D2 --sweep 3 --zoom-fraction 1 --out out/train/synthetic/train_zoom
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

HALO_LEVEL = 0.1  # halo border: profile at 10 % of its peak (current 90 % of the way back to background)
HALO_SMOOTH_PX = 1.0  # Gaussian smoothing of the profile before the halo threshold (real templates are noisy)
ZOOM_NM = 10.0  # nominal frame size of a zoom-style image: any size under 22.5 nm is flattened as a zoom (common.is_zoom)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--library", default=str(cm.REPO / "out" / "train" / "synthetic" / "library"),
                   help="folder written by sort_spots.py")
    p.add_argument("--out", default=str(cm.REPO / "out" / "train" / "synthetic" / "train"))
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
    g = p.add_argument_group("broader backgrounds")
    g.add_argument("--extra-backgrounds", nargs="*", default=[],
                   help="more library folders whose backgrounds/ are added (e.g. a --per-frame library)")
    g.add_argument("--broad", action="store_true",
                   help="randomise backgrounds further: rescaling (other scan sizes), a simulated "
                        "atomic lattice, slow undulations, correlated noise, tip-change steps and "
                        "drift shear")
    g.add_argument("--broad-parts", default="zoom,lattice,undulation,correlated,step,drift",
                   help="which --broad randomisations to use (comma-separated)")
    g = p.add_argument_group("bias sweeps")
    g.add_argument("--sweep", type=int, default=0,
                   help="also store a stack of this many frames at neighbouring biases (odd, e.g. 3): "
                        "backgrounds from the neighbouring biases of the same source, the same spots "
                        "with depths that vary from bias to bias; images/labels stay the centre frame")
    g.add_argument("--sweep-jitter", type=float, default=0.3,
                   help="std of the log depth change from one bias to the next")
    g.add_argument("--sweep-vanish", type=float, default=0.1,
                   help="chance that a spot is absent in a neighbouring frame (e.g. near 0 V)")
    g = p.add_argument_group("halos")
    g.add_argument("--halo-level", type=float, default=HALO_LEVEL,
                   help="halo labels (saved as 'halos' next to the half-max 'labels'): the region "
                        "where the spot's profile is at least this fraction of its peak, i.e. where "
                        "the current is less than (1 - level) of the way back to the background "
                        "(0.1: 90 %%); 0 = no halo labels")
    g = p.add_argument_group("zoom-style images (close-up scans such as Datasets 3 and 4)")
    g.add_argument("--zoom-fraction", type=float, default=0.0,
                   help="fraction of images made like a close-up scan (see above); 1 = only such images, "
                        "e.g. a separate folder that train.py mixes in (--train dir1 dir2)")
    g.add_argument("--zoom-diam", default="0.25,1.1",
                   help="range of the big spot's half-max diameter, as a fraction of the image size")
    g.add_argument("--zoom-tail", default="1.0,2.5",
                   help="range of the exponent p of parametric zoom spots, profile 2^-(r/R)^p (2 = Gaussian, "
                        "smaller = longer tails; real spots reach 10 %% of their peak at 2.6-3.1 half-max "
                        "radii, p ~ 1.1-1.3)")
    g.add_argument("--zoom-real-fraction", type=float, default=0.3,
                   help="fraction of big zoom spots copied from real good spots (only spots no wider than "
                        "0.25 x size: wider ones were cut from zoom scans and are already flattened)")
    g.add_argument("--zoom-depth-scale", type=float, default=2.0,
                   help="zoom spots reach this times the usual max depth (the flattening takes much of it away)")
    g.add_argument("--zoom-extra", type=float, default=0.2,
                   help="chance of 1-2 extra small spots next to the big one")
    g.add_argument("--zoom-highpass", type=float, default=0.5,
                   help="chance of taking out part of the background's slow texture (real zoom backgrounds "
                        "are close to plain pixel noise)")
    g.add_argument("--zoom-lattice", type=float, default=0.6,
                   help="chance of an atomic lattice in the background (period 6.5-10 px, std 0.05-1 x pixel "
                        "noise, as measured in the Dataset 3/4 frames: MoS2 at 0.039 nm/px)")
    g.add_argument("--zoom-tilt", type=float, default=20.0,
                   help="max peak-to-peak height of the tilted plane added before flattening, in pixel-noise units")
    g.add_argument("--zoom-min-contrast", type=float, default=1.0,
                   help="the big spot must still differ from the rest of the frame by this much after flattening "
                        "(median inside its half-max region minus median outside, in pixel-noise units); weaker "
                        "spots are made deeper (up to 3 times), so that no label marks a spot the flattening erased")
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
                          depth=float(d["depth_over_noise_px"]), source=str(d["source"]),
                          dx_nm=float(d["dx_nm"]) if "dx_nm" in d.files else None))
    for f in sorted((lib / "backgrounds").glob("*.npz")):
        d = np.load(f)
        if not _pick_sources(str(d["source"]), args):
            continue
        img = d["image"].astype(float)
        noise = float(d["noise_px"]) or cm.robust_std(img) or 1.0
        diff = d["diff"].astype(float) / noise if "diff" in d.files else None
        bgs.append(dict(id=f.stem, image=(img - np.median(img)) / noise, diff=diff, source=str(d["source"]),
                        bias=float(d["bias"])))
    for extra in args.extra_backgrounds:
        n0 = len(bgs)
        for f in sorted((Path(extra) / "backgrounds").glob("*.npz")):
            d = np.load(f)
            if not _pick_sources(str(d["source"]), args):
                continue
            img = d["image"].astype(float)
            noise = float(d["noise_px"]) or cm.robust_std(img) or 1.0
            diff = d["diff"].astype(float) / noise if "diff" in d.files else None
            bgs.append(dict(id=f"{Path(extra).name}/{f.stem}", image=(img - np.median(img)) / noise, diff=diff,
                            source=str(d["source"])))
        print(f"  {len(bgs) - n0} extra backgrounds from {extra}")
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


def broaden(img, rng, parts=("zoom", "lattice", "undulation", "correlated", "step", "drift")):
    """Extra background variety (--broad); img is in pixel-noise units. Draws
    from its own generator so the rest of the image stays reproducible."""
    size = img.shape[0]
    extra = {}
    if "zoom" in parts and rng.random() < 0.4:  # other scan sizes / pixel scales: rescale, then restore unit pixel noise
        z = float(np.exp(rng.uniform(np.log(0.6), np.log(1.7))))
        sub = ndimage.zoom(img, z, order=1)
        if sub.shape[0] < size:
            sub = np.pad(sub, ((0, size - sub.shape[0]), (0, size - sub.shape[1])), mode="reflect")
        r0, c0 = rng.integers(sub.shape[0] - size + 1), rng.integers(sub.shape[1] - size + 1)
        img = sub[r0:r0 + size, c0:c0 + size]
        hp = cm.robust_std(img - ndimage.gaussian_filter(img, 1.0)) or 1.0
        img = img / hp
        extra["zoom"] = round(z, 2)
    yy, xx = np.mgrid[:size, :size].astype(float)
    if "lattice" in parts and rng.random() < 0.3:  # atomic lattice: three plane waves at 120 degrees
        period, ang, amp = rng.uniform(3, 14), rng.uniform(0, np.pi), rng.uniform(0.2, 1.5)
        lat = sum(np.cos(2 * np.pi / period * (xx * np.cos(ang + k * 2 * np.pi / 3) + yy * np.sin(ang + k * 2 * np.pi / 3)))
                  for k in range(3))
        img = img + amp * lat / 3
        extra["lattice"] = [round(period, 1), round(amp, 2)]
    if "undulation" in parts and rng.random() < 0.3:  # slow undulations of the background current
        sig, amp = rng.uniform(15, 60), rng.uniform(1, 4)
        u = ndimage.gaussian_filter(rng.normal(size=img.shape), sig)
        img = img + amp * u / (u.std() or 1)
        extra["undulation"] = round(amp, 2)
    if "correlated" in parts and rng.random() < 0.3:  # spatially correlated noise
        sig, amp = rng.uniform(0.7, 2.0), rng.uniform(0.3, 1.0)
        c = ndimage.gaussian_filter(rng.normal(size=img.shape), sig)
        img = img + amp * c / (c.std() or 1)
        extra["correlated_noise"] = round(amp, 2)
    if "step" in parts and rng.random() < 0.15:  # tip change: the current level jumps from one scan line on
        j = rng.integers(size // 8, size - size // 8)
        img = img.copy()
        img[j:] += rng.normal(0, 3)
        extra["tip_step_row"] = int(j)
    if "drift" in parts and rng.random() < 0.2:  # thermal drift: lines shifted progressively along the fast axis
        shift = rng.uniform(-6, 6)
        img = np.stack([ndimage.shift(row, shift * i / size, order=1, mode="reflect") for i, row in enumerate(img)])
        extra["drift_px"] = round(shift, 1)
    return img, extra


def halo_mask(prof, core, level, smooth_px=HALO_SMOOTH_PX):
    """The halo of one rendered spot: where |profile| >= level x peak (the profile
    has peak 1), smoothed by smooth_px first so template noise does not fray the
    edge. One solid region: holes filled (an opposite-sign ring around the core is
    enclosed, so the gap between core and ring is filled too), only the parts that
    touch the core, and always containing the core."""
    a = np.abs(ndimage.gaussian_filter(prof, smooth_px)) if smooth_px else np.abs(prof)
    hal = ndimage.binary_fill_holes((a >= level) | core)
    lab, _ = ndimage.label(hal)
    keep = np.unique(lab[core])
    return np.isin(lab, keep[keep > 0]) | core


def place(canvas, labels, prof, mask, amp, k, rng, edge_ok, max_tries=60, halo=None, halos=None):
    """Paste amp * prof with its mask somewhere free; returns the centre or None.
    Placement only looks at the core masks (so data made without halos is the same
    image for image); halo (same shape as mask) is written into halos where no
    earlier halo is, so neighbouring halos may touch."""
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
        if halo is not None and halos is not None:
            hl = halos[cr0:cr1, cc0:cc1]
            hl[halo[sub] & (hl == 0)] = k
        return int(r), int(c), bool(m.sum() < mask.sum())
    return None


def make_one(i, spots, bgs, args, rng, diam_rng, depth_rng, rng_diff=None):
    size = args.size
    img, diff, bg_id, extra = background(bgs, size, rng, args, rng_diff)
    if args.broad:
        img, more = broaden(img, rng_diff, args.broad_parts.split(","))
        extra.update(more)
    canvas = np.zeros_like(img)
    labels = np.zeros(img.shape, np.uint8)
    halos = np.zeros(img.shape, np.uint8)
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
        halo = halo_mask(prof, mask, args.halo_level) if args.halo_level > 0 else None
        got = place(canvas, labels, prof, mask, pol * depth, k + 1, rng, rng.random() < args.edge_fraction,
                    halo=halo, halos=halos)
        if got is None:
            continue
        k += 1
        r, c, cut = got
        meta["spots"].append(dict(label=k, row=r, col=c, cut_by_edge=cut, eq_diam_px=round(diam, 2),
                                  depth=round(depth, 3), polarity=pol, **info,
                                  **({} if halo is None else
                                     dict(halo_eq_diam_px=round(2 * np.sqrt(halo.sum() / np.pi), 2)))))
    return ((img + canvas).astype(np.float32), labels, meta, (None if diff is None else diff.astype(np.float32)),
            halos if args.halo_level > 0 else None)


def sweep_neighbours(bgs, k):
    """For each background, the indices of the k backgrounds of the same source
    at the nearest biases in sweep order (itself in the middle; ends repeat)."""
    by = {}
    for i, bg in enumerate(bgs):
        by.setdefault(bg["source"], []).append(i)
    out = {}
    h = k // 2
    for idx in by.values():
        idx = sorted(idx, key=lambda i: bgs[i].get("bias", 0.0))
        for n, i in enumerate(idx):
            out[i] = [idx[min(max(n + d, 0), len(idx) - 1)] for d in range(-h, h + 1)]
    return out


def make_sweep(i, spots, bgs, nbrs, args, rng, diam_rng, depth_rng):
    """A stack of args.sweep frames at neighbouring biases: same crop and flips
    of the neighbouring backgrounds, the same spots at the same places (with up
    to 1 px drift), depths varying from frame to frame. Returns the centre
    frame, its labels, meta, the stack and the halo labels (None without halos)."""
    size, K = args.size, args.sweep
    c = K // 2
    j0 = int(rng.integers(len(bgs)))
    ids = nbrs[j0]
    shape = bgs[j0]["image"].shape
    r0 = rng.integers(max(1, shape[0] - size + 1))
    c0 = rng.integers(max(1, shape[1] - size + 1))
    fx, fy = rng.random() < 0.5, rng.random() < 0.5
    frames = []
    for j in ids:
        img = bgs[j]["image"]
        if img.shape[0] < size or img.shape[1] < size:
            img = np.pad(img, ((0, max(0, size - img.shape[0])), (0, max(0, size - img.shape[1]))), mode="reflect")
        img = img[r0:r0 + size, c0:c0 + size].copy()
        if fx:
            img = img[:, ::-1]
        if fy:
            img = img[::-1]
        if args.line_noise > 0 and rng.random() < 0.5:
            img = img + rng.normal(0, rng.uniform(0, args.line_noise), size)[:, None]
        if args.white_noise > 0 and rng.random() < 0.3:
            img = img + rng.normal(0, rng.uniform(0, args.white_noise), img.shape)
        frames.append(img)
    canvas = np.zeros((size, size))
    labels = np.zeros((size, size), np.uint8)
    halos = np.zeros((size, size), np.uint8)
    stack_spots = []
    n = rng.integers(args.min_spots, args.max_spots + 1)
    meta = dict(index=i, background=bgs[ids[c]]["id"], sweep=[bgs[j]["id"] for j in ids], spots=[])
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
        before = canvas.copy()
        halo = halo_mask(prof, mask, args.halo_level) if args.halo_level > 0 else None
        got = place(canvas, labels, prof, mask, pol * depth, k + 1, rng, rng.random() < args.edge_fraction,
                    halo=halo, halos=halos)
        if got is None:
            continue
        k += 1
        single = canvas - before
        canvas = before + single
        stack_spots.append(single / depth)  # unit-depth profile in place
        r, cc, cut = got
        meta["spots"].append(dict(label=k, row=r, col=cc, cut_by_edge=cut, eq_diam_px=round(diam, 2),
                                  depth=round(depth, 3), polarity=pol, **info,
                                  **({} if halo is None else
                                     dict(halo_eq_diam_px=round(2 * np.sqrt(halo.sum() / np.pi), 2)))))
    stack = []
    for f, img in enumerate(frames):
        add = np.zeros((size, size))
        for s_i, unit in enumerate(stack_spots):
            d = meta["spots"][s_i]["depth"]
            if f != c:
                d = 0.0 if rng.random() < args.sweep_vanish else d * float(np.exp(rng.normal(0, args.sweep_jitter)))
                unit = np.roll(unit, tuple(rng.integers(-1, 2, 2)), axis=(0, 1))
            add += d * unit
        stack.append((img + add).astype(np.float32))
    return stack[c], labels, meta, np.stack(stack), (halos if args.halo_level > 0 else None)


# --------------------------------------------------------------------------
# Zoom-style images (close-up scans: one spot fills much of the frame)
# --------------------------------------------------------------------------

def _frac_range(text):
    lo, hi = (float(v) for v in text.split(","))
    return lo, hi


def render_parametric_at(shape, centre, diam, rng, p_range, ring_fraction):
    """A parametric spot (as render_parametric, with a profile exponent drawn
    from p_range) evaluated directly on the frame grid, centred at `centre`
    (may lie outside the frame): a spot this big with long tails would need a
    patch many times the frame. Returns the profile (1 at the centre), its
    half-max region inside the frame and info."""
    R0 = diam / 2
    aspect = np.exp(rng.uniform(-0.3, 0.3))
    theta = rng.uniform(0, np.pi)
    p_exp = rng.uniform(*p_range)
    harm = [(k, rng.uniform(0, 0.08), rng.uniform(0, 2 * np.pi)) for k in (2, 3, 4)]
    ring = None
    if rng.random() < ring_fraction:
        ring = (rng.uniform(0.15, 0.45), rng.uniform(1.4, 2.2), rng.uniform(0.25, 0.6))
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(float)
    yy -= centre[0]
    xx -= centre[1]
    xr = xx * np.cos(theta) + yy * np.sin(theta)
    yr = -xx * np.sin(theta) + yy * np.cos(theta)
    phi = np.arctan2(yr, xr)
    rr = np.hypot(xr / aspect, yr * aspect) / R0
    rad = 1 + sum(a * np.cos(k * (phi - ph)) for k, a, ph in harm)
    reff = rr / rad
    prof = 2.0 ** (-reff ** p_exp)
    pk = 1.0
    if ring is not None:
        a, r_ring, w = ring
        prof = prof - a * np.exp(-((reff - r_ring) / w) ** 2)
        pk = 1.0 - a * np.exp(-(r_ring / w) ** 2)  # profile at the centre
    prof = prof / pk
    mask = ndimage.binary_fill_holes(prof > 0.5)  # the half-max region is star-shaped about the centre
    info = dict(kind="parametric", aspect=round(float(aspect), 3), angle_deg=round(float(np.degrees(theta)), 1),
                profile_exponent=round(float(p_exp), 2),
                ripples=[round(float(a), 3) for _, a, _ in harm],
                ring=None if ring is None else [round(float(v), 3) for v in ring])
    return prof, mask, info


def render_real_smooth(spot, diam, rng):
    """render_real for a template blown up many times: the half-max region is
    taken again from the smoothed, rescaled profile, so the template's pixel-level
    border noise does not turn into large wiggles of the label."""
    prof, mask, info = render_real(spot, diam, rng)
    sm = ndimage.gaussian_filter(prof, max(1.0, 0.5 * info["scale"]))
    h = prof.shape[0] // 2
    lab, _ = ndimage.label(sm >= 0.5 * sm[mask].max() if mask.any() else sm >= 0.5)
    if lab[h, h]:
        mask = ndimage.binary_fill_holes(lab == lab[h, h])
    return prof, mask, info


def zoom_flatten(raw, size_nm=ZOOM_NM):
    """Flatten a zoom-style frame exactly as a real zoom (plane, then per-line
    offsets fitted outside the detected spot, three rounds)."""
    dx = size_nm / raw.shape[1]
    img = cm.Image("synthetic", "synthetic", 0.0, dx, size_nm / raw.shape[0], raw)
    flat, dets, _ = cm.flatten_and_detect(img, cm.default_fwhm_nm(img))
    return flat, dets


def _line_offsets(size, rng, s_max):
    s = rng.uniform(0, s_max)
    offs = rng.normal(0, s, size)
    for _ in range(rng.poisson(1)):  # a few lines with large jumps
        j = rng.integers(size)
        offs[j:j + rng.integers(1, 6)] += rng.normal(0, 4 * max(s, 0.3))
    return offs


def make_zoom(i, spots, bgs, nbrs, args, rng, diam_rng, depth_rng):
    """One zoom-style image (a stack of args.sweep frames when --sweep is set):
    real backgrounds of neighbouring biases at their own pixel scale (the zoom
    frames have the same pixel-noise texture as the full frames), a big spot
    (--zoom-diam) and maybe 1-2 small ones, scan-line offsets and a tilted plane,
    each frame flattened like a real zoom. Labels are the clean spots' half-max
    regions (and halos). Returns what make_sweep returns."""
    size = args.size
    K = args.sweep if args.sweep else 1
    c = K // 2
    j0 = int(rng.integers(len(bgs)))
    ids = nbrs[j0] if nbrs is not None else [j0]
    shape = bgs[j0]["image"].shape
    r0 = rng.integers(max(1, shape[0] - size + 1))
    c0 = rng.integers(max(1, shape[1] - size + 1))
    fx, fy = rng.random() < 0.5, rng.random() < 0.5
    hp = (rng.uniform(2, 10), rng.uniform(0.5, 1.0)) if rng.random() < args.zoom_highpass else None
    lattice = None
    if rng.random() < args.zoom_lattice:  # three plane waves at 120 degrees, scaled to a given std
        period, ang = rng.uniform(6.5, 10), rng.uniform(0, np.pi)
        ly, lx = np.mgrid[:size, :size].astype(float)
        ph = rng.uniform(0, 2 * np.pi, 3)
        lat = sum(np.cos(2 * np.pi / period * (lx * np.cos(ang + k * 2 * np.pi / 3) + ly * np.sin(ang + k * 2 * np.pi / 3))
                         + ph[k]) for k in range(3))
        lattice = (lat / np.sqrt(1.5), float(np.exp(rng.uniform(np.log(0.05), np.log(1.0)))), period)
    bg_frames = []
    for j in ids:
        img = bgs[j]["image"]
        if img.shape[0] < size or img.shape[1] < size:
            img = np.pad(img, ((0, max(0, size - img.shape[0])), (0, max(0, size - img.shape[1]))), mode="reflect")
        img = img[r0:r0 + size, c0:c0 + size].copy()
        if fx:
            img = img[:, ::-1]
        if fy:
            img = img[::-1]
        if hp is not None:  # take out part of the slow texture
            img = img - hp[1] * ndimage.gaussian_filter(img, hp[0])
        if lattice is not None:
            img = img + lattice[1] * float(np.exp(rng.normal(0, 0.2))) * lattice[0]
        if args.white_noise > 0 and rng.random() < 0.3:
            img = img + rng.normal(0, rng.uniform(0, args.white_noise), img.shape)
        bg_frames.append(img)
    labels = np.zeros((size, size), np.uint8)
    halos = np.zeros((size, size), np.uint8)
    units = []  # (unit-depth profile on the frame, depth)
    meta = dict(index=i, zoom=True, background=bgs[ids[c]]["id"], sweep=[bgs[j]["id"] for j in ids],
                **({} if hp is None else dict(highpass=[round(float(v), 2) for v in hp])),
                **({} if lattice is None else dict(lattice=[round(lattice[2], 2), round(lattice[1], 3)])), spots=[])
    zlo, zhi = _frac_range(args.zoom_diam)
    big_depth = (depth_rng[0], max(depth_rng[0] * 1.01, args.zoom_depth_scale * depth_rng[1]))
    small = [s for s in spots if s["diam"] <= 0.25 * size]  # wider templates come from zoom scans (already flattened)

    def add(prof, mask, info, depth, pol, r, cc, cut, k):
        halo = halo_mask(prof, mask, args.halo_level) if args.halo_level > 0 else None
        labels[mask & (labels == 0)] = k
        if halo is not None:
            halos[halo & (halos == 0)] = k
        units.append((pol * prof, depth))
        meta["spots"].append(dict(label=k, row=int(r), col=int(cc), cut_by_edge=bool(cut),
                                  eq_diam_px=round(float(info.pop("diam")), 2), depth=round(depth, 3),
                                  polarity=pol, **info,
                                  **({} if halo is None else
                                     dict(halo_px_in_frame=int(halo.sum())))))

    # The big spot.
    diam = float(np.exp(rng.uniform(np.log(zlo * size), np.log(zhi * size))))
    depth = float(np.exp(rng.uniform(*np.log(big_depth))))
    pol = {"dark": -1, "bright": 1}.get(args.polarity, int(rng.choice([-1, 1])))
    got = None
    if small and rng.random() < args.zoom_real_fraction:
        prof, mask, info = render_real_smooth(small[rng.integers(len(small))], diam, rng)
        canvas, lab1 = np.zeros((size, size)), np.zeros((size, size), np.uint8)
        hit = place(canvas, lab1, prof, mask, 1.0, 1, rng, True)
        if hit is not None and (lab1 > 0).sum() <= 0.9 * size * size:
            info.update(diam=diam)
            got = (canvas, lab1 > 0, info, hit)
    if got is None:
        area = np.pi * (diam / 2) ** 2
        for _ in range(30):
            ctr = rng.uniform(-0.25 * diam, size + 0.25 * diam, 2)
            prof, mask, info = render_parametric_at((size, size), ctr, diam, rng, _frac_range(args.zoom_tail),
                                                    args.ring_fraction)
            # at least 30 % of the half-max region inside the frame, and at least 10 % of the frame
            # outside it (else the flattening takes the spot away)
            if mask.sum() >= 0.3 * area and mask.sum() <= 0.9 * size * size:
                info.update(diam=diam)
                inside = 0 <= ctr[0] < size and 0 <= ctr[1] < size
                got = (prof, mask, info, (int(round(ctr[0])), int(round(ctr[1])), bool(mask.sum() < 0.97 * area
                                                                                     or not inside)))
                break
    if got is not None:
        prof, mask, info, (r, cc, cut) = got
        info["in_frame"] = round(float(mask.sum() / (np.pi * (diam / 2) ** 2)), 3)
        add(prof, mask, info, depth, pol, r, cc, cut, 1)
    # Maybe 1-2 small spots where there is room.
    if rng.random() < args.zoom_extra:
        for _ in range(int(rng.integers(1, 3))):
            d2 = float(np.exp(rng.uniform(*np.log(diam_rng))))
            if small and rng.random() < args.real_fraction:
                prof, mask, info = render_real(small[rng.integers(len(small))], d2, rng)
            else:
                prof, mask, info = render_parametric(d2, rng, args.ring_fraction)
            if not mask.any():
                continue
            canvas, lab1 = np.zeros((size, size)), labels.copy()
            k = len(meta["spots"]) + 1
            hit = place(canvas, lab1, prof, mask, 1.0, k, rng, rng.random() < args.edge_fraction)
            if hit is None:
                continue
            m = lab1 == k
            dd = float(np.exp(rng.uniform(*np.log(depth_rng))))
            info.update(diam=d2)
            add(canvas, m, info, dd, {"dark": -1, "bright": 1}.get(args.polarity, int(rng.choice([-1, 1]))),
                *hit, k)
    # Frames: background + spots + line offsets + tilted plane, then the zoom flattening.
    yy, xx = np.mgrid[:size, :size].astype(float) / (size - 1) - 0.5
    big = labels == 1 if got is not None else None
    outside = None
    if big is not None:
        outside = ~ndimage.binary_dilation(labels > 0, iterations=3)
    scale = 1.0
    for attempt in range(4):
        stack = []
        for f, bg in enumerate(bg_frames):
            add_f = np.zeros((size, size))
            for n_u, (unit, d) in enumerate(units):
                if n_u == 0 and big is not None:
                    d = d * scale
                if f != c:
                    d = 0.0 if rng.random() < args.sweep_vanish else d * float(np.exp(rng.normal(0, args.sweep_jitter)))
                    unit = np.roll(unit, tuple(rng.integers(-1, 2, 2)), axis=(0, 1))
                add_f += d * unit
            ang = rng.uniform(0, 2 * np.pi)
            tilt = rng.uniform(0, args.zoom_tilt) * (np.cos(ang) * xx + np.sin(ang) * yy)
            raw = bg + add_f + tilt + (_line_offsets(size, rng, args.line_noise)[:, None] if args.line_noise > 0 else 0)
            flat, dets = zoom_flatten(raw)
            if f == c:
                meta["flatten_detections"] = len(dets)
            stack.append(flat.astype(np.float32))
        if big is None or not outside.any():
            break
        sgn = meta["spots"][0]["polarity"]
        contrast = sgn * float(np.median(stack[c][big]) - np.median(stack[c][outside]))
        meta["spots"][0]["contrast_after_flattening"] = round(contrast, 2)
        if contrast >= args.zoom_min_contrast or attempt == 3:
            break
        scale *= 1.45
        meta["spots"][0]["depth"] = round(units[0][1] * scale, 3)
    return stack[c], labels, meta, (np.stack(stack) if args.sweep else None), \
        (halos if args.halo_level > 0 else None)


def plot_preview(images, labels, path, n=12, halos=None):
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
            if halos is not None:
                a2.contour(halos[j] == k, [0.5], colors="w", linewidths=0.7, linestyles="--")
        a2.set_title("half-max labels" + (" (cyan), halos (white)" if halos is not None else ""), fontsize=8)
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
    # Zoom-style images draw from their own generator, so the other images are the
    # same as in a run without them.
    zrng = np.random.default_rng(args.seed + 7_000_003) if args.zoom_fraction > 0 else None
    if zrng is not None:
        zlo, zhi = _frac_range(args.zoom_diam)
        print(f"  {args.zoom_fraction:.0%} zoom-style images: big spot {zlo * args.size:.0f}-{zhi * args.size:.0f} px, "
              f"depths up to {args.zoom_depth_scale * depth_rng[1]:.1f} x pixel noise before flattening")

    nbrs = sweep_neighbours(bgs, args.sweep) if args.sweep else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_f = open(out / "meta.jsonl", "w")
    preview = None
    for s0 in range(0, args.n, args.shard):
        imgs, labs, diffs, stacks, hals = [], [], [], [], []
        for i in range(s0, min(args.n, s0 + args.shard)):
            if zrng is not None and zrng.random() < args.zoom_fraction:
                img, lab, meta, st, hal = make_zoom(i, spots, bgs, nbrs, args, zrng, (dmin, dmax), depth_rng)
                if args.sweep:
                    stacks.append(st)
                diff = None
            elif args.sweep:
                img, lab, meta, st, hal = make_sweep(i, spots, bgs, nbrs, args, rng, (dmin, dmax), depth_rng)
                stacks.append(st)
                diff = None
            else:
                img, lab, meta, diff, hal = make_one(i, spots, bgs, args, rng, (dmin, dmax), depth_rng, rng_diff)
            imgs.append(img)
            labs.append(lab)
            diffs.append(diff)
            hals.append(hal)
            meta_f.write(json.dumps(meta) + "\n")
        extra = {} if any(d is None for d in diffs) else dict(diffs=np.stack(diffs))
        if stacks:
            extra["stacks"] = np.stack(stacks)
        if args.halo_level > 0:
            extra["halos"] = np.stack(hals)
        np.savez_compressed(out / f"shard_{s0 // args.shard:03d}.npz", images=np.stack(imgs),
                            labels=np.stack(labs), **extra)
        if preview is None:
            preview = (imgs, labs, hals if args.halo_level > 0 else None)
        print(f"  wrote shard {s0 // args.shard} ({len(imgs)} images)")
    meta_f.close()
    if not args.no_preview and preview:
        plot_preview(preview[0], preview[1], out / "preview.png", halos=preview[2])
    print(f"Wrote {args.n} images to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
