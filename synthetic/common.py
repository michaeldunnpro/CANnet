"""Shared helpers for the synthetic-data pipeline.

Loading and averaging of the .ibw current images, flattening, two-polarity spot
detection, and the half-max border used everywhere in this folder:

    border = the contour at 50 % of the spot depth, measured from the local
             off-spot baseline of a lightly smoothed, line-flattened image.

The same definition labels real spots (``sort_spots.py``) and synthetic spots
(``make_synthetic.py``), so a model trained on the synthetic set learns this
border and not some other one.
"""
from __future__ import annotations

import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parent.parent
DATASET_DIRS = (REPO / "datasets", REPO / "datasets" / "training")  # where dataset names are looked up
if str(REPO / "gaussian") not in sys.path:
    sys.path.insert(0, str(REPO / "gaussian"))

import gaussian_fit as bf  # noqa: E402  (loading, plane and masked line flattening)
from gaussian_fit import dataset_name, out_dir  # noqa: E402,F401  (out/<dataset>/ folders)

FWHM_PER_SIGMA = bf.FWHM_PER_SIGMA


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

@dataclass
class Image:
    """One analysis image: by default the average of Trace and Retrace over all
    frames taken at the same bias (the cleanest input found so far)."""
    name: str
    source: str  # dataset tag, e.g. "D1"
    bias: float
    dx: float  # nm per pixel (fast axis)
    dy: float  # nm per pixel (slow axis)
    raw: np.ndarray  # averaged current, nA, [row=slow, col=fast]
    trace: np.ndarray | None = None  # Trace-only average (for consistency checks)
    retrace: np.ndarray | None = None
    frames: list = field(default_factory=list)  # names of the frames averaged
    frame_maps: list = field(default_factory=list)  # one (Trace+Retrace)/2 map per frame, nA

    @property
    def shape(self):
        return self.raw.shape

    @property
    def size_nm(self):
        return min(self.shape[0] * self.dy, self.shape[1] * self.dx)


def _ibw_paths(src: str) -> tuple[str, list[Path]]:
    p = Path(src)
    if p.suffix.lower() == ".ibw" and p.is_file():
        return p.parent.name.replace("Dataset ", "D"), [p]
    if not p.is_dir():  # a folder name or number in datasets/ or datasets/training/
        p = next((c for base in DATASET_DIRS for c in (base / src, base / f"Dataset {src}") if c.is_dir()), p)
    paths = sorted(p.glob("*.ibw"))
    if not paths:
        sys.exit(f"No .ibw files found for {src!r}")
    tag = f"D{src}" if str(src).isdigit() else p.name.replace("Dataset ", "D").replace(" ", "_")
    return tag, paths


def load_images(sources, average=True) -> list[Image]:
    """Load .ibw files from dataset numbers, folders or single files.

    average=True: one image per (source, bias), averaging Trace, Retrace and
    every frame at that bias. average=False: one image per frame (Trace and
    Retrace still averaged).
    """
    images = []
    for src in sources:
        tag, paths = _ibw_paths(str(src))
        frames = [bf.load_frame(p, i, ["trace", "retrace"]) for i, p in enumerate(paths)]
        groups: "OrderedDict[object, list]" = OrderedDict()
        for f in frames:
            key = round(f.bias, 3) if average else f.name
            groups.setdefault(key, []).append(f)
        for key, fs in groups.items():
            f0 = fs[0]
            tr = np.mean([f.raw["trace"] for f in fs], axis=0)
            rt = np.mean([f.raw["retrace"] for f in fs], axis=0)
            name = f"{tag}_{f0.bias:+.2f}V" if average else f"{tag}_{f0.name}"
            images.append(Image(name, tag, f0.bias, f0.dx, f0.dy, 0.5 * (tr + rt), tr, rt,
                                [f.name for f in fs],
                                [0.5 * (f.raw["trace"] + f.raw["retrace"]) for f in fs]))
    return images


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------

def robust_std(a):
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def default_fwhm_nm(img: Image) -> float:
    """Same rule as gaussian/gaussian_fit.py: ~9 nm spots, or 40 % of the frame for the zooms."""
    return min(bf.DEFAULT_FWHM_NM, bf.DEFAULT_FWHM_FRACTION * img.size_nm)


def smooth_sigma_px(img: Image, fwhm_nm: float) -> float:
    # GUESS: smoothing of ~1/12 of the spot FWHM removes pixel noise without
    # moving the half-max border by more than ~1 % of the spot radius.
    return max(1.0, 0.08 * fwhm_nm / img.dx)


def disk(shape, r, c, radius):
    rr, cc = np.ogrid[:shape[0], :shape[1]]
    return (rr - r) ** 2 + (cc - c) ** 2 <= radius ** 2


# --------------------------------------------------------------------------
# Flattening and detection
# --------------------------------------------------------------------------

def flatten(raw, mask=None):
    """Plane, then per-line offset fitted to unmasked pixels (as in gaussian_fit)."""
    if mask is None or not mask.any():
        return bf.subtract_plane(raw)
    return bf.flatten_lines(raw, mask, order=0)


@dataclass
class Detection:
    r: int
    c: int
    polarity: int  # +1 bright, -1 dark (in raw current)
    peak_snr: float  # extremum of the smoothed image / smoothed-image noise


def detect(flat, img: Image, fwhm_nm, k_sigma=5.0, max_spots=6) -> list[Detection]:
    """Find bright and dark spots of about fwhm_nm in a flattened image.

    Both polarities are searched: the spots are dark at V > 0, faint and bright
    at small V < 0, and dark-core + bright-ring near -2 V.
    """
    sig = max(1.0, 0.25 * fwhm_nm / img.dx)
    s = ndimage.gaussian_filter(flat, sig)
    s = s - np.median(s)
    zoom = is_zoom(img, fwhm_nm)
    foot = max(3, int(round(0.8 * fwhm_nm / img.dx)))
    excl = np.zeros(s.shape, bool)
    cands = []
    for _ in range(2):  # noise estimate excluding the strongest spots
        noise = robust_std(s[~excl]) or 1.0
        cands = []
        for pol in (+1, -1):
            v = pol * s
            pk = (v == ndimage.maximum_filter(v, size=foot)) & (v > k_sigma * noise)
            # Drop the fast-axis turn-around columns and (full frames) the edges.
            e = max(1, int(0.03 * s.shape[1]))
            pk[:, :e] = pk[:, -e:] = False
            if not zoom:
                e2 = max(1, int(0.01 * s.shape[0]))
                pk[:e2] = pk[-e2:] = False
            for r, c in zip(*np.nonzero(pk)):
                cands.append(Detection(int(r), int(c), pol, float(v[r, c] / noise)))
        excl = np.zeros(s.shape, bool)
        for d in cands:
            excl |= disk(s.shape, d.r, d.c, 0.75 * fwhm_nm / img.dx)
        if excl.mean() > 0.6:
            break
    cands.sort(key=lambda d: -d.peak_snr)
    kept = []
    min_sep = 0.9 * fwhm_nm / img.dx
    for d in cands:  # a ring around a core gives opposite-sign maxima nearby
        if all((d.r - k.r) ** 2 + (d.c - k.c) ** 2 > min_sep ** 2 for k in kept):
            kept.append(d)
    return kept[:max_spots]


def is_zoom(img: Image, fwhm_nm) -> bool:
    """True when one spot fills a large part of the frame (the 10 nm zooms)."""
    return fwhm_nm > 0.25 * img.size_nm


def flatten_and_detect(img: Image, fwhm_nm, k_sigma=None, max_spots=None, n_iter=3):
    """Iterate: detect -> mask spots -> re-flatten. Returns flat, detections, mask.

    Full frames start from an unmasked per-line flattening (small spots barely
    bias a line median, and heavy streaks otherwise hide every spot). Zooms
    start from a plane only, because an unmasked line fit erases a spot that
    spans most of each line. Defaults as in gaussian_fit: k_sigma 5 and up to 6
    spots, or 2.5 and 1 spot for zooms.
    """
    zoom = is_zoom(img, fwhm_nm)
    if k_sigma is None:
        k_sigma = 2.5 if zoom else 5.0
    if max_spots is None:
        max_spots = 1 if zoom else 6
    flat = flatten(img.raw) if zoom else bf.flatten_lines(img.raw, None, order=0)
    dets, mask = [], np.zeros(img.shape, bool)
    for _ in range(n_iter):
        dets = detect(flat, img, fwhm_nm, k_sigma, max_spots)
        mask = np.zeros(img.shape, bool)
        for d in dets:
            mask |= disk(img.shape, d.r, d.c, fwhm_nm / img.dx)
        flat = flatten(img.raw, mask)
    return flat, dets, mask


# --------------------------------------------------------------------------
# Half-max border
# --------------------------------------------------------------------------

@dataclass
class HalfMax:
    region: np.ndarray  # bool, half-max region (connected, contains the peak)
    signed: np.ndarray  # polarity * (smoothed flat - baseline): spot is positive
    peak_rc: tuple
    depth: float  # nA, peak - baseline (positive)
    baseline: float
    noise: float  # robust std of `signed` off-spot (smoothed-image noise, nA)
    noise_px: float  # robust std of the unsmoothed flat off-spot (pixel noise, nA)
    bg_mask: np.ndarray  # pixels used for baseline / noise


def halfmax(flat, img: Image, r, c, polarity, fwhm_nm, other_mask=None) -> HalfMax | None:
    """Half-max region of the spot seeded at (r, c)."""
    sig = smooth_sigma_px(img, fwhm_nm)
    sm = ndimage.gaussian_filter(flat, sig)
    rr, cc = np.ogrid[:img.shape[0], :img.shape[1]]
    dist = np.hypot(rr - r, cc - c) * img.dx
    bg = dist > 1.25 * fwhm_nm
    local = bg & (dist < 3.0 * fwhm_nm)
    if local.sum() > 0.05 * img.raw.size:
        bg = local
    if other_mask is not None:
        bg &= ~other_mask
    if bg.sum() < 0.03 * img.raw.size:
        return None
    baseline = float(np.median(sm[bg]))
    signed = polarity * (sm - baseline)
    near = dist < 0.5 * fwhm_nm
    pr, pc = np.unravel_index(np.argmax(np.where(near, signed, -np.inf)), signed.shape)
    depth = float(signed[pr, pc])
    if depth <= 0:
        return None
    lab, _ = ndimage.label(signed > 0.5 * depth)
    # Holes (the dark centre of the core + ring spots near -2 V) belong to the spot.
    region = ndimage.binary_fill_holes(lab == lab[pr, pc])
    noise = robust_std(signed[bg]) or 1e-12
    noise_px = robust_std((flat - ndimage.gaussian_filter(flat, 3 * sig))[bg]) or 1e-12
    return HalfMax(region, signed, (int(pr), int(pc)), depth, baseline, noise, noise_px, bg)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def boundary(region):
    return region & ~ndimage.binary_erosion(region)


def solidity(region):
    """Area / convex-hull area (1 for convex shapes)."""
    from scipy.spatial import ConvexHull, QhullError
    pts = np.argwhere(region)
    if len(pts) < 5:
        return 0.0
    # Pixel corners so that thin regions have a sensible hull.
    corners = np.concatenate([pts + d for d in ([0, 0], [0, 1], [1, 0], [1, 1])])
    try:
        hull = ConvexHull(corners)
    except QhullError:
        return 0.0
    return float(region.sum() / hull.volume)
