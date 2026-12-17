#!/usr/bin/env python3
"""Fit and visualise impurity "current blobs" in the conductive-AFM bias sweeps.

Each dataset in ``datasets/Dataset N`` (or ``datasets/training/Dataset N``) is a bias sweep of 256x256 Asylum
``.ibw`` frames (two frames per bias step). The Current channels (Trace and
Retrace, stored in amps) show defects as localised blobs:

* positive bias: dark depressions in the current,
* small negative bias: faint bright spots,
* around -2 V: a dark core surrounded by a bright ring.

Pipeline per frame and channel:

1. load the current (converted to nA) and the bias / scan size from the wave note,
2. flatten scan lines (per-line offset, optionally slope) with the blobs masked,
3. detect blobs on a smoothed copy, with the expected sign chosen from the bias,
4. link detections across frames into tracks (the sweep drifts slowly),
5. fit every tracked blob in every frame with a rotated 2D Gaussian plus a
   constant (and optionally a core + ring model near -2 V) using
   ``scipy.optimize.curve_fit``; frames where a blob was not detected are still
   fitted at the position interpolated from the track, so weak frames give an
   amplitude with an error bar instead of a gap.

Outputs (default ``out/<dataset>/``, the same folder as the U-Net's): the CSV of
every fit in ``quant/gaussian_fits.csv``; in ``images/`` an overview montage with
the fitted FWHM ellipses, a detailed data / model / residual figure for one frame,
and amplitude / FWHM / position versus bias (all named ``gaussian_*.png``).

Usage::

    python gaussian/gaussian_fit.py 1               # datasets/training/Dataset 1, default settings
    python gaussian/gaussian_fit.py "Dataset 3" --frame 0491   # detailed fit figure for MoS2_0491
    python gaussian/gaussian_fit.py 2 --channel trace --ring-model never --show

Choices marked ``GUESS`` below are first-pass defaults picked by eye from the
data and should be checked.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import curve_fit

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "out"
DATASET_DIRS = (REPO / "datasets", REPO / "datasets" / "training")  # where dataset names are looked up


def dataset_name(src) -> str:
    """Name of a dataset's output folder: the folder in datasets/ with spaces as
    underscores ("1" or "datasets/training/Dataset 1" -> "Dataset_1")."""
    src = str(src)
    if src.isdigit():
        return f"Dataset_{src}"
    p = Path(src)
    if p.suffix.lower() == ".ibw":
        p = p.parent
    return p.name.replace(" ", "_")


def out_dir(src) -> Path:
    """out/<dataset>/, which holds images/ (figures) and quant/ (CSV files)."""
    return OUT / dataset_name(src)
CHANNELS = {"trace": 6, "retrace": 7}  # CurrentTrace / CurrentRetrace in wData[..., ch]
FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))

# GUESS: by-eye blob size. Dataset 1/2 blobs are ~8-10 nm across; in the 10 nm
# zooms (3/4) the blob fills ~40 % of the frame. Used only for smoothing, the
# detection footprint and the fit window, not as a constraint on the fit.
DEFAULT_FWHM_NM = 9.0
DEFAULT_FWHM_FRACTION = 0.4


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

@dataclass
class Frame:
    path: Path
    name: str
    index: int  # acquisition order within the dataset
    bias: float  # V (SurfaceVoltage)
    width_nm: float  # fast-scan size
    height_nm: float  # slow-scan size
    raw: dict  # channel -> 2D array [row=slow, col=fast] in nA
    flat: dict = field(default_factory=dict)
    mask: dict = field(default_factory=dict)
    background: dict = field(default_factory=dict)  # median raw current off-blob (nA)

    @property
    def shape(self):
        return next(iter(self.raw.values())).shape

    @property
    def dx(self):
        return self.width_nm / self.shape[1]

    @property
    def dy(self):
        return self.height_nm / self.shape[0]

    def coords(self):
        """Pixel-centre coordinates in nm, (X, Y) each shaped like the image."""
        ny, nx = self.shape
        x = (np.arange(nx) + 0.5) * self.dx
        y = (np.arange(ny) + 0.5) * self.dy
        return np.meshgrid(x, y)


def _note_value(note: str, key: str) -> float | None:
    m = re.search(rf"(?m)^{re.escape(key)}:\s*(\S+)", note)
    return float(m.group(1)) if m else None


def load_frame(path: Path, index: int, channels) -> Frame:
    try:
        from igor2 import binarywave
    except ImportError:  # pragma: no cover
        sys.exit("igor2 is required: pip install igor2")
    wave = binarywave.load(str(path))["wave"]
    note = wave["note"]
    note = (note.decode("latin1") if isinstance(note, bytes) else note).replace("\r", "\n")
    data = np.asarray(wave["wData"], dtype=float)  # [x(fast), y(slow), ch]
    bias = _note_value(note, "SurfaceVoltage")
    size = _note_value(note, "ScanSize")
    fast = _note_value(note, "FastScanSize") or size
    slow = _note_value(note, "SlowScanSize") or size
    bias = 0.0 if bias is None or abs(bias) < 1e-9 else bias
    raw = {c: data[:, :, CHANNELS[c]].T * 1e9 for c in channels}  # -> [row, col], nA
    return Frame(path, path.stem, index, bias, fast * 1e9, slow * 1e9, raw)


def load_dataset(dataset: str, channels) -> list[Frame]:
    d = Path(dataset)  # a folder path, a folder name in datasets/ (or datasets/training/), or a number
    if not d.is_dir():
        d = next((c for base in DATASET_DIRS for c in (base / dataset, base / f"Dataset {dataset}")
                  if c.is_dir()), d)
    paths = sorted(d.glob("*.ibw"))
    if not paths:
        sys.exit(f"No .ibw files found in {d}")
    return [load_frame(p, i, channels) for i, p in enumerate(paths)]


# --------------------------------------------------------------------------
# Line flattening and detection
# --------------------------------------------------------------------------

def flatten_lines(img, mask=None, order=0, min_frac=0.15):
    """Subtract a per-scan-line polynomial fitted to the unmasked pixels.

    Lines with fewer than ``min_frac`` usable pixels get their offset (order 0
    term) interpolated from neighbouring lines and no slope.
    """
    ny, nx = img.shape
    good = np.ones_like(img, bool) if mask is None else ~mask
    x = np.linspace(-1, 1, nx)
    out = np.empty_like(img)
    ok = np.zeros(ny, bool)
    offsets = np.zeros(ny)
    for j in range(ny):
        g = good[j]
        if g.sum() >= max(5, min_frac * nx):
            if order == 0:
                fit = np.full(nx, np.median(img[j, g]))
            else:
                fit = np.polyval(np.polyfit(x[g], img[j, g], order), x)
            out[j] = img[j] - fit
            offsets[j] = fit.mean()
            ok[j] = True
    if not ok.all():
        if ok.any():
            fill = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), offsets[ok])
        else:
            fill = np.full((~ok).sum(), np.median(img))
        out[~ok] = img[~ok] - fill[:, None]
    return out


def subtract_plane(img):
    ny, nx = img.shape
    yy, xx = np.mgrid[:ny, :nx]
    A = np.c_[np.ones(img.size), xx.ravel(), yy.ravel()]
    coef, *_ = np.linalg.lstsq(A, img.ravel(), rcond=None)
    return img - (A @ coef).reshape(img.shape)


def robust_std(a):
    a = a[np.isfinite(a)]
    return 1.4826 * np.median(np.abs(a - np.median(a)))


def expected_sign(bias: float) -> int:
    """GUESS: blobs are current depressions at V > 0 and bright at V < 0.

    In both cases this is a *reduction* of |I| at the defect. At about -2 V the
    centre turns dark again (core + ring); the tracking + forced fits handle that.
    """
    return -1 if bias > 0 else 1


def is_zoom(frame: Frame, fwhm_nm) -> bool:
    """True when the blob is a large fraction of the frame (the 10 nm datasets)."""
    return fwhm_nm > 0.25 * min(frame.width_nm, frame.height_nm)


def detect_blobs(flat, frame: Frame, fwhm_nm, k_sigma, max_blobs, sign):
    """Return a list of (x_nm, y_nm, significance) candidate blob centres."""
    sig_px = fwhm_nm / FWHM_PER_SIGMA / frame.dx
    smooth = ndimage.gaussian_filter(flat, max(1.0, 0.5 * sig_px))
    s = sign * smooth
    # Noise and baseline from the region outside one FWHM of the strongest
    # extremum, so a blob that fills much of a 10 nm zoom frame does not
    # inflate its own noise estimate.
    X, Y = frame.coords()
    r0, c0 = np.unravel_index(np.argmax(s), s.shape)
    outside = (X - X[r0, c0]) ** 2 + (Y - Y[r0, c0]) ** 2 > fwhm_nm ** 2
    if outside.sum() < 0.1 * s.size:
        outside = np.ones_like(s, bool)
    s = s - np.median(s[outside])
    noise = robust_std(s[outside]) or 1.0
    foot = max(3, int(round(fwhm_nm / frame.dx)))
    peaks = (s == ndimage.maximum_filter(s, size=foot)) & (s > k_sigma * noise)
    # Ignore peaks hugging the edge (scan start/stop artefacts), except when the
    # blob is large compared with the frame: in the zooms it drifts partly out
    # of view (dataset 4) and its extremum then sits on the frame edge.
    if not is_zoom(frame, fwhm_nm):
        edge = max(1, int(0.01 * flat.shape[0]))
        peaks[:edge] = peaks[-edge:] = False
        peaks[:, :edge] = peaks[:, -edge:] = False
    else:  # GUESS: still drop the fast-axis turn-around columns
        edge = max(1, int(0.03 * flat.shape[1]))
        peaks[:, :edge] = peaks[:, -edge:] = False
    rows, cols = np.nonzero(peaks)
    order = np.argsort(-s[rows, cols])[:max_blobs]
    return [((cols[i] + 0.5) * frame.dx, (rows[i] + 0.5) * frame.dy, s[rows[i], cols[i]] / noise)
            for i in order]


def blob_mask(frame: Frame, centres, radius_nm):
    X, Y = frame.coords()
    m = np.zeros(frame.shape, bool)
    for x, y, *_ in centres:
        m |= (X - x) ** 2 + (Y - y) ** 2 < radius_nm ** 2
    return m


def preprocess(frames, args):
    """Flatten (twice: unmasked, then with the detected blobs masked) and detect."""
    detections = {}  # (frame index, channel) -> list of centres
    for f in frames:
        fwhm = args.fwhm_for(f)
        sign = expected_sign(f.bias)
        for ch, img in f.raw.items():
            # Pass 0 uses only a global plane: per-line flattening without a
            # mask would erase a blob that spans most of a scan line (10 nm zooms).
            flat = subtract_plane(img)
            dets = []
            for _ in range(3):
                dets = detect_blobs(flat, f, fwhm, args.k_sigma, args.max_blobs, sign)
                mask = blob_mask(f, dets, args.mask_scale * fwhm)
                flat = flatten_lines(img, mask, order=args.line_order)
            f.flat[ch], f.mask[ch] = flat, mask
            f.background[ch] = float(np.median(img[~mask])) if (~mask).any() else float(np.median(img))
            detections[(f.index, ch)] = dets
    return detections


# --------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------

@dataclass
class Track:
    tid: int
    hits: dict = field(default_factory=dict)  # frame index -> (x, y, significance)

    def last(self):
        i = max(self.hits)
        return i, self.hits[i]

    def position(self, index):
        """Linear interpolation of the detected centre in acquisition order."""
        idx = np.array(sorted(self.hits))
        xs = np.array([self.hits[i][0] for i in idx])
        ys = np.array([self.hits[i][1] for i in idx])
        return float(np.interp(index, idx, xs)), float(np.interp(index, idx, ys))


def track_blobs(frames, detections, args):
    """Greedy nearest-neighbour linking in acquisition order.

    Detections from the Trace and Retrace channels of a frame are merged first
    (averaged when they fall within the link distance).
    """
    tracks: list[Track] = []
    for f in frames:
        dets = []
        for ch in f.raw:
            for d in detections[(f.index, ch)]:
                for k, e in enumerate(dets):
                    if np.hypot(d[0] - e[0], d[1] - e[1]) < args.link_nm(f):
                        dets[k] = ((d[0] + e[0]) / 2, (d[1] + e[1]) / 2, max(d[2], e[2]))
                        break
                else:
                    dets.append(d)
        dets.sort(key=lambda d: -d[2])
        used = set()
        for d in dets:
            best, best_dist = None, args.link_nm(f)
            for t in tracks:
                if t.tid in used:
                    continue
                li, (lx, ly, _) = t.last()
                if f.index - li > args.max_gap:
                    continue
                dist = np.hypot(d[0] - lx, d[1] - ly)
                if dist < best_dist:
                    best, best_dist = t, dist
            if best is None:
                best = Track(len(tracks))
                tracks.append(best)
            best.hits[f.index] = d
            used.add(best.tid)
    # Merge fragments of the same blob: tracks that are never detected in the
    # same frame and whose nearest detections lie within the link distance.
    merged = True
    while merged:
        merged = False
        for a in tracks:
            for b in tracks:
                if a is b or set(a.hits) & set(b.hits):
                    continue
                link = args.link_nm(frames[0])
                if min(np.hypot(pa[0] - pb[0], pa[1] - pb[1])
                       for pa in a.hits.values() for pb in b.hits.values()) < link:
                    a.hits.update(b.hits)
                    tracks.remove(b)
                    merged = True
                    break
            if merged:
                break
    keep = [t for t in tracks if len(t.hits) >= args.min_track]
    keep.sort(key=lambda t: -len(t.hits))
    # Drop shorter tracks that sit on top of a longer one (same blob found twice).
    final = []
    for t in keep:
        med = np.median([h[:2] for h in t.hits.values()], axis=0)
        if all(np.hypot(*(med - np.median([h[:2] for h in u.hits.values()], axis=0)))
               > 0.5 * args.fwhm_for(frames[0]) for u in final):
            final.append(t)
    keep = final
    for i, t in enumerate(keep):
        t.tid = i
    return keep


# --------------------------------------------------------------------------
# Models and fitting
# --------------------------------------------------------------------------

def gauss2d(xy, c, amp, x0, y0, sx, sy, theta):
    x, y = xy
    ct, st = np.cos(theta), np.sin(theta)
    u = ct * (x - x0) + st * (y - y0)
    v = -st * (x - x0) + ct * (y - y0)
    return c + amp * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))


def core_ring(xy, c, a_core, x0, y0, s_core, a_ring, r_ring, w_ring):
    x, y = xy
    r = np.hypot(x - x0, y - y0)
    return (c + a_core * np.exp(-0.5 * (r / s_core) ** 2)
            + a_ring * np.exp(-0.5 * ((r - r_ring) / w_ring) ** 2))


GAUSS_PARAMS = ["offset", "amp", "x0", "y0", "sigma_a", "sigma_b", "theta"]
RING_PARAMS = ["offset", "amp", "x0", "y0", "sigma_core", "amp_ring", "r_ring", "w_ring"]


def window(frame: Frame, x0, y0, half_nm):
    """Pixel slice around (x0, y0) of half-width ``half_nm`` (clipped to the frame)."""
    ny, nx = frame.shape
    c0, c1 = int((x0 - half_nm) / frame.dx), int(np.ceil((x0 + half_nm) / frame.dx))
    r0, r1 = int((y0 - half_nm) / frame.dy), int(np.ceil((y0 + half_nm) / frame.dy))
    return slice(max(r0, 0), min(r1, ny)), slice(max(c0, 0), min(c1, nx))


def _bin(a, n):
    """Mean over n x n blocks (edges cropped)."""
    if n == 1:
        return a
    h, w = (a.shape[0] // n) * n, (a.shape[1] // n) * n
    return a[:h, :w].reshape(h // n, n, w // n, n).mean(axis=(1, 3))


def _fit(model, xy, z, p0, lo, hi):
    p0 = np.clip(p0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    popt, pcov = curve_fit(model, xy, z, p0=p0, bounds=(lo, hi), maxfev=20000)
    perr = np.sqrt(np.clip(np.diag(pcov), 0, None))
    resid = z - model(xy, *popt)
    return popt, perr, resid


def fit_blob(frame: Frame, ch, x_seed, y_seed, args, model="gauss", forced=False):
    """Fit one blob around a seed position. Returns a result dict or None.

    ``forced`` fits (blob not detected in this frame, seed from the track) keep
    the centre within 0.25 FWHM-guess of the seed and the width below ~2x the
    guess (GUESS), so that fits to pure noise cannot wander off.
    """
    fwhm = args.fwhm_for(frame)
    half = args.window_scale * fwhm
    rs, cs = window(frame, x_seed, y_seed, half)
    X, Y = frame.coords()
    # Block-average large windows (10 nm zooms) to <= ~100 px per side for speed.
    nb = max(1, int(np.ceil(max(rs.stop - rs.start, cs.stop - cs.start) / args.max_fit_px)))
    x, y, z = (_bin(a[rs, cs], nb).ravel() for a in (X, Y, frame.flat[ch]))
    if z.size < 30:
        return None
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    if is_zoom(frame, fwhm):
        # let the centre sit somewhat outside the frame (blob drifting out of view)
        xmin, xmax, ymin, ymax = xmin - 0.5 * fwhm, xmax + 0.5 * fwhm, ymin - 0.5 * fwhm, ymax + 0.5 * fwhm
    s0 = fwhm / FWHM_PER_SIGMA
    smin = 0.7 * min(frame.dx, frame.dy)
    smax = 2.0 * half
    if forced:
        d = 0.25 * fwhm
        xmin, xmax = max(xmin, x_seed - d), min(xmax, x_seed + d)
        ymin, ymax = max(ymin, y_seed - d), min(ymax, y_seed + d)
        smax = min(smax, 2.0 * s0)
    bg = float(np.median(z))
    near = (x - x_seed) ** 2 + (y - y_seed) ** 2 < (0.5 * s0) ** 2
    amp0 = float(np.mean(z[near]) - bg) if near.any() else 0.0
    if amp0 == 0.0:
        amp0 = expected_sign(frame.bias) * robust_std(z)
    try:
        if model == "gauss":
            p0 = [bg, amp0, x_seed, y_seed, s0, s0, 0.0]
            lo = [-np.inf, -np.inf, xmin, ymin, smin, smin, -np.pi / 2]
            hi = [np.inf, np.inf, xmax, ymax, smax, smax, np.pi / 2]
            popt, perr, resid = _fit(gauss2d, (x, y), z, p0, lo, hi)
        else:
            p0 = [bg, -abs(amp0) or -robust_std(z), x_seed, y_seed, 0.4 * s0,
                  abs(amp0) or robust_std(z), s0, 0.4 * s0]
            lo = [-np.inf, -np.inf, xmin, ymin, smin, -np.inf, 0.0, smin]
            hi = [np.inf, np.inf, xmax, ymax, smax, np.inf, 2 * half, smax]
            popt, perr, resid = _fit(core_ring, (x, y), z, p0, lo, hi)
    except (RuntimeError, ValueError) as exc:
        if args.verbose:
            print(f"  fit failed {frame.name} {ch} {model}: {exc}")
        return None

    names = GAUSS_PARAMS if model == "gauss" else RING_PARAMS
    tol = 1e-3 * fwhm
    at_bound = (min(popt[2] - xmin, xmax - popt[2], popt[3] - ymin, ymax - popt[3]) < tol)
    res = {"model": model, "window": (rs, cs), "popt": popt, "perr": perr,
           "rms_resid": float(np.sqrt(np.mean(resid ** 2))),
           "chi2_red": float(np.sum(resid ** 2) / max(1, z.size - len(popt))),
           "npix": int(z.size), "binning": nb, "centre_at_bound": bool(at_bound),
           "aic": float(z.size * np.log(np.mean(resid ** 2)) + 2 * len(popt))}
    res.update({n: float(v) for n, v in zip(names, popt)})
    res.update({f"{n}_err": float(v) for n, v in zip(names, perr)})
    if model == "gauss":
        # Normalise so sigma_a >= sigma_b (major / minor axis).
        if res["sigma_a"] < res["sigma_b"]:
            res["sigma_a"], res["sigma_b"] = res["sigma_b"], res["sigma_a"]
            res["sigma_a_err"], res["sigma_b_err"] = res["sigma_b_err"], res["sigma_a_err"]
            res["theta"] += np.pi / 2
        res["theta"] = float((res["theta"] + np.pi / 2) % np.pi - np.pi / 2)
        res["fwhm_major"] = FWHM_PER_SIGMA * res["sigma_a"]
        res["fwhm_minor"] = FWHM_PER_SIGMA * res["sigma_b"]
        res["fwhm_major_err"] = FWHM_PER_SIGMA * res["sigma_a_err"]
        res["fwhm_minor_err"] = FWHM_PER_SIGMA * res["sigma_b_err"]
        g = np.sqrt(res["sigma_a"] * res["sigma_b"])
        res["fwhm"] = FWHM_PER_SIGMA * g
        res["fwhm_err"] = 0.5 * res["fwhm"] * np.hypot(res["sigma_a_err"] / res["sigma_a"],
                                                       res["sigma_b_err"] / res["sigma_b"])
    else:
        res["fwhm"] = FWHM_PER_SIGMA * res["sigma_core"]
        res["fwhm_err"] = FWHM_PER_SIGMA * res["sigma_core_err"]
    return res


def use_ring(frame: Frame, args):
    if args.ring_model == "never":
        return False
    if args.ring_model == "always":
        return True
    return frame.bias <= args.ring_bias  # auto


def fit_all(frames, tracks, detections, args):
    zero_bias = min(frames, key=lambda f: abs(f.bias))
    rows = []
    for f in frames:
        margin = 0.25 * args.fwhm_for(f)
        for t in tracks:
            detected = f.index in t.hits
            xs, ys = t.position(f.index)
            if not (-margin < xs < f.width_nm + margin and -margin < ys < f.height_nm + margin):
                continue
            models = ["gauss"] + (["ring"] if use_ring(f, args) else [])
            for ch in f.raw:
                i0 = zero_bias.background[ch]
                for model in models:
                    r = fit_blob(f, ch, xs, ys, args, model, forced=not detected)
                    if r is None:
                        continue
                    # GUESS: |I| contrast relative to the background current with
                    # the amplifier offset (current at ~0 V) removed.
                    denom = f.background[ch] - i0
                    r.update(frame=f.name, index=f.index, bias=f.bias, channel=ch, track=t.tid,
                             detected=detected, x_seed=xs, y_seed=ys,
                             background=f.background[ch], current_offset=i0,
                             rel_contrast=r["amp"] / denom if abs(denom) > args.min_contrast_current
                             else np.nan)
                    rows.append(r)
        if args.verbose:
            print(f"{f.name}  V={f.bias:+.2f}  fits={sum(r['index'] == f.index for r in rows)}")
    return rows


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

CSV_COLS = ["frame", "index", "bias", "channel", "track", "model", "detected", "centre_at_bound",
            "amp", "amp_err", "rel_contrast", "x0", "x0_err", "y0", "y0_err",
            "fwhm", "fwhm_err", "fwhm_major", "fwhm_major_err", "fwhm_minor", "fwhm_minor_err",
            "theta", "theta_err", "offset", "offset_err",
            "sigma_core", "sigma_core_err", "amp_ring", "amp_ring_err", "r_ring", "r_ring_err",
            "w_ring", "w_ring_err", "background", "current_offset",
            "rms_resid", "chi2_red", "aic", "npix", "binning", "x_seed", "y_seed"]


def write_csv(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items() if k in CSV_COLS})


def _ellipse(ax, r, color, lw=1.0):
    from matplotlib.patches import Ellipse
    if r["model"] == "gauss":
        e = Ellipse((r["x0"], r["y0"]), r["fwhm_major"], r["fwhm_minor"],
                    angle=np.degrees(r["theta"]), fill=False, ec=color, lw=lw)
    else:
        e = Ellipse((r["x0"], r["y0"]), 2 * r["r_ring"], 2 * r["r_ring"],
                    fill=False, ec=color, lw=lw, ls="--")
    ax.add_patch(e)


def _imshow(ax, frame, img, **kw):
    lo, hi = np.percentile(img, [1, 99])
    return ax.imshow(img, origin="lower", cmap=kw.pop("cmap", "inferno"), vmin=lo, vmax=hi,
                     extent=[0, frame.width_nm, 0, frame.height_nm], **kw)


TRACK_COLORS = ["#00e5ff", "#7CFC00", "#ff4fd8", "#ffffff", "#ffd400", "#ff7f0e"]


def plot_overview(frames, rows, args, path, max_panels=12):
    import matplotlib.pyplot as plt
    ch = args.plot_channel
    seen, chosen = set(), []
    for f in frames:  # first frame of each bias step
        key = round(f.bias, 3)
        if key not in seen:
            seen.add(key)
            chosen.append(f)
    step = max(1, int(np.ceil(len(chosen) / max_panels)))
    chosen = chosen[::step]
    ncol = min(6, len(chosen))
    nrow = int(np.ceil(len(chosen) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.8 * nrow), squeeze=False)
    for ax, f in zip(axes.flat, chosen):
        _imshow(ax, f, f.flat[ch])
        for r in rows:
            if r["index"] == f.index and r["channel"] == ch:
                col = TRACK_COLORS[r["track"] % len(TRACK_COLORS)]
                _ellipse(ax, r, col)
                if r["model"] == "gauss":
                    ax.text(r["x0"], r["y0"], str(r["track"]), color=col, fontsize=7,
                            ha="center", va="center", alpha=1.0 if r["detected"] else 0.5,
                            clip_on=True)
        ax.set_xlim(0, f.width_nm)
        ax.set_ylim(0, f.height_nm)
        ax.set_title(f"{f.name}  {f.bias:+.1f} V", fontsize=8)
        ax.set_xticks([]), ax.set_yticks([])
    for ax in axes.flat[len(chosen):]:
        ax.axis("off")
    fig.suptitle(f"Dataset {args.dataset}: flattened Current{ch.capitalize()}, fitted FWHM "
                 f"ellipses (solid: Gaussian, dashed: ring radius); faint label = not detected, "
                 f"fitted at tracked position", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_frame_fits(frame, rows, args, path):
    import matplotlib.pyplot as plt
    ch = args.plot_channel
    sel = [r for r in rows if r["index"] == frame.index and r["channel"] == ch]
    if not sel:
        print(f"No fits in frame {frame.name} ({ch}); skipping detail figure")
        return None
    fig, axes = plt.subplots(len(sel) + 1, 4, figsize=(13, 3.1 * (len(sel) + 1)), squeeze=False)
    _imshow(axes[0, 0], frame, frame.raw[ch])
    axes[0, 0].set_title("raw current (nA)", fontsize=9)
    _imshow(axes[0, 1], frame, frame.flat[ch])
    axes[0, 1].set_title("line-flattened", fontsize=9)
    axes[0, 2].imshow(frame.mask[ch], origin="lower", cmap="gray",
                      extent=[0, frame.width_nm, 0, frame.height_nm])
    axes[0, 2].set_title("mask used for flattening", fontsize=9)
    axes[0, 3].axis("off")
    X, Y = frame.coords()
    for k, r in enumerate(sel, start=1):
        rs, cs = r["window"]
        xy = (X[rs, cs], Y[rs, cs])
        data = frame.flat[ch][rs, cs]
        model = (gauss2d if r["model"] == "gauss" else core_ring)(xy, *r["popt"])
        ext = [xy[0].min(), xy[0].max(), xy[1].min(), xy[1].max()]
        lo, hi = np.percentile(data, [1, 99])
        for ax, img, title in [(axes[k, 0], data, "data"), (axes[k, 1], model, "model")]:
            ax.imshow(img, origin="lower", cmap="inferno", vmin=lo, vmax=hi, extent=ext)
            ax.set_title(f"track {r['track']} {r['model']}: {title}", fontsize=9)
        _ellipse(axes[k, 0], r, "#00e5ff")
        res = data - model
        lim = np.percentile(np.abs(res), 99)
        axes[k, 2].imshow(res, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
        axes[k, 2].set_title(f"residual (rms {r['rms_resid']:.3g} nA)", fontsize=9)
        # azimuthally averaged radial profile about the fitted centre
        rad = np.hypot(xy[0] - r["x0"], xy[1] - r["y0"]).ravel()
        bins = np.linspace(0, rad.max(), 40)
        idx = np.digitize(rad, bins)
        prof = [(bins[i - 1], data.ravel()[idx == i].mean(), model.ravel()[idx == i].mean())
                for i in range(1, len(bins)) if (idx == i).any()]
        prof = np.array(prof)
        ax = axes[k, 3]
        ax.plot(prof[:, 0], prof[:, 1], "o", ms=3, label="data")
        ax.plot(prof[:, 0], prof[:, 2], "-", label="fit")
        ax.set_xlabel("r (nm)")
        ax.set_ylabel("I (nA)")
        txt = (f"A = {r['amp']:.3g} ± {r['amp_err']:.2g} nA\n"
               f"FWHM = {r['fwhm']:.3g} ± {r['fwhm_err']:.2g} nm")
        if r["model"] == "ring":
            txt += f"\nR_ring = {r['r_ring']:.3g} ± {r['r_ring_err']:.2g} nm"
        ax.text(0.97, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
        ax.legend(fontsize=7)
    fig.suptitle(f"Dataset {args.dataset}  {frame.name}  V = {frame.bias:+.2f} V  "
                 f"Current{ch.capitalize()}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_vs_bias(rows, args, path):
    import matplotlib.pyplot as plt
    g = [r for r in rows if r["model"] == "gauss"]
    ring = [r for r in rows if r["model"] == "ring"]
    tracks = sorted({r["track"] for r in g})
    panels = [("amp", "amp_err", "Gaussian amplitude (nA)"),
              ("rel_contrast", None, "amplitude / (I_bg - I_0V)"),
              ("fwhm", "fwhm_err", "FWHM, geometric mean (nm)"),
              ("x0", "x0_err", "centre x (nm)"),
              ("y0", "y0_err", "centre y (nm)")]
    if ring:
        panels.append(("r_ring", "r_ring_err", "ring radius (nm), ring model"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(7, 2.3 * len(panels)), sharex=True)
    markers = {"trace": "o", "retrace": "s"}
    for ax, (key, ekey, label) in zip(axes, panels):
        src = ring if key == "r_ring" else g
        for t in tracks:
            col = f"C{t % 10}"
            for ch in markers:
                sel = [r for r in src if r["track"] == t and r["channel"] == ch]
                if not sel:
                    continue
                v = np.array([r["bias"] for r in sel])
                y = np.array([r[key] for r in sel])
                e = np.array([r[ekey] for r in sel]) if ekey else None
                det = np.array([r["detected"] for r in sel])
                # GUESS: hide wild FWHM from fits to noise (undetected, |A| < 2 sigma).
                if key in ("fwhm", "x0", "y0", "r_ring"):
                    amp_ok = np.array([abs(r["amp"]) > 2 * r["amp_err"] for r in sel])
                    keep = det | amp_ok
                    v, y, det = v[keep], y[keep], det[keep]
                    e = e[keep] if e is not None else None
                for d, alpha, fill in [(True, 1.0, col), (False, 0.5, "none")]:
                    m = det == d
                    if m.any():
                        ax.errorbar(v[m], y[m], yerr=None if e is None else e[m],
                                    fmt=markers[ch], ms=4, color=col, mfc=fill, alpha=alpha,
                                    lw=0.8, capsize=1.5,
                                    label=f"track {t} {ch}" if d and ax is axes[0] else None)
        # Axis limits from the values, so one fit with a huge error bar cannot
        # squash the panel.
        vals = np.array([r[key] for r in src if np.isfinite(r[key])])
        if vals.size:
            lo, hi = np.percentile(vals, [1, 99])
            pad = 0.15 * (hi - lo) or 0.1 * abs(hi) or 1.0
            if key == "amp":
                ax.set_yscale("symlog", linthresh=0.01)
                ax.set_ylim(min(lo * 1.5, -0.02), max(hi * 1.5, 0.02))
            else:
                ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel(label, fontsize=8)
        ax.axhline(0, color="0.8", lw=0.5, zorder=0)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("bias (V)")
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].set_title(f"Dataset {args.dataset}: filled = detected, open = fitted at tracked "
                      f"position only", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", help="dataset number (1-4) or a folder of .ibw files")
    p.add_argument("--channel", choices=["trace", "retrace", "both"], default="both",
                   help="current channel(s) to fit (default: both)")
    p.add_argument("--frame", help="frame name or number for the detailed fit figure "
                                   "(default: the frame with the strongest detection)")
    p.add_argument("--outdir", default=None,
                   help="output folder; figures go to images/, the CSV to quant/ (default: out/<dataset>)")
    p.add_argument("--fwhm-guess", type=float, default=None,
                   help=f"expected blob FWHM in nm (default: min({DEFAULT_FWHM_NM}, "
                        f"{DEFAULT_FWHM_FRACTION} x scan size))")
    p.add_argument("--k-sigma", type=float, default=None,
                   help="detection threshold in robust noise units of the smoothed image "
                        "(GUESS: 5, or 2.5 when the blob fills a large part of the frame, as in "
                        "the 10 nm zooms; tracking then rejects the stray noise detections)")
    p.add_argument("--max-blobs", type=int, default=None,
                   help="max detections per frame and channel (default 4, or 1 for the zooms, "
                        "which each show a single defect)")
    p.add_argument("--min-track", type=int, default=6,
                   help="minimum number of frames a track must be detected in (GUESS: 6)")
    p.add_argument("--max-gap", type=int, default=20,
                   help="max frames a track may go undetected and still be linked")
    p.add_argument("--link-fraction", type=float, default=0.12,
                   help="max frame-to-frame jump for linking, as a fraction of the scan size")
    p.add_argument("--line-order", type=int, default=0,
                   help="polynomial order of the per-line background (0 = offset, 1 = offset + slope)")
    p.add_argument("--mask-scale", type=float, default=1.0,
                   help="blob mask radius used for flattening, in units of the FWHM guess")
    p.add_argument("--window-scale", type=float, default=1.5,
                   help="fit window half-width in units of the FWHM guess")
    p.add_argument("--max-fit-px", type=int, default=100,
                   help="block-average the fit window down to about this many pixels per side")
    p.add_argument("--ring-model", choices=["auto", "always", "never"], default="auto",
                   help="also fit a core + ring model (auto: for bias <= --ring-bias)")
    p.add_argument("--ring-bias", type=float, default=-1.75,
                   help="bias at or below which 'auto' adds the ring model (GUESS: -1.75 V)")
    p.add_argument("--min-contrast-current", type=float, default=0.02,
                   help="only report amp/(I_bg - I_0V) when |I_bg - I_0V| exceeds this (nA, GUESS)")
    p.add_argument("--show", action="store_true", help="show the figures interactively")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    def fwhm_for(frame):
        if args.fwhm_guess:
            return args.fwhm_guess
        return min(DEFAULT_FWHM_NM, DEFAULT_FWHM_FRACTION * min(frame.width_nm, frame.height_nm))

    args.fwhm_for = fwhm_for
    args.k_sigma_given = args.k_sigma
    args.link_nm = lambda f: args.link_fraction * max(f.width_nm, f.height_nm)
    args.channels = ["trace", "retrace"] if args.channel == "both" else [args.channel]
    args.plot_channel = args.channels[0]
    args.outdir = Path(args.outdir) if args.outdir else out_dir(args.dataset)
    return args


def main(argv=None):
    args = parse_args(argv)
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    print(f"Loading dataset {args.dataset} ...")
    frames = load_dataset(args.dataset, args.channels)
    f0 = frames[0]
    print(f"  {len(frames)} frames, {f0.width_nm:.3g} x {f0.height_nm:.3g} nm, "
          f"{f0.dx:.3g} nm/px, bias {frames[0].bias:+.2f} -> {frames[-1].bias:+.2f} V")

    if args.k_sigma is None:
        args.k_sigma = 2.5 if is_zoom(f0, args.fwhm_for(f0)) else 5.0
    if args.max_blobs is None:
        args.max_blobs = 1 if is_zoom(f0, args.fwhm_for(f0)) else 4
        print(f"  detection threshold k_sigma = {args.k_sigma}")
    detections = preprocess(frames, args)
    tracks = track_blobs(frames, detections, args)
    print(f"  {len(tracks)} blob track(s): " + ", ".join(
        f"#{t.tid} detected in {len(t.hits)} frames near "
        f"({t.position(min(t.hits))[0]:.1f}, {t.position(min(t.hits))[1]:.1f}) nm" for t in tracks))
    if not tracks:
        print("No blobs found; try --k-sigma lower or --min-track lower.")
        return 1

    rows = fit_all(frames, tracks, detections, args)
    images, quant = args.outdir / "images", args.outdir / "quant"
    images.mkdir(parents=True, exist_ok=True)
    quant.mkdir(parents=True, exist_ok=True)
    write_csv(rows, quant / "gaussian_fits.csv")

    if args.frame:
        key = args.frame.zfill(4) if args.frame.isdigit() else args.frame
        matches = [f for f in frames if f.name == args.frame or f.name.endswith(key)]
        if not matches:
            sys.exit(f"Frame {args.frame} not found")
        detail = matches[0]
    else:
        best = max(tracks[0].hits.items(), key=lambda kv: kv[1][2])[0]
        detail = frames[best]

    plot_overview(frames, rows, args, images / "gaussian_overview.png")
    plot_frame_fits(detail, rows, args, images / f"gaussian_fit_{detail.name}.png")
    plot_vs_bias(rows, args, images / "gaussian_vs_bias.png")

    # Short console summary for the detail frame
    print(f"\nFits in {detail.name} (V = {detail.bias:+.2f} V):")
    for r in rows:
        if r["index"] == detail.index:
            print(f"  track {r['track']} {r['channel']:7s} {r['model']:5s} "
                  f"A = {r['amp']:+.4g} ± {r['amp_err']:.2g} nA  "
                  f"centre = ({r['x0']:.2f} ± {r['x0_err']:.2f}, {r['y0']:.2f} ± {r['y0_err']:.2f}) nm  "
                  f"FWHM = {r['fwhm']:.3g} ± {r['fwhm_err']:.2g} nm")
    print(f"\nWrote results to {args.outdir}")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
