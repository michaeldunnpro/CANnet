"""Feature 1: radius-vs-bias maps of the signed current contrast around each defect.

For every scan, channel and defect this module takes the radial mean of the **raw signed**
current (adopted offset subtracted, which is 0 by the user's decision, so currents are not
offset-corrected) in annuli around the tracked centre and subtracts a defect-free surface
reference taken from the **same scan rows** as each annulus:

    dI_nA(r, V) = I_nA(annulus r) - I_surface_nA(same rows, weighted like the annulus)

"Dark" = more negative signed current (at negative bias that is a *larger* |I|).

Errors (user decision 1): one joint circular block bootstrap over whole scan rows (blocks of
16 consecutive rows, 2000 resamples, seed 0) that resamples annulus and surface together.
Per-row sums and counts are built per radial bin (n_rows x n_bins), the row weights
(n_boot x n_rows) are drawn once, and all resamples are matrix products.

Implementation choice (see docs/notes_radial.md): a block bootstrap over 16-row blocks is
degenerate for bins that span only a few rows (the whole bin falls inside one block, so every
resample reproduces the same value and the error collapses towards 0; the innermost 0.5 nm bin
of an 86 nm scan spans 3 rows). Every error is therefore the larger of the 16-row block
bootstrap SE and the single-row bootstrap SE, both computed from the same kind of row-weight
matrices with the same seed. Both are written to the CSV (``dI_err_block_nA``,
``dI_err_row_nA``) and ``block_rows = 16`` is recorded. Bins spanning fewer than 8 rows (where
even the row bootstrap rests on a handful of rows) also get a floor noise_px / sqrt(n_px)
(``dI_err_floor_nA``; noise_px from the 3x3 local-mean residual). Checked on defect-free placebo
points: repeat-to-repeat differences / combined error have SD 0.9-1.1 in every bin.

Coordinates: x = column = fast axis, y = row = slow axis, pixel centres at (c + 0.5) dx,
origin lower-left (docs/contract.md). The radius is an *apparent* radius (tip size and contact
effects included).

Run ``python -m defect_iv.radial`` to regenerate results/radial/ from the raw files.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
from pathlib import Path

import numpy as np

from . import audit, io, tracking

REPO = io.REPO
OUT_DIR = REPO / "results" / "radial"
CACHE_DIR = REPO / "results" / "cache" / "radial"

N_BOOT = 2000
BLOCK_ROWS = 16  # user decision 1
ZOOM_MAX_NM = 20.0  # frames smaller than this are the 10 nm "zoom" scans
BIN_NM_WIDE, R_MAX_NM_WIDE = 0.5, 30.0  # user decision 3 (86 nm scans)
BIN_NM_ZOOM = 0.1  # 10 nm scans, out to the frame edge
MIN_COVER_FRAC = 0.5  # task: mask bins with less than half the angular range covered
MAX_CLIPPED_FRAC = 0.05  # task: > 5 % clipped -> excluded
N_COVER_ANGLES = 360  # angular samples on the mid-radius circle for cover_frac
MIN_SURFACE_ROW_PX = 8  # a row needs this many surface pixels to give a same-row reference
FILL_MAX_ROWS = 8  # annulus rows without surface may borrow the nearest covered row within this
MIN_FRAME_SURFACE_PX = audit.MIN_SURFACE_PX  # 2000 px ...
MIN_FRAME_SURFACE_ROWS = audit.MIN_SURFACE_ROWS  # ... over >= 32 rows, for a frame reference
SIM_MASK_RADIUS_NM = 15.0  # surface-exclusion disc around each simulated defect (no auditor mask)
MIN_FINITE_DRAWS = 0.5  # an SE needs at least this fraction of resamples that contain the bin
MIN_ROWS_BOOT = 8  # bins spanning fewer rows also get the pixel-noise floor noise_px / sqrt(n_px)
N_AMP_BINS = 2  # contrast amplitude = mean of the innermost 2 bins
Z_HALF = 3.0  # half-contrast radius only when |amplitude z| >= this
Z_RING = 5.0  # ring: min(z vs centre, z vs outside) >= this (calibrated, notes_radial.md)
RING_R_MAX_NM_WIDE = 15.0  # ring search out to this radius in the 86 nm scans
RING_OUTER_BINS = (2, 7)  # "outside" of a ring candidate at bin k = valid bins k+2 .. k+7
RING_SMOOTH_BINS = 3  # ring value = mean of bins k-1, k, k+1
RING_ERR_WINDOW = 6  # ring radius error: argmax within +-6 bins of the observed ring, per draw
CENTRE_SHIFT_SIGMA = 1.0  # survives_centre_shift: centre moved by +-1 sigma in x and in y
SURFACE_KINDS = ("same_rows", "frame", "frame_edge", "annulus")
# local-annulus reference (sensitivity check, contract decision 6): inner radius beyond each defect's
# measured contrast extent (halo analysis, notes_radial.md), outer radius = the map range
ANNULUS_R_IN_NM = {"A": 15.0, "B": 20.0}
ANNULUS_R_IN_DEFAULT_NM = 20.0  # used when the caller gives no inner radius (safe for A and B)
ANNULUS_R_OUT_NM = 30.0

PROFILE_FIELDS = ["dataset", "file", "acq_index", "step_index", "repeat", "has_repeat", "channel", "bias_V",
                  "defect", "centre_status", "x_nm", "y_nm", "r_lo_nm", "r_hi_nm", "r_nm", "I_nA", "I_err_nA",
                  "I_surface_nA", "I_surface_err_nA", "dI_nA", "dI_err_nA", "z", "n_px", "n_rows", "cover_frac",
                  "clipped_frac", "surface_kind", "valid", "reason",
                  # extras
                  "block_rows", "dI_err_block_nA", "dI_err_row_nA", "dI_err_floor_nA", "I_offset_nA"]
HALF_FIELDS = ["dataset", "defect", "file", "acq_index", "step_index", "repeat", "channel", "bias_V", "r_half_nm",
               "r_half_err_nm", "status",
               "amp_dI_nA", "amp_err_nA", "amp_z", "centre_status", "surface_kind", "block_rows"]
RING_FIELDS = ["dataset", "defect", "file", "acq_index", "step_index", "repeat", "channel", "bias_V", "ring_r_nm",
               "ring_r_err_nm", "centre_dI_nA", "ring_dI_nA", "ring_minus_centre_nA", "ring_z",
               "survives_centre_shift", "ring",
               "ring_sign", "outer_dI_nA", "z_vs_centre", "z_vs_outer", "centre_z", "centre_status",
               "n_shift_pass", "z_threshold", "reason", "block_rows"]
CORE_FIELDS = ["dataset", "defect", "r_core_nm", "r_core_err_nm", "bias_V_max_z", "channel", "repeat", "z_max",
               "surface_kind", "method",
               "r_core_negV_nm", "r_core_negV_err_nm", "bias_V_negV", "channel_negV", "repeat_negV", "z_negV",
               "block_rows"]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "nan" if not np.isfinite(v) else f"{float(v):.6g}"
    return "" if v is None else str(v)


def write_csv(rows, path, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in fields})


_INT = {"dataset", "acq_index", "step_index", "repeat", "n_px", "n_rows", "block_rows", "n_shift_pass"}
_BOOL = {"has_repeat", "valid"}
_STR = {"file", "channel", "defect", "centre_status", "surface_kind", "reason", "status", "ring", "method",
        "survives_centre_shift", "channel_negV"}


def _parse_row(r):
    out = {}
    for k, v in r.items():
        if k in _STR:
            out[k] = v
        elif k in _BOOL:
            out[k] = v == "True"
        elif k in _INT:
            out[k] = int(v) if v not in ("", "nan") else -1
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def _read_csv(path):
    with open(path, newline="") as fh:
        return [_parse_row(r) for r in csv.DictReader(fh)]


def is_zoom(scan) -> bool:
    return min(scan.fast_size_nm, scan.slow_size_nm) < ZOOM_MAX_NM


@functools.lru_cache(maxsize=1)
def _adopted_offsets():
    try:
        return audit.load_offsets()
    except FileNotFoundError:
        return {}


def scan_offset_nA(scan, offset_nA=None) -> float:
    """Adopted offset to subtract (audit.load_offsets(); 0 by the user's decision; 0 for sims)."""
    if offset_nA is not None:
        return float(offset_nA)
    return float(_adopted_offsets().get(scan.dataset, (0.0, 0.0))[0])


def _clip_mask(scan, channel, clip_nA=None):
    if clip_nA is None:
        return scan.clipped(channel)
    return np.abs(scan.current_nA[channel]) >= float(clip_nA) - io.CLIP_TOL_NA


def _discs_mask(scan, discs):
    discs = [tuple(d)[:3] for d in (discs or ())]
    if not discs:
        return np.zeros(scan.shape, bool)
    return audit.defect_mask(scan, [d[:2] for d in discs], [d[2] for d in discs])


def _se(draws):
    """Column-wise bootstrap SE ignoring resamples in which the bin is empty (NaN)."""
    draws = np.atleast_2d(draws)
    fin = np.isfinite(draws)
    n = fin.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(fin, draws, 0.0).sum(axis=0) / np.maximum(n, 1)
        v = (np.where(fin, draws - m, 0.0) ** 2).sum(axis=0) / np.maximum(n - 1, 1)
    se = np.sqrt(v)
    se[n < MIN_FINITE_DRAWS * draws.shape[0]] = np.nan
    return se


def pixel_noise_nA(img, good) -> float:
    """Pixel noise (nA): robust std of img minus its 3x3 local mean, times sqrt(9/8), over good pixels.

    Structure smoother than ~1 px cancels, so it works in frames without clean surface (10 nm).
    """
    from scipy import ndimage
    res = (img - ndimage.uniform_filter(img, 3, mode="nearest"))[good]
    if res.size < 10:
        return float("nan")
    return float(1.4826 * np.median(np.abs(res - np.median(res))) * math.sqrt(9 / 8))


def _err(se_block, se_row):
    return np.fmax(se_block, se_row)  # NaN only when both are NaN


# --------------------------------------------------------------------------
# Bootstrap row weights (drawn once per frame height, seed and block length)
# --------------------------------------------------------------------------

def _counts(idx, n):
    b = np.arange(idx.shape[0])[:, None] * n
    return np.bincount((b + idx).ravel(), minlength=idx.shape[0] * n).reshape(idx.shape[0], n).astype(float)


@functools.lru_cache(maxsize=8)
def boot_weights(n_rows: int, n_boot: int = N_BOOT, seed: int = 0, block: int = BLOCK_ROWS):
    """(W_block, W_row): multiplicity of each frame row in each resample, shape (n_boot, n_rows).

    W_block is a circular block bootstrap over ``block`` consecutive rows (as
    audit.row_bootstrap_mean(block=...)), W_row the single-row bootstrap. Read-only, cached.
    """
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n_rows / block))
    starts = rng.integers(0, n_rows, size=(n_boot, nb))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n_rows).reshape(n_boot, -1)[:, :n_rows]
    wb = _counts(idx, n_rows)
    wr = _counts(rng.integers(0, n_rows, size=(n_boot, n_rows)), n_rows)
    wb.setflags(write=False)
    wr.setflags(write=False)
    return wb, wr


# --------------------------------------------------------------------------
# Contract functions
# --------------------------------------------------------------------------

def radial_edges_nm(scan) -> np.ndarray:
    """Bin edges (nm): 0.5 nm to 30 nm for the 86 nm scans, 0.1 nm to the frame diagonal for the
    10 nm scans (bins beyond the frame edge come out invalid through cover_frac)."""
    if is_zoom(scan):
        r_max = math.hypot(scan.fast_size_nm, scan.slow_size_nm)
        n = int(math.ceil(r_max / BIN_NM_ZOOM - 1e-9))
        return np.round(np.arange(n + 1) * BIN_NM_ZOOM, 10)
    n = int(round(R_MAX_NM_WIDE / BIN_NM_WIDE))
    return np.round(np.arange(n + 1) * BIN_NM_WIDE, 10)


def default_surface_mask(scan, centre_nm, *, exclude=(), spec=None, mask_discs=None,
                         own_radius_nm=None) -> np.ndarray:
    """Pixels that may NOT serve as surface (True = masked).

    Real scans (dataset < 100): the auditor's dataset mask (audit.mask_spec + mask_from_spec),
    plus a disc around this defect at its current centre (``own_radius_nm``; default the
    auditor's radius for the nearest track, else SIM_MASK_RADIUS_NM) and the ``exclude`` discs.
    Simulated scans or ``mask_discs`` given: the union of ``mask_discs`` (x, y, r), the own disc
    and the ``exclude`` discs.
    """
    m = _discs_mask(scan, exclude)
    r_own = own_radius_nm
    if mask_discs is not None:
        m |= _discs_mask(scan, mask_discs)
    elif scan.dataset < 100:
        spec = spec if spec is not None else audit.mask_spec(scan.dataset, None)
        m |= audit.mask_from_spec(scan, spec)
        if r_own is None:
            tr = min(spec["tracks"], key=lambda t: math.hypot(t["x_mean_nm"] - centre_nm[0],
                                                              t["y_mean_nm"] - centre_nm[1]))
            r_own = tr["radius_nm"]
    m |= _discs_mask(scan, [(centre_nm[0], centre_nm[1], r_own or SIM_MASK_RADIUS_NM)])
    return m


def _profile(scan, channel, centre_nm, edges, *, exclude=(), surface_mask=None, offset_nA=None,
             n_boot=N_BOOT, seed=0, block=BLOCK_ROWS, surface_kind="auto", clip_nA=None,
             angle_range_rad=None, spec=None, mask_discs=None, return_draws=False, annulus_nm=None) -> dict:
    """Core of radial_profile; see there. ``angle_range_rad`` = (lo, hi) restricts to a sector."""
    edges = np.asarray(edges, float)
    nb = len(edges) - 1
    cx, cy = float(centre_nm[0]), float(centre_nm[1])
    off = scan_offset_nA(scan, offset_nA)
    raw = np.asarray(scan.current_nA[channel], float)
    img = raw - off
    ny, nx = img.shape
    X, Y = scan.coords_nm()
    R = np.hypot(X - cx, Y - cy)
    excl = _discs_mask(scan, exclude)
    clip = _clip_mask(scan, channel, clip_nA)
    annulus = surface_kind == "annulus"
    if annulus:  # the reference pixels are the annulus around this centre, not the surface mask
        r_in, r_out = annulus_nm if annulus_nm is not None else (ANNULUS_R_IN_DEFAULT_NM, ANNULUS_R_OUT_NM)
        surface_mask = ~((R >= float(r_in)) & (R < float(r_out)))
    elif surface_mask is None:
        surface_mask = default_surface_mask(scan, (cx, cy), exclude=exclude, spec=spec, mask_discs=mask_discs)
    surface_mask = np.asarray(surface_mask, bool)

    kbin = np.searchsorted(edges, R, side="right") - 1
    ann = (R >= edges[0]) & (R < edges[-1]) & ~excl
    if angle_range_rad is not None:
        lo, hi = angle_range_rad
        ann &= np.mod(np.arctan2(Y - cy, X - cx) - lo, 2 * np.pi) < np.mod(hi - lo, 2 * np.pi)
    good = ann & ~clip
    rows = np.broadcast_to(np.arange(ny)[:, None], img.shape)
    lin_all = (rows * nb + kbin)[ann]
    lin = (rows * nb + kbin)[good]
    n_all = np.bincount(lin_all, minlength=ny * nb).reshape(ny, nb).astype(float)
    acnt = np.bincount(lin, minlength=ny * nb).reshape(ny, nb).astype(float)
    asum = np.bincount(lin, weights=img[good], minlength=ny * nb).reshape(ny, nb)
    surf = ~surface_mask & ~excl & ~clip
    scnt = surf.sum(axis=1).astype(float)
    ssum = np.where(surf, img, 0.0).sum(axis=1)

    n_px = acnt.sum(axis=0)
    n_tot = n_all.sum(axis=0)
    n_rows = (acnt > 0).sum(axis=0)
    noise_px = pixel_noise_nA(img, ~clip)
    with np.errstate(invalid="ignore", divide="ignore"):
        floor = np.where((n_rows < MIN_ROWS_BOOT) & (n_px > 0), noise_px / np.sqrt(np.maximum(n_px, 1)), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        clipped_frac = np.where(n_tot > 0, (n_tot - n_px) / n_tot, np.nan)
        I = asum.sum(axis=0) / n_px

    # angular coverage on the mid-radius circle: inside the frame, outside the excluded discs
    th = 2 * np.pi * (np.arange(N_COVER_ANGLES) + 0.5) / N_COVER_ANGLES
    if angle_range_rad is not None:
        lo, hi = angle_range_rad
        th = lo + np.mod(hi - lo, 2 * np.pi) * (np.arange(N_COVER_ANGLES) + 0.5) / N_COVER_ANGLES
    rm = 0.5 * (edges[:-1] + edges[1:])
    px = cx + rm[:, None] * np.cos(th)[None, :]
    py = cy + rm[:, None] * np.sin(th)[None, :]
    ok = (px >= 0) & (px < scan.fast_size_nm) & (py >= 0) & (py < scan.slow_size_nm)
    touched = np.zeros(nb, bool)
    for d in exclude or ():
        hit = np.hypot(px - d[0], py - d[1]) < d[2]
        touched |= (hit & ok).any(axis=1)
        ok &= ~hit
    cover = ok.mean(axis=1)

    valid = (cover >= MIN_COVER_FRAC) & (n_px > 0) & ~(clipped_frac > MAX_CLIPPED_FRAC)
    reasons = [[] for _ in range(nb)]
    for k in range(nb):
        if n_px[k] == 0:
            reasons[k].append("no_px")
        if cover[k] < MIN_COVER_FRAC:
            reasons[k].append(f"cover<{MIN_COVER_FRAC:g}")
        if clipped_frac[k] > MAX_CLIPPED_FRAC:
            reasons[k].append(f"clipped>{MAX_CLIPPED_FRAC:g}")
        if touched[k]:
            reasons[k].append("other_defect_masked")

    # surface references
    covered = scnt >= MIN_SURFACE_ROW_PX
    frame_ok = scnt[covered].sum() >= MIN_FRAME_SURFACE_PX and covered.sum() >= MIN_FRAME_SURFACE_ROWS
    cov_idx = np.nonzero(covered)[0]
    fill = np.full(ny, -1)
    if cov_idx.size:
        pos = np.clip(np.searchsorted(cov_idx, np.arange(ny)), 0, cov_idx.size - 1)
        cand = np.stack([cov_idx[np.maximum(pos - 1, 0)], cov_idx[pos]])
        best = cand[np.argmin(np.abs(cand - np.arange(ny)[None, :]), axis=0), np.arange(ny)]
        fill = np.where(np.abs(best - np.arange(ny)) <= FILL_MAX_ROWS, best, -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sbar = np.where(fill >= 0, ssum[np.maximum(fill, 0)] / scnt[np.maximum(fill, 0)], 0.0)
    same_ok = (acnt[fill < 0].sum(axis=0) == 0) & (n_px > 0) & (cov_idx.size > 0)

    kind = surface_kind if surface_kind not in ("auto", "annulus") else "same_rows"
    if surface_kind not in SURFACE_KINDS + ("auto",):
        raise ValueError(f"surface_kind {surface_kind!r}")
    if annulus and not frame_ok:
        raise ValueError(f"annulus reference {r_in:g}-{r_out:g} nm around ({cx:.1f}, {cy:.1f}) nm has only "
                         f"{int(scnt[covered].sum())} usable px in {int(covered.sum())} rows (needs "
                         f"{MIN_FRAME_SURFACE_PX} px over {MIN_FRAME_SURFACE_ROWS} rows); use the default "
                         f"surface (frame_edge in the 10 nm scans)")
    if kind in ("same_rows", "frame") and not frame_ok:
        kind = "frame_edge"
    kinds = np.full(nb, kind, dtype=object)
    if kind == "same_rows":
        kinds[~same_ok] = "frame"
        for k in np.nonzero(~same_ok & (n_px > 0))[0]:
            reasons[k].append("annulus_mean_fallback" if annulus else "surface_frame_fallback")
    k_edge = -1
    if kind == "frame_edge":
        vk = np.nonzero(valid)[0]
        k_edge = int(vk[-1]) if vk.size else -1
        if k_edge < 0:
            valid[:] = False
            for k in range(nb):
                reasons[k].append("no_frame_edge_reference")
        else:
            reasons[k_edge].append("frame_edge_reference_bin")

    wb, wr = boot_weights(ny, n_boot, seed, block)
    w_ann = acnt * sbar[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        is_same = w_ann.sum(axis=0) / n_px
        is_frame = ssum[covered].sum() / scnt[covered].sum() if frame_ok else np.nan
    I_s = np.where(kinds == "same_rows", is_same, is_frame).astype(float)
    if kind == "frame_edge":
        I_s[:] = I[k_edge] if k_edge >= 0 else np.nan
    dI = I - I_s

    def draws(W):
        with np.errstate(invalid="ignore", divide="ignore"):
            ac = W @ acnt
            Id = (W @ asum) / ac
            if kind == "frame_edge":
                Sd = np.repeat(Id[:, [k_edge]], nb, axis=1) if k_edge >= 0 else np.full_like(Id, np.nan)
            else:
                Sf = ((W[:, covered] @ ssum[covered]) / (W[:, covered] @ scnt[covered]))[:, None]
                Ss = (W @ w_ann) / ac
                Sd = np.where((kinds == "same_rows")[None, :], Ss, Sf)
        return Id, Sd, Id - Sd

    Ib, Sb, Db = draws(wb)
    Ir, Sr, Dr = draws(wr)
    I_err = np.fmax(_err(_se(Ib), _se(Ir)), floor)
    S_err = _err(_se(Sb), _se(Sr))
    d_err_b, d_err_r = _se(Db), _se(Dr)
    d_err = np.fmax(_err(d_err_b, d_err_r), floor)
    if kind == "frame_edge" and k_edge >= 0:
        d_err[k_edge] = d_err_b[k_edge] = d_err_r[k_edge] = floor[k_edge] = 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(d_err > 0, dI / d_err, np.nan)
    valid &= np.isfinite(dI)
    out = dict(r_lo_nm=edges[:-1].copy(), r_hi_nm=edges[1:].copy(), r_nm=rm, I_nA=I, I_err_nA=I_err,
               I_surface_nA=I_s, I_surface_err_nA=S_err, dI_nA=dI, dI_err_nA=d_err, z=z,
               n_px=n_px.astype(int), n_rows=n_rows.astype(int), cover_frac=cover, clipped_frac=clipped_frac,
               surface_kind=(np.full(nb, "annulus") if annulus else kinds.astype(str)), valid=valid,
               reason=np.array([";".join(r) for r in reasons]),
               dI_err_block_nA=d_err_b, dI_err_row_nA=d_err_r, dI_err_floor_nA=floor, noise_px_nA=noise_px,
               block_rows=int(block), I_offset_nA=off,
               x_nm=cx, y_nm=cy, k_edge=k_edge)
    if return_draws:
        out["draws"] = (Db, Dr)
    return out


def radial_profile(scan, channel, centre_nm, *, edges_nm=None, exclude=(), n_boot=N_BOOT, seed=0,
                   surface_mask=None, mask_discs=None, spec=None, surface_kind="auto", clip_nA=None,
                   offset_nA=None, block=BLOCK_ROWS, angle_range_rad=None, return_draws=False,
                   surface="same_rows", annulus_r_in_nm=None, annulus_r_out_nm=ANNULUS_R_OUT_NM) -> dict:
    """Radial profile of the signed current contrast around ``centre_nm`` = (x_nm, y_nm).

    exclude: iterable of (x_nm, y_nm, radius_nm) discs (the other defect). Their pixels are left
    out of the annuli and of the surface; a bin is invalid when less than half of its circle is
    covered (inside the frame and outside these discs), when more than 5 % of its pixels are
    clipped, or when it has no pixel.

    surface_mask: bool image, True = not surface. Default: see default_surface_mask (the
    auditor's dataset mask for real scans; discs from ``mask_discs`` or a SIM_MASK_RADIUS_NM disc
    around the centre for simulated scans). surface_kind: "auto"/"same_rows" (same-row
    reference, falling back per bin to "frame" when the annulus has rows without surface),
    "frame", or "frame_edge" (reference = the outermost valid annulus; used automatically when
    the frame has no valid surface). clip_nA: rail to use for the clipped mask (default
    Scan.clipped, i.e. io.CLIP_NA); pass the simulator's rail for lowered-rail sims.

    surface: "same_rows" (default; the reference chosen by ``surface_kind`` as above) or
    "annulus" (sensitivity check, contract decision 6): the reference pixels are those at
    annulus_r_in_nm <= r < annulus_r_out_nm around this centre (default inner radius
    ANNULUS_R_IN_DEFAULT_NM = 20 nm; use ANNULUS_R_IN_NM[label]: A 15, B 20 nm; outer 30 nm),
    outside the ``exclude`` discs and unclipped, ignoring surface_mask. They are used row by row
    exactly like same_rows (bins whose rows lack annulus pixels fall back to the plain annulus
    mean, reason ``annulus_mean_fallback``), with the same joint block bootstrap;
    surface_kind = "annulus". Bins at r >= annulus_r_in_nm overlap the reference itself. Raises
    ValueError when the annulus has < 2000 usable px or < 32 rows (always in the 10 nm scans,
    whose default reference stays frame_edge).

    Returns arrays keyed like the CSV (r_lo_nm, r_hi_nm, r_nm, I_nA, I_err_nA, I_surface_nA,
    I_surface_err_nA, dI_nA, dI_err_nA, z, n_px, n_rows, cover_frac, clipped_frac,
    surface_kind, valid, reason, dI_err_block_nA, dI_err_row_nA) plus block_rows, I_offset_nA,
    x_nm, y_nm, k_edge (frame_edge reference bin or -1) and, with return_draws, the bootstrap
    draws of dI (block, row), each (n_boot, n_bins).
    """
    edges = radial_edges_nm(scan) if edges_nm is None else np.asarray(edges_nm, float)
    kind, ann = _resolve_surface(surface, surface_kind, annulus_r_in_nm, annulus_r_out_nm)
    return _profile(scan, channel, centre_nm, edges, exclude=exclude, surface_mask=surface_mask,
                    offset_nA=offset_nA, n_boot=n_boot, seed=seed, block=block, surface_kind=kind,
                    clip_nA=clip_nA, angle_range_rad=angle_range_rad, spec=spec, mask_discs=mask_discs,
                    return_draws=return_draws, annulus_nm=ann)


def _resolve_surface(surface, surface_kind, r_in, r_out):
    if surface == "same_rows":
        return surface_kind, None
    if surface == "annulus":
        r_in = ANNULUS_R_IN_DEFAULT_NM if r_in is None else float(r_in)
        if not 0 <= r_in < float(r_out):
            raise ValueError(f"annulus radii {r_in} - {r_out} nm")
        return "annulus", (r_in, float(r_out))
    raise ValueError(f"surface must be 'same_rows' or 'annulus', not {surface!r}")


def core_current(scan, channel, centre_nm, r_core_nm, *, exclude=(), n_boot=N_BOOT, seed=0,
                 surface_mask=None, mask_discs=None, spec=None, surface_kind="auto", clip_nA=None,
                 offset_nA=None, block=BLOCK_ROWS, surface="same_rows", annulus_r_in_nm=None,
                 annulus_r_out_nm=ANNULUS_R_OUT_NM) -> dict:
    """Mean signed current inside r <= r_core_nm (the defect I-V point D) and its surface S.

    Same machinery and options as radial_profile (one bin [0, r_core]; for "frame_edge" the bins
    beyond r_core out to the frame edge are profiled to find the reference annulus).
    surface="annulus" (with annulus_r_in_nm / annulus_r_out_nm) takes S from a local annulus
    around the same centre instead of the same-row surface: see radial_profile.

    Returns a dict of scalars:
      I_nA, I_err_nA            mean current in the core (raw minus the adopted offset, which is 0:
                                not offset-corrected) and its bootstrap SE -> D(V)
      I_surface_nA, I_surface_err_nA   surface reference on the same rows (weighted like the
                                core) -> S(V); "frame" or "frame_edge" when same rows are impossible;
                                "annulus" with surface="annulus"
      dI_nA, dI_err_nA          I - I_surface and its SE from the joint bootstrap (I and S resampled
                                together, so dI_err < hypot(I_err, S_err) when streaks cancel)
      n_px, n_rows, clipped_frac, cover_frac, surface_kind, valid, reason, z,
      block_rows (16), I_offset_nA (subtracted; 0), offset_corrected (False), x_nm, y_nm, r_core_nm
    """
    e = radial_edges_nm(scan)
    edges = np.concatenate([[0.0, float(r_core_nm)], e[e > float(r_core_nm) + 1e-9]])
    kind, ann = _resolve_surface(surface, surface_kind, annulus_r_in_nm, annulus_r_out_nm)
    p = _profile(scan, channel, centre_nm, edges, exclude=exclude, surface_mask=surface_mask,
                 offset_nA=offset_nA, n_boot=n_boot, seed=seed, block=block, surface_kind=kind,
                 clip_nA=clip_nA, spec=spec, mask_discs=mask_discs, annulus_nm=ann)
    out = {k: (p[k][0].item() if hasattr(p[k][0], "item") else p[k][0])
           for k in ("I_nA", "I_err_nA", "I_surface_nA", "I_surface_err_nA", "dI_nA", "dI_err_nA", "n_px",
                     "n_rows", "clipped_frac", "cover_frac", "surface_kind", "valid", "reason", "z")}
    if p["k_edge"] == 0:
        out["valid"] = False
        out["reason"] = (out["reason"] + ";core_is_reference_bin").strip(";")
    out.update(block_rows=p["block_rows"], I_offset_nA=p["I_offset_nA"], offset_corrected=False,
               x_nm=p["x_nm"], y_nm=p["y_nm"], r_core_nm=float(r_core_nm))
    return out


# --------------------------------------------------------------------------
# Half-contrast radius
# --------------------------------------------------------------------------

def _valid_prefix(valid):
    v = np.asarray(valid, bool)
    return int(np.argmin(v)) if not v.all() else len(v)


def half_contrast(r_nm, dI_nA, valid=None, draws=None, *, n_amp=N_AMP_BINS, z_min=Z_HALF, floor=None) -> dict:
    """Half-contrast radius from a profile and bootstrap draws (list of (n_boot, n_bins) arrays).

    Amplitude A = mean dI of the innermost ``n_amp`` bins (sign s = sign A). r_half is the first
    radius (bin centres, linear interpolation) where dI / A drops below 1/2, searched over the
    valid bins contiguous from the centre. The error is the larger SE over the draw sets.
    Returns r_half_nm, r_half_err_nm, status ('ok', 'no_contrast', 'no_crossing',
    'centre_invalid', 'unstable' when < 80 % of draws cross), amp_dI_nA, amp_err_nA, amp_z.
    """
    r = np.asarray(r_nm, float)
    d = np.asarray(dI_nA, float)
    valid = np.isfinite(d) if valid is None else (np.asarray(valid, bool) & np.isfinite(d))
    nv = _valid_prefix(valid)
    nan = float("nan")
    out = dict(r_half_nm=nan, r_half_err_nm=nan, status="centre_invalid", amp_dI_nA=nan, amp_err_nA=nan,
               amp_z=nan)
    if nv < n_amp + 1:
        return out
    rr = r[:nv]
    A = float(d[:n_amp].mean())
    draws = [np.asarray(D, float)[:, :nv] for D in (draws or [])]
    amp_err = float(np.nanmax([_se(D[:, :n_amp].mean(axis=1)[:, None])[0] for D in draws])) if draws else nan
    if floor is not None:
        amp_err = float(np.fmax(amp_err, np.sqrt(np.sum(np.nan_to_num(np.asarray(floor, float)[:n_amp]) ** 2)) / n_amp))
    out.update(amp_dI_nA=A, amp_err_nA=amp_err, amp_z=A / amp_err if amp_err > 0 else nan)

    def crossing(curves):
        a = curves[:, :n_amp].mean(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            y = curves / a[:, None]
        y[(np.sign(a) != np.sign(A))] = np.nan
        below = y[:, 1:] < 0.5
        has = below.any(axis=1)
        k = np.argmax(below, axis=1) + 1
        i = np.arange(len(k))
        y0, y1 = y[i, k - 1], y[i, k]
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.clip((y0 - 0.5) / (y0 - y1), 0.0, 1.0)
        frac = np.where(np.isfinite(frac), frac, 0.0)
        rh = rr[k - 1] + frac * (rr[k] - rr[k - 1])
        return np.where(has, rh, np.nan)

    obs = crossing(d[None, :nv])[0]
    if np.isfinite(out["amp_z"]) and abs(out["amp_z"]) < z_min:
        out["status"] = "no_contrast"
        return out
    if not np.isfinite(obs):
        out["status"] = "no_crossing"
        return out
    errs, fracs = [], []
    for D in draws:
        rh = crossing(D)
        a_ok = np.isfinite(D[:, :n_amp].mean(axis=1))  # resamples that contain the centre bins
        fracs.append(np.isfinite(rh[a_ok]).mean() if a_ok.any() else 0.0)
        errs.append(_se(rh[:, None])[0] if np.isfinite(rh).sum() > 2 else nan)
    out["r_half_nm"] = float(obs)
    out["r_half_err_nm"] = float(np.nanmax(errs)) if errs and np.isfinite(errs).any() else nan
    out["status"] = "ok" if (not fracs or min(fracs) >= 0.8) else "unstable"
    return out


def half_contrast_radius(r_nm, dI_nA, dI_err_nA, *, n_boot=500, seed=0) -> tuple[float, float]:
    """(r_half_nm, r_half_err_nm) with a parametric bootstrap (bins resampled independently from
    dI_err_nA; the analysis itself uses the joint row-bootstrap draws instead). NaN bins are
    treated as invalid. NaN when there is no significant contrast or no crossing."""
    d = np.asarray(dI_nA, float)
    e = np.asarray(dI_err_nA, float)
    rng = np.random.default_rng(seed)
    D = d[None, :] + np.nan_to_num(e)[None, :] * rng.standard_normal((n_boot, d.size))
    h = half_contrast(r_nm, d, np.isfinite(d) & np.isfinite(e), [D])
    return h["r_half_nm"], h["r_half_err_nm"]


# --------------------------------------------------------------------------
# Ring test
# --------------------------------------------------------------------------

def ring_test(r_nm, dI_nA, valid, draws, *, n_centre=N_AMP_BINS, outer=RING_OUTER_BINS, r_max_nm=None,
              z_ring=Z_RING, floor=None) -> dict:
    """Is there an annular extremum at r > 0 that stands out from both the centre and the outside?

    For each candidate bin k (beyond the centre bins), ring = mean dI of bins k-1..k+1,
    centre = mean of the innermost ``n_centre`` bins, outside = mean of the valid bins
    k+outer[0] .. k+outer[1]. For sign s = +1 and -1: z_c = s (ring - centre) / SE,
    z_o = s (ring - outside) / SE (joint bootstrap SEs; larger of block and row). The ring is
    the (s, k) with the largest min(z_c, z_o); it counts when that is >= z_ring. Differences
    within one profile, so the result does not depend on the surface reference.
    ring label: 'same_sign' (centre has the ring's sign, or no significant centre contrast),
    'opposite_sign' (significant centre contrast of the other sign: e.g. dark core in a bright
    ring), 'none', or 'untestable' (reason says why).
    """
    r = np.asarray(r_nm, float)
    d = np.asarray(dI_nA, float)
    v = np.asarray(valid, bool) & np.isfinite(d)
    nb = len(r)
    nan = float("nan")
    out = dict(ring_r_nm=nan, ring_r_err_nm=nan, centre_dI_nA=nan, ring_dI_nA=nan, ring_minus_centre_nA=nan,
               ring_z=nan, ring="untestable", ring_sign=0, outer_dI_nA=nan, z_vs_centre=nan, z_vs_outer=nan,
               centre_z=nan, reason="", z_threshold=z_ring, k=-1)
    if not v[:n_centre].all():
        out["reason"] = "centre_invalid"
        return out
    c = np.zeros(nb)
    c[:n_centre] = 1.0 / n_centre
    h = RING_SMOOTH_BINS // 2
    ks, Mr, Mo = [], [], []
    for k in range(n_centre + h, nb - h):
        if r_max_nm is not None and r[k] > r_max_nm:
            break
        if not v[k - h:k + h + 1].all():
            continue
        oj = [j for j in range(k + outer[0], min(nb, k + outer[1] + 1)) if v[j]]
        if len(oj) < 3:
            continue
        a = np.zeros(nb)
        a[k - h:k + h + 1] = 1.0 / RING_SMOOTH_BINS
        o = np.zeros(nb)
        o[oj] = 1.0 / len(oj)
        ks.append(k)
        Mr.append(a)
        Mo.append(o)
    d0 = np.where(v, d, 0.0)
    Dz = [np.where(v[None, :], np.asarray(D, float), 0.0) for D in draws]
    out["centre_dI_nA"] = float(d0 @ c)
    f2 = np.nan_to_num(np.asarray(floor, float)) ** 2 if floor is not None else np.zeros(nb)
    ce = np.fmax(np.nanmax([_se((D @ c)[:, None])[0] for D in Dz]), np.sqrt(f2 @ c ** 2))
    out["centre_z"] = out["centre_dI_nA"] / ce if ce > 0 else nan
    if not ks:
        out["reason"] = "no_room"
        return out
    Mr, Mo = np.array(Mr).T, np.array(Mo).T
    A1, A2 = Mr - c[:, None], Mr - Mo
    d1, d2 = d0 @ A1, d0 @ A2
    se1 = np.fmax(np.nanmax(np.vstack([_se(D @ A1) for D in Dz]), axis=0), np.sqrt(f2 @ A1 ** 2))
    se2 = np.fmax(np.nanmax(np.vstack([_se(D @ A2) for D in Dz]), axis=0), np.sqrt(f2 @ A2 ** 2))
    best = None
    for s in (+1, -1):
        with np.errstate(invalid="ignore", divide="ignore"):
            score = np.fmin(s * d1 / se1, s * d2 / se2)
        if not np.isfinite(score).any():
            continue
        i = int(np.nanargmax(score))
        if best is None or score[i] > best[2]:
            best = (s, i, float(score[i]))
    if best is None:
        out["reason"] = "no_finite_error"
        return out
    s, i, sc = best
    k = ks[i]
    ring_val = float(d0 @ Mr[:, i])
    out.update(ring_r_nm=float(r[k]), ring_dI_nA=ring_val, outer_dI_nA=float(d0 @ Mo[:, i]),
               ring_minus_centre_nA=float(d1[i]), z_vs_centre=float(s * d1[i] / se1[i]),
               z_vs_outer=float(s * d2[i] / se2[i]), ring_z=sc, ring_sign=s, k=k)
    lo, hi = max(0, i - RING_ERR_WINDOW), min(len(ks), i + RING_ERR_WINDOW + 1)
    rk = r[np.array(ks[lo:hi])]
    with np.errstate(invalid="ignore"):
        am = np.nanargmax(np.where(np.isfinite(Dz[0] @ Mr[:, lo:hi]), s * (Dz[0] @ Mr[:, lo:hi]), -np.inf), axis=1)
    out["ring_r_err_nm"] = float(np.std(rk[am], ddof=1))
    if sc >= z_ring:
        cz = out["centre_z"]
        out["ring"] = "opposite_sign" if (np.isfinite(cz) and abs(cz) >= Z_HALF and np.sign(cz) != s) else "same_sign"
    else:
        out["ring"] = "none"
    return out


# --------------------------------------------------------------------------
# Per-dataset driver
# --------------------------------------------------------------------------

def centres_rows_from_truth(sweep, err_nm=0.05) -> list[dict]:
    """Centre rows (tracking-table layout) from a SimSweep's true per-scan centres (status fitted)."""
    t = sweep.truth
    rows = []
    for i, s in enumerate(sweep.scans):
        for k, dft in enumerate(t.defects):
            rows.append(dict(dataset=s.dataset, file=s.file, acq_index=s.acq_index, step_index=s.step_index,
                             repeat=s.repeat, bias_V=s.bias_V, defect=dft.label,
                             x_nm=float(t.centre_nm[i, k, 0]), y_nm=float(t.centre_nm[i, k, 1]),
                             x_err_nm=err_nm, y_err_nm=err_nm, status="fitted", reason="sim_truth"))
    return rows


def _label_radii(scans, centres_rows, spec, mask_radius_nm):
    labels = sorted({r["defect"] for r in centres_rows})
    if isinstance(mask_radius_nm, dict):
        return {lab: float(mask_radius_nm.get(lab, SIM_MASK_RADIUS_NM)) for lab in labels}
    if mask_radius_nm is not None:
        return {lab: float(mask_radius_nm) for lab in labels}
    if spec is None:
        return {lab: SIM_MASK_RADIUS_NM for lab in labels}
    out = {}
    for lab in labels:
        xy = np.array([(r["x_nm"], r["y_nm"]) for r in centres_rows if r["defect"] == lab])
        mx, my = np.nanmedian(xy, axis=0)
        tr = min(spec["tracks"], key=lambda t: math.hypot(t["x_mean_nm"] - mx, t["y_mean_nm"] - my))
        out[lab] = float(tr["radius_nm"])
    return out


def analyse_defect(scans, centres_rows, defect, *, n_boot=N_BOOT, seed=0, surface_kind="auto", spec=None,
                   mask_discs=None, mask_radius_nm=None, clip_nA=None, edges_nm=None, offset_nA=None,
                   channels=io.CHANNELS, ring_test_on=True, z_ring=Z_RING) -> dict:
    """Profiles, half-contrast radii and ring tests for one defect over a list of scans.

    Returns {"profiles": [...], "half": [...], "rings": [...]} (CSV rows). Real scans use the
    auditor's mask (``spec``; loaded when None); simulated scans (dataset >= 100) use
    ``mask_discs`` if given, else discs of ``mask_radius_nm`` (default SIM_MASK_RADIUS_NM)
    around every defect's per-scan centre.
    """
    real = scans[0].dataset < 100
    if real and spec is None and mask_discs is None:
        spec = audit.mask_spec(scans[0].dataset, scans)
    radii = _label_radii(scans, centres_rows, spec if mask_discs is None else None, mask_radius_nm)
    by = {(r["acq_index"], r["defect"]): r for r in centres_rows}
    base = None
    profiles, half, rings = [], [], []
    for s in scans:
        c = by.get((s.acq_index, defect))
        if c is None or not (np.isfinite(c["x_nm"]) and np.isfinite(c["y_nm"])):
            continue
        xy = (c["x_nm"], c["y_nm"])
        others = [(o["x_nm"], o["y_nm"], radii[o["defect"]]) for (a, lab), o in by.items()
                  if a == s.acq_index and lab != defect and np.isfinite(o["x_nm"])]
        if mask_discs is not None:
            m0 = _discs_mask(s, mask_discs)
        elif real:
            if base is None:
                base = audit.mask_from_spec(s, spec)
            m0 = base
        else:
            m0 = np.zeros(s.shape, bool)
        smask = m0 | _discs_mask(s, others + [(xy[0], xy[1], radii[defect])])
        edges = radial_edges_nm(s) if edges_nm is None else np.asarray(edges_nm, float)
        r_max = None if is_zoom(s) else RING_R_MAX_NM_WIDE
        for ch in channels:
            p = _profile(s, ch, xy, edges, exclude=others, surface_mask=smask, offset_nA=offset_nA,
                         n_boot=n_boot, seed=seed, surface_kind=surface_kind, clip_nA=clip_nA, return_draws=True)
            meta = dict(dataset=s.dataset, file=s.file, acq_index=s.acq_index, step_index=s.step_index,
                        repeat=s.repeat, has_repeat=s.has_repeat, channel=ch, bias_V=s.bias_V, defect=defect,
                        centre_status=c.get("status", ""))
            for k in range(len(edges) - 1):
                row = dict(meta, x_nm=xy[0], y_nm=xy[1], block_rows=p["block_rows"], I_offset_nA=p["I_offset_nA"])
                for key in ("r_lo_nm", "r_hi_nm", "r_nm", "I_nA", "I_err_nA", "I_surface_nA", "I_surface_err_nA",
                            "dI_nA", "dI_err_nA", "z", "n_px", "n_rows", "cover_frac", "clipped_frac",
                            "surface_kind", "valid", "reason", "dI_err_block_nA", "dI_err_row_nA",
                            "dI_err_floor_nA"):
                    row[key] = p[key][k]
                profiles.append(row)
            kind = str(p["surface_kind"][0])
            v = p["valid"].copy()
            if p["k_edge"] >= 0:
                v[p["k_edge"]] = False
            hc = half_contrast(p["r_nm"], p["dI_nA"], v, p["draws"], floor=p["dI_err_floor_nA"])
            half.append(dict(dataset=s.dataset, defect=defect, file=s.file, acq_index=s.acq_index,
                             step_index=s.step_index, repeat=s.repeat, channel=ch, bias_V=s.bias_V,
                             centre_status=c.get("status", ""), surface_kind=kind, block_rows=p["block_rows"],
                             **{k: hc[k] for k in ("r_half_nm", "r_half_err_nm", "status", "amp_dI_nA",
                                                   "amp_err_nA", "amp_z")}))
            if not ring_test_on:
                continue
            rt = ring_test(p["r_nm"], p["dI_nA"], p["valid"], p["draws"], r_max_nm=r_max, z_ring=z_ring,
                           floor=p["dI_err_floor_nA"])
            rt_row = dict(dataset=s.dataset, defect=defect, file=s.file, acq_index=s.acq_index,
                          step_index=s.step_index, repeat=s.repeat, channel=ch, bias_V=s.bias_V,
                          centre_status=c.get("status", ""), block_rows=p["block_rows"],
                          **{k: rt[k] for k in ("ring_r_nm", "ring_r_err_nm", "centre_dI_nA", "ring_dI_nA",
                                                "ring_minus_centre_nA", "ring_z", "ring", "ring_sign",
                                                "outer_dI_nA", "z_vs_centre", "z_vs_outer", "centre_z",
                                                "reason", "z_threshold")})
            rt_row["survives_centre_shift"] = ""
            rt_row["n_shift_pass"] = -1
            if c.get("status") != "fitted":
                rt_row["ring_observed"] = rt["ring"]
                rt_row["ring"] = "untestable"
                rt_row["reason"] = (f"centre_{c.get('status', 'unknown')}" +
                                    (f";unshifted:{rt['ring']}" if rt["ring"] != "untestable" else "")).strip(";")
            elif rt["ring"] in ("same_sign", "opposite_sign"):
                sx = max(float(c.get("x_err_nm", 0.0) or 0.0), s.dx_nm) * CENTRE_SHIFT_SIGMA
                sy = max(float(c.get("y_err_nm", 0.0) or 0.0), s.dy_nm) * CENTRE_SHIFT_SIGMA
                n_pass = 0
                for dx, dy in ((sx, 0), (-sx, 0), (0, sy), (0, -sy)):
                    q = _profile(s, ch, (xy[0] + dx, xy[1] + dy), edges, exclude=others, surface_mask=smask,
                                 offset_nA=offset_nA, n_boot=n_boot, seed=seed, surface_kind=surface_kind,
                                 clip_nA=clip_nA, return_draws=True)
                    rq = ring_test(q["r_nm"], q["dI_nA"], q["valid"], q["draws"], r_max_nm=r_max, z_ring=z_ring,
                                   floor=q["dI_err_floor_nA"])
                    n_pass += int(rq["ring"] == rt["ring"] and rq["ring_sign"] == rt["ring_sign"])
                rt_row["n_shift_pass"] = n_pass
                rt_row["survives_centre_shift"] = str(n_pass == 4)
            rings.append(rt_row)
    return dict(profiles=profiles, half=half, rings=rings)


def profiles_for_scans(scans, centres_rows, defect, *, n_boot=N_BOOT, seed=0, **kw) -> list[dict]:
    """Profile CSV rows (PROFILE_FIELDS) for one defect; keyword options as analyse_defect."""
    return analyse_defect(scans, centres_rows, defect, n_boot=n_boot, seed=seed, ring_test_on=False, **kw)["profiles"]


def core_radius_from_half(half_rows) -> dict:
    """Pick the half-contrast radius at the scan/channel with the largest |amp_z| (status ok)."""
    ok = [h for h in half_rows if h["status"] == "ok" and np.isfinite(h["r_half_nm"]) and np.isfinite(h["amp_z"])]
    if not ok:
        return {}
    best = max(ok, key=lambda h: abs(h["amp_z"]))
    neg = [h for h in ok if h["bias_V"] < 0]
    bn = max(neg, key=lambda h: abs(h["amp_z"])) if neg else None
    nan = float("nan")
    return dict(dataset=best["dataset"], defect=best["defect"], r_core_nm=best["r_half_nm"],
                r_core_err_nm=best["r_half_err_nm"], bias_V_max_z=best["bias_V"], channel=best["channel"],
                repeat=best["repeat"], z_max=best["amp_z"], surface_kind=best["surface_kind"],
                method="half_contrast_at_max_abs_z",
                r_core_negV_nm=bn["r_half_nm"] if bn else nan, r_core_negV_err_nm=bn["r_half_err_nm"] if bn else nan,
                bias_V_negV=bn["bias_V"] if bn else nan, channel_negV=bn["channel"] if bn else "",
                repeat_negV=bn["repeat"] if bn else nan, z_negV=bn["amp_z"] if bn else nan,
                block_rows=BLOCK_ROWS)


def load_profiles(dataset, defect, path=None) -> list[dict]:
    path = Path(path) if path else OUT_DIR / f"dataset{dataset}_{defect}_profiles.csv"
    return _read_csv(path)


def load_core_radius(path=None) -> dict:
    """(dataset, defect) -> core_radius.csv row."""
    path = Path(path) if path else OUT_DIR / "core_radius.csv"
    return {(r["dataset"], r["defect"]): r for r in _read_csv(path)}


# --------------------------------------------------------------------------
# Map arrays (bias x radius) for the figures
# --------------------------------------------------------------------------

def map_arrays(profile_rows, channel, repeat, biases=None) -> dict:
    """Arrays [n_r, n_bias] of dI, dI/|I_surface| (masked where |I_surface| < 3 SE), z for one
    channel and repeat, NaN where invalid or missing; plus per-bias flags.

    Keys: bias_V, r_edges_nm, dI, ratio, z, missing (no scan for this repeat), interpolated
    (centre not fitted), clipped (any bin with clipped_frac > 5 %), surface_kind.
    """
    rows = [r for r in profile_rows if r["channel"] == channel]
    if biases is None:
        biases = sorted({round(r["bias_V"], 6) for r in rows})
    biases = np.asarray(biases, float)
    r_lo = sorted({r["r_lo_nm"] for r in rows})
    r_hi = sorted({r["r_hi_nm"] for r in rows})
    edges = np.array(r_lo + [r_hi[-1]])
    nr, nv = len(r_lo), len(biases)
    out = {k: np.full((nr, nv), np.nan) for k in ("dI", "ratio", "z")}
    missing = np.ones(nv, bool)
    interp = np.zeros(nv, bool)
    clipped = np.zeros(nv, bool)
    kinds = set()
    ridx = {v: i for i, v in enumerate(r_lo)}
    bidx = {round(b, 6): j for j, b in enumerate(biases)}
    for r in rows:
        if r["repeat"] != repeat:
            continue
        j = bidx.get(round(r["bias_V"], 6))
        if j is None:
            continue
        i = ridx[r["r_lo_nm"]]
        missing[j] = False
        interp[j] |= r["centre_status"] != "fitted"
        clipped[j] |= bool(r["clipped_frac"] > MAX_CLIPPED_FRAC)
        kinds.add(r["surface_kind"])
        if not r["valid"]:
            continue
        out["dI"][i, j] = r["dI_nA"]
        out["z"][i, j] = r["z"]
        S, Se = r["I_surface_nA"], r["I_surface_err_nA"]
        if np.isfinite(S) and abs(S) > 3 * (Se if np.isfinite(Se) else 0.0) and S != 0:
            out["ratio"][i, j] = r["dI_nA"] / abs(S)
    out.update(bias_V=biases, r_edges_nm=edges, missing=missing, interpolated=interp, clipped=clipped,
               surface_kind=sorted(kinds))
    return out


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

SWEEP = {1: "+2 -> -2 V", 2: "-2 -> +2 V", 3: "+2 -> -2 V", 4: "-2 -> +2 V"}


def _bias_edges(b):
    b = np.asarray(b, float)
    step = np.median(np.diff(b)) if len(b) > 1 else 0.1
    return np.concatenate([b - step / 2, [b[-1] + step / 2]])


def _half_points(half_rows, channel, repeat):
    pts = [(h["bias_V"], h["r_half_nm"], h["r_half_err_nm"]) for h in half_rows
           if h["channel"] == channel and h["repeat"] == repeat and h["status"] == "ok"]
    return np.array(pts).reshape(-1, 3)


def _symlog_ticks(lin, vmax):
    """0 and +-10^k for the decades between 1.5 x linthresh and vmax (no labels crowding at 0)."""
    ks = np.arange(math.ceil(math.log10(lin * 1.5)), math.floor(math.log10(max(vmax, lin * 1.5))) + 1)
    dec = [10.0 ** k for k in ks]
    return [-d for d in dec[::-1]] + [0.0] + dec


def fig_map(profile_rows, half_rows, path, *, dataset, defect, channel="trace", rel_edge=False, r_show_nm=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    maps = [map_arrays(profile_rows, channel, rep) for rep in (0, 1)]
    allb = np.union1d(maps[0]["bias_V"], maps[1]["bias_V"])
    maps = [map_arrays(profile_rows, channel, rep, allb) for rep in (0, 1)]
    be = _bias_edges(allb)
    re = maps[0]["r_edges_nm"]
    dI_all = np.concatenate([m["dI"][np.isfinite(m["dI"])] for m in maps])
    errs = np.array([r["dI_err_nA"] for r in profile_rows if r["valid"] and np.isfinite(r["dI_err_nA"])
                     and r["dI_err_nA"] > 0])
    lin_dI = float(max(np.percentile(errs, 50) * 3 if errs.size else 1e-3, 1e-4))
    vmax_dI = float(np.percentile(np.abs(dI_all), 99.5)) if dI_all.size else 1.0
    z_all = np.concatenate([m["z"][np.isfinite(m["z"])] for m in maps])
    zmax = float(max(np.percentile(np.abs(z_all), 99.5), 10)) if z_all.size else 10.0
    rows_spec = [
        ("dI", "ΔI_nA" + (" (relative to frame edge)" if rel_edge else ""),
         SymLogNorm(linthresh=lin_dI, vmin=-vmax_dI, vmax=vmax_dI, base=10), "RdBu_r"),
        ("ratio", "ΔI / |I_surface|" + (" (rel. frame edge)" if rel_edge else ""), Normalize(-1.0, 1.0), "PuOr_r"),
        ("z", "z = ΔI / err", SymLogNorm(linthresh=3.0, vmin=-zmax, vmax=zmax, base=10), "RdBu_r"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(13, 12.5), sharex=True, sharey=True, constrained_layout=True)
    for i, (key, label, norm, cmap) in enumerate(rows_spec):
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("#d9d9d9")
        for j, m in enumerate(maps):
            ax = axes[i, j]
            im = ax.pcolormesh(be, re, np.ma.masked_invalid(m[key]), norm=norm, cmap=cm, shading="flat")
            for jj in np.nonzero(m["missing"])[0]:
                ax.add_patch(plt.Rectangle((be[jj], re[0]), be[jj + 1] - be[jj], re[-1] - re[0], facecolor="white",
                                           edgecolor="0.3", hatch="////", lw=0.0, zorder=3))
            hp = _half_points(half_rows, channel, j)
            if len(hp):
                ax.errorbar(hp[:, 0], hp[:, 1], yerr=np.nan_to_num(hp[:, 2]), fmt="o", ms=3.5, mfc="k", mec="w",
                            mew=0.6, ecolor="k", elinewidth=0.9, capsize=1.5, zorder=4)
            top = (r_show_nm or re[-1])
            for jj in np.nonzero(m["interpolated"] & ~m["missing"])[0]:
                ax.plot(allb[jj], top * 0.985, marker="v", color="#7a3b00", ms=4.5, zorder=5, clip_on=False)
            for jj in np.nonzero(m["clipped"])[0]:
                ax.plot(allb[jj], re[0] + 0.02 * top, marker="x", color="m", ms=6, zorder=5, clip_on=False)
            if i == 0:
                ax.set_title(f"repeat {j} ({'down' if j == 0 else 'up'} scan), {channel}")
            if j == 0:
                ax.set_ylabel("apparent radius r_nm")
            if i == 2:
                ax.set_xlabel("bias_V (sample)")
            ax.set_ylim(re[0], r_show_nm or re[-1])
        cb = fig.colorbar(im, ax=axes[i, :], shrink=0.95, pad=0.01, extend="both" if key == "ratio" else "neither")
        if key == "dI":
            cb.set_ticks(_symlog_ticks(lin_dI, vmax_dI))
        elif key == "z":
            cb.set_ticks(_symlog_ticks(3.0, zmax))
        cb.set_label(label)
    kinds = sorted(set(maps[0]["surface_kind"]) | set(maps[1]["surface_kind"]))
    handles = [Line2D([], [], ls="none", marker="o", mfc="k", mec="w", label="half-contrast radius ± err"),
               Line2D([], [], ls="none", marker="v", color="#7a3b00", label="centre interpolated/rejected"),
               Line2D([], [], ls="none", marker="x", color="m", label="> 5 % clipped (none found)"),
               Patch(facecolor="white", edgecolor="0.3", hatch="////", label="no scan for this repeat"),
               Patch(facecolor="#d9d9d9", label="invalid bin (coverage/clipping)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.035), fontsize=9, frameon=False)
    ttl = (f"Dataset {dataset}, defect {defect}: radius-vs-bias map (sweep {SWEEP.get(dataset, '')}); "
           f"currents not offset-corrected; surface reference: {', '.join(kinds)}")
    if rel_edge:
        ttl += "\nΔI RELATIVE TO FRAME EDGE (no clean surface in the 10 nm frame)"
    ttl += "\nΔI < 0 = darker (more negative signed current; at V < 0 that is larger |I|). Ratio masked where |I_surface| < 3 SE."
    fig.suptitle(ttl, fontsize=10.5)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def repro_arrays(profile_rows, a, b, biases):
    """(dI_a - dI_b) / hypot(err_a, err_b) on the bias x radius grid; a, b = (channel, repeat)."""
    ma = map_arrays(profile_rows, a[0], a[1], biases)
    mb = map_arrays(profile_rows, b[0], b[1], biases)
    ea = map_arrays([dict(r, dI_nA=r["dI_err_nA"]) for r in profile_rows], a[0], a[1], biases)["dI"]
    eb = map_arrays([dict(r, dI_nA=r["dI_err_nA"]) for r in profile_rows], b[0], b[1], biases)["dI"]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ma["dI"] - mb["dI"]) / np.hypot(ea, eb), ma["r_edges_nm"]


def fig_repro(profile_rows, path, *, dataset, defect, rel_edge=False):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    allb = np.array(sorted({round(r["bias_V"], 6) for r in profile_rows}))
    be = _bias_edges(allb)
    pairs = [((("trace", 0), ("retrace", 0)), "trace − retrace, repeat 0"),
             ((("trace", 1), ("retrace", 1)), "trace − retrace, repeat 1"),
             ((("trace", 0), ("trace", 1)), "repeat 0 − repeat 1, trace"),
             ((("retrace", 0), ("retrace", 1)), "repeat 0 − repeat 1, retrace")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1, 1, 0.7]))
    cm = plt.get_cmap("RdBu_r").copy()
    cm.set_bad("#d9d9d9")
    r_top = max((r["r_hi_nm"] for r in profile_rows if r["valid"]), default=None)
    stats = []
    for n, ((a, b), title) in enumerate(pairs):
        zz, re = repro_arrays(profile_rows, a, b, allb)
        ax = axes[n // 2, n % 2]
        im = ax.pcolormesh(be, re, np.ma.masked_invalid(zz), cmap=cm, norm=Normalize(-5, 5), shading="flat")
        ax.set_title(title)
        ax.set_ylabel("apparent radius r_nm")
        ax.set_xlabel("bias_V (sample)")
        if r_top:
            ax.set_ylim(re[0], min(re[-1], r_top + 0.5))
        v = zz[np.isfinite(zz)]
        stats.append((title, v))
        axh = axes[n // 2, 2]
        if v.size:
            lab = f"{title.split(',')[1].strip()}: SD {np.std(v):.2f}, |d|>3: {np.mean(np.abs(v) > 3) * 100:.1f}%"
            axh.hist(np.clip(v, -8, 8), bins=np.linspace(-8, 8, 65), histtype="step", density=True, lw=1.6,
                     label=lab, color="C0" if n % 2 == 0 else "C1")
    for k in range(2):
        axh = axes[k, 2]
        x = np.linspace(-8, 8, 400)
        axh.plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), "k--", lw=1, label="N(0, 1)")
        axh.set_yscale("log")
        axh.set_ylim(1e-4, 1)
        axh.set_xlabel("difference / combined err (clipped at ±8)")
        axh.set_ylabel("density")
        axh.legend(fontsize=8, loc="upper right")
        axh.set_title("trace − retrace" if k == 0 else "repeat 0 − repeat 1")
    fig.colorbar(im, ax=axes[:, :2], shrink=0.9, pad=0.01, extend="both").set_label("(ΔI_a − ΔI_b) / hypot(err_a, err_b)")
    t = (f"Dataset {dataset}, defect {defect}: reproducibility of ΔI in units of the combined bootstrap error"
         + (" (ΔI relative to frame edge)" if rel_edge else "") +
         "\ntrace/retrace share the same rows (streaks 0.8-0.97 correlated), so their difference is not independent;"
         " repeats differ in time (drift, tip changes)")
    fig.suptitle(t, fontsize=10.5)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return {title: dict(sd=float(np.std(v)) if v.size else float("nan"),
                        frac_gt3=float(np.mean(np.abs(v) > 3)) if v.size else float("nan"), n=int(v.size))
            for title, v in stats}


# --------------------------------------------------------------------------
# Extra analyses for the notes: error calibration, B's halo, D3/D4 flatness
# --------------------------------------------------------------------------

def placebo_centres(scans, spec, *, r_profile_nm=8.0, margin_nm=4.0, n_max=4):
    """Surface points at least r_profile + margin from the auditor's mask and the frame edge."""
    s = scans[0]
    m = audit.mask_from_spec(s, spec)
    X, Y = s.coords_nm()
    from scipy import ndimage
    dist_px = ndimage.distance_transform_edt(~m)
    need = r_profile_nm + margin_nm
    ok = (dist_px * s.dx_nm >= need) & (X >= need) & (X <= s.fast_size_nm - need) & (Y >= need) & \
         (Y <= s.slow_size_nm - need)
    pts = []
    cand = np.argwhere(ok)
    order = np.argsort(-dist_px[ok])
    for i in order:
        r, c = cand[i]
        x, y = X[r, c], Y[r, c]
        if all(math.hypot(x - a, y - b) > 2 * r_profile_nm + 2 for a, b in pts):
            pts.append((float(x), float(y)))
        if len(pts) >= n_max:
            break
    return pts


def placebo_calibration(scans, spec, *, n_boot=N_BOOT, seed=0, r_profile_nm=8.0):
    """Profiles and ring tests around defect-free points (same machinery as the defects).

    z there mixes noise with real static surface structure, so the noise calibration is the
    repeat-to-repeat difference (dI_rep0 - dI_rep1) / hypot(err0, err1) per bin, which should
    have SD ~1. ring_score = min(z_centre, z_outside) of the best candidate (threshold 0), whose
    tail gives the false-ring rate.
    """
    pts = placebo_centres(scans, spec, r_profile_nm=r_profile_nm)
    edges = np.round(np.arange(0, r_profile_nm + 1e-9, BIN_NM_WIDE), 10)
    base = audit.mask_from_spec(scans[0], spec)
    zs, rings, store = [], [], {}
    for n_pt, (x, y) in enumerate(pts):
        smask = base | _discs_mask(scans[0], [(x, y, r_profile_nm + 2.0)])
        for s in scans:
            for ch in io.CHANNELS:
                p = _profile(s, ch, (x, y), edges, surface_mask=smask, n_boot=n_boot, seed=seed, return_draws=True)
                v = p["valid"] & np.isfinite(p["z"])
                zs.append(np.where(v, p["z"], np.nan))
                store[(n_pt, round(s.bias_V, 6), s.repeat, ch)] = (np.where(v, p["dI_nA"], np.nan), p["dI_err_nA"])
                rt = ring_test(p["r_nm"], p["dI_nA"], p["valid"], p["draws"], r_max_nm=r_profile_nm, z_ring=0.0,
                               floor=p["dI_err_floor_nA"])
                rings.append(rt["ring_z"])
    diffs = []
    for (n_pt, V, rep, ch), (d0, e0) in store.items():
        if rep == 0 and (n_pt, V, 1, ch) in store:
            d1, e1 = store[(n_pt, V, 1, ch)]
            with np.errstate(invalid="ignore", divide="ignore"):
                diffs.append((d0 - d1) / np.hypot(e0, e1))
    z = np.array(zs)
    dd = np.array(diffs)
    rz = np.array(rings, float)
    return dict(points=pts, n_profiles=len(zs), r_nm=(0.5 * (edges[:-1] + edges[1:])).tolist(),
                z_sd=float(np.nanstd(z)), z_sd_by_bin=np.nanstd(z, axis=0).tolist(),
                repdiff_sd=float(np.nanstd(dd)), repdiff_sd_by_bin=np.nanstd(dd, axis=0).tolist(),
                repdiff_frac_gt3=float(np.nanmean(np.abs(dd[np.isfinite(dd)]) > 3)),
                ring_score=rz, ring_score_max=float(np.nanmax(rz)),
                ring_fp={str(t): float(np.mean(rz >= t)) for t in (3, 4, 5, 6)})


SECTORS = {"right": (-np.pi / 4, np.pi / 4), "up": (np.pi / 4, 3 * np.pi / 4),
           "left": (3 * np.pi / 4, 5 * np.pi / 4), "down": (5 * np.pi / 4, 7 * np.pi / 4)}


def halo_sectors(scans, centres_rows, defect, spec, half_rows, *, n_boot=N_BOOT, seed=0, min_abs_z=10.0,
                 channel="trace"):
    """Sector-resolved normalised profiles dI(r) / amplitude, median over scans with |amp_z| >= min_abs_z.

    A real halo is the same in every direction; an x-gradient across the frame (the same-row
    reference removes any y-gradient) makes left and right differ in sign or size.
    """
    by = {(r["acq_index"], r["defect"]): r for r in centres_rows}
    radii = _label_radii(scans, centres_rows, spec, None)
    strong = {(h["acq_index"]) for h in half_rows if h["channel"] == channel and np.isfinite(h["amp_z"])
              and abs(h["amp_z"]) >= min_abs_z and h["centre_status"] == "fitted"}
    edges = radial_edges_nm(scans[0])
    base = audit.mask_from_spec(scans[0], spec)
    res = {k: [] for k in ["all"] + list(SECTORS)}
    biases = []
    for s in scans:
        if s.acq_index not in strong:
            continue
        c = by[(s.acq_index, defect)]
        xy = (c["x_nm"], c["y_nm"])
        others = [(o["x_nm"], o["y_nm"], radii[o["defect"]]) for (a, lab), o in by.items()
                  if a == s.acq_index and lab != defect]
        smask = base | _discs_mask(s, others + [(xy[0], xy[1], radii[defect])])
        full = _profile(s, channel, xy, edges, exclude=others, surface_mask=smask, n_boot=200, seed=seed)
        amp = np.nanmean(full["dI_nA"][:N_AMP_BINS])
        if not np.isfinite(amp) or amp == 0:
            continue
        biases.append(s.bias_V)
        res["all"].append(np.where(full["valid"], full["dI_nA"] / amp, np.nan))
        for name, rng_ in SECTORS.items():
            p = _profile(s, channel, xy, edges, exclude=others, surface_mask=smask, n_boot=200, seed=seed,
                         angle_range_rad=rng_)
            res[name].append(np.where(p["valid"], p["dI_nA"] / amp, np.nan))
    r = 0.5 * (edges[:-1] + edges[1:])
    out = dict(r_nm=r.tolist(), biases=biases, n=len(biases))
    for k, v in res.items():
        a = np.array(v)
        out[k] = (np.nanmedian(a, axis=0) if a.size else np.full(r.size, np.nan)).tolist()
        out[k + "_q"] = ((np.nanpercentile(a, [25, 75], axis=0)).tolist() if a.size else [])
    return out


def flatness_test(profile_rows, half_rows, *, outer_nm=1.0, min_abs_z=5.0):
    """D3/D4: does dI(r) flatten before the frame edge?

    For every scan and channel with |amp_z| >= min_abs_z, fit dI = a + b r over the outermost
    ``outer_nm`` of valid bins (before the reference bin) by weighted least squares. The profile
    'flattens' when |b| < 3 SE(b) AND the change over that range |b| outer_nm is < 10 % of the
    amplitude. Returns per-scan records and the fraction that flatten.
    """
    hz = {(h["acq_index"], h["channel"]): h for h in half_rows}
    groups = {}
    for r in profile_rows:
        groups.setdefault((r["acq_index"], r["channel"]), []).append(r)
    recs = []
    for key, rows in groups.items():
        h = hz.get(key)
        if h is None or not np.isfinite(h["amp_z"]) or abs(h["amp_z"]) < min_abs_z:
            continue
        rows = [r for r in rows if r["valid"] and np.isfinite(r["dI_err_nA"]) and r["dI_err_nA"] > 0]
        if len(rows) < 5:
            continue
        rmax = max(r["r_hi_nm"] for r in rows)
        sel = [r for r in rows if r["r_lo_nm"] >= rmax - outer_nm]
        if len(sel) < 4:
            continue
        x = np.array([r["r_nm"] for r in sel])
        y = np.array([r["dI_nA"] for r in sel])
        w = 1 / np.array([r["dI_err_nA"] for r in sel]) ** 2
        A = np.vstack([np.ones_like(x), x]).T
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        b = cov @ (A.T @ (w * y))
        chi2 = float(((y - A @ b) ** 2 * w).sum() / max(1, len(x) - 2))
        se_b = float(np.sqrt(cov[1, 1] * max(1.0, chi2)))
        frac = abs(b[1]) * outer_nm / abs(h["amp_dI_nA"])
        recs.append(dict(acq_index=key[0], channel=key[1], bias_V=h["bias_V"], r_edge_nm=rmax,
                         slope_nA_per_nm=float(b[1]), slope_z=float(b[1] / se_b), change_frac_of_amp=float(frac),
                         amp_z=h["amp_z"], flat=bool(abs(b[1] / se_b) < 3 and frac < 0.10)))
    return dict(records=recs, n=len(recs), frac_flat=float(np.mean([r["flat"] for r in recs])) if recs else float("nan"))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def fig_halo(halo, path):
    import matplotlib.pyplot as plt
    keys = [k for k in halo]
    fig, axes = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 4.4), sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, keys):
        h = halo[key]
        r = np.array(h["r_nm"])
        for name, col in zip(["all"] + list(SECTORS), ["k", "C0", "C1", "C2", "C3"]):
            y = np.array(h[name], float)
            ax.plot(r, y, color=col, lw=2.2 if name == "all" else 1.4, label=name)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_title(f"{key} (n = {h['n']} scans, trace)")
        ax.set_xlabel("apparent radius r_nm")
        ax.set_ylim(-0.3, 1.1)
    axes[0].set_ylabel("ΔI / ΔI(centre), median over strong-contrast scans")
    axes[-1].legend(title="sector (from centre)", fontsize=8)
    fig.suptitle("Sector profiles: an isotropic halo is the same in every direction; an x-gradient makes "
                 "left and right differ (same-row reference removes y-gradients). Currents not offset-corrected.",
                 fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_flatness(flat, profile_sets, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for d, f in flat.items():
        rec = f["records"]
        if not rec:
            continue
        axes[0].scatter([r["bias_V"] for r in rec], [r["slope_z"] for r in rec], s=14, label=f"D{d}")
        axes[1].scatter([r["bias_V"] for r in rec], [r["change_frac_of_amp"] for r in rec], s=14, label=f"D{d}")
    axes[0].axhspan(-3, 3, color="0.9")
    axes[0].set_yscale("symlog", linthresh=3)
    axes[0].set_ylabel("slope z over outermost 1 nm (relative to frame edge)")
    axes[1].axhline(0.10, color="k", ls="--", lw=1)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("|ΔI change| over outermost 1 nm / |amplitude|")
    for ax in axes:
        ax.set_xlabel("bias_V")
        ax.legend()
    fig.suptitle("D3/D4 flatness test: flat = |slope z| < 3 and change < 10 % of the amplitude "
                 "(scans with |amp z| >= 5). ΔI relative to frame edge.", fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_placebo(cal, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for d, c in cal.items():
        axes[0].plot(c["r_nm"], c["repdiff_sd_by_bin"], marker="o", ms=3, color=f"C{d - 1}",
                     label=f"D{d}: (rep0 − rep1) / err")
        axes[0].plot(c["r_nm"], c["z_sd_by_bin"], marker="s", ms=3, ls=":", color=f"C{d - 1}",
                     label=f"D{d}: z itself (incl. static texture)")
        rz = np.asarray(c["ring_score"], float)
        rz = rz[np.isfinite(rz)]
        axes[1].hist(np.clip(rz, -2, 10), bins=np.linspace(-2, 10, 49), histtype="step", lw=1.5,
                     label=f"D{d}: {int(np.sum(rz >= 3))} of {rz.size} profiles >= 3, max {np.max(rz):.1f}")
    axes[0].axhline(1, color="k", ls="--", lw=1)
    axes[0].set_xlabel("placebo radius r_nm")
    axes[0].set_ylabel("SD over all scans and channels")
    axes[0].set_title("ΔI error calibration on defect-free points")
    axes[0].legend()
    axes[1].axvline(Z_RING, color="k", ls="--", lw=1, label=f"threshold {Z_RING:g}")
    axes[1].set_xlabel("ring score min(z_centre, z_outside)")
    axes[1].set_ylabel("count")
    axes[1].set_title("ring test on defect-free points")
    axes[1].legend()
    fig.suptitle("Placebo profiles (same machinery, centred on defect-free surface). "
                 "Currents not offset-corrected.", fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def run_dataset(d, *, n_boot=N_BOOT, seed=0, out=OUT_DIR, figures=True):
    scans = io.load_dataset(d)
    centres = tracking.load_centres(d)
    spec = audit.mask_spec(d, scans)
    zoom = is_zoom(scans[0])
    labels = sorted({r["defect"] for r in centres})
    res = {}
    for lab in labels:
        a = analyse_defect(scans, centres, lab, n_boot=n_boot, seed=seed, spec=spec)
        write_csv(a["profiles"], out / f"dataset{d}_{lab}_profiles.csv", PROFILE_FIELDS)
        res[lab] = a
        if figures:
            rel = any(r["surface_kind"] == "frame_edge" for r in a["profiles"])
            for ch in ("trace", "retrace"):
                suffix = "" if ch == "trace" else "_retrace"
                fig_map(a["profiles"], a["half"], out / f"dataset{d}_{lab}_map{suffix}.png", dataset=d, defect=lab,
                        channel=ch, rel_edge=rel, r_show_nm=(7.5 if zoom else None))
            res[lab]["repro"] = fig_repro(a["profiles"], out / f"dataset{d}_{lab}_repro.png", dataset=d, defect=lab,
                                          rel_edge=rel)
    return scans, centres, spec, res


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description="Radius-vs-bias maps (Feature 1)")
    ap.add_argument("--datasets", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    half_all, ring_all, core_rows = [], [], []
    summary = dict(block_rows=BLOCK_ROWS, n_boot=args.n_boot, seed=args.seed, z_ring=Z_RING, datasets={})
    cal, halo, flat = {}, {}, {}
    for d in args.datasets:
        print(f"dataset {d} ...", flush=True)
        scans, centres, spec, res = run_dataset(d, n_boot=args.n_boot, seed=args.seed, figures=not args.no_figures)
        ds = {}
        for lab, a in res.items():
            half_all += a["half"]
            ring_all += a["rings"]
            cr = core_radius_from_half(a["half"])
            if cr:
                core_rows.append(cr)
            ds[lab] = dict(core=cr, repro=a.get("repro"),
                           rings=[dict(bias_V=r["bias_V"], repeat=r["repeat"], channel=r["channel"],
                                       ring=r["ring"], ring_r_nm=r["ring_r_nm"], ring_r_err_nm=r["ring_r_err_nm"],
                                       ring_z=r["ring_z"], survives=r["survives_centre_shift"],
                                       centre_status=r["centre_status"], reason=r["reason"])
                                  for r in a["rings"] if r["ring"] in ("same_sign", "opposite_sign")
                                  or "unshifted:" in r["reason"]],
                           half=[dict(bias_V=h["bias_V"], repeat=h["repeat"], channel=h["channel"],
                                      r_half_nm=h["r_half_nm"], r_half_err_nm=h["r_half_err_nm"], amp_z=h["amp_z"],
                                      status=h["status"], centre_status=h["centre_status"]) for h in a["half"]])
        if not is_zoom(scans[0]):
            print(f"  placebo calibration d{d}", flush=True)
            cal[d] = placebo_calibration(scans, spec, n_boot=args.n_boot, seed=args.seed)
            for lab in res:
                halo[f"D{d} {lab}"] = halo_sectors(scans, centres, lab, spec, res[lab]["half"], seed=args.seed)
        else:
            lab = next(iter(res))
            flat[d] = flatness_test(res[lab]["profiles"], res[lab]["half"])
        summary["datasets"][d] = ds
    # a partial run (--datasets subset) keeps the other datasets' rows instead of deleting them
    def _keep_others(rows, name):
        path = OUT_DIR / name
        if set(args.datasets) >= {1, 2, 3, 4} or not path.exists():
            return rows
        return [r for r in _read_csv(path) if r["dataset"] not in args.datasets] + rows
    write_csv(_keep_others(half_all, "half_contrast.csv"), OUT_DIR / "half_contrast.csv", HALF_FIELDS)
    write_csv(_keep_others(ring_all, "rings.csv"), OUT_DIR / "rings.csv", RING_FIELDS)
    write_csv(_keep_others(core_rows, "core_radius.csv"), OUT_DIR / "core_radius.csv", CORE_FIELDS)
    summary["placebo"] = {d: {k: v for k, v in c.items() if k != "ring_score"} for d, c in cal.items()}
    summary["halo"] = halo
    summary["flatness"] = flat
    if not args.no_figures:
        if cal:
            fig_placebo(cal, OUT_DIR / "placebo_calibration.png")
        if halo:
            fig_halo(halo, OUT_DIR / "halo_sectors.png")
        if flat:
            fig_flatness(flat, None, OUT_DIR / "d3_d4_flatness.png")
    if not set(args.datasets) >= {1, 2, 3, 4} and (OUT_DIR / "summary.json").exists():
        # partial run: keep the other datasets' summary entries (figures show only this run)
        prev = json.loads((OUT_DIR / "summary.json").read_text())
        keep = lambda k: int(str(k).split()[0].lstrip("D")) not in args.datasets
        for key in ("datasets", "placebo", "flatness", "halo"):
            for k, v in prev.get(key, {}).items():
                if keep(k):
                    summary[key][k] = v
        print("  partial run: other datasets' CSV rows and summary entries kept; "
              "summary figures show only the datasets run", flush=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(_jsonable(summary), indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
