"""Data audit: loader checks, defect masks, signed surface current, offset, clipping and noise.

Run ``python -m defect_iv.audit`` to write everything under ``results/audit/``:

* ``dataset{N}_surface.csv``: one row per scan and channel (contract columns).
* ``offsets.csv``: zero-current offset estimates per dataset. The ``adopted`` row is the one
  downstream code subtracts; by the user's decision of 2026-12-16 it is 0 +- 0 (no correction),
  while the measured estimates are kept in the other rows.
* ``gate_summary.md``: the Gate numbers (numbers only, no conclusions).
* ``noise_model.csv``: ``sigma = a + b * |I_surface|`` per dataset for pixel and row noise.
* ``loader_checks.csv``, ``audit_summary.md`` and the figures.

All current values are signed and come from the raw ``Scan.current_nA`` arrays. Flattened
images are only used to measure the radial extent of the defect contrast (mask radius) and to
look for extra spots. Error bars come from bootstrapping whole scan rows (2000 resamples,
seed 0), because the noise is correlated along each scan line.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import io

REPO = io.REPO
OUT = REPO / "results" / "audit"
CACHE = REPO / "results" / "cache" / "audit"

N_BOOT = 2000
MIN_ROW_PX = 8  # a row needs this many good pixels to give a row mean (noise_row, lag-1)
MIN_SURFACE_PX = 2000  # surface_valid needs at least this many good pixels ...
MIN_SURFACE_ROWS = 32  # ... spread over at least this many rows
MAX_CLIPPED_FRAC = 0.05  # ... and at most this clipped fraction (task rule)
R_FLOOR_NM = 15.0  # smallest mask radius (task: "start at 15 nm")
R_MARGIN_NM = 3.0  # added to the measured contrast extent (centre uncertainty, drift between hits)
EXTENT_FRAC = 0.02  # contrast extent = radius where |profile / profile(0)| drops below this
EXTENT_MIN_Z = 10.0  # use only scans whose centre contrast is at least this many sigma
EXTRA_SPOT_K_SIGMA = 5.0  # threshold for extra spots in bias-averaged images (blob_fit default)
EXTRA_SPOT_RADIUS_NM = 15.0
EXTRA_SPOT_MIN_DIST_NM = 10.0  # a detection this far from every track hit counts as an extra spot
BIAS_GROUPS_V = ((1.5, 2.0), (0.8, 1.4), (0.3, 0.7), (-0.6, -0.1), (-1.4, -0.7), (-2.0, -1.5))
GATE_BIASES_V = (-2.0, -1.0, 1.0, 2.0)
TABLE_BIASES_V = (-2.0, -1.5, -1.0, -0.5, -0.3, 0.0, 0.5, 1.0, 2.0)
Z_CLEAR = 3.0  # Gate (a): |I| / noise must exceed this
OFFSET_FRAC = 0.10  # Gate (b) threshold
SMOOTH_FIT_MAX_V = 0.3  # offset cross-check: quadratic through 0 < |V| <= this, evaluated at 0

SURFACE_FIELDS = ["dataset", "file", "acq_index", "step_index", "repeat", "has_repeat", "scan_down",
                  "channel", "bias_V", "I_frame_raw_nA", "I_surface_raw_nA", "I_surface_nA",
                  "I_surface_err_nA", "I_surface_err_tot_nA", "noise_px_nA", "noise_row_nA",
                  "trace_minus_retrace_nA", "clipped_frac", "clipped_frac_surface", "n_surface_px",
                  "n_surface_rows", "surface_valid"]
OFFSET_FIELDS = ["dataset", "method", "I_offset_nA", "I_offset_err_nA", "n_scans", "note"]
NOISE_FIELDS = ["dataset", "kind", "a_nA", "b_frac"]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def robust_std(a) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "nan" if not np.isfinite(v) else f"{float(v):.6g}"
    return str(v)


def write_csv(rows, path: Path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r[k]) for k in fields})


def _parse(v: str):
    if v in ("True", "False"):
        return v == "True"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def _rows_index(rows, ny):
    """rows (None, bool array or indices) -> sorted unique row indices."""
    if rows is None:
        return np.arange(ny)
    rows = np.asarray(rows)
    if rows.dtype == bool:
        return np.nonzero(rows)[0]
    return np.unique(rows.astype(int))


# --------------------------------------------------------------------------
# Contract functions
# --------------------------------------------------------------------------

def defect_mask(scan, centres_nm, radius_nm) -> np.ndarray:
    """Union of discs (True = masked) around centres (x_nm, y_nm, ...) in scan coordinates.

    ``radius_nm`` is one radius for every centre or a sequence with one radius per centre.
    """
    X, Y = scan.coords_nm()
    centres = [tuple(c)[:2] for c in centres_nm]
    radii = np.broadcast_to(np.asarray(radius_nm, float), (len(centres),)) if centres else []
    m = np.zeros(scan.shape, bool)
    for (x, y), r in zip(centres, radii):
        m |= (X - x) ** 2 + (Y - y) ** 2 < r ** 2
    return m


def row_bootstrap_mean(img, good, rows=None, *, n_boot=N_BOOT, seed=0, block=1):
    """Pixel mean of img[good] and its standard error from resampling whole rows.

    The mean is the ratio estimator sum(row sums) / sum(row counts), so it equals the plain pixel
    mean. ``rows`` restricts the rows used. ``block`` > 1 gives a circular block bootstrap over
    consecutive rows (for checking how much row-to-row streak correlation inflates the error;
    the contract value is block = 1). Returns (nan, nan) when no pixel is good.
    """
    img = np.asarray(img, float)
    good = np.asarray(good, bool)
    idx = _rows_index(rows, img.shape[0])
    cnt = good[idx].sum(axis=1)
    sums = np.where(good[idx], img[idx], 0.0).sum(axis=1)
    keep = cnt > 0
    cnt, sums = cnt[keep], sums[keep]
    n = cnt.size
    if n == 0:
        return float("nan"), float("nan")
    mean = float(sums.sum() / cnt.sum())
    if n == 1:
        return mean, float("nan")
    rng = np.random.default_rng(seed)
    if block <= 1:
        draw = rng.integers(0, n, size=(n_boot, n))
    else:
        nb = int(math.ceil(n / block))
        starts = rng.integers(0, n, size=(n_boot, nb))
        draw = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]
    boot = sums[draw].sum(axis=1) / cnt[draw].sum(axis=1)
    return mean, float(boot.std(ddof=1))


def surface_current(scan, channel, mask, rows=None, *, n_boot=N_BOOT, seed=0, block=1) -> dict:
    """Signed surface current (raw, not offset-corrected) of one scan and channel.

    Uses the unclipped pixels outside ``mask`` (True = defect) in ``rows`` (default: all rows).
    Keys: I_raw_nA, err_nA (row bootstrap SE), noise_px_nA (robust std after subtracting each
    row's median), noise_row_nA (std of the row means), n_px, n_rows, clipped_frac (fraction of
    the unmasked pixels in those rows that are clipped), row_lag1 (lag-1 correlation of
    consecutive row means: the streak correlation).
    """
    img = np.asarray(scan.current_nA[channel], float)
    ny = img.shape[0]
    idx = _rows_index(rows, ny)
    in_rows = np.zeros(img.shape, bool)
    in_rows[idx] = True
    mask = np.zeros(img.shape, bool) if mask is None else np.asarray(mask, bool)
    region = in_rows & ~mask
    clip = scan.clipped(channel)
    good = region & ~clip
    n_region = int(region.sum())
    out = dict(n_px=int(good.sum()), clipped_frac=float((region & clip).sum() / n_region) if n_region else float("nan"))
    mean, se = row_bootstrap_mean(img, good, idx, n_boot=n_boot, seed=seed, block=block)
    out["I_raw_nA"], out["err_nA"] = mean, se
    resid, row_means = [], []
    full_rows = []
    for r in idx:
        g = good[r]
        if g.sum() == 0:
            continue
        v = img[r, g]
        resid.append(v - np.median(v))
        if g.sum() >= MIN_ROW_PX:
            row_means.append(v.mean())
            full_rows.append(r)
    out["n_rows"] = int(sum(1 for r in idx if good[r].any()))
    out["noise_px_nA"] = robust_std(np.concatenate(resid)) if resid else float("nan")
    rm = np.asarray(row_means)
    out["noise_row_nA"] = float(rm.std(ddof=1)) if rm.size > 1 else float("nan")
    fr = np.asarray(full_rows)
    if rm.size > 3:
        adj = np.nonzero(np.diff(fr) == 1)[0]
        a, b = rm[adj] - rm.mean(), rm[adj + 1] - rm.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        out["row_lag1"] = float((a * b).sum() / den) if adj.size > 2 and den > 0 else float("nan")
    else:
        out["row_lag1"] = float("nan")
    return out


def estimate_offset(scans, masks, *, n_boot=N_BOOT, seed=0) -> dict:
    """Zero-current offset estimates for one dataset.

    ``masks`` is one boolean mask for every scan, a dict acq_index -> mask, or None (no mask;
    used for the 10 nm scans, where the 0 V frames show no defect contrast).
    Returns {method: {I_offset_nA, I_offset_err_nA, n_scans, note}} with the methods
    zero_bias (all 0 V scans and channels), zero_bias_{trace,retrace,rep0,rep1},
    trace_retrace_halfdiff (direction-dependent part at 0 V; a DC offset gives ~0),
    smooth_fit (quadratic through 0 < |V| <= 0.3 V, evaluated at 0 V), combined (the measured
    value, with the spread between the estimates added in quadrature) and adopted (what
    downstream code subtracts: 0 by the user's decision; see docs/contract.md).
    """
    def m_for(s):
        if masks is None:
            return None
        if isinstance(masks, dict):
            return masks[s.acq_index]
        return masks

    vals = []  # (bias, channel, repeat, I, err)
    near = [s for s in scans if abs(s.bias_V) <= SMOOTH_FIT_MAX_V + 1e-6]
    for s in near:
        for ch in io.CHANNELS:
            r = surface_current(s, ch, m_for(s), n_boot=n_boot, seed=seed)
            vals.append((s.bias_V, ch, s.repeat, r["I_raw_nA"], r["err_nA"]))
    zero = [v for v in vals if v[0] == 0.0]
    out = {}

    def pooled(sel, note):
        I = np.array([v[3] for v in sel])
        e = np.array([v[4] for v in sel])
        mean = float(I.mean())
        stat = float(np.sqrt((e ** 2).sum()) / len(e))  # errors treated as independent
        spread = float(I.std(ddof=1)) if len(I) > 1 else 0.0
        return dict(I_offset_nA=mean, I_offset_err_nA=float(np.hypot(stat, spread)),
                    n_scans=len({(v[2]) for v in sel}), note=note + f"; stat {stat:.3g}, spread {spread:.3g}")

    out["zero_bias"] = pooled(zero, "mean of the 0 V surface currents (both repeats, both channels)")
    for ch in io.CHANNELS:
        out[f"zero_bias_{ch}"] = pooled([v for v in zero if v[1] == ch], f"0 V, {ch} only")
    for rep in sorted({v[2] for v in zero}):
        out[f"zero_bias_rep{rep}"] = pooled([v for v in zero if v[2] == rep], f"0 V, repeat {rep} only")
    hd = []
    for rep in sorted({v[2] for v in zero}):
        t = [v for v in zero if v[2] == rep and v[1] == "trace"][0]
        r = [v for v in zero if v[2] == rep and v[1] == "retrace"][0]
        hd.append(((t[3] - r[3]) / 2, np.hypot(t[4], r[4]) / 2))
    hd_v = float(np.mean([h[0] for h in hd]))
    hd_e = float(np.hypot(np.sqrt(sum(h[1] ** 2 for h in hd)) / len(hd),
                          np.std([h[0] for h in hd], ddof=1) if len(hd) > 1 else 0.0))
    out["trace_retrace_halfdiff"] = dict(I_offset_nA=hd_v, I_offset_err_nA=hd_e, n_scans=len(hd),
                                         note="(trace - retrace)/2 at 0 V: scan-direction-dependent part "
                                              "(capacitive pickup); not subtracted")
    fitv = [v for v in vals if v[0] != 0.0]
    V = np.array([v[0] for v in fitv])
    I = np.array([v[3] for v in fitv])
    E = np.array([v[4] for v in fitv])
    A = np.vstack([np.ones_like(V), V, V ** 2]).T
    w = 1.0 / E
    coef, *_ = np.linalg.lstsq(A * w[:, None], I * w, rcond=None)
    resid = (I - A @ coef) * w
    dof = max(1, len(I) - 3)
    chi2r = float((resid ** 2).sum() / dof)
    cov = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None])) * max(1.0, chi2r)
    out["smooth_fit"] = dict(I_offset_nA=float(coef[0]), I_offset_err_nA=float(np.sqrt(cov[0, 0])),
                             n_scans=len({(v[0], v[2]) for v in fitv}),
                             note=f"quadratic in V through 0 < |V| <= {SMOOTH_FIT_MAX_V} V (0 V excluded), "
                                  f"weighted, chi2/dof {chi2r:.3g} (errors scaled up when > 1)")
    zb = out["zero_bias"]
    others = [out[k]["I_offset_nA"] for k in out if k.startswith("zero_bias_")] + [out["smooth_fit"]["I_offset_nA"]]
    spread = max(abs(o - zb["I_offset_nA"]) for o in others)
    out["combined"] = dict(I_offset_nA=zb["I_offset_nA"], I_offset_err_nA=float(np.hypot(zb["I_offset_err_nA"], spread)),
                           n_scans=zb["n_scans"],
                           note=f"measured offset: zero_bias value; error = zero_bias error (+) largest deviation "
                                f"of the other estimates ({spread:.3g} nA)")
    out["adopted"] = dict(I_offset_nA=0.0, I_offset_err_nA=0.0, n_scans=0,
                          note="user decision 2026-12-16: no offset correction (measured value: zero_bias / combined rows)")
    return out


def load_offsets(path=None) -> dict:
    """dataset -> (I_offset_nA, I_offset_err_nA) of the ``adopted`` rows of offsets.csv."""
    path = Path(path) if path else OUT / "offsets.csv"
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["method"] == "adopted":
                out[int(r["dataset"])] = (float(r["I_offset_nA"]), float(r["I_offset_err_nA"]))
    return out


def load_surface_table(dataset, path=None) -> list[dict]:
    """Rows of results/audit/dataset{N}_surface.csv with numbers and booleans parsed."""
    path = Path(path) if path else OUT / f"dataset{dataset}_surface.csv"
    with open(path, newline="") as fh:
        return [{k: _parse(v) if k not in ("file", "channel") else v for k, v in r.items()}
                for r in csv.DictReader(fh)]


# --------------------------------------------------------------------------
# blob_fit in-process (cached) and the defect masks
# --------------------------------------------------------------------------

def _blob_fit():
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import blob_fit as bf
    return bf


def blob_tracks(dataset: int, *, refresh: bool = False, scans=None) -> list[dict]:
    """blob_fit tracks for a dataset, run in-process exactly as blob_fit.main() does, cached as JSON.

    Returns a list of {"tid", "hits": {acq_index: [x_nm, y_nm, significance]}}.
    """
    path = CACHE / f"blobfit_tracks_d{dataset}.json"
    if path.exists() and not refresh:
        raw = json.loads(path.read_text())
        return [{"tid": t["tid"], "hits": {int(k): v for k, v in t["hits"].items()}} for t in raw["tracks"]]
    bf = _blob_fit()
    scans = scans if scans is not None else io.load_dataset(dataset)
    d = io.dataset_dir(dataset)
    frames = [bf.Frame(Path(d / f"{s.file}.ibw"), s.file, s.acq_index, s.bias_V, s.fast_size_nm,
                       s.slow_size_nm, raw={ch: s.current_nA[ch] for ch in io.CHANNELS}) for s in scans]
    args = bf.parse_args([str(d)])
    f0 = frames[0]
    zoom = bf.is_zoom(f0, args.fwhm_for(f0))
    if args.k_sigma is None:
        args.k_sigma = 2.5 if zoom else 5.0
    if args.max_blobs is None:
        args.max_blobs = 1 if zoom else 4
    det = bf.preprocess(frames, args)
    tracks = bf.track_blobs(frames, det, args)
    out = [{"tid": t.tid, "hits": {int(i): [float(v) for v in h] for i, h in t.hits.items()}} for t in tracks]
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"dataset": dataset, "k_sigma": args.k_sigma, "max_blobs": args.max_blobs,
                                "fwhm_nm": args.fwhm_for(f0), "tracks": out}, indent=1))
    return [{"tid": t["tid"], "hits": t["hits"]} for t in out]


def track_position(track, acq_index) -> tuple[float, float]:
    """Linear interpolation of the detected centres in acquisition order (as blob_fit's Track)."""
    idx = np.array(sorted(track["hits"]))
    h = track["hits"]
    return (float(np.interp(acq_index, idx, [h[k][0] for k in idx])),
            float(np.interp(acq_index, idx, [h[k][1] for k in idx])))


def contrast_extent(scans, tracks, *, channel="trace", frac=EXTENT_FRAC, min_z=EXTENT_MIN_Z,
                    r_max_nm=40.0, bin_nm=1.0) -> dict:
    """Radius (nm) beyond which each track's same-sign contrast stays below ``frac`` of its centre value.

    Detection-only use of flattened images: per scan, lines are flattened (offset per line,
    blob_fit.flatten_lines) with 30 nm discs around every defect masked, then the radial mean
    around the track's interpolated centre is taken relative to the 32-42 nm annulus (the other
    defect excluded within 15 nm) and normalised by its centre bin. Only scans with a centre
    contrast of at least ``min_z`` row-sigma are used; the median over those scans is the
    profile. Returns {tid: {"extent_nm", "n_scans", "profile", "r_nm"}}.
    """
    bf = _blob_fit()
    X, Y = scans[0].coords_nm()
    edges = np.arange(0.0, r_max_nm + 1e-9, bin_nm)
    out = {}
    for t in tracks:
        profs = []
        for s in scans:
            img = s.current_nA[channel]
            cs = [track_position(u, s.acq_index) for u in tracks]
            m = np.zeros(img.shape, bool)
            for x, y in cs:
                m |= (X - x) ** 2 + (Y - y) ** 2 < 30.0 ** 2
            flat = bf.flatten_lines(img, m, order=0)
            x, y = track_position(t, s.acq_index)
            R = np.hypot(X - x, Y - y)
            other = np.zeros(img.shape, bool)
            for u, (x2, y2) in zip(tracks, cs):
                if u is not t:
                    other |= (X - x2) ** 2 + (Y - y2) ** 2 < 15.0 ** 2
            refsel = (R > 32) & (R < 42) & ~other
            if refsel.sum() < 500:
                continue
            ref = np.median(flat[refsel])
            sel0 = R < edges[1]
            v0 = flat[sel0] - ref
            nrow0 = len(np.unique(np.nonzero(sel0)[0]))
            z0 = v0.mean() / (v0.std() / np.sqrt(max(nrow0, 1)) + 1e-30)
            if abs(z0) < min_z:
                continue
            p = np.array([np.mean(flat[(R >= a) & (R < b) & ~other]) - ref if ((R >= a) & (R < b) & ~other).any()
                          else np.nan for a, b in zip(edges[:-1], edges[1:])])
            profs.append(p / p[0])
        if not profs:
            out[t["tid"]] = dict(extent_nm=float("nan"), n_scans=0, profile=[], r_nm=[])
            continue
        P = np.nanmedian(profs, axis=0)
        below = P < frac  # signed: opposite-sign values (streak steps, a ring) do not extend the halo
        # first radius from which the profile stays below frac out to r_max
        stay = np.array([below[i:].all() for i in range(len(P))])
        i0 = int(np.argmax(stay)) if stay.any() else len(P)
        out[t["tid"]] = dict(extent_nm=float(edges[i0]), n_scans=len(profs), profile=P.tolist(),
                             r_nm=(edges[:-1] + bin_nm / 2).tolist())
    return out


def extra_spots(scans, tracks, *, k_sigma=EXTRA_SPOT_K_SIGMA, groups=BIAS_GROUPS_V) -> list[dict]:
    """Two-polarity spot search (synthetic.common.flatten_and_detect) on bias-averaged images.

    Every detection is returned with its distance to the nearest track hit; ``extra`` is True
    when it is further than EXTRA_SPOT_MIN_DIST_NM from every hit of every track.
    """
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from synthetic import common as sc
    hits = np.array([h[:2] for t in tracks for h in t["hits"].values()]) if tracks else np.zeros((0, 2))
    out = []
    for lo, hi in groups:
        sel = [s for s in scans if lo - 1e-6 <= s.bias_V <= hi + 1e-6]
        if not sel:
            continue
        raw = np.mean([(s.current_nA["trace"] + s.current_nA["retrace"]) / 2 for s in sel], axis=0)
        img = sc.Image(name=f"D{sel[0].dataset}_{lo:+.1f}_{hi:+.1f}", source=f"D{sel[0].dataset}",
                       bias=(lo + hi) / 2, dx=sel[0].dx_nm, dy=sel[0].dy_nm, raw=raw)
        fw = sc.default_fwhm_nm(img)
        _, dets, _ = sc.flatten_and_detect(img, fw, k_sigma=k_sigma, max_spots=8)
        for d in dets:
            x, y = (d.c + 0.5) * img.dx, (d.r + 0.5) * img.dy
            dist = float(np.min(np.hypot(hits[:, 0] - x, hits[:, 1] - y))) if len(hits) else float("inf")
            out.append(dict(V_lo=lo, V_hi=hi, n_scans=len(sel), x_nm=x, y_nm=y, polarity=int(d.polarity),
                            snr=float(d.peak_snr), dist_to_track_nm=dist,
                            extra=bool(dist > EXTRA_SPOT_MIN_DIST_NM)))
    return out


def mask_spec(dataset: int, scans, *, refresh: bool = False) -> dict:
    """Per-dataset mask: discs around every blob_fit hit of every track (union over the sweep).

    Radius per track = max(R_FLOOR_NM, contrast extent + R_MARGIN_NM) for the 86 nm scans;
    the 10 nm scans use R_FLOOR_NM (their frame is too small to measure the extent).
    Extra spots found in bias-averaged images get EXTRA_SPOT_RADIUS_NM. Cached as JSON.
    """
    path = CACHE / f"mask_d{dataset}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    if scans is None:  # fresh checkout: no cache yet, build from the raw files
        scans = io.load_dataset(dataset)
    tracks = blob_tracks(dataset, scans=scans)
    zoom = min(scans[0].fast_size_nm, scans[0].slow_size_nm) < 20.0
    spec = dict(dataset=dataset, zoom=zoom, tracks=[], extra=[], discs=[])
    ext = {} if zoom else contrast_extent(scans, tracks)
    for t in tracks:
        e = ext.get(t["tid"], {}).get("extent_nm", float("nan"))
        r = R_FLOOR_NM if (zoom or not np.isfinite(e)) else max(R_FLOOR_NM, float(math.ceil(e + R_MARGIN_NM)))
        hits = np.array([h[:2] for h in t["hits"].values()])
        spec["tracks"].append(dict(tid=t["tid"], n_hits=len(t["hits"]), radius_nm=r, extent_nm=e,
                                   n_extent_scans=ext.get(t["tid"], {}).get("n_scans", 0),
                                   profile=ext.get(t["tid"], {}).get("profile", []),
                                   r_nm=ext.get(t["tid"], {}).get("r_nm", []),
                                   x_mean_nm=float(hits[:, 0].mean()), y_mean_nm=float(hits[:, 1].mean()),
                                   x_range_nm=[float(hits[:, 0].min()), float(hits[:, 0].max())],
                                   y_range_nm=[float(hits[:, 1].min()), float(hits[:, 1].max())],
                                   first_hit=min(t["hits"]), last_hit=max(t["hits"])))
        spec["discs"] += [[float(h[0]), float(h[1]), r] for h in t["hits"].values()]
    if not zoom:
        spec["extra"] = extra_spots(scans, tracks)
        for e in spec["extra"]:
            if e["extra"]:
                spec["discs"].append([e["x_nm"], e["y_nm"], EXTRA_SPOT_RADIUS_NM])
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=1))
    return spec


def mask_from_spec(scan, spec, scale: float = 1.0) -> np.ndarray:
    discs = spec["discs"]
    return defect_mask(scan, [d[:2] for d in discs], [d[2] * scale for d in discs])


# --------------------------------------------------------------------------
# Independent loader checks (raw igor2 reads)
# --------------------------------------------------------------------------

def raw_read(path):
    """wData as float64 [axis0, axis1, layer], the note and the layer labels, straight from igor2."""
    from igor2 import binarywave
    w = binarywave.load(str(path))["wave"]
    note = w["note"]
    note = (note.decode("latin1") if isinstance(note, bytes) else note).replace("\r", "\n")
    labels = [lab.decode("latin1") if isinstance(lab, bytes) else lab for lab in w["labels"][2]]
    return np.asarray(w["wData"], float), note, labels


def _note(note, key):
    m = re.search(rf"(?m)^{re.escape(key)}:\s*(.*?)\s*$", note)
    return m.group(1) if m else None


def _acf(a, axis, kmax):
    x = np.moveaxis(a, axis, -1)
    x = x - x.mean(axis=-1, keepdims=True)
    v = (x * x).mean()
    return np.array([(x[..., :-k] * x[..., k:]).mean() / v for k in range(1, kmax + 1)])


def axis_stats(A, *, kmax=8, smooth_px=8.0) -> dict:
    """Axis-order statistics of one image A (any axis order).

    A smooth surface (Gaussian, ``smooth_px``) is removed, then the residual is double-centred
    (every line mean along both axes removed, which takes out row streaks and any line-locked
    column pattern). ``q_ax{0,1}`` is the Ljung-Box-type sum n * sum_k rho_k^2 (k = 1..kmax) of
    the autocorrelation along that axis. The fast axis has strong pixel-to-pixel correlation
    (amplifier bandwidth: neighbouring fast-axis pixels are ~0.1 ms apart, neighbouring lines
    64 ms), so q is much larger along the fast axis at every bias. Also returned: lag-1..3
    autocorrelations along each axis, and the old test, ``var_line_means_ax{0,1}``: variance of
    the means taken along that axis (large along the fast axis when row streaks dominate).
    """
    A = np.asarray(A, float)
    res = A - ndimage.gaussian_filter(A, smooth_px)
    dc = res - res.mean(axis=0, keepdims=True) - res.mean(axis=1, keepdims=True) + res.mean()
    r0, r1 = _acf(dc, 0, kmax), _acf(dc, 1, kmax)
    n = A.shape[1]
    return dict(q_ax0=float(A.shape[1] * (r0 ** 2).sum()), q_ax1=float(A.shape[0] * (r1 ** 2).sum()),
                acf_ax0=r0[:3].tolist(), acf_ax1=r1[:3].tolist(),
                var_line_means_ax0=float(res.mean(axis=0).var()), var_line_means_ax1=float(res.mean(axis=1).var()),
                n=n)


def fast_axis_ratio(img_row_col) -> float:
    """q(fast) / q(slow) for an image stored [row = slow, col = fast]; > 1 means the order is right."""
    s = axis_stats(img_row_col)
    return s["q_ax1"] / s["q_ax0"]


def _orient_prep(A_fast_slow):
    """Detection-only preprocessing for the down/up orientation test: line offsets removed, smoothed."""
    B = A_fast_slow - np.median(A_fast_slow, axis=0, keepdims=True)  # one offset per line (fast axis = axis 0)
    B = B - np.median(B, axis=1, keepdims=True)  # line-locked column pattern: it survives a slow-axis flip
    B = ndimage.gaussian_filter(B, 2.0)
    return B[8:-8, 8:-8]


def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def loader_checks(dataset: int, scans=None) -> list[dict]:
    """Independent checks from raw igor2 reads, one row per file.

    Columns: file, file_number, bias_note_V, bias_V (0.1 V grid), scan_down, labels_ok,
    sizes, q_fast (raw axis 0), q_slow (raw axis 1), fast_ratio, var-of-line-means ratio,
    acf1 along each axis (trace), max |I| (both channels), pair orientation correlations
    (unflipped and flipped along the slow axis, for the second scan of each pair), and whether
    io.load_dataset agrees (bias, repeat, array equal to raw transposed).
    """
    paths = sorted(io.dataset_dir(dataset).glob("*.ibw"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    scans = scans if scans is not None else io.load_dataset(dataset)
    by_file = {s.file: s for s in scans}
    rows, prev = [], None
    for p in paths:
        data, note, labels = raw_read(p)
        sv = float(_note(note, "SurfaceVoltage"))
        r = dict(dataset=dataset, file=p.stem, file_number=int(re.findall(r"\d+", p.stem)[-1]),
                 bias_note_V=sv, bias_V=round(sv / 0.1) * 0.1 + 0.0,
                 scan_down=int(float(_note(note, "ScanDown"))),
                 labels_ok=(labels[7] == "CurrentTrace" and labels[8] == "CurrentRetrace"),
                 shape="x".join(map(str, data.shape)),
                 fast_nm=float(_note(note, "FastScanSize")) * 1e9, slow_nm=float(_note(note, "SlowScanSize")) * 1e9,
                 points=int(float(_note(note, "ScanPoints"))), lines=int(float(_note(note, "ScanLines"))))
        if abs(r["bias_V"]) < 1e-9:
            r["bias_V"] = 0.0
        st = {}
        for ch, layer in io.CHANNEL_LAYERS.items():
            st[ch] = axis_stats(data[:, :, layer] * 1e9)
        r["q_fast_trace"], r["q_slow_trace"] = st["trace"]["q_ax0"], st["trace"]["q_ax1"]
        r["fast_ratio_trace"] = r["q_fast_trace"] / r["q_slow_trace"]
        r["fast_ratio_retrace"] = st["retrace"]["q_ax0"] / st["retrace"]["q_ax1"]
        r["acf1_fast"], r["acf1_slow"] = st["trace"]["acf_ax0"][0], st["trace"]["acf_ax1"][0]
        r["acf2_fast"], r["acf3_fast"] = st["trace"]["acf_ax0"][1], st["trace"]["acf_ax0"][2]
        # old test: variance of means of each line (mean over fast axis = per line) / per column
        r["linevar_ratio_trace"] = st["trace"]["var_line_means_ax0"] / st["trace"]["var_line_means_ax1"]
        cur = data[:, :, 6:8] * 1e9
        r["max_abs_I_nA"] = float(np.abs(cur).max())
        r["n_px_at_max"] = int((np.abs(cur) >= 0.999 * r["max_abs_I_nA"]).sum())
        r["n_px_clipped"] = int((np.abs(cur) >= io.CLIP_NA - io.CLIP_TOL_NA).sum())
        # orientation: correlate with the previous file when it is the first scan of the same bias
        r["corr_unflipped"] = r["corr_flipped"] = r["colpattern_corr"] = float("nan")
        img = _orient_prep(data[:, :, 6] * 1e9)
        A6 = data[:, :, 6] * 1e9
        res6 = A6 - ndimage.gaussian_filter(A6, 8.0)
        col = res6.mean(axis=1)[8:-8]  # mean over lines at each fast-axis position: the column pattern
        r["colpattern_std_nA"] = float(col.std())
        if prev is not None and abs(prev["bias_V"] - r["bias_V"]) < 1e-6:
            r["corr_unflipped"] = _corr(prev["_img"], img)
            r["corr_flipped"] = _corr(prev["_img"], _orient_prep((data[:, :, 6] * 1e9)[:, ::-1]))
            r["colpattern_corr"] = _corr(prev["_col"], col)
        s = by_file.get(p.stem)
        r["io_ok"] = bool(s is not None and abs(s.bias_V - r["bias_V"]) < 1e-9 and s.scan_down == bool(r["scan_down"])
                          and np.array_equal(s.current_nA["trace"], data[:, :, 6].T * 1e9)
                          and np.array_equal(s.current_nA["retrace"], data[:, :, 7].T * 1e9))
        r["io_repeat"] = s.repeat if s is not None else -1
        r["_img"], r["_col"] = img, col
        rows.append(r)
        prev = r
    # bias vs file order, independent of io.assign_steps
    groups = []
    for r in rows:
        if groups and abs(groups[-1][-1]["bias_V"] - r["bias_V"]) < 1e-6:
            groups[-1].append(r)
        else:
            groups.append([r])
    sign = io.SWEEP_SIGN[dataset]
    for k, g in enumerate(groups):
        step_ok = k == 0 or abs((g[0]["bias_V"] - groups[k - 1][0]["bias_V"]) * sign - 0.1) < 1e-6
        downs = [x["scan_down"] for x in g]
        pair_ok = downs == [1, 0] or (len(g) == 1 and k in (0, len(groups) - 1))
        for x in g:
            x["step_index"] = k
            x["order_ok"] = bool(step_ok and pair_ok)
    for r in rows:
        r.pop("_img"); r.pop("_col")
    return rows


LOADER_FIELDS = ["dataset", "file", "file_number", "bias_note_V", "bias_V", "step_index", "scan_down", "io_repeat",
                 "order_ok", "io_ok", "labels_ok", "shape", "points", "lines", "fast_nm", "slow_nm",
                 "q_fast_trace", "q_slow_trace", "fast_ratio_trace", "fast_ratio_retrace", "linevar_ratio_trace",
                 "acf1_fast", "acf2_fast", "acf3_fast", "acf1_slow", "max_abs_I_nA", "n_px_at_max", "n_px_clipped",
                 "corr_unflipped", "corr_flipped", "colpattern_corr", "colpattern_std_nA"]


# --------------------------------------------------------------------------
# The surface table
# --------------------------------------------------------------------------

def surface_rows(scans, mask, offset, *, n_boot=N_BOOT, seed=0) -> list[dict]:
    """Contract rows (one per scan and channel) for one dataset.

    ``offset`` is (I_offset_nA, I_offset_err_nA), the adopted value. When the mask leaves no
    valid surface (the 10 nm scans), I_surface_* are NaN and the noise columns are computed over
    the whole frame (they then include the defect's own structure).
    """
    off, off_err = offset
    rows = []
    for s in scans:
        res = {}
        for ch in io.CHANNELS:
            r = surface_current(s, ch, mask, n_boot=n_boot, seed=seed)
            img = s.current_nA[ch]
            clip = s.clipped(ch)
            valid = (r["n_px"] >= MIN_SURFACE_PX and r["n_rows"] >= MIN_SURFACE_ROWS
                     and r["clipped_frac"] <= MAX_CLIPPED_FRAC)
            noise = r if r["n_px"] > 0 else surface_current(s, ch, None, n_boot=2, seed=seed)
            I_s = r["I_raw_nA"] if valid else float("nan")
            e_s = r["err_nA"] if valid else float("nan")
            res[ch] = dict(dataset=s.dataset, file=s.file, acq_index=s.acq_index, step_index=s.step_index,
                           repeat=s.repeat, has_repeat=s.has_repeat, scan_down=s.scan_down, channel=ch,
                           bias_V=s.bias_V, I_frame_raw_nA=float(img[~clip].mean()) if (~clip).any() else float("nan"),
                           I_surface_raw_nA=I_s, I_surface_nA=I_s - off, I_surface_err_nA=e_s,
                           I_surface_err_tot_nA=float(np.hypot(e_s, off_err)),
                           noise_px_nA=noise["noise_px_nA"], noise_row_nA=noise["noise_row_nA"],
                           clipped_frac=float(clip.mean()), clipped_frac_surface=r["clipped_frac"],
                           n_surface_px=r["n_px"], n_surface_rows=r["n_rows"], surface_valid=bool(valid),
                           _row_lag1=noise["row_lag1"])
        d = res["trace"]["I_surface_raw_nA"] - res["retrace"]["I_surface_raw_nA"]
        for ch in io.CHANNELS:
            res[ch]["trace_minus_retrace_nA"] = d
            rows.append(res[ch])
    return rows


def fit_noise_model(absI, sigma) -> tuple[float, float]:
    """sigma = a + b * |I| with a, b >= 0: robust (soft-L1) least squares on log(sigma)."""
    from scipy.optimize import least_squares
    absI, sigma = np.asarray(absI, float), np.asarray(sigma, float)
    ok = np.isfinite(absI) & np.isfinite(sigma) & (sigma > 0)
    x, y = absI[ok], np.log(sigma[ok])
    a0 = float(np.exp(np.percentile(y, 10)))
    fun = lambda p: np.log(np.exp(p[0]) + np.exp(p[1]) * x) - y
    r = least_squares(fun, [np.log(a0), np.log(0.05)], loss="soft_l1", f_scale=0.3)
    return float(np.exp(r.x[0])), float(np.exp(r.x[1]))


# --------------------------------------------------------------------------
# Gate and summaries
# --------------------------------------------------------------------------

def _pick(rows, V, ch=None, rep=None):
    return [r for r in rows if abs(r["bias_V"] - V) < 1e-6 and (ch is None or r["channel"] == ch)
            and (rep is None or r["repeat"] == rep)]


def gate_numbers(rows, measured_offset) -> dict:
    """Per-dataset Gate numbers. measured_offset = (zero_bias value, combined error), for the *_corr columns and (b)."""
    off, off_err = measured_offset
    out = dict(points=[], a=[], b=[])
    for V in GATE_BIASES_V:
        for ch in io.CHANNELS:
            sel = _pick(rows, V, ch)
            by_rep = {r["repeat"]: r for r in sel}
            rdiff = (by_rep[0]["I_surface_nA"] - by_rep[1]["I_surface_nA"]) if (0 in by_rep and 1 in by_rep) else float("nan")
            for rep, r in sorted(by_rep.items()):
                I, e = r["I_surface_nA"], r["I_surface_err_tot_nA"]
                noise = max(e, abs(rdiff)) if np.isfinite(rdiff) else e
                Ic = r["I_surface_raw_nA"] - off
                ec = float(np.hypot(r["I_surface_err_nA"], off_err))
                noise_c = max(ec, abs(rdiff)) if np.isfinite(rdiff) else ec
                out["points"].append(dict(V=V, ch=ch, rep=rep, I=I, err_tot=e, z=I / e if e > 0 else float("nan"),
                                          rep_diff=rdiff, tr_diff=r["trace_minus_retrace_nA"], noise=noise,
                                          ratio=-I / noise, I_corr=Ic, err_corr=ec, z_corr=Ic / ec, noise_corr=noise_c,
                                          ratio_corr=-Ic / noise_c,
                                          valid=r["surface_valid"]))
    for p in out["points"]:
        if p["V"] < 0:
            out["a"].append(p)
        if abs(p["V"]) == 1.0:
            out["b"].append(dict(V=p["V"], ch=p["ch"], rep=p["rep"], frac=abs(off) / abs(p["I"]) if p["I"] else float("inf"),
                                 frac_hi=(abs(off) + off_err) / abs(p["I"]) if p["I"] else float("inf")))
    va = [p for p in out["a"] if p["valid"]]
    out["cond_a"] = bool(va) and all(p["ratio"] > Z_CLEAR for p in va)
    out["cond_a_corr"] = bool(va) and all(p["ratio_corr"] > Z_CLEAR for p in va)
    out["cond_b"] = any(b["frac"] > OFFSET_FRAC for b in out["b"])
    return out


def per_bias_table(rows, biases=TABLE_BIASES_V, ch="trace") -> list[str]:
    lines = ["| bias_V | rep 0: I_surface_nA ± err_tot | rep 1: I_surface_nA ± err_tot | rep0 - rep1 (nA) |",
             "|---:|---:|---:|---:|"]
    for V in biases:
        sel = {r["repeat"]: r for r in _pick(rows, V, ch)}
        cells = []
        for rep in (0, 1):
            r = sel.get(rep)
            cells.append("n/a" if r is None or not r["surface_valid"] else
                         f"{r['I_surface_nA']:+.5f} ± {r['I_surface_err_tot_nA']:.5f}")
        d = (sel[0]["I_surface_nA"] - sel[1]["I_surface_nA"]) if (0 in sel and 1 in sel and sel[0]["surface_valid"]) else float("nan")
        lines.append(f"| {V:+.1f} | {cells[0]} | {cells[1]} | {'n/a' if not np.isfinite(d) else f'{d:+.5f}'} |")
    return lines


def frame_table(rows, biases=TABLE_BIASES_V, ch="trace") -> list[str]:
    lines = ["| bias_V | rep 0: I_frame_raw_nA | rep 1: I_frame_raw_nA |", "|---:|---:|---:|"]
    for V in biases:
        sel = {r["repeat"]: r for r in _pick(rows, V, ch)}
        lines.append(f"| {V:+.1f} | " + " | ".join(f"{sel[k]['I_frame_raw_nA']:+.5f}" if k in sel else "n/a" for k in (0, 1)) + " |")
    return lines


def write_gate_summary(path, gates, offsets, all_rows):
    L = ["# Gate summary (auditor, numbers only)", "",
         "Generated by `python -m defect_iv.audit`. Currents are signed, in nA, from raw pixels outside the defect "
         "masks, mean of unclipped pixels; errors are row-bootstrap standard errors (2000 resamples, seed 0).",
         "",
         "**Offset: not corrected.** By the user's decision (docs/contract.md, 2026-12-16) the `adopted` offset is "
         "0 ± 0, so `I_surface_nA` = raw and `err_tot` = row-bootstrap error (columns `I_surface_nA`, `err_tot_nA`, `z`). "
         "The `*_corr` columns subtract the measured `zero_bias` offset; `err_tot_corr` adds in quadrature the "
         "`combined` offset error (the zero_bias error plus the largest deviation of the other estimates). "
         "Condition (b) always uses the measured zero_bias offset.", "",
         f"Gate (a): at -1 V and -2 V, `I_surface_nA` < 0 and |I| / noise > {Z_CLEAR:g}, where noise = "
         "max(err_tot, |rep0 - rep1|), required for every channel and repeat with a valid surface.",
         f"Gate (b): |measured offset| > {OFFSET_FRAC:.0%} of |I_surface_nA| at -1 V or +1 V (any channel/repeat).", ""]
    for d in sorted(gates):
        g = gates[d]
        o = offsets[d]
        L += [f"## Dataset {d}", "",
              f"- measured offset (`combined`): {o['combined']['I_offset_nA']:+.5f} ± {o['combined']['I_offset_err_nA']:.5f} nA; "
              f"`zero_bias`: {o['zero_bias']['I_offset_nA']:+.5f} ± {o['zero_bias']['I_offset_err_nA']:.5f} nA; "
              f"`smooth_fit`: {o['smooth_fit']['I_offset_nA']:+.5f} ± {o['smooth_fit']['I_offset_err_nA']:.5f} nA",
              f"- adopted offset: {o['adopted']['I_offset_nA']:+.5f} ± {o['adopted']['I_offset_err_nA']:.5f} nA", ""]
        if not any(p["valid"] for p in g["points"]):
            L += ["No valid surface reference (10 nm scan; every pixel lies within the defect mask). Frame means "
                  "(`I_frame_raw_nA`, which include the defect) for reference:", ""]
            L += frame_table(all_rows[d], GATE_BIASES_V, "trace") + [""]
            L += [f"- Gate (a): not evaluated (no valid surface)",
                  f"- Gate (b): not evaluated (no valid surface)", ""]
            continue
        L += ["| bias_V | channel | repeat | I_surface_nA | err_tot_nA | z = I/err_tot | rep0 - rep1 (nA) | "
              "trace - retrace (nA) | noise (nA) | -I/noise | I_corr (nA) | err_tot_corr (nA) | z_corr | -I_corr/noise_corr |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for p in g["points"]:
            f = lambda v, s="+.5f": "n/a" if not np.isfinite(v) else format(v, s)
            L.append(f"| {p['V']:+.1f} | {p['ch']} | {p['rep']} | {f(p['I'])} | {f(p['err_tot'], '.5f')} | {f(p['z'], '+.1f')} | "
                     f"{f(p['rep_diff'])} | {f(p['tr_diff'])} | {f(p['noise'], '.5f')} | {f(p['ratio'], '+.1f')} | "
                     f"{f(p['I_corr'])} | {f(p['err_corr'], '.5f')} | {f(p['z_corr'], '+.1f')} | {f(p['ratio_corr'], '+.1f')} |")
        L += ["", "| bias_V | channel | repeat | abs(offset)/abs(I_surface) | (abs(offset)+err)/abs(I_surface) |", "|---:|---|---:|---:|---:|"]
        for b in g["b"]:
            L.append(f"| {b['V']:+.1f} | {b['ch']} | {b['rep']} | {b['frac']:.3f} | {b['frac_hi']:.3f} |")
        amin = min(p["ratio"] for p in g["a"] if p["valid"])
        amin_c = min(p["ratio_corr"] for p in g["a"] if p["valid"])
        L += ["", f"- Gate (a) surface current at -1 V and -2 V clearly negative: **{g['cond_a']}** "
                  f"(smallest -I/noise = {amin:+.1f}); with the measured offset subtracted: **{g['cond_a_corr']}** "
                  f"(smallest = {amin_c:+.1f})",
              f"- Gate (b) |offset| > 10% of |I_surface| at ±1 V: **{g['cond_b']}** "
              f"(largest ratio = {max(b['frac'] for b in g['b']):.3f}, at "
              f"{max(g['b'], key=lambda b: b['frac'])['V']:+.1f} V)", ""]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

MARKERS = {("trace", 0): ("o", "C0"), ("trace", 1): ("s", "C1"), ("retrace", 0): ("^", "C2"), ("retrace", 1): ("v", "C3")}


def fig_surface_iv(rows, d, path, offset_measured=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5.5))
    valid = any(r["surface_valid"] for r in rows)
    key = "I_surface_nA" if valid else "I_frame_raw_nA"
    dx = {("trace", 0): -0.012, ("trace", 1): -0.004, ("retrace", 0): 0.004, ("retrace", 1): 0.012}
    for (ch, rep), (mk, col) in MARKERS.items():
        sel = [r for r in rows if r["channel"] == ch and r["repeat"] == rep]
        if not sel:
            continue
        V = np.array([r["bias_V"] for r in sel]) + dx[(ch, rep)]
        I = np.array([r[key] for r in sel])
        e = np.array([r["I_surface_err_tot_nA"] for r in sel]) if valid else None
        ax.errorbar(V, I, yerr=e, fmt=mk, color=col, ms=4, lw=0.8, capsize=1.5, mfc=col if valid else "none",
                    label=f"{ch}, repeat {rep} ({'down' if rep == 0 else 'up'} scan)")
    if offset_measured is not None:
        ax.axhline(offset_measured, color="k", ls=":", lw=1,
                   label=f"measured 0 V offset {offset_measured:+.4f} nA (not subtracted)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_yscale("symlog", linthresh=0.01, linscale=1.0)
    ax.set_xlabel("bias_V (SurfaceVoltage)")
    if valid:
        ax.set_ylabel("I_surface_nA (signed, raw = not offset-corrected)")
        ax.set_title(f"Dataset {d}: surface current (defect masks excluded), error bars = row bootstrap SE")
    else:
        ax.set_ylabel("I_frame_raw_nA (signed, whole frame)")
        ax.set_title(f"Dataset {d}: FRAME mean (includes the defect; no valid surface reference)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_noise(all_rows, models, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    for i, d in enumerate(sorted(all_rows)):
        rows = all_rows[d]
        col = f"C{i}"
        for j, kind in enumerate(("px", "row")):
            for ch, mk in (("trace", "o"), ("retrace", "x")):
                sel = [r for r in rows if r["channel"] == ch]
                ax[0, j].plot([r["bias_V"] for r in sel], [r[f"noise_{kind}_nA"] for r in sel], mk, color=col, ms=3,
                              label=f"D{d} {ch}" + ("" if sel[0]["surface_valid"] else " (whole frame)"))
                absI = [abs(r["I_surface_nA"] if r["surface_valid"] else r["I_frame_raw_nA"]) for r in sel]
                ax[1, j].plot(absI, [r[f"noise_{kind}_nA"] for r in sel], mk, color=col, ms=3)
            a, b = models[(d, kind)]
            xx = np.logspace(-3.5, 1.2, 100)
            ax[1, j].plot(xx, a + b * xx, "-", color=col, lw=1, label=f"D{d}: {a:.3g} nA + {b:.3g}·|I|")
    for j, kind in enumerate(("px", "row")):
        ax[0, j].set_yscale("log"); ax[0, j].set_xlabel("bias_V"); ax[0, j].set_ylabel(f"noise_{kind}_nA")
        ax[0, j].set_title({"px": "pixel noise within a line (robust std after row median)",
                            "row": "row-to-row streak amplitude (std of row means)"}[kind], fontsize=10)
        ax[1, j].set_xscale("log"); ax[1, j].set_yscale("log")
        ax[1, j].set_xlabel("|I_surface_nA| (D3/D4: |I_frame_raw_nA|)"); ax[1, j].set_ylabel(f"noise_{kind}_nA")
        ax[1, j].legend(fontsize=7); ax[0, j].grid(alpha=0.3, which="both"); ax[1, j].grid(alpha=0.3, which="both")
    ax[0, 0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_offsets(offsets, zero_rows, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    methods = ["zero_bias", "zero_bias_trace", "zero_bias_retrace", "zero_bias_rep0", "zero_bias_rep1", "smooth_fit", "combined"]
    for i, d in enumerate(sorted(offsets)):
        for j, m in enumerate(methods):
            o = offsets[d][m]
            ax.errorbar(i + (j - 3) * 0.1, o["I_offset_nA"], yerr=o["I_offset_err_nA"], fmt="o", color=f"C{j}", ms=4,
                        capsize=2, label=m if i == 0 else None)
        for r in zero_rows[d]:
            mk = {("trace", 0): "+", ("trace", 1): "x", ("retrace", 0): "1", ("retrace", 1): "2"}[(r["channel"], r["repeat"])]
            ax.plot(i + 0.45, r["I_surface_raw_nA"] if r["surface_valid"] else r["I_frame_raw_nA"], mk, color="k", ms=6)
    ax.plot([], [], "+", color="k", label="single 0 V scans (+ x: trace rep0/1; 1 2: retrace rep0/1)")
    ax.set_xticks(range(len(offsets)), [f"Dataset {d}" for d in sorted(offsets)])
    ax.set_ylabel("I_offset_nA (signed)")
    ax.set_title("Zero-current offset estimates (adopted = 0: currents are not offset-corrected)")
    ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def fig_mask(scan, mask, spec, path):
    import matplotlib.pyplot as plt
    img = scan.current_nA["trace"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    ext = [0, scan.fast_size_nm, 0, scan.slow_size_nm]
    lo, hi = np.percentile(img, [1, 99])
    for a, data, title in ((ax[0], img, "raw current"),
                           (ax[1], img - np.median(img, axis=1, keepdims=True), "raw minus row median (display only)")):
        lo, hi = np.percentile(data, [1, 99])
        im = a.imshow(data, origin="lower", extent=ext, cmap="gray", vmin=lo, vmax=hi)
        a.contour(*scan.coords_nm(), mask.astype(float), levels=[0.5], colors="r", linewidths=1)
        a.imshow(np.ma.masked_where(~mask, mask), origin="lower", extent=ext, cmap="autumn", alpha=0.25)
        for t in spec["tracks"]:
            a.plot(t["x_mean_nm"], t["y_mean_nm"], "c+", ms=10)
            a.text(t["x_mean_nm"], t["y_mean_nm"] + 1.5, f"track {t['tid']} r={t['radius_nm']:g} nm", color="c", fontsize=8)
        a.set_xlabel("x_nm (fast)"); a.set_ylabel("y_nm (slow)")
        a.set_title(f"D{scan.dataset} {scan.file} {scan.bias_V:+.1f} V trace: {title}", fontsize=9)
        fig.colorbar(im, ax=a, label="I_nA")
    fig.suptitle(f"Surface mask (red, shaded = excluded): union of discs over the whole sweep; "
                 f"{(~mask).mean():.1%} of pixels left", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def fig_axis(loader_rows, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, d in enumerate(sorted({r["dataset"] for r in loader_rows})):
        sel = [r for r in loader_rows if r["dataset"] == d]
        ax[0].plot([r["bias_V"] for r in sel], [r["fast_ratio_trace"] for r in sel], "o", color=f"C{i}", ms=3, label=f"D{d} trace")
        ax[0].plot([r["bias_V"] for r in sel], [r["fast_ratio_retrace"] for r in sel], "x", color=f"C{i}", ms=3)
        ax[1].plot([r["bias_V"] for r in sel], [r["linevar_ratio_trace"] for r in sel], "o", color=f"C{i}", ms=3, label=f"D{d}")
    for a in ax:
        a.set_yscale("log"); a.axhline(1, color="k", lw=0.8); a.set_xlabel("bias_V"); a.grid(alpha=0.3, which="both"); a.legend(fontsize=8)
    ax[0].set_ylabel("q(raw axis 0) / q(raw axis 1)")
    ax[0].set_title("New test: multi-lag autocorrelation of double-centred residual\n(> 1: raw axis 0 is the fast axis)", fontsize=9)
    ax[1].set_ylabel("var(line means along raw axis 0) / var(along axis 1)")
    ax[1].set_title("Old test: variance of line means (flips below 1 at low signal)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description="Data audit of the C-AFM bias sweeps")
    p.add_argument("--datasets", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--refresh", action="store_true", help="rerun blob_fit and the mask construction")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    OUT.mkdir(parents=True, exist_ok=True)

    all_rows, offsets, zero_rows, specs, masks, loader, scans_by = {}, {}, {}, {}, {}, [], {}
    summary = ["# Audit summary (generated by `python -m defect_iv.audit`)", ""]
    sens_lines, block_lines, lag_lines = [], [], []
    for d in a.datasets:
        print(f"Dataset {d}: loading", flush=True)
        scans = io.load_dataset(d)
        scans_by[d] = scans
        if a.refresh:
            blob_tracks(d, refresh=True, scans=scans)
        spec = mask_spec(d, scans, refresh=a.refresh)
        specs[d] = spec
        mask = mask_from_spec(scans[0], spec)
        masks[d] = mask
        print(f"  loader checks", flush=True)
        loader += loader_checks(d, scans)
        print(f"  offsets", flush=True)
        offsets[d] = estimate_offset(scans, None if spec["zoom"] else mask, n_boot=a.n_boot, seed=a.seed)
        adopted = (offsets[d]["adopted"]["I_offset_nA"], offsets[d]["adopted"]["I_offset_err_nA"])
        print(f"  surface table", flush=True)
        rows = surface_rows(scans, mask, adopted, n_boot=a.n_boot, seed=a.seed)
        all_rows[d] = rows
        write_csv(rows, OUT / f"dataset{d}_surface.csv", SURFACE_FIELDS)
        zero_rows[d] = [r for r in rows if r["bias_V"] == 0.0]
        if not spec["zoom"]:
            # mask-radius sensitivity and block-bootstrap inflation at the Gate biases (trace)
            for V in GATE_BIASES_V:
                for s in [s for s in scans if abs(s.bias_V - V) < 1e-6]:
                    vals = []
                    for sc_ in (0.67, 1.0, 1.33):
                        m = mask_from_spec(s, spec, sc_)
                        vals.append(surface_current(s, "trace", m, n_boot=200, seed=a.seed)["I_raw_nA"])
                    sens_lines.append(f"| {d} | {V:+.1f} | {s.repeat} | {vals[0]:+.5f} | {vals[1]:+.5f} | {vals[2]:+.5f} | "
                                      f"{(max(vals) - min(vals)) / 2:.5f} |")
                    ses = [surface_current(s, "trace", mask, n_boot=a.n_boot, seed=a.seed, block=b)["err_nA"] for b in (1, 4, 16, 32)]
                    block_lines.append(f"| {d} | {V:+.1f} | {s.repeat} | {ses[0]:.5f} | {ses[1] / ses[0]:.2f} | "
                                       f"{ses[2] / ses[0]:.2f} | {ses[3] / ses[0]:.2f} |")
    write_csv(loader, OUT / "loader_checks.csv", LOADER_FIELDS)
    off_rows = [dict(dataset=d, method=m, **v) for d in offsets for m, v in offsets[d].items()]
    write_csv(off_rows, OUT / "offsets.csv", OFFSET_FIELDS)

    # noise model
    models, noise_rows = {}, []
    sel_kind = {"px": lambda V: True, "row": lambda V: True, "px_negV": lambda V: V < 0, "px_posV": lambda V: V > 0,
                "row_negV": lambda V: V < 0, "row_posV": lambda V: V > 0}
    for d, rows in all_rows.items():
        for kind in sel_kind:
            rr = [r for r in rows if sel_kind[kind](r["bias_V"])]
            absI = [abs(r["I_surface_nA"] if r["surface_valid"] else r["I_frame_raw_nA"]) for r in rr]
            sig = [r["noise_%s_nA" % kind.split("_")[0]] for r in rr]
            models[(d, kind)] = fit_noise_model(absI, sig)
            noise_rows.append(dict(dataset=d, kind=kind, a_nA=models[(d, kind)][0], b_frac=models[(d, kind)][1]))
            pred = models[(d, kind)][0] + models[(d, kind)][1] * np.array(absI)
            rel = np.abs(np.array(sig) / pred - 1)
            lag_lines.append(f"| {d} | {kind} | {models[(d, kind)][0]:.4g} | {models[(d, kind)][1]:.4g} | "
                             f"{np.nanmedian(rel):.2f} | {np.nanmax(rel):.2f} |")
    write_csv(noise_rows, OUT / "noise_model.csv", NOISE_FIELDS)

    gates = {d: gate_numbers(all_rows[d], (offsets[d]["zero_bias"]["I_offset_nA"], offsets[d]["combined"]["I_offset_err_nA"]))
             for d in all_rows}
    write_gate_summary(OUT / "gate_summary.md", gates, offsets, all_rows)

    # ---------- audit_summary.md (every number quoted in docs/notes_audit.md comes from here)
    S = summary
    S += ["## Loader checks (raw igor2 reads, independent of defect_iv.io)", ""]
    for d in a.datasets:
        L = [r for r in loader if r["dataset"] == d]
        zs = [r for r in L if r["bias_V"] == 0.0]
        orient = [r for r in L if np.isfinite(r["corr_unflipped"])]
        amb = [r for r in orient if not (r["corr_unflipped"] > 0.3 and r["corr_unflipped"] - r["corr_flipped"] > 0.2)]
        amb_b = sorted({round(r["bias_V"], 1) for r in amb})
        line_wrong = sorted({round(r["bias_V"], 1) for r in L if r["linevar_ratio_trace"] < 1})
        S += [f"### Dataset {d}",
              f"- files {L[0]['file']}..{L[-1]['file']} ({len(L)}), all labels ok: {all(r['labels_ok'] for r in L)}, "
              f"shape {set(r['shape'] for r in L)}, ScanPoints x ScanLines {set((r['points'], r['lines']) for r in L)}, "
              f"Fast/Slow size {set((round(r['fast_nm'], 3), round(r['slow_nm'], 3)) for r in L)} nm",
              f"- bias order and down/up pairing ok (independent grouping): {all(r['order_ok'] for r in L)}; "
              f"io.load_dataset agrees (bias, ScanDown, arrays == raw.T*1e9): {all(r['io_ok'] for r in L)}",
              f"- bias first/last: {L[0]['bias_V']:+.1f} / {L[-1]['bias_V']:+.1f} V; steps: {L[-1]['step_index'] + 1}; "
              f"single-scan steps: {[(r['file'], r['bias_V'], r['scan_down']) for r in L if sum(1 for x in L if x['step_index'] == r['step_index']) == 1]}",
              f"- '0 V' SurfaceVoltage note values: {sorted({repr(r['bias_note_V']) for r in zs})}",
              f"- axis test q(raw axis0)/q(raw axis1), all files and both channels: min "
              f"{min(min(r['fast_ratio_trace'], r['fast_ratio_retrace']) for r in L):.3g} "
              f"(at {min(L, key=lambda r: min(r['fast_ratio_trace'], r['fast_ratio_retrace']))['bias_V']:+.1f} V), "
              f"median {np.median([r['fast_ratio_trace'] for r in L]):.3g}; count < 1: "
              f"{sum(1 for r in L if min(r['fast_ratio_trace'], r['fast_ratio_retrace']) < 1)}",
              f"- old line-means test points the wrong way (ratio < 1) at {len(line_wrong)} biases: "
              f"{line_wrong if len(line_wrong) < 45 else 'many'}",
              f"- lag-1 autocorrelation of the residual at 0 V (trace): fast axis "
              f"{np.mean([r['acf1_fast'] for r in zs]):+.3f} (lag 2 {np.mean([r['acf2_fast'] for r in zs]):+.3f}, "
              f"lag 3 {np.mean([r['acf3_fast'] for r in zs]):+.3f}), slow axis {np.mean([r['acf1_slow'] for r in zs]):+.3f}",
              f"- down/up orientation: corr(unflipped) - corr(flipped) median "
              f"{np.median([r['corr_unflipped'] - r['corr_flipped'] for r in orient]):+.3f}, "
              f"flipped better at {sum(1 for r in orient if r['corr_flipped'] > r['corr_unflipped'])} of {len(orient)} pairs; "
              f"ambiguous (corr_unflipped <= 0.3 or difference <= 0.2) at biases: {amb_b}",
              f"- line-locked column pattern (mean over lines at each fast position, smooth removed): std median "
              f"{np.median([r['colpattern_std_nA'] for r in L]) * 1e3:.3f} pA; correlation between the two scans of a "
              f"pair, median {np.nanmedian([r['colpattern_corr'] for r in orient]):+.3f} (for |V| <= 0.5 V: "
              f"{np.nanmedian([r['colpattern_corr'] for r in orient if abs(r['bias_V']) <= 0.5]):+.3f})",
              f"- max |I| (both channels, all files): {max(r['max_abs_I_nA'] for r in L):.4f} nA in "
              f"{max(L, key=lambda r: r['max_abs_I_nA'])['file']} ({max(L, key=lambda r: r['max_abs_I_nA'])['bias_V']:+.1f} V); "
              f"pixels with |I| >= {io.CLIP_NA - io.CLIP_TOL_NA} nA: {sum(r['n_px_clipped'] for r in L)}; "
              f"pixels within 0.1% of the file maximum in that file: "
              f"{max(L, key=lambda r: r['max_abs_I_nA'])['n_px_at_max']}", ""]
    S += ["## Masks", ""]
    for d in a.datasets:
        sp = specs[d]
        S.append(f"### Dataset {d} ({'10 nm zoom' if sp['zoom'] else '86 nm'}): surface pixels left "
                 f"{(~masks[d]).mean():.1%}, rows with surface pixels {int((~masks[d]).any(axis=1).sum())}")
        for t in sp["tracks"]:
            P = t["profile"]
            pv = ", ".join(f"{P[int(k)]:+.3f}" for k in (5, 10, 15, 20, 25, 30) if int(k) < len(P))
            S.append(f"- track {t['tid']}: {t['n_hits']} hits (acq {t['first_hit']}..{t['last_hit']}), mean centre "
                     f"({t['x_mean_nm']:.1f}, {t['y_mean_nm']:.1f}) nm, x range {t['x_range_nm'][0]:.1f}-{t['x_range_nm'][1]:.1f}, "
                     f"y range {t['y_range_nm'][0]:.1f}-{t['y_range_nm'][1]:.1f} nm; contrast extent "
                     f"({EXTENT_FRAC:.0%} of centre, median of {t['n_extent_scans']} scans) = {t['extent_nm']} nm; "
                     f"normalised profile at r = 5.5, 10.5, 15.5, 20.5, 25.5, 30.5 nm: [{pv}]; mask radius {t['radius_nm']} nm")
        for e in sp["extra"]:
            S.append(f"- spot search [{e['V_lo']:+.1f}, {e['V_hi']:+.1f}] V ({e['n_scans']} scans): ({e['x_nm']:.1f}, {e['y_nm']:.1f}) nm, "
                     f"polarity {e['polarity']:+d}, snr {e['snr']:.1f}, {e['dist_to_track_nm']:.1f} nm from nearest track hit, "
                     f"extra = {e['extra']}")
        S.append("")
    S += ["## Mask-radius sensitivity (trace, I_surface_raw_nA with all radii x0.67 / x1 / x1.33)", "",
          "| dataset | bias_V | repeat | x0.67 | x1 | x1.33 | half-range (nA) |", "|---|---:|---:|---:|---:|---:|---:|"] + sens_lines
    S += ["", "## Row-correlation check: block bootstrap SE / row bootstrap SE (trace)", "",
          "| dataset | bias_V | repeat | SE rows (nA) | block 4 | block 16 | block 32 |", "|---|---:|---:|---:|---:|---:|---:|"] + block_lines
    S += ["", "## Noise model sigma = a + b*|I| (robust fit in log sigma; median and max |obs/model - 1|; "
          "|I| = |I_surface_nA|, or |I_frame_raw_nA| for D3/D4; *_negV / *_posV use only V < 0 / V > 0)", "",
          "| dataset | kind | a_nA | b_frac | median rel. dev. | max rel. dev. |", "|---|---|---:|---:|---:|---:|"] + lag_lines
    S += ["", "## Streak correlation: lag-1 correlation of consecutive surface row means (trace)", "",
          "| dataset | bias range | median | min | max |", "|---|---|---:|---:|---:|"]
    for d, rows in all_rows.items():
        for lo, hi in ((-2.0, -0.55), (-0.5, 0.5), (0.55, 2.0)):
            v = [r["_row_lag1"] for r in rows if r["channel"] == "trace" and lo - 1e-6 <= r["bias_V"] <= hi + 1e-6]
            S.append(f"| {d} | {lo:+.1f}..{hi:+.1f} V | {np.nanmedian(v):+.3f} | {np.nanmin(v):+.3f} | {np.nanmax(v):+.3f} |")
    S += ["", "## Offsets (all methods)", "", "| dataset | method | I_offset_nA | err_nA | n_scans | note |", "|---|---|---:|---:|---:|---|"]
    for r in off_rows:
        S.append(f"| {r['dataset']} | {r['method']} | {r['I_offset_nA']:+.5f} | {r['I_offset_err_nA']:.5f} | {r['n_scans']} | {r['note']} |")
    S += ["", "## 0 V scans (surface or, for D3/D4, frame mean)", "", "| dataset | file | repeat | channel | I_nA | err_nA |", "|---|---|---:|---|---:|---:|"]
    for d in all_rows:
        for r in zero_rows[d]:
            v = r["I_surface_raw_nA"] if r["surface_valid"] else r["I_frame_raw_nA"]
            S.append(f"| {d} | {r['file']} | {r['repeat']} | {r['channel']} | {v:+.5f} | "
                     f"{r['I_surface_err_nA'] if r['surface_valid'] else float('nan'):.5f} |")
    S += ["", "## Surface current at selected biases (trace; I_surface_nA = raw, adopted offset 0)", ""]
    for d in all_rows:
        S += [f"### Dataset {d}", ""]
        S += (per_bias_table(all_rows[d]) if any(r["surface_valid"] for r in all_rows[d]) else
              ["No valid surface; frame means instead:", ""] + frame_table(all_rows[d])) + [""]
    S += ["## Trace minus retrace (surface, nA): median |diff| and max |diff| over all scans", ""]
    for d, rows in all_rows.items():
        v = np.array([r["trace_minus_retrace_nA"] for r in rows if r["channel"] == "trace" and r["surface_valid"]])
        if v.size:
            S.append(f"- D{d}: median |diff| {np.median(np.abs(v)):.5f}, max |diff| {np.max(np.abs(v)):.5f} nA")
        else:
            fr = [(r["I_frame_raw_nA"]) for r in rows]
            t = np.array([r["I_frame_raw_nA"] for r in rows if r["channel"] == "trace"])
            rr = np.array([r["I_frame_raw_nA"] for r in rows if r["channel"] == "retrace"])
            S.append(f"- D{d} (frame means): median |diff| {np.median(np.abs(t - rr)):.5f}, max {np.max(np.abs(t - rr)):.5f} nA")
    S += ["", "## Clipping", ""]
    for d, rows in all_rows.items():
        S.append(f"- D{d}: max clipped_frac {max(r['clipped_frac'] for r in rows):.3g}; surface rows valid "
                 f"{sum(r['surface_valid'] for r in rows)} of {len(rows)}")
    (OUT / "audit_summary.md").write_text("\n".join(S) + "\n", encoding="utf-8")

    if not a.no_figures:
        print("figures", flush=True)
        for d, rows in all_rows.items():
            fig_surface_iv(rows, d, OUT / f"surface_iv_d{d}.png", offsets[d]["combined"]["I_offset_nA"])
            s = [x for x in scans_by[d] if abs(x.bias_V - 1.0) < 1e-6 and x.repeat == 0][0]
            fig_mask(s, masks[d], specs[d], OUT / f"mask_example_d{d}.png")
        fig_noise(all_rows, models, OUT / "noise_vs_bias.png")
        fig_offsets(offsets, zero_rows, OUT / "offsets.png")
        fig_axis(loader, OUT / "axis_test.png")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
