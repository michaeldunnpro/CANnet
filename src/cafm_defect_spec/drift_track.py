"""Stage B: blind drift tracking and defect detection / cataloguing for each dataset.

Informative frames (blob peak >= PEAK_MIN sigma, radius >= R_MIN px) are registered pairwise with a
constrained FFT cross-correlation on polarity-agnostic blob maps; silent frames are bridged by the
global least-squares drift model (GCV smoothing spline + PCHIP). Outputs go to ``<out>/tracked``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator, make_smoothing_spline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage import measure, morphology
from skimage.registration import phase_cross_correlation
from sklearn.cluster import DBSCAN

from .io_clean import (RunConfig, load_ibw, frame_meta, current_image, destripe_hp, mad_sigma)

PEAK_MIN = 10.0        # a blob must peak above this many sigma (noise clutter peaks <= ~9) ...
R_MIN = 5.0            # ... and have at least this equivalent radius (px) to count as a defect
WIDE_FIELD_NM = 40.0   # fields wider than this: defects are small -> flatten rows completely
NEIGHBOUR_OFFSETS = [1, 2, 3, 4, 5, 6, 8]   # pair each informative frame with these later informative ones
N_ANCHORS = 14                              # plus with ~this many anchor frames spread over the sweep
Q_MIN = 0.30           # minimum overlap correlation to accept a pairwise shift
DET_THR = 5.0          # blob detection threshold (sigma of 2-px-smoothed noise)
COLORS = ["lime", "cyan", "magenta", "yellow", "white", "orange"]


# ================================================================ feature maps
def hist_mode(a):
    lo, hi = np.percentile(a, [1, 99])
    h, e = np.histogram(a, bins=128, range=(lo, hi))
    h = ndi.gaussian_filter1d(h.astype(float), 1.5)
    k = int(np.argmax(h))
    return 0.5 * (e[k] + e[k + 1])


def analyse_frame(c):
    """c: destriped current image (A). Returns dict with smoothed map, z map, SNR."""
    c = np.where(np.isfinite(c), c, np.nanmedian(c))
    s = ndi.gaussian_filter(c, 2.0)
    s4 = ndi.gaussian_filter(c, 4.0)
    sig = mad_sigma(s - ndi.gaussian_filter(s, 8.0))
    sig4 = mad_sigma(s4 - ndi.gaussian_filter(s4, 12.0))
    sig = sig if np.isfinite(sig) and sig > 0 else 1e-12
    sig4 = sig4 if np.isfinite(sig4) and sig4 > 0 else 1e-12
    z = (s - hist_mode(s)) / sig
    z4 = (s4 - hist_mode(s4)) / sig4
    snr = float(np.percentile(np.abs(z4), 99))
    A = ndi.gaussian_filter(np.clip(np.abs(z) - 3.0, 0, 15), 2.0)       # polarity-agnostic map
    return dict(c=c, z=z, snr=snr, A=A)


def load_dataset(ds, chan, cfg: RunConfig):
    """Destriped feature images; cached in ``<out>/cache`` (validated against file list, sizes and
    the saturation limit; ``--no-cache`` disables it)."""
    sig = dict(name=ds.name, chan=chan, sat=float(cfg.sat_limit_A),
               files=[(p.name, p.stat().st_size) for p in ds.files])
    cf = cfg.cache_dir / f"D{ds.id}_{chan}.npz"
    cs = meta = None
    if cfg.use_cache and cf.exists():
        try:
            z = np.load(cf, allow_pickle=True)
            if str(z["sig"]) == repr(sig):
                cs, meta = z["c"], list(z["meta"])
        except Exception:
            cs = meta = None
    if cs is None:
        cs, meta = [], []
        for p in ds.files:
            data, h, note, labs = load_ibw(p)
            m = frame_meta(note, h, data.shape)
            img, sat = current_image(data, chan, cfg.sat_limit_A, labs)
            base = "full" if m["size_nm"] > WIDE_FIELD_NM else "hp"
            cs.append(destripe_hp(img, sat, baseline=base)[0].astype(np.float32))
            meta.append(dict(file=p.name, bias=m["bias"], size_nm=m["size_nm"], nm_px=m["nm_per_px"],
                             sat_px=int(sat.sum())))
        cs = np.array(cs)
        if cfg.use_cache:
            cfg.cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cf, c=cs, meta=np.array(meta, dtype=object), sig=np.array(repr(sig)))
    frames = []
    for c, m in zip(cs, meta):
        f = analyse_frame(c.astype(np.float64))
        f.update(m)
        frames.append(f)
    return frames


# ============================================================== detection
def detect(z, thr=DET_THR):
    """Blobs of both polarities. Core = pixels above max(thr, 50% of the blob's peak)."""
    ny, nx = z.shape
    dets = []
    for pol in (+1, -1):
        zz = pol * z
        m = ndi.binary_opening(zz > thr, structure=morphology.disk(2))
        lab, n = ndi.label(m)
        for r in measure.regionprops(lab, intensity_image=zz):
            peak = r.intensity_max
            core = (lab == r.label) & (zz >= max(thr, 0.5 * peak))
            cl, cn = ndi.label(core)
            if cn == 0:
                continue
            if cn > 1:
                sizes = ndi.sum(core, cl, range(1, cn + 1))
                core = cl == (1 + int(np.argmax(sizes)))
            area = int(core.sum())
            if area < 30 or peak < PEAK_MIN or np.sqrt(area / np.pi) < R_MIN:
                continue
            rp = measure.regionprops(core.astype(np.uint8))[0]
            ratio = rp.axis_major_length / max(rp.axis_minor_length, 1e-6)
            ys, xs = np.nonzero(core)
            edge = bool(ys.min() == 0 or xs.min() == 0 or ys.max() == ny - 1 or xs.max() == nx - 1)
            if ratio > 4.0 and not edge:         # streaks / residual banding are not defects
                continue
            if rp.solidity < 0.6 and not edge:
                continue
            dets.append(dict(x=float(xs.mean()), y=float(ys.mean()), r=float(np.sqrt(area / np.pi)),
                             pol=pol, peak=float(peak), edge=edge, area=area, mask=core))
    if dets:                                       # keep only dominant blobs of this frame
        top = max(d["peak"] for d in dets)
        dets = [d for d in dets if d["peak"] >= 0.4 * top]
    return dets


# ============================================================== registration
_W = None


def window(shape):
    global _W
    if _W is None or _W.shape != shape:
        _W = np.outer(np.hanning(shape[0]), np.hanning(shape[1]))
    return _W


def pair_shift(Ai, Aj, lim):
    """Returns (d=(dy,dx) = content position of j minus i in px, quality)."""
    W = window(Ai.shape)
    N = Ai.shape[0]
    cc = np.fft.fftshift(np.fft.ifft2(np.fft.fft2(Ai * W) * np.conj(np.fft.fft2(Aj * W))).real)
    yy, xx = np.mgrid[0:N, 0:N]
    rr = np.hypot(yy - N // 2, xx - N // 2)
    cc = np.where(rr <= lim, cc, -np.inf)       # only physically plausible shifts are candidates
    iy, ix = np.unravel_index(int(np.argmax(cc)), cc.shape)
    sub = [0.0, 0.0]
    for ax, (i0, line) in enumerate([(iy, cc[:, ix]), (ix, cc[iy, :])]):
        if 0 < i0 < N - 1 and np.all(np.isfinite(line[i0 - 1:i0 + 2])):
            den = line[i0 - 1] - 2 * line[i0] + line[i0 + 1]
            if den < 0:
                sub[ax] = float(np.clip(0.5 * (line[i0 - 1] - line[i0 + 1]) / den, -0.5, 0.5))
    shift = np.array([iy - N // 2 + sub[0], ix - N // 2 + sub[1]])
    shifted = ndi.shift(Aj, shift, order=1, mode="constant")
    ones = ndi.shift(np.ones_like(Aj), shift, order=1, mode="constant") > 0.99
    if ones.sum() < 0.25 * Ai.size:
        return -shift, 0.0
    a, b = Ai[ones], shifted[ones]
    q = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    return -np.asarray(shift, float), q


def solve_segments(H, pairs):
    """Global robust LS over pair measurements. Returns list of (frames, pos[n,2]) segments."""
    idx = {f: i for i, f in enumerate(H)}
    if not pairs:
        return []
    rows = np.array([idx[i] for i, j, d, q in pairs]), np.array([idx[j] for i, j, d, q in pairs])
    g = coo_matrix((np.ones(len(pairs)), rows), shape=(len(H), len(H)))
    ncomp, lab = connected_components(g, directed=False)
    segs = []
    for c in range(ncomp):
        members = [f for f in H if lab[idx[f]] == c]
        if len(members) < 3:
            continue
        loc = {f: i for i, f in enumerate(members)}
        prs = [(loc[i], loc[j], d, q) for i, j, d, q in pairs if i in loc and j in loc]
        n = len(members)
        ref = 0
        p = np.zeros((n, 2))
        for ax in range(2):
            def resid(x):
                full = np.insert(x, ref, 0.0)
                return np.array([np.sqrt(q) * (full[j] - full[i] - d[ax]) for i, j, d, q in prs])
            sol = least_squares(resid, np.zeros(n - 1), loss="soft_l1", f_scale=1.0)
            p[:, ax] = np.insert(sol.x, ref, 0.0)
        segs.append((members, p))
    return segs


def fit_drift(segs, nframes):
    """Smooth polynomial drift shared by all segments (per-segment offsets). Returns dict."""
    obs_f = np.concatenate([np.array(m, float) for m, p in segs])
    obs_p = np.vstack([p for m, p in segs])
    seg_id = np.concatenate([np.full(len(m), k) for k, (m, p) in enumerate(segs)])
    ns = len(segs)
    span = max(nframes - 1, 1)
    t = (obs_f - span / 2) / (span / 2)
    maxdeg = 3 if ns == 1 else 2
    best = None
    for deg in range(1, maxdeg + 1):
        if len(t) < deg + 2 + (ns - 1):
            continue
        tot_cost, coefs, offs = 0.0, [], []
        for ax in range(2):
            V = np.vander(t, deg + 1, increasing=True)
            O = np.zeros((len(t), ns - 1))
            for k in range(1, ns):
                O[seg_id == k, k - 1] = 1.0
            M = np.hstack([V, -O])             # poly(t) - c_seg = p
            sol = least_squares(lambda x: M @ x - obs_p[:, ax], np.zeros(M.shape[1]),
                                loss="soft_l1", f_scale=1.0)
            r = sol.fun
            sig = max(mad_sigma(r), 0.05)
            tot_cost += np.sum(np.minimum((r / sig) ** 2, 9.0))
            coefs.append(sol.x[:deg + 1]); offs.append(sol.x[deg + 1:])
        bic = tot_cost + 2 * (deg + 1 + ns - 1) * np.log(len(t))
        if best is None or bic < best[0]:
            best = (bic, deg, coefs, offs)
    if best is None:
        return None
    _, deg, coefs, offs = best
    off_full = np.zeros((ns, 2))
    for ax in range(2):
        off_full[1:, ax] = offs[ax]
    # corrected measurement (segment offsets applied)
    meas = obs_p - off_full[seg_id]
    tt = (np.arange(nframes) - span / 2) / (span / 2)
    model = np.stack([np.polyval(coefs[ax][::-1], tt) for ax in range(2)], axis=1)
    res = meas - model[obs_f.astype(int)]
    return dict(deg=deg, model=model, obs_f=obs_f.astype(int), meas=meas, res=res)


def drift_for(frames, nframes, only=None):
    for f in frames:
        if "dets" not in f:
            f["dets"] = detect(f["z"])
    H = [i for i, f in enumerate(frames) if f["dets"] and (only is None or i in only)]   # informative frames
    for f in frames:        # clean polarity-agnostic blob map (noise speckle excluded)
        m = np.zeros(f["z"].shape)
        for dd in f["dets"]:
            m[dd["mask"]] = 1.0
        f["A"] = ndi.gaussian_filter(m, 4.0)
    # pair each informative frame with its temporal neighbours AND with a sparse set of anchor
    # frames spread over the whole sweep, so that frames at either end of a silent gap (any
    # contrast sign) connect to each other by measurement rather than by extrapolation
    nH = len(H)
    step = max(1, nH // N_ANCHORS)
    anchors = list(range(0, nH, step))
    pairset = set()
    for a in range(nH):
        for o in NEIGHBOUR_OFFSETS:
            if a + o < nH:
                pairset.add((a, a + o))
        for b in anchors:
            if b != a:
                pairset.add((min(a, b), max(a, b)))
    pairs = []
    lim_max = 0.45 * frames[0]["A"].shape[0]
    # phase 1: adjacent informative frames (unconstrained up to lim_max) -> data-driven drift speed
    near = [(a, b) for a, b in sorted(pairset) if b - a <= 2]
    speeds = []
    for a, b in near:
        d, q = pair_shift(frames[H[a]]["A"], frames[H[b]]["A"], lim_max)
        if q >= 0.5:
            pairs.append((H[a], H[b], d, q))
            speeds.append(np.hypot(*d) / max(H[b] - H[a], 1))
    v_hi = float(np.percentile(speeds, 90)) if speeds else 2.0
    # phase 2: all other pairs; allowed shift grows with sqrt(frame gap) (drift is not ballistic)
    done = set(near)
    for a, b in sorted(pairset):
        if (a, b) in done:
            continue
        lim = min(lim_max, max(10.0, 4.0 * max(v_hi, 0.5) * np.sqrt(H[b] - H[a])))
        d, q = pair_shift(frames[H[a]]["A"], frames[H[b]]["A"], lim)
        if q >= Q_MIN:
            pairs.append((H[a], H[b], d, q))
    segs = solve_segments(H, pairs)
    out = dict(H=H, npairs=len(pairs), nsegs=len(segs), ok=False)
    if not segs:
        return out
    # all frames of every segment are locked: no frame is discarded for deviating from a model.
    # (a low-order polynomial is used ONLY to align separate segments, if there are several)
    if len(segs) > 1:
        fit = fit_drift(segs, nframes)
        if fit is None:
            return out
        obs_f, meas = fit["obs_f"], fit["meas"]
    else:
        obs_f, meas = np.array(segs[0][0]), segs[0][1]
    order = np.argsort(obs_f)
    locked, meas = obs_f[order], meas[order]
    out.update(ok=True, locked=locked, meas=meas, nframes=nframes)
    finalize_pos(out)
    return out


def reject_jumps(L, meas, win=7, k=5.0, min_scale=2.0):
    """Smooth drift-velocity constraint: a locked frame whose position jumps far outside the local
    trajectory (running median over `win` neighbouring locked frames) is a mis-registration or a
    detection of the wrong structure and is excluded (it becomes an interpolated frame)."""
    n = len(L)
    keep = np.ones(n, bool)
    if n < win:
        return keep
    for _ in range(4):
        idx = np.flatnonzero(keep)
        if len(idx) < win:
            break
        ref = np.zeros_like(meas)
        for ax in range(2):
            rm = ndi.median_filter(meas[idx, ax], size=win, mode="nearest")
            ref[:, ax] = np.interp(L, L[idx], rm)
        r = np.hypot(*(meas - ref).T)
        scale = max(1.4826 * np.median(r[keep]), min_scale)
        new = r <= k * scale
        if new.sum() < 5 or (new == keep).all():
            break
        keep = new
    return keep


def finalize_pos(drift):
    """Smooth, shape-preserving drift trajectory anchored on all locked frames.

    1. GCV smoothing spline of the locked-frame measurements (suppresses per-frame centroid noise)
    2. PCHIP through the smoothed anchor values -> no overshoot across silent gaps; constant beyond
       the first/last locked frame.
    Sets drift['pos'] (dy, dx px, zero at first locked frame) and drift['res_px'].
    """
    L, meas, nf = drift["locked"], drift["meas"], drift["nframes"]
    keep = reject_jumps(L, meas)
    drift["rejected_jumps"] = [int(f) for f in L[~keep]]
    L, meas = L[keep], meas[keep]
    drift["locked"], drift["meas"] = L, meas
    ys = np.zeros_like(meas)
    for ax in range(2):
        if len(L) >= 6:
            try:
                ys[:, ax] = make_smoothing_spline(L.astype(float), meas[:, ax])(L.astype(float))
            except Exception:
                ys[:, ax] = ndi.uniform_filter1d(meas[:, ax], 5, mode="nearest")
        else:
            ys[:, ax] = meas[:, ax]
    f_all = np.arange(nf)
    pos = np.zeros((nf, 2))
    for ax in range(2):
        pch = PchipInterpolator(L.astype(float), ys[:, ax], extrapolate=False)
        v = pch(f_all)
        v[f_all < L[0]] = ys[0, ax]
        v[f_all > L[-1]] = ys[-1, ax]
        pos[:, ax] = v
    ref = pos[L[0]].copy()
    drift["pos"] = pos - ref
    drift["meas"] = meas - ref
    drift["res_px"] = float(np.median(np.linalg.norm(meas - ref - drift["pos"][L], axis=1)))


# ============================================================== tracking
def track_defects(frames, drift):
    """Cluster detections in drift-free coordinates -> defect catalogue + per-frame tracks."""
    nf = len(frames)
    pos = drift["pos"]                                  # (dy, dx) content position per frame
    N = frames[0]["z"].shape[0]
    dets = {}
    pts, meta = [], []
    for fr in frames:
        for dd in fr.get("dets", []):
            dd["kept"] = False
    for f in drift["H"]:
        dl = frames[f]["dets"]
        dets[f] = dl
        for k, dd in enumerate(dl):
            pts.append([dd["x"] - pos[f, 1], dd["y"] - pos[f, 0]])
            meta.append((f, k))
    if not pts:
        return [], dets
    pts = np.array(pts)
    rad = np.median([dd["r"] for f in dets for dd in dets[f]])
    eps = max(6.0, 0.8 * rad)
    nlock = max(len(drift["H"]), 1)
    ms = max(4, int(0.2 * nlock))
    lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(pts)
    cat = []
    for L in sorted(set(lab) - {-1}):
        sel = np.flatnonzero(lab == L)
        mem = [dets[meta[i][0]][meta[i][1]] for i in sel]
        inner = [i for i, dd in zip(sel, mem) if not dd["edge"]]
        use = inner if len(inner) >= 3 else list(sel)
        cen = np.median(pts[use], axis=0)
        # characteristic radius: median radius of well-resolved detections (not edge-cropped, and
        # at least median peak contrast). If every detection is cropped use the 75th percentile.
        pk_med = np.median([dd["peak"] for dd in mem])
        good = [dd["r"] for dd in mem if not dd["edge"] and dd["peak"] >= pk_med]
        r = float(np.median(good)) if len(good) >= 2 else float(np.percentile([dd["r"] for dd in mem], 75))
        cat.append(dict(id=len(cat), lab=int(L), x_ref=float(cen[0]), y_ref=float(cen[1]), r=r, n_det=len(sel),
                        edge_frac=float(np.mean([dd["edge"] for dd in mem])),
                        n_dark=sum(dd["pol"] < 0 for dd in mem), n_bright=sum(dd["pol"] > 0 for dd in mem)))
    # partial-edge clusters: mostly edge-touching AND far less often seen than the best cluster
    if cat:
        nbest = max(c["n_det"] for c in cat)
        cat = [c for c in cat if not (c["edge_frac"] >= 0.8 and c["n_det"] < 0.5 * nbest)]
    # order catalogue by position for stable ids
    cat.sort(key=lambda c: (c["y_ref"], c["x_ref"]))
    for i, c in enumerate(cat):
        c["id"] = i
    kept = {c["lab"] for c in cat}
    for i, (f, k) in enumerate(meta):                    # flag detections that belong to a defect
        dets[f][k]["kept"] = bool(lab[i] in kept)
    return cat, dets


def match_det(dets_f, px, py, lim, used):
    best, bd = None, 1e9
    for k, dd in enumerate(dets_f):
        if k in used:
            continue
        dist = np.hypot(dd["x"] - px, dd["y"] - py)
        if dist < bd:
            best, bd = k, dist
    return (best if (best is not None and bd <= lim) else None), bd


def refine_drift(frames, drift, cat, dets):
    """Replace blob-map registration by centroid offsets of matched, fully-resolved detections
    (more accurate and polarity independent); frames with only cropped detections keep their
    registration value. Then rebuild the smooth trajectory."""
    pos, L = drift["pos"], drift["locked"]
    new = drift["meas"].copy()
    nref = 0
    for i, f in enumerate(L):
        offs = []
        used = set()
        for c in cat:
            k, _ = match_det(dets.get(f, []), c["x_ref"] + pos[f, 1], c["y_ref"] + pos[f, 0],
                             max(1.5 * c["r"], 8.0), used)
            if k is not None and not dets[f][k]["edge"]:
                dd = dets[f][k]
                cand = np.array([dd["y"] - c["y_ref"], dd["x"] - c["x_ref"]])
                # plausibility guard: the refined position must stay near the smooth trajectory
                if np.hypot(*(cand - pos[f])) <= max(0.5 * c["r"], 6.0):
                    used.add(k)
                    offs.append(list(cand))
        if offs:
            new[i] = np.median(offs, axis=0)
            nref += 1
    drift["meas"] = new
    finalize_pos(drift)
    drift["n_refined"] = nref


def local_refine(fr, px, py, R):
    """Centroid refinement for a frame without a detected blob (moderate SNR): look for a
    statistically significant (relative to the frame's own noise) blob near the predicted centre."""
    if "m3" not in fr:
        fr["m3"] = ndi.gaussian_filter(fr["z"], 3.0)
        fr["m3_mad"] = max(mad_sigma(fr["m3"]), 1e-9)
    N = fr["z"].shape[0]
    yy, xx = np.mgrid[0:N, 0:N]
    win = (xx - px) ** 2 + (yy - py) ** 2 <= (1.5 * R) ** 2
    if win.sum() < 50:
        return None
    m = fr["m3"]
    mad = fr["m3_mad"]
    a = np.abs(m)
    if a[win].max() < 6.0 * mad:
        return None
    w = np.where(win & (a >= 0.5 * a[win].max()), a, 0.0)
    cx, cy = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
    if np.hypot(cx - px, cy - py) > 0.75 * R:
        return None
    return cx, cy, float(np.sign(m[int(round(cy)), int(round(cx))])), float(a[win].max() / mad)


def build_tracks(frames, drift, cat, dets):
    nf, N = len(frames), frames[0]["z"].shape[0]
    pos = drift["pos"]
    yy, xx = np.mgrid[0:N, 0:N]
    rows, masks = [], np.zeros((nf, N, N), np.uint8)
    Hset = set(drift["H"])
    for f in range(nf):
        used = set()
        for c in cat:
            px, py = c["x_ref"] + pos[f, 1], c["y_ref"] + pos[f, 0]
            rr = c["r"]                      # stable characteristic radius, clipped to the frame
            k, bd = match_det(dets.get(f, []), px, py, max(1.5 * c["r"], 8.0), used)
            status = "predicted"
            mx = my = pol = pk = np.nan
            edge = False
            meas_r = np.nan
            if k is not None:
                used.add(k)
                dd = dets[f][k]
                mx, my, pol, pk, edge, meas_r = dd["x"], dd["y"], dd["pol"], dd["peak"], dd["edge"], dd["r"]
                status = "measured"
            else:
                rf = local_refine(frames[f], px, py, rr)
                if rf is not None:
                    mx, my, pol, pk = rf
                    status = "refined"
            masks[f][(xx - px) ** 2 + (yy - py) ** 2 <= rr ** 2] = c["id"] + 1
            dist_out = max(-px, px - (N - 1), -py, py - (N - 1))      # >0: centre outside frame
            if dist_out > rr:
                vis = "outside"
            elif min(px, py, N - 1 - px, N - 1 - py) < rr:
                vis = "cropped"
            else:
                vis = "inside"
            rows.append(dict(frame=f, file=frames[f]["file"], bias=frames[f]["bias"], defect=c["id"],
                             x_px=px, y_px=py, x_nm=px * frames[f]["nm_px"], y_nm=py * frames[f]["nm_px"],
                             radius_px=rr, radius_nm=rr * frames[f]["nm_px"],
                             status=status, meas_radius_px=meas_r, meas_x_px=mx, meas_y_px=my,
                             polarity=pol, peak_z=pk, edge_touch=edge, visibility=vis,
                             frame_snr=frames[f]["snr"], frame_locked=f in Hset))
    return pd.DataFrame(rows), masks


# ================================================================ plotting
DIVERGING = {"RdBu_r", "RdBu", "coolwarm", "seismic", "bwr", "PuOr", "PiYG", "BrBG", "RdYlBu_r", "Spectral_r"}
CIRCLE_COLOR = "#00E5FF"


def _nice_length(span):
    """Round scale-bar length (1/2/5 x 10^k) of roughly 20 % of the field."""
    raw = 0.2 * span
    e = 10 ** np.floor(np.log10(raw))
    return float(min((m * e for m in (1, 2, 5, 10)), key=lambda v: abs(v - raw)))


def overview(frames, tracks, drift, ds, fname, cat, cmap="inferno"):
    """Grid of tracked-defect panels (one per bias). Perceptually uniform colormap, 2-98 percentile
    clipping, physical nm axes, per-panel colorbar and scale bar, cyan defect circles.
    A diverging ``cmap`` (e.g. RdBu_r) shows the signed contrast (frame minus its median) with
    TwoSlopeNorm(vcenter=0)."""
    from matplotlib.colors import TwoSlopeNorm
    import matplotlib.patheffects as pe
    signed = cmap in DIVERGING
    groups = {}
    for i, f in enumerate(frames):
        groups.setdefault(round(f["bias"], 1), []).append(i)
    keys = list(groups)
    ncol = 6
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.7 * ncol, 3.5 * nrow), squeeze=False)
    locked = set(drift["locked"]) if drift.get("ok") else set()
    for a in axes.ravel():
        a.axis("off")
    for a, k in zip(axes.ravel(), keys):
        a.axis("on")
        f = groups[k][0]
        S = float(frames[f]["size_nm"])
        nmpx = float(frames[f]["nm_px"])
        c = np.asarray(frames[f]["c"], float)
        if signed:
            c = c - np.nanmedian(c)
        unit, sc = ("pA", 1e12) if np.nanmax(np.abs(c)) < 1e-9 else ("nA", 1e9)
        img = c * sc
        lo, hi = np.percentile(img, [2, 98])
        if signed:
            lo, hi = min(lo, -1e-12), max(hi, 1e-12)
            im = a.imshow(img, cmap=cmap, norm=TwoSlopeNorm(vcenter=0.0, vmin=lo, vmax=hi),
                          origin="lower", extent=[0, S, 0, S])
        else:
            im = a.imshow(img, cmap=cmap, vmin=lo, vmax=hi, origin="lower", extent=[0, S, 0, S])
        cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.02)
        cb.set_label(f"Current ({unit})" if not signed else f"Current - median ({unit})", fontsize=7)
        cb.ax.tick_params(labelsize=6)
        is_lock = f in locked
        a.set_title(f"{k:+.1f} V  (f{f})  {'locked' if is_lock else 'interpolated'}", fontsize=8,
                    color="k" if is_lock else "#B22222")
        a.set_xlabel("x (nm)", fontsize=7)
        a.set_ylabel("y (nm)", fontsize=7)
        a.tick_params(labelsize=6)
        if len(tracks):
            for _, t in tracks[tracks.frame == f].iterrows():
                r_nm = t.radius_px * nmpx
                x_nm, y_nm = t.x_px * nmpx, t.y_px * nmpx
                a.add_patch(Circle((x_nm, y_nm), r_nm, fill=False, ec=CIRCLE_COLOR, lw=1.4,
                                   ls={"measured": "-", "refined": ":"}.get(t.status, "--")))
                a.plot([x_nm], [y_nm], "+", color=CIRCLE_COLOR, ms=4)
                a.text(min(max(x_nm, 0.06 * S), 0.94 * S), min(max(y_nm + r_nm, 0.06 * S), 0.94 * S),
                       f"#{int(t.defect)}", color="white", fontsize=7, ha="center", va="bottom",
                       bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65))
        L = _nice_length(S)
        x0, y0 = 0.06 * S, 0.06 * S
        a.plot([x0, x0 + L], [y0, y0], "-", color="white", lw=2.5,
               path_effects=[pe.withStroke(linewidth=4, foreground="black")])
        a.text(x0 + L / 2, y0 + 0.02 * S, f"{L:g} nm", color="white", fontsize=7, ha="center", va="bottom",
               path_effects=[pe.withStroke(linewidth=2, foreground="black")])
        a.set_xlim(0, S)
        a.set_ylim(0, S)
    fig.suptitle(f"Dataset {ds}: tracked defects - cyan circle: solid = detected, dotted = locally refined, "
                 f"dashed = drift-interpolated; title shows bias and lock status (locked / interpolated)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(fname, dpi=80)
    plt.close(fig)


def drift_plot(frames, drift, ds, fname, trace_pos=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    if drift.get("ok"):
        nm = frames[0]["nm_px"]
        for k, (lab, col) in enumerate([("dy", "tab:blue"), ("dx", "tab:red")]):
            ax[0].plot(drift["pos"][:, k] * nm, color=col, lw=1, label=f"{lab} tracked")
            ax[0].plot(drift["locked"], drift["pos"][drift["locked"], k] * nm, ".", color=col, ms=4)
        ax[0].set_xlabel("frame"); ax[0].set_ylabel("drift (nm)"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot([f["snr"] for f in frames], ".-", ms=3)
    ax[1].plot([i for i, f in enumerate(frames) if f["dets"]], [frames[i]["snr"] for i, f in enumerate(frames) if f["dets"]], "r.", ms=5, label="blob found")
    ax[1].set_xlabel("frame"); ax[1].set_ylabel("SNR"); ax[1].set_yscale("log"); ax[1].grid(alpha=.3)
    fig.suptitle(f"Dataset {ds}")
    fig.tight_layout(); fig.savefig(fname, dpi=100); plt.close(fig)


def solve_verified(frames, nf):
    """Drift + catalogue with noise-frame verification (used for both channels)."""
    drift = drift_for(frames, nf)
    if not drift["ok"]:
        return drift, [], {}
    cat, dets = track_defects(frames, drift)
    # a frame stays informative if one of its blobs belongs to a persistent (catalogued) defect OR
    # its strongest blob is far above the detection threshold (strong evidence is never discarded);
    # weak, unmatched blobs in noise-only frames are removed and the drift is re-solved.
    strong = 2.0 * PEAK_MIN
    verified = {f for f in drift["H"]
                if any(dd.get("kept") for dd in dets.get(f, []))
                or max(dd["peak"] for dd in frames[f]["dets"]) >= strong}
    n_rej = len(drift["H"]) - len(verified)
    if n_rej > 0 and len(verified) >= 5:
        d2 = drift_for(frames, nf, only=verified)
        if d2["ok"]:
            drift = d2
            cat, dets = track_defects(frames, drift)
    drift["n_rejected_noise_frames"] = n_rej
    return drift, cat, dets


# ===================================================================== main
def run_tracking(datasets, cfg: RunConfig, log=print):
    """Track every dataset. Returns (summary DataFrame, {ds.id: tracks DataFrame})."""
    TRK = cfg.tracked_dir
    TRK.mkdir(parents=True, exist_ok=True)
    summary, tracked = [], {}
    for dso in datasets:
        ds = dso.id
        frames = load_dataset(dso, "trace", cfg)
        nf = len(frames)
        drift, cat, dets = solve_verified(frames, nf)
        if not drift["ok"]:
            log(f"[warn] Dataset {ds}: no drift lock (informative frames={len(drift['H'])})")
            summary.append(dict(ds=ds, frames=nf, locked=0)); continue
        nm = frames[0]["nm_px"]
        pos = drift["pos"]
        # retrace consistency check (independent registration, same verified procedure)
        frs_r = load_dataset(dso, "retrace", cfg)
        dr, _, _ = solve_verified(frs_r, nf)
        agree = np.nan
        if dr["ok"]:
            common = np.intersect1d(drift["locked"], dr["locked"])
            if len(common) > 2:
                dd = (pos[common] - pos[common[0]]) - (dr["pos"][common] - dr["pos"][common[0]])
                agree = float(np.median(np.linalg.norm(dd, axis=1)))
        refine_drift(frames, drift, cat, dets)
        tracks, masks = build_tracks(frames, drift, cat, dets)
        tracked[ds] = tracks

        # outputs
        lock = np.zeros(nf, bool); lock[drift["locked"]] = True
        meas = np.full((nf, 2), np.nan); meas[drift["locked"]] = drift["meas"]
        ddf = pd.DataFrame(dict(
            frame=np.arange(nf), file=[f["file"] for f in frames], bias=[f["bias"] for f in frames],
            snr_trace=[f["snr"] for f in frames], snr_retrace=[f["snr"] for f in frs_r],
            status=np.where(lock, "locked", "interpolated"), informative=[i in set(drift["H"]) for i in range(nf)],
            dy_px=pos[:, 0], dx_px=pos[:, 1], dy_nm=pos[:, 0] * nm, dx_nm=pos[:, 1] * nm,
            meas_dy_px=meas[:, 0], meas_dx_px=meas[:, 1],
            retrace_dy_px=(dr["pos"][:, 0] if dr["ok"] else np.nan),
            retrace_dx_px=(dr["pos"][:, 1] if dr["ok"] else np.nan)))
        ddf.to_csv(TRK / f"D{ds}_drift.csv", index=False)
        tracks.to_csv(TRK / f"D{ds}_defects_per_frame.csv", index=False)
        pd.DataFrame([dict(c, x_nm=c["x_ref"] * nm, y_nm=c["y_ref"] * nm, r_nm=c["r"] * nm) for c in cat]
                     ).to_csv(TRK / f"D{ds}_defect_catalog.csv", index=False)
        np.savez_compressed(TRK / f"D{ds}_masks.npz", masks=masks, bias=ddf.bias.values,
                            files=ddf.file.values, note="value k>0 = defect id k-1")
        overview(frames, tracks, drift, ds, cfg.out / f"02_tracking_D{ds}.png", cat, cmap=cfg.cmap)
        drift_plot(frames, drift, ds, TRK / f"D{ds}_drift.png")

        # drift rates from the locked frames (linear fit, nm/frame)
        L = drift["locked"]
        vy = np.polyfit(L, pos[L, 0] * nm, 1)[0]
        vx = np.polyfit(L, pos[L, 1] * nm, 1)[0]
        nd = max(len(cat), 1)
        tm = tracks.status.eq("measured").mean() if len(tracks) else np.nan
        summary.append(dict(
            ds=ds, frames=nf, jumps_rej=len(drift.get("rejected_jumps", [])), informative=len(drift["H"]), noise_rej=drift["n_rejected_noise_frames"], locked=len(L), interp=nf - len(L),
            inf_locked_pct=round(100 * len(set(drift["H"]) & set(L)) / max(len(drift["H"]), 1)),
            track_err_px=round(float(np.median(np.hypot(
                tracks[(tracks.status == "measured") & ~tracks.edge_touch].meas_x_px - tracks[(tracks.status == "measured") & ~tracks.edge_touch].x_px,
                tracks[(tracks.status == "measured") & ~tracks.edge_touch].meas_y_px - tracks[(tracks.status == "measured") & ~tracks.edge_touch].y_px))), 2)
            if len(tracks) else np.nan,
            segs=drift["nsegs"], vx_nm_fr=round(vx, 3), vy_nm_fr=round(vy, 3),
            speed=round(float(np.hypot(vx, vy)), 3), fit_res_px=round(drift["res_px"], 2),
            retr_diff_px=round(agree, 2), defects=len(cat),
            det_frames=int(tracks[tracks.status == "measured"].frame.nunique()) if len(tracks) else 0,
            measured_pct=round(100 * tm, 0) if len(tracks) else 0,
            in_view_pct=round(100 * tracks.visibility.isin(["inside", "cropped"]).mean(), 0)
            if len(tracks) else 0))
        Lset, Hs = set(L), drift["H"]
        ends = [(i, round(frames[i]["bias"], 1), "L" if i in Lset else "i") for i in Hs if i < 8 or i >= nf - 8]
        log(f"D{ds}: done ({len(cat)} defects, {len(L)}/{nf} locked); informative frames not locked: "
              f"{[i for i in Hs if i not in Lset]}; sweep-end informative frames (idx, V, state): {ends}")
    return pd.DataFrame(summary), tracked
