#!/usr/bin/env python3
"""Brute-force image transforms for Gaussian blob fits near the sign transition.

Between about -0.5 V and +0.5 V the blob signal shrinks to a few pA against
~7 pA per-pixel noise plus scan-line streaks, and the plain Gaussian fit in
``blob_fit.py`` becomes unreliable. This script tries many image-wise
transforms on the frames in that window and scores each one by how cleanly a
2D Gaussian can be fitted afterwards.

Scoring (per frame, transform and blob):

* ``z``: fitted amplitude divided by the spread of amplitudes from identical
  fits at ~30 blob-free "null" positions in the same transformed image. This
  is an honest signal-to-noise ratio: it accounts for spatially correlated
  noise and for smoothing, which the covariance error bars do not.
* ``null_fp``: fraction of null fits with |A| larger than the blob's |A|.
* ``fwhm`` and ``fwhm_corr``: fitted FWHM, and FWHM with the Gaussian blur of
  the transform removed in quadrature (when the transform has a known blur).
* ``trace_retrace``: for transforms applied to Trace and Retrace separately,
  the relative difference of the two amplitudes (independent noise, same blob).

Blob positions come from the strong-bias frames (fixed reference positions,
the fit may move the centre by up to 3 nm).

Usage::

    python experiments/transition_transforms.py           # dataset 1, -0.5..0.5 V
    python experiments/transition_transforms.py --dataset 3 --vmin -0.5 --vmax 0.5
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import blob_fit as bf  # noqa: E402

FWHM_PER_SIGMA = bf.FWHM_PER_SIGMA


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def reference_positions(frames, args):
    """Blob centres (nm) from the strong-bias frames, using blob_fit's tracker."""
    a = bf.parse_args([str(args.dataset)])
    f0 = frames[0]
    a.k_sigma = 2.5 if bf.is_zoom(f0, a.fwhm_for(f0)) else 5.0
    a.max_blobs = 1 if bf.is_zoom(f0, a.fwhm_for(f0)) else 4
    strong = [f for f in frames if abs(f.bias) >= 0.8]
    dets = bf.preprocess(strong, a)
    # reindex so tracking works on the subset
    for i, f in enumerate(strong):
        for ch in f.raw:
            dets[(i, ch)] = dets.pop((f.index, ch))
        f.index = i
    tracks = bf.track_blobs(strong, dets, a)
    refs = {}
    for t in tracks:
        pts = np.array([h[:2] for h in t.hits.values()])
        refs[t.tid] = np.median(pts, axis=0)
    return refs, a.fwhm_for(f0)


def ref_mask(frame, refs, radius):
    X, Y = frame.coords()
    m = np.zeros(frame.shape, bool)
    for x, y in refs.values():
        m |= (X - x) ** 2 + (Y - y) ** 2 < radius ** 2
    return m


# --------------------------------------------------------------------------
# Transforms. Each takes a context dict and returns (image, blur_sigma_nm, kind)
# kind = "per-channel" (applied to trace and retrace separately) or "combined".
# --------------------------------------------------------------------------

def flat(img, ctx, order=0):
    return bf.flatten_lines(img, ctx["mask"], order=order)


def gsmooth(img, ctx, s_nm):
    return ndimage.gaussian_filter(img, s_nm / ctx["dx"])


def t_baseline(ctx, ch):
    return flat(ctx["raw"][ch], ctx), 0.0


def t_line_poly2(ctx, ch):
    return flat(ctx["raw"][ch], ctx, order=2), 0.0


def t_line_mean_then_col(ctx, ch):
    """Line flatten, then also subtract a per-column median (slow-axis drift)."""
    img = flat(ctx["raw"][ch], ctx)
    m = ctx["mask"]
    col = np.array([np.median(img[~m[:, j], j]) if (~m[:, j]).sum() > 10 else 0.0
                    for j in range(img.shape[1])])
    return img - ndimage.uniform_filter1d(col, 9)[None, :], 0.0


def t_line_std_norm(ctx, ch):
    """Line flatten, then divide each line by its robust noise (equalise streaky lines)."""
    img = flat(ctx["raw"][ch], ctx)
    m = ctx["mask"]
    s = np.array([bf.robust_std(img[j, ~m[j]]) if (~m[j]).sum() > 10 else np.nan
                  for j in range(img.shape[0])])
    s = np.where(np.isfinite(s) & (s > 0), s, np.nanmedian(s))
    return img / s[:, None] * np.median(s), 0.0


def t_gauss(s_nm):
    def f(ctx, ch):
        return gsmooth(flat(ctx["raw"][ch], ctx), ctx, s_nm), s_nm
    f.__name__ = f"gauss{s_nm:g}nm"
    return f


def t_median(size):
    def f(ctx, ch):
        return ndimage.median_filter(flat(ctx["raw"][ch], ctx), size=size), 0.0
    return f


def t_bin(n):
    """Block average n x n and upsample back (nearest); blur ~ box of n px."""
    def f(ctx, ch):
        img = flat(ctx["raw"][ch], ctx)
        h, w = (img.shape[0] // n) * n, (img.shape[1] // n) * n
        b = img[:h, :w].reshape(h // n, n, w // n, n).mean(axis=(1, 3))
        out = np.repeat(np.repeat(b, n, 0), n, 1)
        full = np.zeros_like(img)
        full[:h, :w] = out
        full[h:, :] = full[h - 1:h, :]
        full[:, w:] = full[:, w - 1:w]
        return full, n * ctx["dx"] / np.sqrt(12)  # box blur sigma
    return f


def t_fft_lowpass(cut_nm):
    """Butterworth low-pass in 2D Fourier space, cutoff wavelength cut_nm."""
    def f(ctx, ch):
        img = flat(ctx["raw"][ch], ctx)
        ny, nx = img.shape
        kx = np.fft.fftfreq(nx, ctx["dx"])
        ky = np.fft.fftfreq(ny, ctx["dy"])
        K = np.hypot(*np.meshgrid(kx, ky))
        H = 1 / (1 + (K * cut_nm) ** 8)
        return np.real(np.fft.ifft2(np.fft.fft2(img) * H)), 0.0
    return f


def t_fft_destripe(ctx, ch):
    """Suppress the kx = 0 column of the spectrum (pure line-to-line streaks) except low ky,
    then low-pass at 2 nm."""
    img = flat(ctx["raw"][ch], ctx)
    ny, nx = img.shape
    F = np.fft.fft2(img)
    kx = np.fft.fftfreq(nx, ctx["dx"])
    ky = np.fft.fftfreq(ny, ctx["dy"])
    KX, KY = np.meshgrid(kx, ky)
    stripe = (np.abs(KX) < 1.5 / (nx * ctx["dx"])) & (np.abs(KY) > 1 / 20.0)
    F[stripe] = 0
    K = np.hypot(KX, KY)
    F *= 1 / (1 + (K * 2.0) ** 8)
    return np.real(np.fft.ifft2(F)), 0.0


def t_wavelet(ctx, ch):
    from skimage.restoration import denoise_wavelet
    img = flat(ctx["raw"][ch], ctx)
    return denoise_wavelet(img, method="BayesShrink", mode="soft", wavelet="db4",
                           rescale_sigma=True), 0.0


def t_tv(weight_frac):
    def f(ctx, ch):
        from skimage.restoration import denoise_tv_chambolle
        img = flat(ctx["raw"][ch], ctx)
        s = bf.robust_std(img)
        return denoise_tv_chambolle(img / s, weight=weight_frac) * s, 0.0
    return f


def t_nlm(ctx, ch):
    from skimage.restoration import denoise_nl_means, estimate_sigma
    img = flat(ctx["raw"][ch], ctx)
    sig = estimate_sigma(img)
    return denoise_nl_means(img, h=0.8 * sig, sigma=sig, patch_size=5,
                            patch_distance=6, fast_mode=True), 0.0


def t_bilateral(ctx, ch):
    from skimage.restoration import denoise_bilateral
    img = flat(ctx["raw"][ch], ctx)
    lo = img.min()
    span = img.max() - lo
    out = denoise_bilateral((img - lo) / span, sigma_color=0.1, sigma_spatial=3)
    return out * span + lo, 0.0


# combined transforms (use both channels and/or the paired frame)

def c_avg_tr(ctx):
    return 0.5 * (flat(ctx["raw"]["trace"], ctx) + flat(ctx["raw"]["retrace"], ctx)), 0.0


def c_avg4(ctx):
    imgs = [flat(ctx["raw"][c], ctx) for c in ("trace", "retrace")]
    if ctx.get("pair") is not None:
        imgs += [flat(ctx["pair"][c], ctx) for c in ("trace", "retrace")]
    return np.mean(imgs, axis=0), 0.0


def c_avg4_gauss(s_nm):
    def f(ctx):
        img, _ = c_avg4(ctx)
        return gsmooth(img, ctx, s_nm), s_nm
    return f


def c_avg4_destripe_gauss(ctx):
    sub = dict(ctx)
    img, _ = c_avg4(ctx)
    sub["raw"] = {"trace": img}
    sub["mask"] = ctx["mask"]
    out, _ = t_fft_destripe(sub, "trace")
    return gsmooth(out, ctx, 1.0), 1.0


def c_avg4_wavelet(ctx):
    from skimage.restoration import denoise_wavelet
    img, _ = c_avg4(ctx)
    return denoise_wavelet(img, method="BayesShrink", mode="soft", wavelet="db4",
                           rescale_sigma=True), 0.0


def c_avg4_matched(ctx):
    """Matched filter: smooth with the blob's own Gaussian (sigma from strong frames)."""
    img, _ = c_avg4(ctx)
    s = ctx["fwhm_ref"] / FWHM_PER_SIGMA
    return gsmooth(img, ctx, s), s


PER_CHANNEL = {
    "baseline (line median)": t_baseline,
    "line poly2": t_line_poly2,
    "line + column": t_line_mean_then_col,
    "line std-normalised": t_line_std_norm,
    "gauss 0.7 nm": t_gauss(0.7),
    "gauss 1.5 nm": t_gauss(1.5),
    "median 5px": t_median(5),
    "bin 4x4": t_bin(4),
    "FFT low-pass 2 nm": t_fft_lowpass(2.0),
    "FFT destripe+LP": t_fft_destripe,
    "wavelet": t_wavelet,
    "TV": t_tv(0.6),
    "non-local means": t_nlm,
    "bilateral": t_bilateral,
}
COMBINED = {
    "avg trace+retrace": c_avg_tr,
    "avg 4 (T/R x 2 frames)": c_avg4,
    "avg4 + gauss 1 nm": c_avg4_gauss(1.0),
    "avg4 + destripe + gauss": c_avg4_destripe_gauss,
    "avg4 + wavelet": c_avg4_wavelet,
    "avg4 + matched filter": c_avg4_matched,
}


# --------------------------------------------------------------------------
# Fitting and scoring
# --------------------------------------------------------------------------

def fit_at(img, X, Y, x0, y0, fwhm_ref, move_nm, fixed_sigma=None):
    half = 1.5 * fwhm_ref
    sel = (np.abs(X - x0) < half) & (np.abs(Y - y0) < half)
    x, y, z = X[sel], Y[sel], img[sel]
    # bin to <= ~80x80 for speed
    if z.size > 6400:
        k = int(np.ceil(np.sqrt(z.size / 6400)))
        rows = np.unique(np.nonzero(sel)[0])
        cols = np.unique(np.nonzero(sel)[1])
        sub = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        x, y, z = (bf._bin(a[sub], k).ravel() for a in (X, Y, img))
    s0 = fwhm_ref / FWHM_PER_SIGMA
    c0 = float(np.median(z))
    near = (x - x0) ** 2 + (y - y0) ** 2 < (0.5 * s0) ** 2
    a0 = float(z[near].mean() - c0) if near.any() else 0.0
    try:
        if fixed_sigma is None:
            p0 = [c0, a0, x0, y0, s0, s0, 0.0]
            lo = [-np.inf, -np.inf, x0 - move_nm, y0 - move_nm, 0.15 * s0, 0.15 * s0, -np.pi / 2]
            hi = [np.inf, np.inf, x0 + move_nm, y0 + move_nm, 3 * s0, 3 * s0, np.pi / 2]
            p, cov = curve_fit(bf.gauss2d, (x, y), z, p0=p0, bounds=(lo, hi), maxfev=4000)
            sa, sb = p[4], p[5]
        else:
            def m(xy, c, a, xc, yc):
                return bf.gauss2d(xy, c, a, xc, yc, fixed_sigma, fixed_sigma, 0.0)
            p0 = [c0, a0, x0, y0]
            lo = [-np.inf, -np.inf, x0 - move_nm, y0 - move_nm]
            hi = [np.inf, np.inf, x0 + move_nm, y0 + move_nm]
            p, cov = curve_fit(m, (x, y), z, p0=p0, bounds=(lo, hi), maxfev=4000)
            sa = sb = fixed_sigma
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
    except (RuntimeError, ValueError):
        return None
    return {"amp": p[1], "amp_err": err[1], "x0": p[2], "y0": p[3],
            "fwhm": FWHM_PER_SIGMA * np.sqrt(sa * sb), "at_bound": bool(
                min(p[2] - lo[2], hi[2] - p[2], p[3] - lo[3], hi[3] - p[3]) < 1e-3)}


def null_positions(frame, refs, fwhm_ref, n, rng):
    half = 1.5 * fwhm_ref
    pts = []
    tries = 0
    while len(pts) < n and tries < 5000:
        tries += 1
        x = rng.uniform(half, frame.width_nm - half)
        y = rng.uniform(half, frame.height_nm - half)
        if all(np.hypot(x - rx, y - ry) > 2.2 * fwhm_ref for rx, ry in refs.values()):
            pts.append((x, y))
    return pts


def score(img, frame, refs, fwhm_ref, nulls, blur, fixed_sigma=None):
    X, Y = frame.coords()
    move = 0.35 * fwhm_ref
    null_amps = []
    for (x, y) in nulls:
        r = fit_at(img, X, Y, x, y, fwhm_ref, move, fixed_sigma)
        if r is not None:
            null_amps.append(r["amp"])
    null_amps = np.array(null_amps)
    # robust spread of null amplitudes
    spread = bf.robust_std(null_amps) if null_amps.size > 5 else np.nan
    centre = np.median(null_amps) if null_amps.size else 0.0
    out = {}
    for tid, (x, y) in refs.items():
        r = fit_at(img, X, Y, x, y, fwhm_ref, move, fixed_sigma)
        if r is None:
            out[tid] = None
            continue
        r["z"] = (r["amp"] - centre) / spread if spread else np.nan
        r["null_fp"] = float(np.mean(np.abs(null_amps - centre) >= abs(r["amp"] - centre))) \
            if null_amps.size else np.nan
        r["fwhm_corr"] = float(np.sqrt(max(r["fwhm"] ** 2 - (FWHM_PER_SIGMA * blur) ** 2, 0)))
        r["null_spread"] = spread
        out[tid] = r
    return out


# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="1")
    p.add_argument("--vmin", type=float, default=-0.5)
    p.add_argument("--vmax", type=float, default=0.5)
    p.add_argument("--nulls", type=int, default=30)
    p.add_argument("--one-per-bias", action="store_true",
                   help="use only the first frame of each bias step (faster)")
    p.add_argument("--only", nargs="*", help="restrict to these method names")
    p.add_argument("--outdir", default=str(ROOT / "experiments" / "output"))
    args = p.parse_args(argv)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    frames = bf.load_dataset(args.dataset, ["trace", "retrace"])
    refs, fwhm_guess = reference_positions(frames, args)
    print("reference blob positions (nm):", {k: tuple(np.round(v, 1)) for k, v in refs.items()})
    # reload (reference_positions reindexed)
    frames = bf.load_dataset(args.dataset, ["trace", "retrace"])
    test = [f for f in frames if args.vmin - 1e-6 <= f.bias <= args.vmax + 1e-6]
    if args.one_per_bias:
        seen, keep = set(), []
        for f in test:
            if round(f.bias, 2) not in seen:
                seen.add(round(f.bias, 2))
                keep.append(f)
        test = keep
    by_bias = {}
    for f in frames:
        by_bias.setdefault(round(f.bias, 2), []).append(f)

    # reference width: median FWHM at strong positive bias (from blob_fit-style fits)
    fwhm_ref = fwhm_guess
    rng = np.random.default_rng(0)
    rows = []
    methods = list(PER_CHANNEL) + list(COMBINED) + ["avg4 + fixed-width fit", "avg4+gauss1 + fixed-width fit"]
    if args.only:
        methods = [m for m in methods if m in args.only]
    timings = {m: 0.0 for m in methods}
    examples = {}
    for f in test:
        pair = [g for g in by_bias[round(f.bias, 2)] if g is not f]
        ctx = {"raw": f.raw, "pair": pair[0].raw if pair else None, "dx": f.dx, "dy": f.dy,
               "mask": ref_mask(f, refs, fwhm_ref), "fwhm_ref": fwhm_ref}
        nulls = null_positions(f, refs, fwhm_ref, args.nulls, rng)
        for m in methods:
            t0 = time.time()
            if m in PER_CHANNEL:
                res_ch = {}
                for ch in ("trace", "retrace"):
                    img, blur = PER_CHANNEL[m](ctx, ch)
                    res_ch[ch] = score(img, f, refs, fwhm_ref, nulls, blur)
                    if ch == "trace":
                        examples[(f.name, m)] = img
                for tid in refs:
                    rt, rr = res_ch["trace"][tid], res_ch["retrace"][tid]
                    if rt is None:
                        continue
                    row = dict(rt)
                    row["trace_retrace"] = (abs(rt["amp"] - rr["amp"]) / max(1e-12, 0.5 * abs(rt["amp"] + rr["amp"]))
                                            if rr else np.nan)
                    rows.append({"frame": f.name, "bias": f.bias, "method": m, "track": tid, **row})
            else:
                fixed = None
                if m.endswith("fixed-width fit"):
                    fixed = fwhm_ref / FWHM_PER_SIGMA
                    base = c_avg4 if m.startswith("avg4 +") else c_avg4_gauss(1.0)
                    img, blur = base(ctx)
                    if blur:
                        fixed = np.sqrt(fixed ** 2 + blur ** 2)
                else:
                    img, blur = COMBINED[m](ctx)
                examples[(f.name, m)] = img
                res = score(img, f, refs, fwhm_ref, nulls, blur, fixed)
                for tid, r in res.items():
                    if r is not None:
                        rows.append({"frame": f.name, "bias": f.bias, "method": m, "track": tid,
                                     "trace_retrace": np.nan, **r})
            timings[m] += time.time() - t0
        print(f"  {f.name} {f.bias:+.2f} V done")

    keys = ["frame", "bias", "method", "track", "amp", "amp_err", "z", "null_fp", "null_spread",
            "fwhm", "fwhm_corr", "x0", "y0", "at_bound", "trace_retrace"]
    tag = f"dataset{args.dataset}"
    with open(out / f"{tag}_transition_scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items() if k in keys})

    summarise(rows, methods, refs, timings, out, tag)
    plot_examples(examples, test, methods, refs, fwhm_ref, out, tag)
    plot_vs_bias(rows, methods, refs, fwhm_ref, out, tag)
    print(f"wrote {out}")


def summarise(rows, methods, refs, timings, out, tag):
    lines = ["method | median |z| | frames |z|>5 | FWHM spread (nm, IQR) | centre scatter (nm) | T/R amp diff | s/frame"]
    stats = []
    nframes = len({r["frame"] for r in rows})
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        z = np.array([abs(r["z"]) for r in rs])
        fw = np.array([r["fwhm_corr"] for r in rs if abs(r["z"]) > 3])
        cen = []
        for tid, (x, y) in refs.items():
            pts = np.array([(r["x0"], r["y0"]) for r in rs if r["track"] == tid])
            if len(pts):
                cen.append(np.median(np.hypot(pts[:, 0] - np.median(pts[:, 0]), pts[:, 1] - np.median(pts[:, 1]))))
        tr = np.array([r["trace_retrace"] for r in rs if np.isfinite(r.get("trace_retrace", np.nan))])
        iqr = np.subtract(*np.percentile(fw, [75, 25])) if fw.size > 3 else np.nan
        stats.append((m, np.median(z), np.mean(z > 5), iqr, np.mean(cen) if cen else np.nan,
                      np.median(tr) if tr.size else np.nan, timings[m] / max(1, nframes)))
    stats.sort(key=lambda s: -s[1])
    for s in stats:
        lines.append(f"{s[0]} | {s[1]:.1f} | {100 * s[2]:.0f}% | {s[3]:.2f} | {s[4]:.2f} | "
                     f"{'-' if not np.isfinite(s[5]) else f'{s[5]:.2f}'} | {s[6]:.2f}")
    txt = "\n".join(lines)
    (out / f"{tag}_transition_summary.txt").write_text(txt + "\n")
    print(txt)


def plot_examples(examples, test, methods, refs, fwhm_ref, out, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # pick the frame closest to -0.1 V and +0.1 V as showcases
    for target in (-0.1, 0.1, 0.3):
        f = min(test, key=lambda g: abs(g.bias - target))
        ms = [m for m in methods if (f.name, m) in examples]
        ncol = 5
        nrow = int(np.ceil(len(ms) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 3.1 * nrow), squeeze=False)
        for ax, m in zip(axes.flat, ms):
            img = examples[(f.name, m)]
            lo, hi = np.percentile(img, [1, 99])
            ax.imshow(img, origin="lower", cmap="inferno", vmin=lo, vmax=hi,
                      extent=[0, f.width_nm, 0, f.height_nm])
            for x, y in refs.values():
                ax.add_patch(plt.Circle((x, y), fwhm_ref / 2, fill=False, ec="#00e5ff", lw=0.6, ls=":"))
            ax.set_title(m, fontsize=8)
            ax.set_xticks([]), ax.set_yticks([])
        for ax in axes.flat[len(ms):]:
            ax.axis("off")
        fig.suptitle(f"{tag} {f.name} V = {f.bias:+.2f} V: transformed images (dotted circles = "
                     f"blob positions from strong-bias frames)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{tag}_transforms_{f.name}.png", dpi=110)
        plt.close(fig)


def plot_vs_bias(rows, methods, refs, fwhm_ref, out, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [m for m in ["baseline (line median)", "avg 4 (T/R x 2 frames)", "gauss 1.5 nm",
                        "avg4 + gauss 1 nm", "avg4 + destripe + gauss", "avg4 + wavelet",
                        "avg4 + matched filter", "non-local means", "avg4 + fixed-width fit"] if m in methods]
    fig, axes = plt.subplots(3, len(refs), figsize=(6.5 * len(refs), 9), squeeze=False, sharex=True)
    for j, tid in enumerate(refs):
        for i, m in enumerate(show):
            rs = sorted([r for r in rows if r["method"] == m and r["track"] == tid], key=lambda r: r["bias"])
            if not rs:
                continue
            v = np.array([r["bias"] for r in rs]) + (i - len(show) / 2) * 0.006
            col = f"C{i}"
            axes[0, j].plot(v, [r["amp"] * 1e3 for r in rs], "o-", ms=3, lw=0.8, color=col, label=m)
            axes[1, j].plot(v, [r["z"] for r in rs], "o-", ms=3, lw=0.8, color=col)
            ok = [r for r in rs if abs(r["z"]) > 3]
            axes[2, j].plot([r["bias"] + (i - len(show) / 2) * 0.006 for r in ok],
                            [r["fwhm_corr"] for r in ok], "o", ms=3, color=col)
        axes[0, j].set_title(f"blob {tid}", fontsize=10)
        axes[0, j].set_ylabel("amplitude (pA)")
        axes[1, j].set_ylabel("z = A / null spread")
        axes[1, j].axhspan(-3, 3, color="0.9", zorder=0)
        axes[2, j].set_ylabel("FWHM, blur removed (nm)\n(only |z| > 3)")
        axes[2, j].set_ylim(0, 3 * fwhm_ref)
        axes[2, j].set_xlabel("bias (V)")
        for ax in axes[:, j]:
            ax.axhline(0, color="0.6", lw=0.5)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{tag}: Gaussian fits near the sign transition for different image transforms", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f"{tag}_transition_vs_bias.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
