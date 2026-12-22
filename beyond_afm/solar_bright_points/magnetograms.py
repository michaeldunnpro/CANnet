"""Hinode NFI Stokes V maps on the G-band grid: a magnetic truth for bright points.

    python beyond_afm/solar_bright_points/magnetograms.py fetch      # nearest V frame for every G-band frame
    python beyond_afm/solar_bright_points/magnetograms.py register   # -> data/hinode_sets/<role>/v_on_g.npz + check figure

Magnetic bright points are G-band brightenings ON strong magnetic flux. The narrow-band filter imager
(NFI) took circular-polarisation (Stokes V) maps in the same hours as the G-band frames:

| role | line | product | sampling |
|---|---|---|---|
| test (2007-03-01 10 UT) | Fe I 6302 (Lande g 2.5) | FGSIV, shutterless I and V, 32 x 82 arcsec | 0.079 arcsec/px |
| train, clf (2007-09-10 12, 13 UT) | Na I D1 5896 (g 1.33) | FGIV, shuttered I and V, 82 x 82 arcsec | 0.079 arcsec/px |
| plage (2007-02-27 13 UT, NOAA 10944 two days before the test) | Fe I 6302 | FGSIV, as the test hour | 0.079 arcsec/px |

The test hour uses a different line from the training hours, so a net taught with Na D labels is
scored against an independent magnetogram. V is put on the co-aligned G-band grid with the FITS
pointing (both imagers share the 0.41 deg roll, so it is a scale + shift), then a global BFI-NFI
offset is fitted per hour by cross-correlating |V| with the G-band small-scale brightness.

Units: signal to noise of V smoothed over 1 NFI px, after its large-scale level (scattered sunspot
light, the unipolar moat field) is subtracted: >= 5 is clearly magnetic. On the test hour the shutterless I is unusable (zero over most of the frame), so V is
not divided by I there; in sigma units this does not matter.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "prototype"), str(HERE.parent), str(HERE)]
from real_backgrounds import DATA, SETS, load_set  # noqa: E402
from real_hinode import BASE  # noqa: E402

KIND = {"test": "FGSIV", "train": "FGIV", "clf": "FGIV", "plage": "FGSIV", "test2": "FGSIV", "nov16": "FGIV",
        "train11": "FGIV", "quiet2": "FGIV", "quiet3": "FGIV"}
from more_hours import registry as _more  # noqa: E402
KIND.update({r: c["kind"] for r, c in _more().items()})
SEARCH = 60  # G px: largest BFI-NFI offset searched


def tsec(name):
    m = re.search(r"\d{8}_(\d\d)(\d\d)(\d\d\.\d)", name)
    return 3600 * int(m[1]) + 60 * int(m[2]) + float(m[3])


def cmd_fetch(a):
    for role in a.only or KIND:
        day, hour, _ = SETS[role]
        url = f"{BASE}/{day}/{KIND[role]}/H{hour:02d}00"
        html = subprocess.run(["curl", "-s", "-m", "60", url + "/"], capture_output=True, text=True, check=True).stdout
        names = sorted(set(re.findall(KIND[role] + r"[0-9_.]+\.fits", html)))
        gs = sorted((DATA / role / "g").glob("*.fits"))
        want = sorted({min(names, key=lambda v: abs(tsec(v) - tsec(g.name))) for g in gs})
        (DATA / role / "v").mkdir(parents=True, exist_ok=True)
        for v in want:
            if not (DATA / role / "v" / v).exists():
                subprocess.run(["curl", "-s", "-m", "300", "-o", str(DATA / role / "v" / v), f"{url}/{v}"], check=True)
        gaps = [min(abs(tsec(v) - tsec(g.name)) for v in want) for g in gs]
        print(f"{role}: {len(want)} {KIND[role]} frames for {len(gs)} G-band frames, "
              f"time gap median {np.median(gaps):.0f} s, max {max(gaps):.0f} s", flush=True)


def _v_sigma(f, subtract_large=True, sp_like=False):
    """Stokes V of one NFI file as a signal-to-noise map: V smoothed over 1 NFI px, minus its large-scale
    level (scattered sunspot light, the unipolar moat field), over the smoothed pixel noise."""
    from astropy.io import fits
    d = fits.getdata(f).astype(np.float32)
    noise = fits.getheader(f).get("NOISE")
    if noise is not None:  # SP map (sp_hours.py): [continuum I,] V amplitude, noise set by its maker
        V = d[-1]
        small = ndimage.zoom(V, 0.25, order=1)
        large = ndimage.zoom(ndimage.median_filter(small, 11), np.array(V.shape) / small.shape, order=1)
        return (V - large) / float(noise)
    if d.ndim == 2:  # FGMG magnetogram: already V / I
        V = d
    else:
        I, V = d[0], d[1]
        if np.mean(I > 0.5 * np.median(I[I > 0])) > 0.9:  # shuttered I and V: use V / I
            V = V / np.maximum(I, 0.5 * np.median(I))
    if sp_like:  # round 12 check: the NFI label at the SP's pixel size (2x2 bins, ~0.32"), same pipeline
        ny, nx = (V.shape[0] // 2) * 2, (V.shape[1] // 2) * 2
        Vb = V[:ny, :nx].reshape(ny // 2, 2, nx // 2, 2).mean((1, 3))
        small = ndimage.zoom(Vb, 0.25, order=1)
        large = ndimage.zoom(ndimage.median_filter(small, 11), np.array(Vb.shape) / small.shape, order=1)
        hp = Vb - ndimage.median_filter(Vb, 5)
        noise = 1.4826 * np.median(np.abs(hp - np.median(hp)))
        out = np.full(V.shape, np.nan, np.float32)
        out[:ny, :nx] = ndimage.zoom((ndimage.gaussian_filter(Vb, 1.0) - large) / (0.282 * noise), 2, order=1)[:ny, :nx]
        return out
    small = ndimage.zoom(V, 0.25, order=1)
    large = ndimage.zoom(ndimage.median_filter(small, 11), np.array(V.shape) / small.shape, order=1)
    hp = V - ndimage.median_filter(V, 5)
    noise = 1.4826 * np.median(np.abs(hp - np.median(hp)))
    if not subtract_large:  # round 11 check: one zero level for the map instead of the local large-scale level
        Vs = ndimage.gaussian_filter(V, 1.0)
        return (Vs - zero_level(Vs)) / (0.282 * noise)
    return (ndimage.gaussian_filter(V, 1.0) - large) / (0.282 * noise)  # 0.282: white noise after the 1-px smoothing


def clipped_noise(x, k=3.0, n=10):
    """Noise of a map with strong field in part of it: the MAD, re-estimated on the pixels within k of it.
    A plain whole-map MAD is inflated wherever much of the map is magnetic (plage, sunspots)."""
    x = x[np.isfinite(x)]
    m, sg = np.median(x), 1.4826 * np.median(np.abs(x - np.median(x)))
    for _ in range(n):
        q = x[np.abs(x - m) < k * sg]
        m, sg = np.median(q), 1.4826 * np.median(np.abs(q - np.median(q)))
    return float(sg)


def zero_level(p):
    """Most common value: the middle of the narrowest interval that holds a fifth of the pixels (from the
    magnetogram thread's pairs.py: in one-signed plage the median is not zero, the mode of the quiet part is)."""
    q = np.sort(p[np.isfinite(p)].ravel())[::7]
    k = len(q) // 5
    i = int(np.argmin(q[k:] - q[:-k]))
    return float(np.median(q[i:i + k]))


def _pix_map(hg, hv, shape, off=(0.0, 0.0)):
    """V-image (row, col) for every raw G-band pixel; off = (dy, dx) arcsec added to the solar position."""
    r, c = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    x = hg["CRVAL1"] + (c + 1 - hg["CRPIX1"]) * hg["CDELT1"] + off[1]
    y = hg["CRVAL2"] + (r + 1 - hg["CRPIX2"]) * hg["CDELT2"] + off[0]
    return (hv["CRPIX2"] - 1 + (y - hv["CRVAL2"]) / hv["CDELT2"],
            hv["CRPIX1"] - 1 + (x - hv["CRVAL1"]) / hv["CDELT1"])


def v_on_g(gfile, vfile, shape, shift, off=(0.0, 0.0), subtract_large=True, sp_like=False):
    """V/sigma on the CO-ALIGNED G-band grid of this frame (aligned = raw shifted by `shift`), NaN outside."""
    from astropy.io import fits
    hg, hv = fits.getheader(gfile), fits.getheader(vfile)
    rv, cv = _pix_map(hg, hv, shape, off)
    rv = ndimage.shift(rv, shift, order=1, mode="nearest")  # aligned(p) = raw(p - shift)
    cv = ndimage.shift(cv, shift, order=1, mode="nearest")
    return ndimage.map_coordinates(_v_sigma(vfile, subtract_large, sp_like), [rv, cv], order=1, mode="constant", cval=np.nan)


def i_on_g(gfile, vfile, shape, shift, off=(0.0, 0.0)):
    """NFI Stokes I (shuttered FGIV only) on the co-aligned G-band grid, NaN outside; None if no I plane."""
    from astropy.io import fits
    d = fits.getdata(vfile).astype(np.float32)
    if d.ndim != 3 or np.mean(d[0] > 0.5 * np.median(d[0][d[0] > 0])) < 0.5:  # shutterless: I plane mostly empty
        return None
    hg, hv = fits.getheader(gfile), fits.getheader(vfile)
    rv, cv = _pix_map(hg, hv, shape, off)
    rv = ndimage.shift(rv, shift, order=1, mode="nearest")
    cv = ndimage.shift(cv, shift, order=1, mode="nearest")
    return ndimage.map_coordinates(d[0], [rv, cv], order=1, mode="constant", cval=np.nan)


def flat_hp(img, ok, s_small, s_large=25.0, s_flat=60.0):
    """Limb-darkening corrected band-pass: divide by a wide normalised-convolution background, then keep
    scales between s_small and s_large (granulation, pores, spot edges)."""
    a = np.where(ok, img, 0.0)
    w = ndimage.gaussian_filter(ok.astype(np.float32), s_flat)
    bg = ndimage.gaussian_filter(a, s_flat) / np.maximum(w, 1e-3)
    f = np.where(ok, a / np.maximum(bg, 1e-3), 1.0)
    return np.where(ok, ndimage.gaussian_filter(f, s_small) - ndimage.gaussian_filter(f, s_large), 0.0)


def fit_offset_i(G, Is, cover):
    """Global (dy, dx) in G px lining NFI Stokes I up with the G band (both limb-darkening corrected):
    an intensity-intensity cross-correlation that needs no magnetic signal, for limb hours where |V| is weak.
    Returns the offset, the peak z, and the sign of the correlation (line-wing I can show reversed granulation)."""
    acc = None
    for g, im in zip(G, Is):
        ok = np.isfinite(im) & cover
        if ok.mean() < 0.1:
            continue
        ok = ndimage.binary_erosion(ok, iterations=10)
        a, b = flat_hp(np.nan_to_num(im), ok, 1.0), flat_hp(g, ok, 3.0)
        xc = np.real(np.fft.ifft2(np.fft.fft2(b) * np.conj(np.fft.fft2(a))))
        acc = xc if acc is None else acc + xc
    acc = np.fft.fftshift(acc)
    cy, cx = np.array(acc.shape) // 2
    win = acc[cy - SEARCH:cy + SEARCH + 1, cx - SEARCH:cx + SEARCH + 1]
    out = []
    for sign in (1, -1):
        w = sign * win
        iy, ix = np.unravel_index(np.argmax(w), w.shape)
        out.append((np.array([iy - SEARCH, ix - SEARCH], float), float((w.max() - w.mean()) / w.std()), sign))
    return max(out, key=lambda o: o[1])


def small_scale(g):
    """G-band brightness on bright-point scales (compact, above the local lane level)."""
    return np.clip(ndimage.gaussian_filter(g, 1.5) - ndimage.gaussian_filter(g, 6.0), 0, None)


def fit_offset(G, Vs, mask, near=None, radius=12):
    """Global (dy, dx) in G px that best lines |V| up with G-band small-scale brightness (FFT cross-correlation).
    With `near` (an offset from Stokes I), only offsets within `radius` px of it are searched; z is still
    measured against the whole +-SEARCH window."""
    acc = None
    for g, v in zip(G, Vs):
        if np.mean(np.isfinite(v) & mask) < 0.1:  # V does not cover this frame (pointing changed)
            continue
        a = np.where(mask & np.isfinite(v), np.abs(np.nan_to_num(v)), 0)
        a = np.clip(a, 0, 30)
        b = np.where(mask, small_scale(g), 0)
        a, b = a - a[a > 0].mean() * (a > 0), b - b[mask].mean() * mask
        xc = np.real(np.fft.ifft2(np.fft.fft2(b) * np.conj(np.fft.fft2(a))))
        acc = xc if acc is None else acc + xc
    acc = np.fft.fftshift(acc)
    cy, cx = np.array(acc.shape) // 2
    win = acc[cy - SEARCH:cy + SEARCH + 1, cx - SEARCH:cx + SEARCH + 1]
    look = win
    if near is not None:
        yy, xx = np.mgrid[-SEARCH:SEARCH + 1, -SEARCH:SEARCH + 1]
        look = np.where(np.hypot(yy - near[0], xx - near[1]) <= radius, win, -np.inf)
    iy, ix = np.unravel_index(np.argmax(look), win.shape)
    z = (win[iy, ix] - win.mean()) / win.std()
    return np.array([iy - SEARCH, ix - SEARCH], float), float(z)


def fit_offset_wide(gfile, vfile, pad=40.0, plane=0):
    """(dy, dx) arcsec to add to the G-band solar position to land on the same feature in an SP map, from
    the cross-correlation of the band-passed G band (degraded to the SP pixel) with the SP plane (0 =
    continuum) over +-pad arcsec, with a parabolic sub-pixel peak; and the peak's z score. SP pointing can
    be off by 20 arcsec, far past SEARCH."""
    from astropy.io import fits
    from scipy.signal import fftconvolve
    hg, hv = fits.getheader(gfile), fits.getheader(vfile)
    G = fits.getdata(gfile).astype(np.float32)
    src = fits.getdata(vfile).astype(np.float32)[plane]
    s = float(hv["CDELT1"])
    x0 = hg["CRVAL1"] + (1 - hg["CRPIX1"]) * hg["CDELT1"]
    y0 = hg["CRVAL2"] + (1 - hg["CRPIX2"]) * hg["CDELT2"]
    nx, ny = int(G.shape[1] * hg["CDELT1"] / s), int(G.shape[0] * hg["CDELT2"] / s)
    Gd = ndimage.zoom(ndimage.gaussian_filter(G, s / hg["CDELT1"] / 2), (ny / G.shape[0], nx / G.shape[1]), order=1)
    P = int(pad / s)
    rr = (y0 + np.arange(-P, ny + P) * s - hv["CRVAL2"]) / hv["CDELT2"] + hv["CRPIX2"] - 1
    cc = (x0 + np.arange(-P, nx + P) * s - hv["CRVAL1"]) / hv["CDELT1"] + hv["CRPIX1"] - 1
    R, C = np.meshgrid(rr, cc, indexing="ij")
    S = ndimage.map_coordinates(src, [R, C], order=1, cval=np.nan)
    ok = np.isfinite(S)
    S = np.where(ok, S, np.nanmedian(S))

    def bp(x):
        return ndimage.gaussian_filter(x, 1) - ndimage.gaussian_filter(x, 8)
    a = bp(Gd)
    a = (a - a.mean()) / a.std()
    xc = fftconvolve(np.where(ok, bp(S), 0), a[::-1, ::-1], mode="valid")
    iy, ix = np.unravel_index(np.argmax(xc), xc.shape)

    def sub(m, p, q):
        d = m - 2 * p + q
        return 0.0 if d == 0 else 0.5 * (m - q) / d
    fy = sub(xc[iy - 1, ix], xc[iy, ix], xc[iy + 1, ix]) if 0 < iy < xc.shape[0] - 1 else 0.0
    fx = sub(xc[iy, ix - 1], xc[iy, ix], xc[iy, ix + 1]) if 0 < ix < xc.shape[1] - 1 else 0.0
    z = float((xc.max() - xc.mean()) / xc.std())
    return np.array([(iy + fy - P) * s, (ix + fx - P) * s]), z, bool(min(iy, ix) == 0 or iy == xc.shape[0] - 1 or ix == xc.shape[1] - 1)


def cmd_register(a):
    from astropy.io import fits
    for role in a.only or KIND:
        G, CA, qm, times, shifts = load_set(role, with_shifts=True)
        gs = sorted((DATA / role / "g").glob("*.fits"))
        vs = sorted((DATA / role / "v").glob("*.fits"))
        pick = [min(vs, key=lambda v: abs(tsec(v.name) - tsec(g.name))) for g in gs]
        shape = G[0].shape
        cd = fits.getheader(gs[0])["CDELT1"]
        V0 = [v_on_g(g, v, shape, s) for g, v, s in zip(gs, pick, shifts)]
        # pixel shift of the V map on the G grid -> arcsec offset of the solar position (opposite sign)
        sel = list(range(0, len(G), max(1, len(G) // 8)))
        pix, z = fit_offset([G[i] for i in sel], [V0[i] for i in sel], qm)
        if "NOISE" in fits.getheader(pick[0]):  # SP map: wide continuum search, one offset for the hour
            fits_ = [fit_offset_wide(gs[i], pick[i]) for i in sel]
            offs = np.array([f[0] for f in fits_])
            off = tuple(np.median(offs, 0))
            z = float(np.median([f[1] for f in fits_]))
            pix = -np.array(off) / cd
            print(f"{role}: SP continuum offset per frame (arcsec) {offs.round(2).tolist()}, z {[round(f[1], 1) for f in fits_]}"
                  f"{'; PEAK AT SEARCH EDGE' if any(f[2] for f in fits_) else ''}", flush=True)
        elif a.by_i or a.check_i:
            I0 = [i_on_g(gs[i], pick[i], shape, shifts[i]) for i in sel]
            if any(x is None for x in I0):
                print(f"{role}: no usable Stokes I plane; keeping the |V| offset", flush=True)
                if a.check_i:
                    continue
            else:
                pi, zi, sg = fit_offset_i([G[i] for i in sel], I0, np.ones(shape, bool))
                print(f"{role}: offset from |V| {pix} (z {z:.1f}); from limb-corrected I {pi} (z {zi:.1f}, sign {sg:+d})", flush=True)
                if a.check_i:
                    continue
                pix, z = fit_offset([G[i] for i in sel], [V0[i] for i in sel], qm, near=pi)
                print(f"{role}: |V| searched within 12 px of the I offset: {pix} (z {z:.1f})", flush=True)
        if "NOISE" not in fits.getheader(pick[0]):
            off = (-pix[0] * cd, -pix[1] * cd)
        V = np.stack([v_on_g(g, v, shape, s, off) for g, v, s in zip(gs, pick, shifts)]).clip(-999, 999).astype(np.float16)
        cov = np.isfinite(V[0].astype(np.float32)) & qm
        np.savez_compressed(DATA / role / "v_on_g.npz", v=V, off_arcsec=np.array(off), z=z,
                            dt=np.array([tsec(v.name) - tsec(g.name) for g, v in zip(gs, pick)]))
        b = np.concatenate([small_scale(G[i])[cov] for i in sel])
        vv = np.concatenate([np.abs(V[i].astype(np.float32))[cov] for i in sel])
        hi = b > np.percentile(b, 99)
        print(f"{role}: BFI-NFI offset {pix} G px = ({off[0]:.2f}, {off[1]:.2f}) arcsec, peak z {z:.1f}; "
              f"quiet area with V {cov.mean():.2f} of frame; |V|>5 sigma on {np.mean(vv > 5):.3f} of it, "
              f"on {np.mean(vv[hi] > 5):.3f} of the brightest 1 % small-scale G-band pixels", flush=True)
        _check_fig(role, G[len(G) // 2], V[len(G) // 2].astype(np.float32), qm)


def _check_fig(role, g, v, qm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = REPO / "out" / "beyond_afm" / "solar_real" / "magnetograms"
    out.mkdir(parents=True, exist_ok=True)
    ys, xs = np.nonzero(np.isfinite(v) & qm)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    sl = (slice(max(0, cy - 150), cy + 150), slice(max(0, cx - 150), cx + 150))
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(g[sl], cmap="gray", origin="lower", vmin=600, vmax=1500)
    ax[0].contour(np.abs(np.nan_to_num(v[sl])), levels=[5], colors="r", linewidths=0.6)
    ax[0].set_title(f"{role}: G band, |V| = 5 sigma contour")
    ax[1].imshow(v[sl], cmap="RdBu_r", origin="lower", vmin=-15, vmax=15)
    ax[1].set_title("V / sigma on the G-band grid")
    for x in ax:
        x.set_xticks([]), x.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / f"check_{role}.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    for n in ("fetch", "register"):
        q = sp.add_parser(n)
        q.add_argument("--only", nargs="*")
        if n == "register":
            q.add_argument("--by-i", action="store_true",
                           help="search |V| only near the offset from limb-corrected Stokes I (limb hours)")
            q.add_argument("--check-i", action="store_true", help="print both offsets, write nothing")
    a = p.parse_args(argv)
    return {"fetch": cmd_fetch, "register": cmd_register}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
