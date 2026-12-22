"""Image / magnetogram pairs for the predicted-magnetogram experiment.

    python beyond_afm/solar_magnetograms/pairs.py build [--only quiet3 ...]   # after magnetograms.py register

One file per Hinode hour, data/magnetogram_pairs/<hour>.npz, up to MAX_FRAMES frames each:

  g      (n, 3, H, W)      co-aligned G band a minute before, at, and a minute after (quiet Sun = 1)
  v      (n, H/2, W/2)     Stokes V in percent of I on the G-band grid binned 2 x 2 (0.107 arcsec), minus one
                           constant per frame (its most common value, the instrument's zero level). Unlike
                           magnetograms._v_sigma, the local background is NOT subtracted: inside plage and
                           sunspots that would carve holes of false opposite polarity into one-signed field.
                           Every hour is smoothed to the same resolution (Gaussian sigma 0.158 arcsec).
  ok     (n, H/2, W/2)     where V exists and the G triplet is inside the field
  spot   (H/2, W/2)        sunspots and pores (real_hinode.quiet_mask inverted, no margin)
  mu     cosine of the angle from disc centre; nad = 1 for the Na D line; vpix = V pixel size (arcsec)

SP hours (extra_hours.py): the slit crosses the window in 10 to 40 minutes, so each G frame is paired only with
the strip that was measured within SP_DT seconds of it (ok is False elsewhere).

GROUP says which hours show the same region of the Sun. Folds hold out whole groups.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "solar_bright_points")]
import extra_hours  # noqa: E402
extra_hours.install()
from real_backgrounds import DATA, load_set  # noqa: E402
from magnetograms import KIND, tsec  # noqa: E402
from experts import HOURS, REGION  # noqa: E402

OUT = REPO / "beyond_afm" / "data" / "magnetogram_pairs"
MAX_FRAMES = 8
DT = 60.0
SP_DT = 200.0
SLESS_I = 4944.0


def group(hour):
    if extra_hours.group(hour):
        return extra_hours.group(hour)
    day = HOURS[hour][0] if hour in HOURS else {"clf": "2007-09-10"}[hour]
    return REGION.get(day, day)


def bin2(a):
    h, w = a.shape[-2] // 2 * 2, a.shape[-1] // 2 * 2
    a = a[..., :h, :w]
    return a.reshape(*a.shape[:-2], h // 2, 2, w // 2, 2).mean((-3, -1))


def header(hour):
    import datetime as dt
    from astropy.io import fits
    from round9 import rsun_arcsec
    h = fits.getheader(sorted((DATA / hour / "g").glob("*.fits"))[0])
    hv = fits.getheader(sorted((DATA / hour / "v").glob("*.fits"))[0])
    x = h["CRVAL1"] + (h["NAXIS1"] / 2 + 0.5 - h["CRPIX1"]) * h["CDELT1"]
    y = h["CRVAL2"] + (h["NAXIS2"] / 2 + 0.5 - h["CRPIX2"]) * h["CDELT2"]
    r = np.hypot(x, y) / rsun_arcsec(dt.date.fromisoformat(h["DATE_OBS"][:10]))
    return dict(x=float(x), y=float(y), mu=float(np.sqrt(max(0.0, 1 - r * r))),
                nad=int("5896" in str(hv.get("WAVE"))), vpix=float(hv["CDELT1"]), date=h["DATE_OBS"])


def zero_level(p):
    """Most common value: the middle of the narrowest interval that holds a fifth of the pixels."""
    q = np.sort(p.ravel())[::7]
    k = len(q) // 5
    i = int(np.argmin(q[k:] - q[:-k]))
    return float(np.median(q[i:i + k]))


def v_percent(f, shuttered):
    """-> V in percent of I, smoothed to a sigma of 0.158 arcsec, zero level removed; and its noise.
    The shutterless (FGSIV) files have no usable I plane. Its level there is one constant (all our frames have the
    same exposure settings), SLESS_I counts, scaled once from the photon noise of V (which goes as sqrt(I)) and the
    shuttered Fe I hours: 8.4 counts of noise at I = 2480. (Until 22 Dec 2026 it was estimated per frame; V is
    stored in whole counts, so that jumped by 26 % at random between frames.)"""
    from astropy.io import fits
    I, V = fits.getdata(f).astype(np.float32)
    sp = "SP" in str(fits.getheader(f).get("WAVE"))
    if sp:  # SP's own V amplitude over the local continuum, in the common percent (sp_scale.py)
        c = ndimage.gaussian_filter(I, 0.3 / float(fits.getheader(f)["CDELT1"])) / np.percentile(I[I > 0], 70)
        V = V / np.maximum(c, 0.1) / json.loads((HERE / "scale.json").read_text())["sp_units_per_percent"]
        I, shuttered = np.full_like(V, 100.0), True
    px = float(fits.getheader(f)["CDELT1"])
    hp = V - ndimage.median_filter(V, 5)
    s = 1.4826 * np.median(np.abs(hp - np.median(hp)))
    if shuttered:
        med = np.percentile(I, 75)
        p = 100 * V / np.maximum(I, 0.2 * med)
    else:
        med = SLESS_I
        p = 100 * V / med
    p = ndimage.gaussian_filter(p, 0.158 / px)
    if sp:  # an inversion's V has its true zero already
        return p, 100 * s / med
    return p - zero_level(p), 100 * s / med


def v_on_grid(gf, vf, shape, shift, off, shuttered):
    from astropy.io import fits
    from magnetograms import _pix_map
    rv, cv = _pix_map(fits.getheader(gf), fits.getheader(vf), shape, off)
    rv, cv = (ndimage.shift(q, shift, order=1, mode="nearest") for q in (rv, cv))
    p, s = v_percent(vf, shuttered)
    return ndimage.map_coordinates(p, [rv, cv], order=1, mode="constant", cval=np.nan), s


def slit_dt(gf, vf, shape, shift, off, t):
    """|time the slit measured this pixel - time of the G frame|, s, on the raw G grid of the frame."""
    import datetime as dt
    from astropy.io import fits
    from magnetograms import _pix_map
    hv = fits.getheader(vf)
    sl = np.load(vf.parent.parent / "slit_time.npy")  # s since the raster began, per column of the V map
    cv = ndimage.shift(_pix_map(fits.getheader(gf), hv, shape, off)[1], shift, order=1, mode="nearest")
    a = dt.datetime.fromisoformat(hv["TSTART"][:19])
    s0 = a.hour * 3600 + a.minute * 60 + a.second
    return np.abs(s0 + np.interp(cv, np.arange(len(sl)), sl, left=1e9, right=1e9) - t)


def spot_mask(g):
    sm = ndimage.gaussian_filter(g, 8)
    ref = np.median(sm)
    if ref < 0.85 * np.percentile(sm, 90):
        ref = np.percentile(sm, 90)
    return sm < 0.85 * ref


def build(hour):
    G, _, qm, times, shifts = load_set(hour, with_shifts=True)
    z = np.load(DATA / hour / "v_on_g.npz")
    V, dt = z["v"], np.abs(z["dt"])
    step = np.median(np.diff(times))
    k = max(1, int(round(DT / step)))
    cand = np.arange(k, len(G) - k) if len(G) > 2 * k else np.arange(len(G))
    # one G frame per V frame (the closest in time), then up to MAX_FRAMES spread over the hour
    vt = np.round(times + z["dt"], 1)
    gf, vf = (sorted((DATA / hour / q).glob("*.fits")) for q in "gv")
    sp = KIND[hour] == "SP"
    if sp:
        D = {i: slit_dt(gf[i], vf[0], G[0].shape, shifts[i], z["off_arcsec"], times[i]) for i in cand}
        best = [i for i in cand if ((D[i] <= SP_DT) & np.isfinite(V[i])).mean() > 0.1]
    else:
        best = [min((i for i in cand if vt[i] == t), key=lambda i: dt[i]) for t in np.unique(vt[cand])]
        best = [i for i in best if dt[i] <= extra_hours.SLOW_V.get(hour, 90) and np.isfinite(V[i]).mean() > 0.1]
    best = sorted(np.array(best)[np.unique(np.linspace(0, len(best) - 1, min(MAX_FRAMES, len(best))).round().astype(int))])
    H, W = G[0].shape[0] // 32 * 32, G[0].shape[1] // 32 * 32
    ok_g = np.zeros((H, W), bool)
    m = 8 + int(np.ceil(np.abs(shifts).max()))
    ok_g[m:H - m, m:W - m] = True
    g = np.stack([[G[max(i - k, 0)][:H, :W], G[i][:H, :W], G[min(i + k, len(G) - 1)][:H, :W]] for i in best]) / 1000
    near = [min(vf, key=lambda q: abs(tsec(q.name) - times[i])) for i in best]
    R = [v_on_grid(gf[i], f, G[0].shape, shifts[i], z["off_arcsec"], KIND[hour] == "FGIV") for i, f in zip(best, near)]
    v = np.stack([bin2(r[0][:H, :W]) for r in R])
    ok = np.isfinite(v) & (bin2(ok_g.astype(np.float32)) == 1)
    if sp:
        ok &= np.stack([bin2(D[i][:H, :W]) <= SP_DT for i in best])
    ok = np.stack([ndimage.binary_erosion(o, iterations=2) for o in ok])
    spot = bin2(spot_mask(G[best[0]][:H, :W]).astype(np.float32)) > 0.5
    hd = header(hour)
    hd["noise"] = float(np.median([r[1] for r in R]))  # per V pixel, before smoothing
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{hour}.npz", g=g.astype(np.float16), v=np.nan_to_num(v).astype(np.float16), ok=ok, spot=spot,
             frames=np.array(best), dt=dt[best], meta=json.dumps(dict(hd, group=group(hour), hour=hour)))
    a = np.abs(v[ok])
    print(f"{hour}: group {group(hour)}, {len(best)} frames {H}x{W}, mu {hd['mu']:.2f}, NaD {hd['nad']}, V px {hd['vpix']:.3f}, noise/px {hd['noise']:.2f} %, "
          f"cover {ok.mean():.2f}, spot {spot.mean():.2f}, |V| median {np.median(a):.3f}, 99% {np.percentile(a, 99):.2f}, "
          f">1 % on {np.mean(a > 1):.3f}, reg z {float(z['z']):.1f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["build"])
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    for h in a.only or sorted(q.parent.name for q in DATA.glob("*/v_on_g.npz")):
        build(h)


if __name__ == "__main__":
    main()
