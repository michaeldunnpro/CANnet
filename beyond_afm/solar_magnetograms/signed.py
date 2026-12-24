"""Signed magnetogram from Hinode images alone: one command.

    python beyond_afm/solar_magnetograms/signed.py --g before.fits image.fits after.fits --ca calcium.fits --ha halpha.fits --weights predictor_weights.pt --out signed.fits

  --g, --ca  as for predict.py, which gives the strength; here Ca II H is needed
  --ha       the H-alpha image nearest in time (at most 5 minutes away), within 0.36 A of the line centre
  --disk     better than --ha, which is then not needed: a full-disk H-alpha image of Kanzelhoehe Observatory from the same day
             (cesar.kso.ac.at, halpha1a/ to 2004, halpha2a/ 2005 to 2010, folder processed/), at most 1.4 days away
  --out      FITS file: first the field in percent (|Stokes V| of the continuum) with its sign, plus = towards us; nan where no sign was given.
             STRENGTH the predicted strength everywhere; AGREEMENT how many of the six runs gave a patch the same sign (1 = all), with --disk how sure the network is;
             HAS_CA where Ca II H covers the field. A picture is saved beside it (.png).

How: every magnetic patch gets a sign by a Monte Carlo (polarity_mc.py with polarity_fix.py's rule) from the direction of the H-alpha threads
and from its neighbours; the best of six runs counts. Images cannot tell plus from minus overall, so that comes from the sunspot cycle:
which polarity lies west in a region is known for each cycle and hemisphere (Hale's law).

How far to trust it (SOHO check, hinode_wide.py and polarity_fresh.py). In views with both polarities about 83 % of the field in the patches is
grouped right; field of 0.8 % and more up to 5 arcsec outside them goes with the nearest patch, right for about 80 %. Weaker field gets no
sign. Where both polarities are FOUND, plus and minus are the right way round in about 9 of 10 regions. Where only ONE polarity is found (the lesser under
10 % of the field) the command says so: plus or minus is then hardly better than a guess, and a second polarity may have been missed.
--refined adds two more pieces of physics (polarity_refine.py) and is a second opinion for that case: it mended five of nine such views it was
tuned around, but on new places it added a wrong second polarity in two views and mended none. It also hangs on
small changes in the input: 28 Apr 2007 came out right in the tuning test and not from this command.
With --disk a network that sees 460 arcsec round the view gives plus and minus (full_disk_net.py, taught on 2,129 other days of 1996 to 2026). Plus and minus
right for 89 % of the field over 45 places, against 71 % without; where one polarity was missed 69 % against 50 %, where both had been found 86 % against 80 %.
A region whose polarities lie the wrong way round for its cycle can come out reversed as a whole (July 2005 and 19 May 2007 did).
Checked for 2004 to 2010, at most 45 degrees from the disk centre.
"""
import argparse
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solar_bright_points")]
import dot_mdi as X  # noqa: E402
import polarity_fix as F  # noqa: E402
import polarity_mc as M  # noqa: E402
import polarity_refine as R  # noqa: E402
import predict as P  # noqa: E402

G = M.G
RULE = (0.5, 0.2)
SEEDS = range(400, 406)
DISK, UNSURE = X.DATA / "full_disk_net", 0.7
USUAL, NEAR = (12, -2), 8  # H-alpha's place against its header, pixels of 0.16 arcsec (rows, columns), and how far it may be from that
LEAST = 0.1  # share of the lesser polarity below which only one counts as found

FILL, WEAK = 5.0, 0.8  # arcsec; percent


def local(z, s=60):
    """Brightness and contrast evened out over 10 arcsec: an air bubble in Hinode's H-alpha filter darkens part of the field."""
    q = np.log(np.clip(np.nan_to_num(z / np.nanmedian(z), nan=1.0), 0.1, 5))
    q = ndimage.gaussian_filter(q, 2)
    q = q - ndimage.gaussian_filter(q, s)
    return np.clip(q / np.sqrt(ndimage.gaussian_filter(q * q, s) + 1e-6), -3, 3)


def correlation(ca, ha, reach):
    """Of Ca II H and H-alpha against the offset, in units of its own scatter."""
    A, B = local(ca), local(ha)
    w = np.outer(np.hanning(A.shape[0]), np.hanning(A.shape[1]))
    A, B = (A - A.mean()) * w, (B - B.mean()) * w
    x = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(A) * np.conj(np.fft.rfft2(B)), A.shape))
    r, c = (n // 2 for n in A.shape)
    return (x / x.std())[r - reach:r + reach + 1, c - reach:c + reach + 1]


def grids(p, g, ca, ok, hg, h, hh):
    """Strength and G band on 0.32 arcsec, Ca II H and H-alpha (header position) on 0.16 arcsec, all on the G band field."""
    p = np.where(ok, ndimage.gaussian_filter(p, 1.2), np.nan)
    s = float(hg["CDELT1"])
    H, W = (int(n * s / G) for n in g.shape)
    r, c = (q * G for q in np.mgrid[:H, :W])
    at = lambda a, px: ndimage.map_coordinates(a, [r / px - .5 * (px > s), c / px - .5 * (px > s)], order=1, cval=np.nan).astype(np.float32)  # noqa: E731
    pp, gg = at(p, 2 * s), at(ndimage.gaussian_filter(g, 2.4), s)
    a, b = (q * G / 2 for q in np.mgrid[:2 * H, :2 * W])
    x, y = (b / s + 1 - hg["CRPIX1"]) * s + hg["CRVAL1"], (a / s + 1 - hg["CRPIX2"]) * s + hg["CRVAL2"]
    h = ndimage.gaussian_filter(h / np.median(h[h > 0]), 0.8 * 0.16 / hh["CDELT1"] * 0.5)
    ro, co = (y - hh["CRVAL2"]) / hh["CDELT2"] + hh["CRPIX2"] - 1, (x - hh["CRVAL1"]) / hh["CDELT1"] + hh["CRPIX1"] - 1
    ha = ndimage.map_coordinates(h, [ro, co], order=1, cval=np.nan).astype(np.float32)
    k = 2 * s
    return pp, gg, ndimage.map_coordinates(np.where(ok, ca, 1), [a / k, b / k], order=1, mode="nearest").astype(np.float32), ha


def halpha_shift(ca, ha):
    """-> H-alpha moved onto Ca II H, whether the match was clear"""
    x = correlation(ca, ha, 50)
    r, c = np.mgrid[-50:51, -50:51]
    x = np.where(np.maximum(abs(r - USUAL[0]), abs(c - USUAL[1])) <= NEAR, x, -9)
    k = np.array(np.unravel_index(x.argmax(), x.shape)) - 50
    clear = x.max() > 6
    return ndimage.shift(ha, k if clear else USUAL, order=0, cval=np.nan), bool(clear)


def problem(p, g, ha):
    g = np.where(np.isfinite(g), g, np.nanmedian(g)) / np.nanmedian(g)
    k = M.Problem(p, ha, X.J, spot=ndimage.gaussian_filter(g, 2) < 0.8)
    if k.n < 2:
        return k
    k.K0, w = k.K.copy(), k.flux / k.flux.mean()
    k.w2 = np.outer(w, w)
    return F.rule(k, *RULE)


SHARED = {}


def _start(*a):
    from threadpoolctl import threadpool_limits
    SHARED["limit"] = threadpool_limits(1)
    SHARED["k"] = problem(*a)


def _run(seed):
    b, _ = SHARED["k"].run(np.random.default_rng(seed), sweeps=X.SWEEPS)
    return b[0], b[1]


def _start_refined(p, g, ha):
    from threadpoolctl import threadpool_limits
    SHARED["limit"] = threadpool_limits(1)
    SHARED["k0"], SHARED["k8"] = R.Refined(p, g, ha), R.Refined(p, g, ha, 8)


def _run_refined(j):
    """One chain under one of the settings, its result scored under the final one; j < 0: all one polarity."""
    a, b = SHARED["k0"], SHARED["k8"]
    if j < 0:
        s = np.ones(a.n)
    else:
        r, cb, cf, d = R.RUN[j // 2]
        s = (b if d else a).set(r, cb, cf).run(np.random.default_rng(500 + 10 * (j // 2) + j % 2), sweeps=150)[0][1]
    return R.score(a, b, s), s


def leading(when, lat):
    """Sign of the western polarity of a region (Hale's law). Cycle 23 until 2008, 24 until 2019, 25 since; a new cycle starts at high latitudes."""
    turns = sum(when.year > y or (when.year == y and abs(lat) >= 20) for y in (2008, 2019))
    return (1 if lat >= 0 else -1) * (-1) ** turns


def signs(p, g, ha, when, lat, refined=False):
    """-> sign map and agreement map (0.32 arcsec), share of the lesser polarity"""
    k = problem(p, g, ha)
    if k.n < 2:
        sys.exit("fewer than two magnetic patches in this field: nothing to give a sign to")
    start, run, jobs = (_start_refined, _run_refined, range(-1, 2 * len(R.RUN))) if refined else (_start, _run, SEEDS)
    with get_context("spawn").Pool(min(len(SEEDS), os.cpu_count() or 1), start, (p, g, ha)) as pool:
        C = sorted(pool.map(run, jobs, chunksize=1), key=lambda c: -c[0])[:len(SEEDS)]
    s = C[0][1]
    w = k.flux / k.flux.sum()
    A = np.array([q * (1 if (w * q * s).sum() >= 0 else -1) for _, q in C])
    x = np.array(ndimage.center_of_mass(k.L > 0, k.L, np.arange(1, k.n + 1)))[:, 1]  # west is to the right in Hinode's images
    f = {q: w[s == q].sum() for q in (1, -1)}
    if min(f.values()) < LEAST:
        west = max(f, key=f.get)  # what is seen is taken for the leading polarity
    else:
        west = max((1, -1), key=lambda q: np.average(x[s == q], weights=w[s == q]))
    return *spread(k.L, p, s * west * leading(when, lat), (A == s).mean(0)), min(f.values())


def spread(patch, p, s, a):
    """Signs and agreement per patch -> maps; field the patches left out goes with the nearest one"""
    d, (i, j) = ndimage.distance_transform_edt(patch == 0, return_indices=True)
    L = np.where((d * G < FILL) & (np.nan_to_num(ndimage.gaussian_filter(np.nan_to_num(p), 1.0)) > WEAK), patch[i, j], 0)
    return np.concatenate([[0], s])[L], np.concatenate([[0], a])[L]


def disk_signs(p, g, disk, folder, hg, when, x, y, r, b0):
    """Plus and minus from the whole region in a full-disk H-alpha image (full_disk_net.py)."""
    import full_disk as D
    import full_disk_net as N
    import full_disk_views as V
    nets = N.nets(Path(folder))
    if not nets:
        sys.exit(f"no full-disk networks (s0.pt, s1.pt) in {folder}; give their place with --disk-weights")
    ha, h = D.halpha(Path(disk).read_bytes())
    days = (P.when({"DATE_OBS": h["DATE_OBS"].rstrip("Z")}) - when).total_seconds() / 86400
    if abs(days) > 1.4:
        sys.exit(f"{disk}: {abs(days):.1f} days from the view; tested up to 1.4")
    q = V.log_odds(ha, *V.places(x, y, 0.0, r, b0, p.shape, days), when, np.degrees(b0), nets)
    L, m = M.whole_spots(*M.patches(p), ndimage.gaussian_filter(np.where(np.isfinite(g), g, 1), 2) < 0.8)
    if m < 1:
        sys.exit("no magnetic patch in this field: nothing to give a sign to")
    n, w = np.arange(1, m + 1), np.nan_to_num(p)
    u = np.array(ndimage.sum(w, L, n))
    q = np.array(ndimage.sum(w * q, L, n)) / u
    s, sure = np.where(q > 0, 1.0, -1.0), 1 / (1 + np.exp(-np.abs(q)))
    u = u / u.sum()
    return *spread(L, p, s, sure), float(min(u[s > 0].sum(), u[s < 0].sum())), float((u * sure).sum())


def picture(out, v, hg, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    H, W = v.shape
    s = 2 * hg["CDELT1"]
    x0, y0 = hg["CRVAL1"] + (0.5 - hg["CRPIX1"]) * hg["CDELT1"], hg["CRVAL2"] + (0.5 - hg["CRPIX2"]) * hg["CDELT2"]
    fig, ax = plt.subplots(figsize=(1.4 + 5 * min(2, W / H), 5.5), layout="constrained")
    im = ax.imshow(np.nan_to_num(v), origin="lower", cmap="RdBu_r", vmin=-3, vmax=3, extent=[x0, x0 + W * s, y0, y0 + H * s])
    ax.set(xlabel="solar x (arcsec)", ylabel="solar y (arcsec)", title=title)
    fig.colorbar(im, label="field with sign (% of intensity)", shrink=0.8, extend="both")
    fig.savefig(Path(out).with_suffix(".png"), dpi=150)
    plt.close(fig)


def signed(g_files, ca_file, ha_file=None, weights=P.WEIGHTS, refined=False, disk=None, disk_weights=DISK):
    """-> signed field, strength, agreement (0.107 arcsec), where Ca II H exists, G band header, dict of notes"""
    from astropy.io import fits
    from round9 import rsun_arcsec
    if not disk:
        with fits.open(ha_file) as z:
            q = next((q for q in z if q.data is not None and q.data.ndim == 2), None)
            if q is None:
                sys.exit(f"{ha_file}: no 2-D image in this file")
            h, hh = q.data.astype(np.float32), q.header
        if "6563" not in str(hh.get("WAVE", "6563")):
            sys.exit(f"{ha_file}: this is a \"{hh['WAVE']}\" image, not H-alpha")
        if abs(float(hh.get("WAVEOFF", 0))) > 360:
            sys.exit(f"{ha_file}: H-alpha {hh['WAVEOFF']} mA from the line centre; the threads show only near it")
    keep = {}
    p, ok, hg, gaps = P.predict(g_files, ca_file, weights, keep=keep)
    if abs(float(hg.get("CROTA1", hg.get("SAT_ROT", 0)) or 0)) > 5:
        sys.exit("the images are turned against solar north; west must be to the right")
    if not disk:
        gap = abs((P.when(hh) - P.when(hg)).total_seconds())
        if gap > 300:
            print(f"note: the H-alpha image is {gap:.0f} s away from the G band image; tested up to 300 s")
        pp, gg, ca, ha = grids(p, keep["g"][1], keep["ca"], ok, hg, h, hh)
        if not np.isfinite(ha).mean() > 0.5:
            sys.exit(f"{ha_file}: the H-alpha image does not cover the G band image")
        ha, clear = halpha_shift(ca, ha)
        if not clear:
            print("note: H-alpha could not be lined up clearly; its usual offset was used")
    else:
        pp, gg, *_ = grids(p, keep["g"][1], keep["ca"], ok, hg, np.ones((8, 8), np.float32), dict(CDELT1=1, CDELT2=1, CRPIX1=1, CRPIX2=1, CRVAL1=0, CRVAL2=0))
        clear = True
    when = P.when(hg)
    x, y = (hg["CRVAL" + k] + (hg["NAXIS" + k] / 2 + 0.5 - hg["CRPIX" + k]) * hg["CDELT" + k] for k in "12")
    b0 = np.radians(7.25 * np.sin(2 * np.pi * (when.timetuple().tm_yday - 158) / 365.25))  # tilt of the Sun's axis towards us
    r = rsun_arcsec(when.date())
    lat = float(np.degrees(np.arcsin(np.clip(y / r * np.cos(b0) + keep["mu"] * np.sin(b0), -1, 1))))
    sure = None
    if disk:
        S, A, small, sure = disk_signs(pp, gg, disk, disk_weights, hg, when, x, y, r, b0)
    else:
        S, A, small = signs(pp, gg, ha, when, lat, refined)
    s = float(hg["CDELT1"])
    H, W = p.shape
    i, j = (np.clip(np.round((np.arange(n) + .5) * 2 * s / G - .5 * s / G).astype(int), 0, m - 1) for n, m in zip((H, W), S.shape))
    S, A = S[np.ix_(i, j)], A[np.ix_(i, j)]
    both = small >= LEAST
    if disk and sure < UNSURE:
        print(f"WARNING: the network is unsure about this view ({sure:.0%} on average).")
    if not both and not disk:
        print(f"WARNING: only one polarity was found (the other holds {small:.0%} of the field). Plus or minus is then hardly better than a guess, and a second polarity may have been missed." + ("" if refined else " Give a full-disk H-alpha image with --disk: it sees the rest of the region."))
    if abs(lat) < 5:
        print(f"note: {abs(lat):.0f} degrees from the equator; a region that belongs to the other hemisphere would come out reversed")
    if keep["mu"] < 0.7:
        print(f"note: signs were only tested nearer the disk centre (mu 0.7 or more; here {keep['mu']:.2f})")
    return np.where(S != 0, p * S, np.nan), p, A, ok, hg, dict(both=both, sure=sure, small=small, lat=lat, gaps=gaps, clear=clear)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--g", nargs="+", required=True, help="one to three G band images")
    a.add_argument("--ca", required=True, help="Ca II H image")
    a.add_argument("--ha", help="H-alpha image of the view; not needed with --disk")
    a.add_argument("--disk", help="better: full-disk H-alpha image of Kanzelhoehe Observatory (.fts.gz), nearest in time")
    a.add_argument("--disk-weights", type=Path, default=DISK)
    a.add_argument("--out", default="signed_magnetogram.fits")
    a.add_argument("--weights", type=Path, default=P.WEIGHTS)
    a.add_argument("--refined", action="store_true", help="second opinion where only one polarity is found (filaments and balance added; 5 to 15 minutes; not better on places it had not seen)")
    a.add_argument("--no-picture", action="store_true")
    a = a.parse_args()
    if not (a.ha or a.disk):
        sys.exit("give --disk (better) or --ha")
    if len(a.g) > 3:
        sys.exit("--g takes at most three images")
    if not a.weights.exists():
        sys.exit(f"no network weights at {a.weights}; give their place with --weights")
    from astropy.io import fits
    v, p, A, ok, hg, n = signed(a.g, a.ca, a.ha, a.weights, a.refined, a.disk, a.disk_weights)
    h = P.header(hg, a.g + [a.ca])
    del h["COMMENT"]
    h["BOTHPOL"] = (n["both"], "both polarities found" + ("" if a.disk else "; if F, do not trust the sign"))
    h["LESSPOL"] = (round(float(n["small"]), 3), "share of the lesser polarity")
    h["COMMENT"] = "PREDICTED field, percent of the continuum, sign from " + ("a full-disk H-alpha image." if a.disk else "H-alpha threads and Hale's law.")
    h["RULE"] = ("full disk" if a.disk else "refined" if a.refined else "standard", "how the relative signs were found")
    h["COMMENT"] = "Not a measurement. nan: no sign given. See signed.py for how far to trust it."
    fits.HDUList([fits.PrimaryHDU(v.astype(np.float32), h), fits.ImageHDU(p.astype(np.float32), name="STRENGTH"), fits.ImageHDU(A.astype(np.float32), name="AGREEMENT"),
                  fits.ImageHDU(ok.astype(np.uint8), name="HAS_CA")]).writeto(a.out, overwrite=True)
    if not a.no_picture:
        picture(a.out, v, hg, f"Predicted field with sign, {hg['DATE_OBS'][:19]}" + ("" if n["both"] or a.disk else "\nONLY ONE POLARITY FOUND: sign not reliable"))
    f = np.abs(v[np.isfinite(v)])
    print(f"{a.out}: plus {f[v[np.isfinite(v)] > 0].sum() / f.sum():.0%}, minus {f[v[np.isfinite(v)] < 0].sum() / f.sum():.0%} of the field; latitude {n['lat']:.0f}")


if __name__ == "__main__":
    main()
