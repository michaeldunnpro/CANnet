"""Ca II H images for the hours of pairs.py: a second color of the same camera, lined up with the G band.

In strong plage the visible continuum of magnetic elements stops brightening and turns over (Kahil et al. 2019, arXiv
1811.05759) while Ca II H keeps rising and then levels off, so it may say how strong a bright network is.

    python beyond_afm/solar_magnetograms/calcium.py fetch [--only hours]    # raw frames, data/calcium/<hour>/
    python beyond_afm/solar_magnetograms/calcium.py build                   # data/calcium/<hour>.npz

fetch takes, for each G frame that pairs.py kept, the nearest Ca frame within 3 minutes. build puts them on the grid of the
magnetograms. The two colors are a few pixels apart, one offset per hour from the bright points of all its frames. No
magnetogram is used, neither for the offset nor for the unit (1 = the darker third of the frame outside spots).
"""
import argparse
import io
import json
import re
import sys
from datetime import datetime, timedelta
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solar_bright_points")]
import common as C  # noqa: E402
from more_hours import BASE  # noqa: E402
from pairs import DATA  # noqa: E402
from sp_scale import get, header  # noqa: E402  (ask again when the archive says it is busy)

OUT = HERE.parent / "data" / "calcium"
MAX_DT = 180.0
USUAL = (-6, -2)  # G pixels (0.054 arcsec): the offset between the two filters in the hours with the clearest match
SEARCH = 12


def stamp(name):
    m = re.search(r"(\d{8}_\d{6})", name)
    return datetime.strptime(m[1], "%Y%m%d_%H%M%S")


def g_frames(h):
    gf = sorted((DATA / h / "g").glob("*.fits"))
    return [gf[i] for i in C.load(h)["frames"]]


def fetch_one(h):
    from astropy.io import fits
    d = OUT / h
    d.mkdir(parents=True, exist_ok=True)
    seen, lists, pick = {}, {}, []
    for f in g_frames(h):
        t = stamp(f.name)
        cand = []
        for q in {(t + timedelta(seconds=s)).strftime("%Y/%m/%d/FG/H%H00") for s in (-MAX_DT, 0, MAX_DT)}:
            if q not in lists:
                lists[q] = sorted(set(re.findall(r"FG[0-9_.]+\.fits", get(f"{BASE}/{q}/").decode("latin1"))))
            cand += [(abs((stamp(n) - t).total_seconds()), n, q) for n in lists[q]]
        got = None
        for dt, n, q in sorted(cand):
            if dt > MAX_DT:
                break
            if n not in seen:
                seen[n] = header(f"{BASE}/{q}/{n}").get("WAVE")
            if seen[n] == "Ca II H line":
                got = n
                if not (d / n).exists():
                    with fits.open(io.BytesIO(get(f"{BASE}/{q}/{n}"))) as z:
                        fits.PrimaryHDU(z[0].data, z[0].header).writeto(d / n, output_verify="silentfix")
                break
        pick.append(got)
    (d / "pick.json").write_text(json.dumps(pick))
    return h, sum(p is not None for p in pick), len(pick)


def cmd_fetch(a):
    hs = a.only or C.hours() + C.extra_hours()
    for r in ThreadPool(2).imap_unordered(fetch_one, [h for h in hs if not (OUT / h / "pick.json").exists()]):  # the archive refuses more
        print("%s: Ca II H for %d of %d frames" % r, flush=True)


def build_one(h):
    from astropy.io import fits
    d = C.load(h)
    pick = json.loads((OUT / h / "pick.json").read_text())
    n, _, H, W = d["g"].shape
    A = np.full((n, H, W), np.nan, np.float32)
    F = np.zeros((2 * SEARCH + 1, 2 * SEARCH + 1))
    spot = np.kron(d["spot"], np.ones((2, 2), bool))
    r, c = np.mgrid[0:H, 0:W].astype(np.float32)

    def points(z):
        z = ndimage.gaussian_filter(z, 1.5) - ndimage.gaussian_filter(z, 8)
        z = np.clip(z, *np.percentile(z, [96, 99.8])) - np.percentile(z, 96)  # bright points only: granules look reversed in Ca II H
        z = z * ~spot
        return z - z.mean()
    for i, (f, p) in enumerate(zip(g_frames(h), pick)):
        if p is None:
            continue
        hg = fits.getheader(f)
        with fits.open(OUT / h / p) as z:
            a, hc = z[0].data.astype(np.float32), z[0].header
        X = (c + 1 - hg["CRPIX1"]) * hg["CDELT1"] + hg["CRVAL1"]
        Y = (r + 1 - hg["CRPIX2"]) * hg["CDELT2"] + hg["CRVAL2"]
        A[i] = ndimage.map_coordinates(a, [(Y - hc["CRVAL2"]) / hc["CDELT2"] + hc["CRPIX2"] - 1, (X - hc["CRVAL1"]) / hc["CDELT1"] + hc["CRPIX1"] - 1],
                                       order=1, cval=np.nan)
        q = np.where(np.isfinite(A[i]), A[i], np.nanmedian(A[i]))
        x = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(points(d["g"][i, 1])) * np.conj(np.fft.rfft2(points(q))), (H, W)))
        x /= x.std()
        y0, x0 = H // 2 + USUAL[0] - SEARCH, W // 2 + USUAL[1] - SEARCH
        F += x[y0:y0 + 2 * SEARCH + 1, x0:x0 + 2 * SEARCH + 1]
    have = np.array([p is not None for p in pick])
    if not have.any():
        return h, 0, n, None, 0.0
    F /= have.sum()
    k = np.unravel_index(F.argmax(), F.shape)
    sh = (int(k[0]) + USUAL[0] - SEARCH, int(k[1]) + USUAL[1] - SEARCH)
    out = np.zeros((n, H // 2, W // 2), np.float32)
    ok = np.zeros(out.shape, bool)
    for i in np.flatnonzero(have):
        q = ndimage.shift(A[i], sh, order=0, mode="constant", cval=np.nan).reshape(H // 2, 2, W // 2, 2).mean((1, 3))
        ok[i] = np.isfinite(q)
        out[i] = np.where(ok[i], q / np.percentile(q[ok[i] & ~d["spot"]], 33), 1)
    np.savez(OUT / f"{h}.npz", ca=out.astype(np.float16), ok=ok, shift=np.array(sh), z=F.max())
    return h, int(have.sum()), n, sh, float(F.max())


def cmd_build(a):
    for h in a.only or C.hours() + C.extra_hours():
        print("%s: %d of %d frames, offset %s, match %.1f" % build_one(h), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["fetch", "build"])
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
