"""Ca II H images for the hours of pairs.py: a second color of the same camera, lined up with the G band.

In strong plage the visible continuum of magnetic elements stops brightening and turns over (Kahil et al. 2019, arXiv
1811.05759) while Ca II H keeps rising and then levels off, so it may say how strong a bright network is.

    python beyond_afm/solar_magnetograms/calcium.py fetch [--only hours]    # raw frames, data/calcium/<hour>/
    python beyond_afm/solar_magnetograms/calcium.py build                   # data/calcium/<hour>.npz
    python beyond_afm/solar_magnetograms/calcium.py more                    # up to four more frames, 1.5 and 3 minutes before and after
    python beyond_afm/solar_magnetograms/calcium.py average                 # data/calcium/<hour>_mean.npz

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
MORE = (-180, -90, 90, 180)  # s from the G frame; Ca II H brightness swings with a period of 3 to 5 minutes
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
                        fits.PrimaryHDU(z[0].data, z[0].header).writeto(d / n, output_verify="silentfix", overwrite=True)
                break
        pick.append(got)
    (d / "pick.json").write_text(json.dumps(pick))
    return h, sum(p is not None for p in pick), len(pick)


def cmd_fetch(a):
    hs = a.only or C.hours() + C.extra_hours()
    for r in ThreadPool(2).imap_unordered(fetch_one, [h for h in hs if not (OUT / h / "pick.json").exists()]):  # the archive refuses more
        print("%s: Ca II H for %d of %d frames" % r, flush=True)


def more_one(h):
    from astropy.io import fits
    d = OUT / h
    near = json.loads((d / "pick.json").read_text())
    kinds = json.loads((d / "kinds.json").read_text()) if (d / "kinds.json").exists() else {n: "Ca II H line" for n in near if n}
    lists, out = {}, []
    for f, n0 in zip(g_frames(h), near):
        got = []
        t = stamp(f.name)
        for s in MORE if n0 else ():
            u = t + timedelta(seconds=s)
            cand = []
            for q in {(u + timedelta(seconds=e)).strftime("%Y/%m/%d/FG/H%H00") for e in (-45, 45)}:
                if q not in lists:
                    lists[q] = sorted(set(re.findall(r"FG[0-9_.]+\.fits", get(f"{BASE}/{q}/").decode("latin1"))))
                cand += [(abs((stamp(n) - u).total_seconds()), n, q) for n in lists[q]]
            for dt, n, q in sorted(cand):
                if dt > 45:
                    break
                if n not in kinds:
                    kinds[n] = header(f"{BASE}/{q}/{n}").get("WAVE")
                if kinds[n] == "Ca II H line":
                    if n != n0 and n not in got:
                        got.append(n)
                        if not (d / n).exists():
                            with fits.open(io.BytesIO(get(f"{BASE}/{q}/{n}"))) as z:
                                fits.PrimaryHDU(z[0].data, z[0].header).writeto(d / n, output_verify="silentfix", overwrite=True)
                    break
        out.append(got)
    (d / "kinds.json").write_text(json.dumps(kinds))
    (d / "more.json").write_text(json.dumps(out))
    return h, sum(map(len, out)), len(out)


def cmd_more(a):
    hs = [h for h in a.only or C.hours() + C.extra_hours() if (OUT / f"{h}.npz").exists() and not (OUT / h / "more.json").exists()]
    for r in ThreadPool(2).imap_unordered(more_one, hs):
        print("%s: %d more Ca II H frames for %d G frames" % r, flush=True)


def average_one(h):
    """Mean of the nearest Ca frame and its neighbours in time, each first lined up with the nearest one (whole pixels)."""
    from astropy.io import fits
    d = C.load(h)
    z = np.load(OUT / f"{h}.npz")
    more, pick = (json.loads((OUT / h / f).read_text()) for f in ("more.json", "pick.json"))
    n, _, H, W = d["g"].shape
    r, c = np.mgrid[0:H, 0:W].astype(np.float32)
    out, ok, used, moved = z["ca"].astype(np.float32), z["ok"].copy(), np.ones(n, int), []

    def on_grid(name, hg):
        with fits.open(OUT / h / name) as q:
            a, hc = q[0].data.astype(np.float32), q[0].header
        X = (c + 1 - hg["CRPIX1"]) * hg["CDELT1"] + hg["CRVAL1"]
        Y = (r + 1 - hg["CRPIX2"]) * hg["CDELT2"] + hg["CRVAL2"]
        A = ndimage.map_coordinates(a, [(Y - hc["CRVAL2"]) / hc["CDELT2"] + hc["CRPIX2"] - 1, (X - hc["CRVAL1"]) / hc["CDELT1"] + hc["CRPIX1"] - 1], order=1, cval=np.nan)
        return ndimage.shift(A, z["shift"], order=0, mode="constant", cval=np.nan)

    def flat(q):
        q = np.where(np.isfinite(q), q, np.nanmedian(q))
        q = ndimage.gaussian_filter(q, 1) - ndimage.gaussian_filter(q, 12)
        q = np.clip(q, *np.percentile(q, [1, 99.5]))
        return np.fft.rfft2(q - q.mean())
    for i, (f, p) in enumerate(zip(g_frames(h), pick)):
        if p is None or not more[i]:
            continue
        hg = fits.getheader(f)
        A = on_grid(p, hg)
        S, N, F = np.nan_to_num(A), np.isfinite(A).astype(np.float32), flat(A)
        lev = np.nanmedian(A)
        for m in more[i]:
            B = on_grid(m, hg)
            x = np.fft.fftshift(np.fft.irfft2(F * np.conj(flat(B)), (H, W)))[H // 2 - 20:H // 2 + 21, W // 2 - 20:W // 2 + 21]
            k = np.array(np.unravel_index(x.argmax(), x.shape)) - 20
            moved.append(np.abs(k).max())
            if moved[-1] >= 20:
                continue
            B = ndimage.shift(B * lev / np.nanmedian(B), k, order=0, mode="constant", cval=np.nan)
            S, N = S + np.nan_to_num(B), N + np.isfinite(B)
            used[i] += 1
        q = np.where(N > 0, S / np.maximum(N, 1), np.nan).reshape(H // 2, 2, W // 2, 2).mean((1, 3))
        ok[i] = np.isfinite(q)
        out[i] = np.where(ok[i], q / np.percentile(q[ok[i] & ~d["spot"]], 33), 1)
    np.savez(OUT / f"{h}_mean.npz", ca=out.astype(np.float16), ok=ok, used=used)
    return h, used.mean(), max(moved, default=0)


def cmd_average(a):
    for h in a.only or C.hours() + C.extra_hours():
        if (OUT / h / "more.json").exists():
            print("%s: %.1f Ca frames per G frame, moved by at most %d px" % average_one(h), flush=True)


def on_grid(a, hc, hg, shape):
    """Image a (header hc) at the solar positions of the G band pixels (header hg)."""
    r, c = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    X = (c + 1 - hg["CRPIX1"]) * hg["CDELT1"] + hg["CRVAL1"]
    Y = (r + 1 - hg["CRPIX2"]) * hg["CDELT2"] + hg["CRVAL2"]
    return ndimage.map_coordinates(a, [(Y - hc["CRVAL2"]) / hc["CDELT2"] + hc["CRPIX2"] - 1, (X - hc["CRVAL1"]) / hc["CDELT1"] + hc["CRPIX1"] - 1],
                                   order=1, cval=np.nan)


def align(pairs, spot):
    """One whole-pixel shift for all (G, Ca on the G grid) pairs, near the usual one; and how far its peak stands out."""
    H, W = spot.shape
    F = np.zeros((2 * SEARCH + 1, 2 * SEARCH + 1))

    def points(z):
        z = ndimage.gaussian_filter(z, 1.5) - ndimage.gaussian_filter(z, 8)
        z = np.clip(z, *np.percentile(z, [96, 99.8])) - np.percentile(z, 96)  # bright points only: granules look reversed in Ca II H
        z = z * ~spot
        return z - z.mean()
    for g, A in pairs:
        q = np.where(np.isfinite(A), A, np.nanmedian(A))
        x = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(points(g)) * np.conj(np.fft.rfft2(points(q))), (H, W)))
        x /= x.std()
        y0, x0 = H // 2 + USUAL[0] - SEARCH, W // 2 + USUAL[1] - SEARCH
        F += x[y0:y0 + 2 * SEARCH + 1, x0:x0 + 2 * SEARCH + 1]
    F /= len(pairs)
    k = np.unravel_index(F.argmax(), F.shape)
    return (int(k[0]) + USUAL[0] - SEARCH, int(k[1]) + USUAL[1] - SEARCH), float(F.max())


def level(A, shift, spot):
    """Shifted, binned 2 x 2 and divided by the quiet level -> brightness, where it exists"""
    H, W = A.shape
    q = ndimage.shift(A, shift, order=0, mode="constant", cval=np.nan).reshape(H // 2, 2, W // 2, 2).mean((1, 3))
    ok = np.isfinite(q)
    return np.where(ok, q / np.percentile(q[ok & ~spot], 33), 1).astype(np.float32), ok


def build_one(h):
    from astropy.io import fits
    d = C.load(h)
    pick = json.loads((OUT / h / "pick.json").read_text())
    n, _, H, W = d["g"].shape
    A = {}
    for i, (f, p) in enumerate(zip(g_frames(h), pick)):
        if p is not None:
            with fits.open(OUT / h / p) as z:
                A[i] = on_grid(z[0].data.astype(np.float32), z[0].header, fits.getheader(f), (H, W))
    if not A:
        return h, 0, n, None, 0.0
    sh, z = align([(d["g"][i, 1], a) for i, a in A.items()], np.kron(d["spot"], np.ones((2, 2), bool)))
    out = np.zeros((n, H // 2, W // 2), np.float32)
    ok = np.zeros(out.shape, bool)
    for i, a in A.items():
        out[i], ok[i] = level(a, sh, d["spot"])
    np.savez(OUT / f"{h}.npz", ca=out.astype(np.float16), ok=ok, shift=np.array(sh), z=z)
    return h, len(A), n, sh, z


def cmd_build(a):
    for h in a.only or C.hours() + C.extra_hours():
        print("%s: %d of %d frames, offset %s, match %.1f" % build_one(h), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["fetch", "build", "more", "average"])
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
