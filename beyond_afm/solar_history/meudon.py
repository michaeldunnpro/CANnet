"""Sharp images for lead_follow.py's question: Meudon's spectroheliograph since June 2017 (about 1 arcsec a pixel) against SDO's magnetograms at the same sharpness, cut out region by region.

    python beyond_afm/solar_history/meudon.py days          days with an active region (from the magnetograms of ../solar_magnetograms/full_disk_today.py) on which Meudon observed -> data/meudon_days.json
    python beyond_afm/solar_history/meudon.py sharp [PART]  Kanzelhoehe's camera since 2010 at full sharpness (0.7 Angstrom, 1 arcsec a pixel; mostly sharper than Meudon) in the same way -> data/sharp
    python beyond_afm/solar_history/meudon.py get [PART]    four images and a magnetogram a day, two days at a time -> one file a region in data/meudon

Images: H-alpha in the middle of the line and .5 Angstrom to the violet and to the red of it, out of one scan, so taken together; calcium K, a scan of its own some minutes later. Meudon's slit cuts out about a quarter
of an Angstrom, where Kanzelhoehe's filter takes .7. Credit: "We acknowledge Paris Observatory for the use of spectroheliograms", provided by BASS2000 (CC BY-NC-SA 4.0); field courtesy of NASA/SDO and the HMI science team.
Grid: solar north up, west right, 800 pixels a radius (870 km). Each image is moved onto the field region by region, by the strength of the field alone, never its sign.
"""
import datetime as dt
import gzip
import io
import json
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("solar_evolution", "solar_magnetograms")]
import full_disk_map as M  # noqa: E402
import full_disk_today as K  # noqa: E402
import physics as P  # noqa: E402
import truth as T  # noqa: E402

BASE, OUT, SHARP, LIST = "https://bass2000.obspm.fr/bass2000/data/pub/meudon/spc", K.STORE.parent / "meudon", K.STORE.parent / "sharp", K.STORE.parent / "meudon_days.json"
CH, RS, HALF, G = dict(ha=("Ha", "ha"), violet=("Ha2v", "ha2v"), red=("Ha2r", "ha2r"), ca=("K", "Cak")), 800, 130, ndimage.gaussian_filter
once = K.Q.once


def folder(ch, month):
    try:
        return re.findall(rf'href="spectro_obspm_{CH[ch][1]}_(\d{{8}}_\d{{6}})\.fits\.gz"', once(f"{BASE}/{CH[ch][0]}/{month}/").decode("latin-1"))
    except RuntimeError:
        return []


def active(day):
    v = np.nan_to_num(T.field(day))
    lab = ndimage.label(G(np.abs(v), 8) > 25)[0]
    k = (P.R < .75) & (np.abs(P.Y) < .65) & (np.abs(G(v, 1)) > 40) & (lab > 0)
    return any(min(((lab == i) & k & (v > 0)).sum(), ((lab == i) & k & (v < 0)).sum()) >= 80 for i in np.unique(lab[k]))


def days():
    D = [d for d in T.measured() if d > "201706" and active(d)]
    months = sorted({d[2:6] for d in D})
    with ThreadPoolExecutor(2) as p:
        F = dict(zip([(c, m) for c in ("violet", "ca") for m in months], p.map(lambda q: folder(*q), [(c, m) for c in ("violet", "ca") for m in months])))
    out = {}
    for d in D:
        a = sorted(s for s in F["violet", d[2:6]] if s.startswith(d) and s[9:] > "0730")
        if a:
            t = when(a[0])
            c = [s for s in F["ca", d[2:6]] if s.startswith(d) and abs((when(s) - t).total_seconds()) < 5400]
            out[d] = dict(ha=a[0], ca=min(c, key=lambda s: abs((when(s) - t).total_seconds())) if c else None)
    LIST.write_text(json.dumps(out, indent=0))
    print(len(D), "days with a region,", len(out), "of them at Meudon,", sum(q["ca"] is not None for q in out.values()), "with calcium")


def when(s):
    return dt.datetime.strptime(s, "%Y%m%d_%H%M%S")


def image(b):
    """Brightness on the grid by the header's centre and radius (put right later, region by region), undisturbed Sun = 1 at every distance from the middle"""
    from astropy.io import fits
    with fits.open(io.BytesIO(gzip.decompress(b))) as z:
        a, h = z[0].data.astype(np.float32), z[0].header
    y, x = (np.mgrid[:2 * RS, :2 * RS] - RS + .5) / RS
    r = float(h["RAPP_SUN"])
    a = ndimage.map_coordinates(a, [h["CENTER_Y"] - 1 + y * r / h["CDELT2"], h["CENTER_X"] - 1 + x * r / h["CDELT1"]], order=1)
    q, e = np.hypot(x, y), np.linspace(0, .97, 60)
    m = [np.median(a[(q >= lo) & (q < hi)][::7]) for lo, hi in zip(e[:-1], e[1:])]
    return a / np.interp(q, (e[1:] + e[:-1]) / 2, m)


def field(b, m):
    from astropy.io import fits
    with fits.open(io.BytesIO(b)) as z:
        a = np.nan_to_num(np.asarray(z[-1].data, np.float32))
    y, x = (np.mgrid[:2 * RS, :2 * RS] - RS + .5) / RS
    r, c = float(m["RSUN_OBS"]) / float(m["CDELT1"]), np.radians(float(m["CROTA2"]))
    return ndimage.map_coordinates(a, [float(m["CRPIX2"]) - 1 + r * (np.cos(c) * y - np.sin(c) * x), float(m["CRPIX1"]) - 1 + r * (np.cos(c) * x + np.sin(c) * y)], order=1) * 1.4  # SOHO's scale, as elsewhere


def magnetogram(t):
    j = json.loads(once(f"{K.JSOC}/cgi-bin/ajax/jsoc_info?op=rs_list&ds=hmi.M_720s%5B{t:%Y.%m.%d_%H:%M:%S}_TAI/12m%5D&key=QUALITY,CRPIX1,CRPIX2,CDELT1,CROTA2,CRLT_OBS,RSUN_OBS&seg=magnetogram"))
    m = {k["name"]: k["values"][0] for k in j.get("keywords", [])}
    if not j.get("count") or "MISSING" in m.values():
        raise RuntimeError("no magnetogram")
    return field(once(K.FILES + j["segments"][0]["values"][0]), m)


def onto(a, s, reach=14):
    """Shift (rows, columns) that lays image a best on the strength s of the field, and how well"""
    hp = lambda q: G(q, 2) - G(q, 25)  # noqa: E731
    w = np.outer(np.hanning(len(s)), np.hanning(len(s)))
    A, B = hp(a) * w, hp(np.sqrt(np.minimum(s, 500))) * w
    x = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(B) * np.conj(np.fft.rfft2(A)), s.shape))
    c = len(s) // 2
    q = x[c - reach:c + reach + 1, c - reach:c + reach + 1]
    k = np.array(np.unravel_index(q.argmax(), q.shape)) - reach
    return k, float(q.max() / np.sqrt((A**2).sum() * (B**2).sum()))


def matrix(g, fy, fx):
    co, si = np.cos(np.radians(g)), np.sin(np.radians(g))
    return np.array([[fy * co, fy * si], [-fx * si, fx * co]])


def like(a, how):
    g, fy, fx, r, k = how
    p, m = matrix(g, fy, fx), np.array([RS - .5, RS - .5])
    return ndimage.affine_transform(a, p, m - p @ m + p @ np.array([r, k]), order=1, cval=1)


def whole(a, v):
    """The whole disk first: turned, stretched (up and across apart, as the slit scans across) and moved so that image a lies best on the strength of the field v; and how"""
    c, on = 4, np.hypot(*(np.mgrid[:RS // 2, :RS // 2] - RS / 4 + .5)) / (RS / 4)
    small = lambda q: q.reshape(RS // 2, c, RS // 2, c).mean((1, 3))  # noqa: E731
    hp = lambda q: np.where(on < .9, G(q, .7) - G(q, 6), 0)  # noqa: E731
    B, seen = np.conj(np.fft.rfft2(hp(np.sqrt(np.minimum(small(np.abs(v)), 500))))), {}
    z, m = small(np.where(np.isfinite(a), a, 1)), np.array([RS / 4 - .5, RS / 4 - .5])

    def look(q):
        q = tuple(round(float(u), 4) for u in q)
        if q not in seen:
            p = matrix(*q)
            x = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(hp(ndimage.affine_transform(z, p, m - p @ m, order=1, cval=1))) * B, z.shape))[RS // 4 - 12:RS // 4 + 13, RS // 4 - 12:RS // 4 + 13]
            k = np.unravel_index(x.argmax(), x.shape)
            seen[q] = x.max(), int(k[0] - 12) * c, int(k[1] - 12) * c
        return seen[q]
    b = max(((g, f, f) for g in np.arange(-6, 6.1, .5) for f in (.98, 1, 1.02)), key=look)
    for step in (.01, .005, .0025):
        for _ in range(3):
            old = b
            for i, d in ((0, 40 * step), (1, step), (2, step)):
                b = max((tuple(u + (e * d if n == i else 0) for n, u in enumerate(b)) for e in (0, -1, 1)), key=look)
            if b == old:
                break
    how = (*(round(float(u), 4) for u in b), *look(b)[1:])
    return like(a, how), how


def one(day):
    q = json.loads(LIST.read_text())[day]
    if (OUT / f"{day}.done").exists():
        return day, "there"
    warnings.filterwarnings("ignore")
    t = when(q["ha"])
    try:
        I = {c: image(once(f"{BASE}/{CH[c][0]}/{day[2:6]}/spectro_obspm_{CH[c][1]}_{q['ca'] if c == 'ca' else q['ha']}.fits.gz")) for c in CH if c != "ca" or q["ca"]}
        v = magnetogram(t)
    except (RuntimeError, OSError, KeyError, ValueError) as e:
        return day, repr(e)[:90]
    laid = {}
    for c in ("ha", "ca"):
        if c in I:
            I[c], laid[c] = whole(I[c], v)
    for c in ("violet", "red"):  # out of the same scan as the middle of the line
        I[c] = like(I[c], laid["ha"])
    n = cut(I, v, t, laid, OUT / day)
    (OUT / f"{day}.done").write_text(str(n))
    return day, n


def cut(I, v, t, laid, stem):
    """One file a region: the field and the images, each moved onto it (the wings as the middle of the line, being one scan)"""
    b0, n, big = M.tilt(t), 0, G(np.abs(v), 32)[4::8, 4::8]
    y, x = (np.mgrid[:2 * RS, :2 * RS] - RS + .5) / RS
    lab, m = ndimage.label((big > 25) & (np.hypot(y, x)[4::8, 4::8] < .8))
    for i in range(1, m + 1):
        r, c = (int(8 * u + 4) for u in ndimage.center_of_mass(big * (lab == i)))
        yy, xx = (r - RS + .5) / RS, (c - RS + .5) / RS
        lat, lon = place(yy, xx, b0)
        if np.hypot(yy, xx) > .75 or not 4 < abs(lat) < 40:
            continue
        s, wide = (np.s_[r - HALF - e:r + HALF + e, c - HALF - e:c + HALF + e] for e in (0, 16))
        out = dict(v=np.round(v[s]).astype(np.int16), lat=lat, lon=lon, x=xx, y=yy, b0=b0, time=str(t), mine=np.kron(lab == i, np.ones((8, 8), bool))[s])
        shifts = {f"whole {k}": q for k, q in laid.items()}
        for ch, a in I.items():
            if ch not in ("violet", "red"):
                move, good = onto(a[s], np.abs(v[s]))
                shifts[ch] = [int(move[0]), int(move[1]), good]
            out[ch] = np.clip(np.round(np.roll(a[wide], tuple(move), (0, 1))[16:-16, 16:-16] * 1000), 0, 4000).astype(np.int16)
        np.savez_compressed(f"{stem}_{i}.npz", shifts=json.dumps(shifts), **out)
        n += 1
    return n


def place(y, x, b0):
    b, z = np.radians(b0), np.sqrt(max(1 - y * y - x * x, 0))
    return float(np.degrees(np.arcsin(y * np.cos(b) + z * np.sin(b)))), float(np.degrees(np.arctan2(x, z * np.cos(b) - y * np.sin(b))))


def camera(b):
    """Kanzelhoehe's image on the same grid, at full sharpness"""
    from astropy.io import fits
    with fits.open(io.BytesIO(gzip.decompress(b))) as z:
        a, h = z[0].data.astype(np.float32), z[0].header
    a, t = a[0] if a.ndim == 3 else a, np.radians(h["ANGLE"])
    y, x = (np.mgrid[:2 * RS, :2 * RS] - RS + .5) / RS * h["SOLAR_R"]
    s = K.D.TURN * np.sin(t)
    a = ndimage.map_coordinates(a, [h["CENTER_Y"] - 1 + np.cos(t) * y + s * x, h["CENTER_X"] - 1 + np.cos(t) * x - s * y], order=1)
    q, e = np.hypot(x, y) / h["SOLAR_R"], np.linspace(0, .97, 60)
    m = [np.median(a[(q >= lo) & (q < hi)][::7]) for lo, hi in zip(e[:-1], e[1:])]
    return a / np.interp(q, (e[1:] + e[:-1]) / 2, m)


def second(day):
    if (SHARP / f"{day}.done").exists():
        return day, "there"
    warnings.filterwarnings("ignore")
    t = T.time(day)
    try:
        a, v = camera(once(K.images()[day][1])), magnetogram(t)
    except (RuntimeError, OSError, KeyError, ValueError) as e:
        return day, repr(e)[:90]
    a, how = whole(a, v)
    n = cut(dict(kanz=a), v, t, dict(kanz=how), SHARP / day)
    (SHARP / f"{day}.done").write_text(str(n))
    return day, n


def sharp(part="0/1"):
    i, n = map(int, part.split("/"))
    go(second, [d for d in T.measured() if active(d) and (K.STORE / f"h_{d}.npy").exists()][i::n], SHARP)


def get(part="0/1"):
    i, n = map(int, part.split("/"))
    go(one, sorted(json.loads(LIST.read_text()))[i::n], OUT)


def go(do, L, folder):
    folder.mkdir(exist_ok=True)
    row, L = 0, [L[i] for i in np.random.default_rng(0).permutation(len(L))]  # in no order, so that any part of them covers all years
    for k, d in enumerate(L):
        d, r = do(d)
        row = row + 1 if isinstance(r, str) and r != "there" else 0
        if k % 10 == 0 or row:
            print(k, "of", len(L), d, r, flush=True)
        if row == 8:
            raise SystemExit("eight failures in a row, stopped")


if __name__ == "__main__":
    dict(days=days, get=get, sharp=sharp)[sys.argv[1]](*sys.argv[2:])
