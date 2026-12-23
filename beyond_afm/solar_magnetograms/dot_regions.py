"""Sunspot regions filmed by the Dutch Open Telescope while Hinode's spectro-polarimeter mapped them.

    python beyond_afm/solar_magnetograms/dot_regions.py fetch|align|predict|score [--days 20100920 ...]

As dot.py (networks unchanged, no magnetic measurement goes in), with three changes a sunspot region needs:
  the sharpness filter is worked out on the calmest patches (darkest in Ca II H, no spot), not on the whole image
  Hinode's spectra to match come from its images at the same distance from the disk centre (mu within 0.1)
  the film is lined up with the Hinode map's CONTINUUM, starting from the Sun's tilt (P angle) of the day
AR 10955 (May 2007) is in the networks' training one and two days later; AR 10969 (August 2007) and the region of 2008 are not in it.
Only on 12 May 2007 (and the quiet 15 October) was the slit inside the film while it ran. On the other days the nearest frame
is minutes from the slit (column "gap"), so granulation no longer matches and the spots alone line the images up; the
scales are then held at those of the simultaneous days. Tried and dropped: 4 November 2008 (the telescopes looked at
different places), 20 September 2010 (no clear match with the map).
"""
import argparse
import io
import json
import re
import sys
import time
import warnings
from multiprocessing.pool import Pool, ThreadPool
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solar_bright_points")]
import common as C  # noqa: E402
import dot as D  # noqa: E402

BASE = "https://dotdb.strw.leidenuniv.nl/ftp/DOT"
P, F = D.PIXEL, D.FINE
DAYS = {  # folder with {}: G band, Ca II H; name of the files; Hinode map; mu; P angle (deg); how far in time a frame may be from the slit (s)
    "20070512": ("2007/2007-05-12/AR0955/FITS/{}/", "AR0955", "20070512_081715", 0.975, -21.6, 60),
    "20070513": ("2007/2007-05-13/AR10955/FITS/{}/", "AR0955", "20070513_111032", 0.875, -21.3, 1800),
    "20070827": ("2007/2007-08-27/AR10969/FITS/{}/", "AR0969", "20070827_073404", 0.98, 20.0, 2500),
    "20081015": ("2008/2008-10-15/ActiveRegion/FITS/{}/", "ActiveRegion", "20081015_080006", 0.93, 26.2, 3000),
    "20071015": (None, None, "20071015_090509", 1.0, 26.2, 60),  # the quiet day of dot.py, as a check
}


def sec(t):
    return int(t[:2]) * 3600 + int(t[2:4]) * 60 + int(t[4:])


def sp(m):
    """Hinode's map: continuum, |V| (percent, the unit of the training maps), second of the day per slit position, steps (arcsec)."""
    from scipy.io import readsav
    q = readsav(D.DATA / "sp" / f"{m}.save")
    f = lambda k: np.asarray(q[k], float)  # noqa: E731
    c = f("conti")
    dy, dx = (0.15999, 0.14857) if c.shape[1] > 600 and m == "20100920_081747" else (0.31998, 0.29714)
    return dict(c=c / np.median(c), v=57.6 * np.abs(f("pv")) / 0.5, t=f("utimed")[0] * 3600, dy=dy, dx=dx)


def fetch_one(j):
    from astropy.io import fits
    warnings.filterwarnings("ignore")
    u, o = j
    if o.exists():
        return
    b = D.get(u)
    with fits.open(io.BytesIO(b + b"\0" * (-len(b) % 2880)), do_not_scale_image_data=True) as z:
        a = np.array(z[0].data[0]).astype(np.int16)
    t = o.with_suffix(".tmp")
    with open(t, "wb") as f:
        np.save(f, a)
    t.replace(o)


def cmd_fetch(a):
    J = []
    for day in a.days:
        url, name, m, *_ = DAYS[day]
        if url is None:
            continue
        t = sp(m)["t"]
        for ch, d in (("gb", "GBand"), ("ca", "CaIIH")):
            u = f"{BASE}/{url.format(d)}"
            N = sorted(set(re.findall(name + "-" + ch + r"-\d{4}-" + day[:8] + r"-\d{6}\.fits", D.get(u).decode())))
            T = np.array([sec(n[-11:-5]) for n in N])
            lo, hi = max(t.min() - 100, min(T.min(), t.max() - 100)), min(t.max() + 100, max(T.max(), t.min() + 100))
            if T.min() > t.max():
                lo, hi = T.min(), T.min() + 240  # the film began after the map: its first minutes
            elif T.max() < t.min():
                lo, hi = T.max() - 240, T.max()
            N = [n for n, q in zip(N, T) if lo <= q <= hi]
            keep, last = [], -99
            for n in N:  # one every half minute is enough
                if sec(n[-11:-5]) - last >= 25:
                    keep.append(n)
                    last = sec(n[-11:-5])
            print(day, ch, len(N), "->", len(keep), keep[0][-11:-5], keep[-1][-11:-5], "map", time.strftime("%H%M%S", time.gmtime(t.min())), time.strftime("%H%M%S", time.gmtime(t.max())), flush=True)
            (D.DATA / day).mkdir(parents=True, exist_ok=True)
            J += [(u + n, D.DATA / day / f"{ch}_{n[-11:-5]}.npy") for n in keep]
    ThreadPool(3).map(fetch_one, J)


class Film:
    def __init__(self, day):
        self.day, self.dir = day, D.DATA / day
        self.T = {ch: sorted(re.findall(ch + r"_(\d{6})\.npy", " ".join(q.name for q in self.dir.glob("*.npy")))) for ch in ("gb", "ca")}
        if day == "20071015":  # only while Hinode mapped
            self.T = {k: [t for t in v if sec("090300") < sec(t) < sec("091700")] for k, v in self.T.items()}
        self.T["gb"] = [t for t in self.T["gb"] if np.median(self.raw("gb", t)) > 0]
        self.T["ca"] = [t for t in self.T["ca"] if np.median(self.raw("ca", t)) > 0]
        self.s = np.array([sec(t) for t in self.T["gb"]])
        self.sca = np.array([sec(t) for t in self.T["ca"]])
        size = [np.load(self.dir / f"{ch}_{t}.npy", mmap_mode="r").shape for ch in ("gb", "ca") for t in self.T[ch]]
        self.size = tuple(int(v) - 5 for v in np.min(size, 0))  # the frames differ a little in size
        f = self.dir / "film.npz"
        if not f.exists():
            S, z = self.shifts()
            np.savez(f, shift=S, ca=self.ca_offset(), z=z)
        q = np.load(f)
        self.shift, self.ca = q["shift"], q["ca"]

    def raw(self, ch, t):
        return np.load(self.dir / f"{ch}_{t}.npy").astype(np.float32) / 3000

    def shifts(self):
        """Each G band frame against the one before, summed; granulation and spots alike, contrast limited."""
        H, W = self.size
        w = np.outer(np.hanning(H), np.hanning(W))

        def hp(t):
            a = self.raw("gb", t)[:H, :W]
            z = np.clip(a / np.median(a), 0.6, 1.4)
            z = ndimage.gaussian_filter(z, 2) - ndimage.gaussian_filter(z, 15)
            return np.fft.rfft2((z - z.mean()) * w)
        S, Z, last = [np.zeros(2)], [], hp(self.T["gb"][0])
        for t in self.T["gb"][1:]:
            f = hp(t)
            x = np.fft.irfft2(last * np.conj(f), w.shape)
            k = np.unravel_index(x.argmax(), x.shape)
            Z.append(x.max() / x.std())
            S.append(S[-1] + [v if v < n // 2 else v - n for v, n in zip(k, w.shape)])
            last = f
        return np.array(S), np.array(Z)

    def ca_offset(self):
        """How far Ca II H lies from the G band (rows, columns), one value for the whole stretch: bright points only, all pairs added up."""
        def points(z):
            z = ndimage.gaussian_filter(z, 1.2) - ndimage.gaussian_filter(z, 8)
            q = np.percentile(z, [94, 99.8])
            z = np.clip(z, *q) - q[0]
            return z - z.mean()
        X, (H, W) = [], self.size
        for i in range(0, len(self.s), max(1, len(self.s) // 14)):
            A, B = points(self.raw("gb", self.T["gb"][i])[:H, :W]), points(self.raw("ca", self.T["ca"][int(np.abs(self.sca - self.s[i]).argmin())])[:H, :W])
            x = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(A) * np.conj(np.fft.rfft2(B)), A.shape))
            X.append(x / x.std())
        x = np.sum(X, 0) / np.sqrt(len(X))
        R0, C0 = np.mgrid[:H, :W] - np.array([H // 2, W // 2])[:, None, None]
        x[(np.abs(R0) > 200) | (np.abs(C0) > 200)] = 0
        k = np.array(np.unravel_index(x.argmax(), x.shape)) - [H // 2, W // 2]
        far = np.where(np.hypot(R0 - k[0], C0 - k[1]) > 30, x, 0).max()
        print(self.day, "Ca II H offset", k, "match %.1f, best elsewhere %.1f" % (x.max(), far), flush=True)
        assert x.max() > 2 * far, "Ca II H does not match the G band"
        return k.astype(float)


def sample(film, S, p, img, gap=None):
    """The film where and when the slit was. p: row, column (first frame's system) of the map's centre, angle, scales. img(i) -> image i, DOT pixels."""
    r0, c0, th, sx, sy = p
    gap = gap or DAYS[film.day][5]
    ny, nx = S["c"].shape
    y, x = (np.arange(ny) - ny / 2) * S["dy"] * sy, (np.arange(nx) - nx / 2) * S["dx"] * sx
    d = np.abs(film.s[:, None] - S["t"][None])
    use, near = d.argmin(0), d.min(0) <= gap
    out = np.full((ny, nx), np.nan, np.float32)
    co, si = np.cos(np.radians(th)), np.sin(np.radians(th))
    for i in np.unique(use[near]):
        j = np.flatnonzero((use == i) & near)
        X, Y = np.meshgrid(x[j], y)
        R, Q = r0 + (co * Y + si * X) / P - film.shift[i][0], c0 + (-si * Y + co * X) / P - film.shift[i][1]
        out[:, j] = img(i, R, Q)
    return out


def cmd_align(a):
    for day in a.days:
        film, S = Film(day), sp(DAYS[day][2])
        lim = lambda z: np.clip(z, 0.6, 1.25)  # noqa: E731
        cache = {}

        def g(i, R, Q):
            if i not in cache:
                b = film.raw("gb", film.T["gb"][i])
                b = b / np.median(b)
                cache[i] = ndimage.gaussian_filter(b if DAYS[day][5] > 60 else lim(b), 1.8)
            return ndimage.map_coordinates(cache[i], [R, Q], order=1, cval=np.nan)
        ref = lim(S["c"])
        # coarse: the middle frame, turned, slid over the whole map at 0.3 arcsec
        near = np.abs(film.s[:, None] - S["t"][None]).min(1)
        i = int(np.argmin(np.abs(film.s - np.clip(np.median(S["t"]), film.s.min() + 60, film.s.max() - 60))))
        q = 0.32
        b = film.raw("gb", film.T["gb"][i])
        b = ndimage.zoom(ndimage.gaussian_filter(lim(b / np.median(b)), 1.8), P / q, order=1)
        m = ndimage.zoom(ref, (S["dy"] / q, S["dx"] / q), order=1)
        hp = lambda z: ndimage.gaussian_filter(z, 0.8) - ndimage.gaussian_filter(z, 12)  # noqa: E731
        m = hp(m)
        best = []
        for th in DAYS[day][4] + np.arange(-6, 6.1, 0.5):
            t = ndimage.rotate(b, th, reshape=True, order=1, cval=np.nan)
            k = np.isfinite(t)
            t = np.where(k, hp(np.where(k, t, 1)), 0) * ndimage.binary_erosion(k, iterations=6)
            sh = (m.shape[0] + t.shape[0], m.shape[1] + t.shape[1])
            x = np.fft.irfft2(np.fft.rfft2(m, sh) * np.conj(np.fft.rfft2(t, sh)), sh)
            k = np.unravel_index(x.argmax(), x.shape)
            best.append((x.max() / x.std(), th, *[int(v if v < n else v - s) for v, n, s in zip(k, m.shape, sh)], t.shape))
        best.sort(key=lambda e: -e[0])
        z, th, dr, dc, ts = best[0]
        print(day, "coarse match %.1f at angle %.1f; next angles" % (z, th), [(round(e[0], 1), float(e[1])) for e in best[1:4]])
        o = np.array([m.shape[0] / 2 - dr, m.shape[1] / 2 - dc]) - (np.array(ts) - 1) / 2  # map centre in the turned image
        co, si = np.cos(np.radians(th)), np.sin(np.radians(th))
        c = np.array([co * o[0] + si * o[1], -si * o[0] + co * o[1]]) + (np.array(b.shape) - 1) / 2
        p = np.r_[c * q / P + film.shift[i], th, 1.0, 1.0]
        # fine: the frames where and when the slit was
        k0 = [0]

        def cost(p, blur=0):
            w = sample(film, S, p, g)
            ok = np.isfinite(w)
            k0[0] = ok.sum()
            if ok.sum() < 5000:
                return 0
            if DAYS[day][5] > 60:  # spots alone: the granulation has changed
                f = lambda z: np.clip(ndimage.gaussian_filter(np.where(ok, z, 1), 1.5), 0.4, 0.9)  # noqa: E731
                return -np.corrcoef(f(w)[ok], f(S["c"])[ok])[0, 1]
            return -np.corrcoef(w[ok], ref[ok])[0, 1]
        for step in ([14, 14, 1.0, .01, .01], [5, 5, .4, .006, .006], [2, 2, .2, .003, .003]):
            simplex = np.vstack([p, p + np.diag(step)])
            if DAYS[day][5] > 60:
                f = lambda v: cost(np.r_[v, p[3:]])  # noqa: E731, B023
                v = optimize.minimize(f, p[:3], method="Nelder-Mead", options=dict(initial_simplex=simplex[:4, :3], maxiter=140, xatol=.01, fatol=1e-5)).x
                p = np.r_[v, p[3:]]
            else:
                p = optimize.minimize(cost, p, method="Nelder-Mead", options=dict(initial_simplex=simplex, maxiter=140, xatol=.01, fatol=1e-5)).x
        w = sample(film, S, p, g)
        ok = np.isfinite(w) & (ndimage.gaussian_filter(S["c"], 1) > 0.9)
        print(day, "fit", p.round(3), "r continuum %.3f, spots left out %.3f, pixels %d" % (-cost(p), np.corrcoef(w[ok], S["c"][ok])[0, 1], k0[0]), flush=True)
        (film.dir / "fit.json").write_text(json.dumps(dict(p=list(p), r=-cost(p), r_nospot=float(np.corrcoef(w[ok], S["c"][ok])[0, 1]), coarse=float(z))))


def calm_spectrum(g, c, p, tile=13.7):
    """Median amplitude per band over the calmest third of the patches: darkest in Ca II H, without a spot. c has g's shape."""
    n = int(tile / p) // 2 * 2
    R = []
    for r in range(0, g.shape[0] - n + 1, n // 2):
        for k in range(0, g.shape[1] - n + 1, n // 2):
            t = g[r:r + n, k:k + n]
            if np.isfinite(t).all() and ndimage.gaussian_filter(t, 0.5 / p).min() > 0.75:
                R.append((c[r:r + n, k:k + n].mean(), r, k))
    if len(R) < 3:
        return None
    R = sorted(R)[:max(3, len(R) // 3)]
    s = lambda a: np.median([D.spectrum(a[r:r + n, k:k + n] / a[r:r + n, k:k + n].mean(), p) for _, r, k in R], 0)  # noqa: E731
    return s(g), s(c)


def up(c):
    return c.repeat(2, 0).repeat(2, 1)


def targets(mu):
    """Hinode's calm-patch spectra (G band, Ca II H on G's pixels) at this distance from the disk centre; training windows only."""
    f = D.DATA / f"calm_{mu:.3f}.npz"
    if not f.exists():
        G, A, used = [], [], []
        J = json.loads((HERE / "hours_extra.json").read_text())
        for q in sorted((HERE.parent / "data" / "calcium").glob("*.npz")):
            h = q.stem
            if h.endswith("_mean") or J.get(h, {}).get("test") or not (C.PAIRS / f"{h}.npz").exists() or abs(C.meta(h)["mu"] - mu) > 0.1:
                continue
            d, z = C.load(h), np.load(q)
            if not z["ok"][0].mean() > 0.95:
                continue
            g = d["g"][0][1].astype(np.float32)
            s = calm_spectrum(g / np.median(g), np.maximum(up(z["ca"][0].astype(np.float32)), 0.05), F)
            if s is not None:
                G.append(s[0]), A.append(s[1]), used.append(h)
        np.savez(f, g=np.median(G, 0), ca=np.median(A, 0), hours=used)
        print("Hinode spectra at mu", mu, "from", len(used), "windows; scatter G", np.std(np.log(G), 0).round(2), "Ca", np.std(np.log(A), 0).round(2), flush=True)
    z = np.load(f)
    return z["g"], z["ca"]


def apply(a, p, T):
    """a filtered by factors T per band of dot.EDGES; as dot.match: never amplified at fine scales."""
    ok = np.isfinite(T)
    fc = ((D.EDGES[:-1] + D.EDGES[1:]) / 2)[ok]
    T = np.minimum(T[ok], np.r_[T[ok][:2], np.ones(ok.sum() - 2)])
    H, W = a.shape
    q = np.pad(a, 32, mode="reflect")
    f = np.hypot(np.fft.fftfreq(H + 64, p)[:, None], np.fft.rfftfreq(W + 64, p)[None])
    m = q.mean()
    q = m + np.fft.irfft2(np.fft.rfft2(q - m) * np.interp(f, fc, T), q.shape)
    return q[32:-32, 32:-32].astype(np.float32)


def channels(film, i, want, mu, plain=False):
    from nets import inputs
    n0, n1 = film.size
    H, W = (int(n * P / F) // 32 * 32 for n in (n0, n1))
    r, c = np.mgrid[0:H, 0:W].astype(np.float32) * (F / P)
    a = film.raw("ca", film.T["ca"][int(np.abs(film.sca - film.s[i]).argmin())])
    ca = ndimage.map_coordinates(a, [r - film.ca[0], c - film.ca[1]], order=3, mode="nearest").astype(np.float32)
    h, w = a.shape
    has = (r - film.ca[0] >= 0) & (r - film.ca[0] < h - 1) & (c - film.ca[1] >= 0) & (c - film.ca[1] < w - 1)
    ca = np.maximum(ca / np.percentile(ca[has], 33), 0.05)
    G, fil = [], None
    for dt in (-60, 0, 60):
        j = int(np.abs(film.s - film.s[i] - dt).argmin())
        d = film.shift[i] - film.shift[j]
        b = film.raw("gb", film.T["gb"][j])
        g = ndimage.map_coordinates(b / np.median(b), [r + d[0], c + d[1]], order=3, mode="nearest").astype(np.float32)
        if not plain:
            s = calm_spectrum(g, ca, F)
            g = apply(g, F, want[0] / s[0])
            if dt == 0:
                fil = s
        G.append(g / np.median(g))
    if not plain:
        ca = apply(ca, F, want[1] / fil[1])
        fil = (want[0] / fil[0], want[1] / fil[1])
    x = inputs(dict(g=np.stack(G)[None], meta=dict(mu=mu, nad=0)))
    ca = ca.reshape(H // 2, 2, W // 2, 2).mean((1, 3))
    has = has.reshape(H // 2, 2, W // 2, 2).all((1, 3))
    ca = ca / np.percentile(ca[has], 33)
    e = np.stack([2 * np.log(np.clip(ca, 0.2, 10)) * has, has.astype(np.float32)])[None]
    return np.concatenate([x, e.astype(np.float16)], 1).astype(np.float32), fil


def predict_one(j):
    day, i, plain, k = j
    import torch
    from region_net import blended
    torch.set_num_threads(1)
    film, mu = Film(day), DAYS[day][3]
    o = D.DATA / day / ("plain" if plain else "predicted") / f"{film.T['gb'][i]}.npz"
    if o.exists():
        return
    X, fil = channels(film, i, None if plain else targets(mu), mu, plain)
    X = torch.from_numpy(X)
    p = C.from_y(np.mean([np.maximum(blended(n, X, "calcium")[0], 0) for n in D.networks(k)], 0))
    np.savez(o, p=np.where(X[0, 15].numpy() > 0, p, np.nan).astype(np.float16), ca=X[0, 14].numpy().astype(np.float16), g=X[0, 4:8].mean(0).numpy().astype(np.float16))
    if fil:
        print(day, film.T["gb"][i], "filters G", fil[0].round(2), "Ca", fil[1].round(2), flush=True)


def cmd_predict(a):
    J = []
    for day in a.days:
        film, t = Film(day), sp(DAYS[day][2])["t"]
        targets(DAYS[day][3])
        use = np.abs(film.s[:, None] - t[None]).argmin(0)
        for plain in (False, True):
            (D.DATA / day / ("plain" if plain else "predicted")).mkdir(exist_ok=True)
            J += [(day, i, plain, a.nets) for i in range(len(film.s)) if i in use and (not plain or i % 2 == 0 or len(set(use)) < 3)]
    print(len(J), "frames", flush=True)
    with Pool(a.jobs) as p:
        p.map(predict_one, J, chunksize=1)


def rast(day, key="p", folder="predicted", gap=None):
    film, S = Film(day), sp(DAYS[day][2])
    have = [i for i in range(len(film.s)) if (D.DATA / day / folder / f"{film.T['gb'][i]}.npz").exists()]
    film.s, film.shift, film.T["gb"] = film.s[have], film.shift[have], [film.T["gb"][i] for i in have]
    Z = {}

    def img(i, R, Q):
        if i not in Z:
            q = np.load(D.DATA / day / folder / f"{film.T['gb'][i]}.npz")
            Z[i] = np.where(np.isfinite(q["p"]), ndimage.gaussian_filter(np.where(np.isfinite(q["p"]), q[key], 0).astype(np.float32), 1.2), np.nan)
        return ndimage.map_coordinates(Z[i], [(R * P / F - .5) / 2, (Q * P / F - .5) / 2], order=1, cval=np.nan)
    return sample(film, S, json.loads((D.DATA / day / "fit.json").read_text())["p"], img, gap), S


def cmd_score(a):
    import pandas as pd
    rows = []
    for day, late in [(d, 0) for d in a.days] + [(d, 1800) for d in a.days if d == "20070512"]:  # late: slit positions minutes before the film began
        k = dict(gap=late or None)
        A = {"predicted": rast(day, **k)[0], "without filter": rast(day, "p", "plain", **k)[0], "Ca II H brightness": rast(day, "ca", **k)[0], "G band brightness": rast(day, "g", **k)[0]}
        S = sp(DAYS[day][2])
        film = Film(day)
        if late:
            far = np.abs(film.s[:, None] - S["t"][None]).min(0) > 60
            A = {n: np.where(far[None], q, np.nan) for n, q in A.items()}
        R_, C_ = (np.flatnonzero(np.isfinite(A["predicted"]).any(k)) for k in (1, 0))
        box = np.s_[R_[0]:R_[-1] + 1, C_[0]:C_[-1] + 1]  # turned about the middle of the filmed area
        A["predicted, turned 180"] = np.full(S["c"].shape, np.nan, np.float32)
        A["predicted, turned 180"][box] = A["predicted"][box][::-1, ::-1]
        gap = np.abs(film.s[:, None] - S["t"][None]).min(0)[np.isfinite(A["predicted"]).any(0)] / 60
        area = np.isfinite(A["predicted"]) & np.isfinite(A["without filter"])
        area = ndimage.binary_erosion(area, iterations=int(1 / S["dy"]))
        spot = ndimage.gaussian_filter(S["c"], (0.5 / S["dy"], 0.5 / S["dx"])) < 0.85
        ok = area & ~spot
        y = lambda q: np.arcsinh(np.maximum(q, 0) / 0.3)  # noqa: E731
        sm = lambda q, m, s: ndimage.gaussian_filter(np.where(m, q, 0), (s / S["dy"], s / S["dx"])) / np.maximum(ndimage.gaussian_filter(m.astype(float), (s / S["dy"], s / S["dx"])), 1e-6)  # noqa: E731
        print(f"\n{day}{' late' if late else ''}: {ok.sum() * S['dx'] * S['dy']:.0f} square arcsec outside spots, spots {(area & spot).sum() / area.sum():.3f} of the area, frame to slit {gap.min():.0f} to {gap.max():.0f} min, mean |V| {S['v'][ok].mean():.3f} %, above 1 % {(S['v'][ok] > 1).mean():.3f}")
        for n, q in A.items():
            m = ok & np.isfinite(q)
            r = dict(day=day + (" late" if late else ""), map=n, gap=float(np.median(gap)), area=float(m.sum() * S["dx"] * S["dy"]))
            f = (lambda z: z) if "brightness" in n else y
            for nm, s in (("r_05", .5 / 2.355), ("r_1", 1 / 2.355), ("r_24", 2.4 / 2.355)):
                r[nm] = np.corrcoef(y(sm(S["v"], m, s))[m], f(sm(q, m, s))[m])[0, 1]
            if "brightness" not in n:
                u, v = sm(q, m, 1 / 2.355), sm(S["v"], m, 1 / 2.355)
                t, tv = m & (u >= np.quantile(u[m], .95)), m & (v >= np.quantile(v[m], .95))
                r.update(strong=u[t].sum() / v[t].sum(), total=q[m].sum() / S["v"][m].sum(), overlap=(t & tv).sum() / tv.sum(), pred_top=u[t].mean(), meas_top=v[t].mean())
                b = m & (v > 1)
                r["where_measured_strong"] = u[b].sum() / v[b].sum() if b.sum() > 50 else np.nan
                if n == "predicted":
                    mm = area & np.isfinite(q)
                    r["r_1_with_spots"] = np.corrcoef(y(sm(S["v"], mm, 1 / 2.355))[mm], y(sm(q, mm, 1 / 2.355))[mm])[0, 1]
            rows.append(r)
            print(f"  {n:22s}", " ".join(f"{k} {v:.3f}" for k, v in r.items() if k not in ("day", "map", "area")))
    pd.DataFrame(rows).to_csv(C.OUT / "dot_regions.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["fetch", "align", "predict", "score"])
    p.add_argument("--days", nargs="+", default=list(DAYS))
    p.add_argument("--nets", type=int, default=6)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
