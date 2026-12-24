"""The frozen polarity method (polarity_mc.py) on sunspot regions of 2004 to 2006, checked with SOHO/MDI magnetograms.

    python beyond_afm/solar_magnetograms/dot_mdi_list.py beyond_afm/data/dot_mdi.json
    python beyond_afm/solar_magnetograms/dot_mdi.py calm | maps | signs | score | extra (maps of all other films)

Fixed on 23 Dec 2026 before any map or score of these regions was seen (only their H-alpha frames, to tell the wavelengths apart):
  films     one per active region with G band, Ca II H and H-alpha within 50 minutes of a magnetogram and mu of at least 0.7:
            the one closest to the disk centre, then the smallest gap; H-alpha within 0.35 A of the line centre
  input     strengths predicted from the images by the current networks (none of these regions is in their training), H-alpha
  method    as on 23 Dec: threads 1, neighbours 1 (J below, from Hinode maps of other regions), twist, smooth far field, each dark
            sunspot one polarity; the best-scoring of 6 chains of 250 sweeps; the overall sign is set to the better one
  truth     sign of MDI's net flux in each patch, patches weighted by that flux. MDI is lined up by its UNSIGNED field
  dropped   films whose Ca II H, H-alpha or magnetogram cannot be lined up (rules in the code), reported
  question  in regions with at least 20 % of the flux in the lesser polarity ("mixed"): is the share of flux with the right sign
            above calling everything one polarity, and above the same runs with the H-alpha image turned by 180 degrees?
"""
import io
import json
import re
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solar_bright_points")]
import closed_sites  # noqa: E402
import dot as D  # noqa: E402
import dot_regions as R  # noqa: E402
import polarity_mc as M  # noqa: E402

DATA = HERE.parent / "data"
OUT = DATA / "dot_mdi"
G = M.G
J = np.array([.603, .279, .209, .035, .020, -.008, .004])
CHAINS, SWEEPS = 6, 250


def films(every=False):
    """One film per region; with every=True all films (mu, gap as above), the extra ones named after region, day and letter."""
    best, rest = {}, []
    for t in json.loads((DATA / "dot_mdi.json").read_text()):
        if "drop" in t or not t["mu"] >= 0.7:
            continue
        k = t["path"].split("/")[2][:7]
        if k not in best or (-t["mu"], t["gap"]) < (-best[k]["mu"], best[k]["gap"]):
            best[k] = dict(t, name=k, region=k)
        q = t["path"].split("/")[2]
        rest.append(dict(t, name=f"{k}_{t['day']}{q[7:]}", region=k))
    if every:
        return [best[k] for k in sorted(best)] + [t for t in rest if t["path"] not in {b["path"] for b in best.values()}]
    return [best[k] for k in sorted(best)]


def planes(u):
    from astropy.io import fits
    warnings.filterwarnings("ignore")
    b = D.get(u)
    with fits.open(io.BytesIO(b + b"\0" * (-len(b) % 2880)), do_not_scale_image_data=True) as z:
        a, h = np.array(z[0].data).astype(np.float32), str(z[0].header.tostring())
    h = h.replace("CONTINUE", "").replace("&", "").replace("'", "")
    w = re.findall(r"-?\d+\.\d+", re.split(r"\]|ARCS_PP", h.split("D_LAMBDA=")[1])[0]) if "D_LAMBDA=" in h else None
    sc = re.search(r"ARCS_PP *= *([\d.]+)", h)
    return a, None if w is None else [float(v) for v in w], float(sc.group(1)) if sc else D.PIXEL


def url(t, ch, name):
    """The films of 2010 lie in one folder, the earlier ones in one per channel."""
    return f"{R.BASE}/{t['path']}/FITS/{name}" if t.get("flat") else f"{R.BASE}/{t['path']}/FITS/{ch}/{name}"


def line_core(t):
    """-> line centre, wide-band image taken with it or None. The files hold [wide band,] then the wavelengths of the header."""
    a, w, sc = planes(url(t, "Halpha", t["ha"]))
    if sc > 0.08:  # the H-alpha camera of 2008 on
        a = [ndimage.zoom(p[2:-2, 2:-2], sc / D.PIXEL, order=1) for p in a[:len(w or a[1:]) + 1]]
        t["zoomed"] = True
    med = [np.median(p) for p in a]
    if w is None:
        off = t["ha"].split("-ha-")[1][:4]
        if off.isdigit() and int(off) > 350:
            raise ValueError(f"H-alpha only at {off} mA from the line centre")
        wide = med[0] > 1.3 * med[1]
        return (a[1], a[0]) if wide else (a[0], None)
    assert len(a) > len(w), "planes and wavelengths do not match"
    k = int(np.argmin(np.abs(w)))
    if abs(w[k]) > 0.36:
        raise ValueError("no H-alpha near the line centre")
    return a[k + 1], a[0]


class Film(R.Film):
    """Three G band frames and one of Ca II H, in memory."""

    def __init__(self, t):
        self.day = t["name"]
        self.A = {("gb", k): planes(url(t, "GBand", n))[0][0] / 3000 for k, n in zip("012", t["g"])}
        self.A["ca", "0"] = planes(url(t, "CaIIH", t["ca"]))[0][0] / 3000
        self.T = {"gb": list("012"), "ca": ["0"]}
        self.s, self.sca = np.array([R.sec(n[-11:-5]) for n in t["g"]]), np.array([R.sec(t["ca"][-11:-5])])
        self.size = tuple(int(v) - 5 for v in np.min([a.shape for a in self.A.values()], 0))
        self.shift, self.z = self.shifts()
        self.ca = self.ca_offset()

    def raw(self, ch, k):
        return self.A[ch, k]


def padded(a, b):
    """Two images filled up at the far edges to one size, when one is a good deal larger."""
    if max(abs(n - m) for n, m in zip(a.shape, b.shape)) < 40:
        return a, b
    n = np.max([a.shape, b.shape], 0)
    return [np.pad(q, [(0, i - j) for i, j in zip(n, q.shape)], mode="median") for q in (a, b)]


def match(a, b, reach, f):
    """Rows and columns by which b's content must move to lie on a; and the peak over the best one 30 pixels away."""
    H, W = (min(p, q) for p, q in zip(a.shape, b.shape))
    w = np.outer(np.hanning(H), np.hanning(W))
    A, B = ((lambda z: (z - z.mean()) * w)(f(q[:H, :W])) for q in (a, b))
    x = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(A) * np.conj(np.fft.rfft2(B)), A.shape))
    r, c = np.mgrid[:H, :W] - np.array([H // 2, W // 2])[:, None, None]
    x[(np.abs(r) > reach) | (np.abs(c) > reach)] = 0
    k = np.unravel_index(x.argmax(), x.shape)
    k = (k[0] - H // 2, k[1] - W // 2)
    return np.array(k, float), x.max() / np.where(np.hypot(r - k[0], c - k[1]) > 30, x, 0).max()


def tilt(day):
    from datetime import date
    jd = date(int(day[:4]), int(day[4:6]), int(day[6:])).toordinal() + 1721424.5 + 10 / 24  # 10 UT; Meeus, chapter 29
    T = (jd - 2451545) / 36525
    L0, m = 280.46646 + 36000.76983 * T, np.radians(357.52911 + 35999.05029 * T)
    lam = np.radians(L0 + 1.914602 * np.sin(m) + 0.019993 * np.sin(2 * m))
    inc, K, eps = np.radians(7.25), np.radians(73.6667 + 1.3958333 * (jd - 2396758) / 36525), np.radians(23.439)
    return float(np.degrees(np.arctan(-np.cos(lam) * np.tan(eps)) + np.arctan(-np.cos(lam - K) * np.tan(inc))))


def download(u):
    import urllib.request
    closed_sites.check(u)
    for k in range(5):
        try:
            return urllib.request.urlopen(u, timeout=120).read()
        except OSError as e:
            if getattr(e, "code", 0) == 404:
                break
            time.sleep(4 * k + 3)
    raise RuntimeError(f"no answer from {u}")


def magnetogram(t):
    from astropy.io import fits
    warnings.filterwarnings("ignore")
    f = OUT / f"{t['name']}_mdi.npy"
    if not f.exists():
        with fits.open(io.BytesIO(download(t["mdi"]["url"]))) as z:
            a = np.asarray(z[-1].data, np.float32)
        if t["name"] != t["region"]:
            return a
        np.save(f, a)
    return np.load(f)


def place(t, p, mdi):
    """MDI on the film's grid, lined up by |field| alone. -> signed field, dict of the fit."""
    q = t["mdi"]
    d, x0, y0 = float(q["CDELT1"]), float(q["CRPIX1"]) - 1, float(q["CRPIX2"]) - 1
    lat, lon, b0, rs = np.radians(t["lat"]), np.radians(t["lon"]), np.radians(float(q["CRLT_OBS"])), float(q["RSUN_OBS"])
    X, Y = rs * np.cos(lat) * np.sin(lon), rs * (np.sin(lat) * np.cos(b0) - np.cos(lat) * np.cos(lon) * np.sin(b0))
    ro = np.radians(float(q["CROTA2"]))  # SOHO flew upside down for months at a time
    m = np.nan_to_num(mdi)
    ok = np.isfinite(p)
    s = 1.2 / G
    pw = ndimage.gaussian_filter(np.where(ok, np.minimum(p, 8), 0), s)[::4, ::4]
    use = ndimage.binary_erosion(ok, iterations=6)[::4, ::4]
    yy, xx = (np.mgrid[:p.shape[0], :p.shape[1]] - (np.array(p.shape)[:, None, None] - 1) / 2) * G

    def at(dx, dy, th, sub=1):
        co, si = np.cos(np.radians(th)), np.sin(np.radians(th))
        u, v = xx[::sub, ::sub], yy[::sub, ::sub]
        sx, sy = X + dx + co * u - si * v, Y + dy + si * u + co * v  # solar west and north, arcsec
        return ndimage.map_coordinates(m, [y0 + (np.cos(ro) * sy - np.sin(ro) * sx) / d, x0 + (np.cos(ro) * sx + np.sin(ro) * sy) / d], order=1)
    lim = lambda z: np.sqrt(np.minimum(np.abs(z), 800))  # noqa: E731
    a = (np.sqrt(pw) - np.sqrt(pw)[use].mean()) * use
    P = t.get("tilt", tilt(t["day"]))
    best, allz = (-1,), []
    for sg in (1, -1):  # the sense of the tilt is told by the match
        for th in sg * P + np.arange(-3, 3.1, 1.5):
            for dx in np.arange(-80, 81, 5.0):
                for dy in np.arange(-80, 81, 5.0):
                    b = lim(at(dx, dy, th, 4))
                    b = (b - b[use].mean()) * use
                    r = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9)
                    allz.append((r, dx, dy, sg))
                    if r > best[0]:
                        best = (r, dx, dy, th, sg)
    far = max(z[0] for z in allz if np.hypot(z[1] - best[1], z[2] - best[2]) > 20)
    from scipy.optimize import minimize

    def cost(v):
        b = lim(at(*v, 4))
        return -np.corrcoef(a[use], b[use])[0, 1]
    v = minimize(cost, best[1:4], method="Nelder-Mead", options=dict(initial_simplex=np.array(best[1:4]) + np.vstack([np.zeros(3), np.diag([3, 3, 1.])]), maxiter=120)).x
    return at(*v), dict(r=float(-cost(v)), elsewhere=float(far), dx=float(v[0]), dy=float(v[1]), angle=float(v[2]), P=P, sense=best[4])


def mu_(t):
    return min(round(t["mu"] * 20) / 20, 1.0)


def one(t):
    import torch
    from region_net import blended
    torch.set_num_threads(1)
    o = OUT / f"{t['name']}.npz"
    if o.exists():
        return
    t0 = time.time()
    try:
        core, wide = line_core(t)
        film = Film(t)
        hp = lambda z: (lambda q: ndimage.gaussian_filter(q, 1.5) - ndimage.gaussian_filter(q, 12))(np.clip(z / np.median(z), 0.5, 1.5))  # noqa: E731
        if wide is not None:
            sh, sure = match(*padded(film.raw("gb", "1")[2:-2, 2:-2], wide[2:-2, 2:-2]), 450 if t.get("zoomed") else 150, hp)
        else:  # line centre against Ca II H: bright plage and dark spots
            lo = lambda z: (lambda q: ndimage.gaussian_filter(q, 6) - ndimage.gaussian_filter(q, 60))(np.clip(z / np.median(z), 0.4, 2))  # noqa: E731
            sh, sure = match(*padded(film.raw("ca", "0")[2:-2, 2:-2], core[2:-2, 2:-2]), 450 if t.get("zoomed") else 150, lo)
            if t["day"][:4] == "2007" and t["day"] >= "200708":  # that camera already, though headers say 0.071 (turned out on 27 Aug 2007)
                big = ndimage.zoom(core[2:-2, 2:-2], 0.109 / 0.071, order=1)
                s2, u2 = match(*padded(film.raw("ca", "0")[2:-2, 2:-2], big), 450, lo)
                if u2 > sure:
                    core, sh, sure = np.pad(big, 2, mode="edge"), s2, u2
            sh = sh + film.ca
        if sure < (1.5 if wide is not None else 1.1):
            raise ValueError(f"H-alpha does not match ({sure:.2f})")
        X, _ = R.channels(film, 1, R.targets(mu_(t)), t["mu"])
        X = torch.from_numpy(X)
        import common as C
        p = C.from_y(np.mean([np.maximum(blended(n, X, "calcium")[0], 0) for n in D.networks(6)], 0))
        p = np.where(X[0, 15].numpy() > 0, p, np.nan)
        ok = np.isfinite(p)
        p = np.where(ok, ndimage.gaussian_filter(np.where(ok, p, 0), 1.2), np.nan)
        H, W = (int(n * D.PIXEL / G) for n in film.size)
        r, c = (q * G for q in np.mgrid[:H, :W])  # arcsec in the G band frame
        P = ndimage.map_coordinates(p, [(r / D.FINE - .5) / 2, (c / D.FINE - .5) / 2], order=1, cval=np.nan).astype(np.float32)
        g = film.raw("gb", "1")
        g = ndimage.map_coordinates(ndimage.gaussian_filter(g / np.median(g), 1.8), [r / D.PIXEL, c / D.PIXEL], order=1, cval=np.nan).astype(np.float32)
        a, b = (q * G / 2 / D.PIXEL for q in np.mgrid[:2 * H, :2 * W])
        h = ndimage.gaussian_filter(core[4:-4, 4:-4] / np.median(core), 0.8)
        ha = ndimage.map_coordinates(h, [a - sh[0] - 4, b - sh[1] - 4], order=1, cval=np.nan).astype(np.float32)
        v, fit = place(t, P, magnetogram(t))
        np.savez_compressed(o, p=P.astype(np.float16), g=g.astype(np.float16), ha=ha.astype(np.float16), v=v.astype(np.float32), fit=json.dumps(dict(fit, ha_sure=float(sure), ha_shift=list(sh), wide=wide is not None)))
        print(t["name"], t["path"], f"{time.time() - t0:.0f} s", "H-alpha match %.2f" % sure, "MDI", {k: round(x, 2) for k, x in fit.items()}, flush=True)
    except (ValueError, AssertionError) as e:
        print(t["name"], t["path"], "DROPPED:", e, flush=True)
        (OUT / f"{t['name']}.drop").write_text(str(e))


def problem(name):
    q = np.load(OUT / f"{name}.npz")
    p, ha, v, g = (q[k].astype(np.float32) for k in ("p", "ha", "v", "g"))
    g = np.where(np.isfinite(g), g, np.nanmedian(g)) / np.nanmedian(g)
    k = M.Problem(p, ha, J, spot=ndimage.gaussian_filter(g, 2) < 0.8)
    x = np.array(ndimage.sum(np.where(np.isfinite(p), v, 0), k.L, np.arange(1, k.n + 1)))
    k.true, k.net = np.where(x < 0, -1.0, 1.0), np.abs(x)
    return k


def signs(name):
    import copy
    from threadpoolctl import threadpool_limits
    rows = []
    with threadpool_limits(1):
        k = problem(name)
        for variant in ("frozen", "image turned round"):
            q = copy.copy(k)
            if variant != "frozen":
                q.w, q.C, q.S = q.w[::-1], q.C[::-1], q.S[::-1]
            for seed in range(200, 200 + CHAINS):
                b, _ = q.run(np.random.default_rng(seed), sweeps=SWEEPS)
                x = M.share(k.net, k.true, b[1])
                rows.append(dict(name=name, variant=variant, seed=seed, logp=b[0], twist=b[3], agree=b[4], right=x[0], balanced=x[1],
                                 one=M.share(k.net, k.true, np.ones(k.n))[0], patches=k.n, signs="".join("+" if s > 0 else "-" for s in b[1])))
    return rows


def main(cmd):
    import pandas as pd
    OUT.mkdir(exist_ok=True)
    F = films()
    if cmd == "calm":
        with get_context("spawn").Pool(3) as p:
            p.map(R.targets, sorted({mu_(t) for t in F}), chunksize=1)
    if cmd == "maps":
        with get_context("spawn").Pool(4) as p:
            p.map(one, F, chunksize=1)
    if cmd == "extra":
        with get_context("spawn").Pool(4) as p:
            p.map(one, films(True), chunksize=1)
    have = [t["name"] for t in F if (OUT / f"{t['name']}.npz").exists()]
    if cmd == "signs":
        with get_context("spawn").Pool(4) as p:
            pd.DataFrame(sum(p.map(signs, have, chunksize=1), [])).to_csv(OUT / "chains.csv", index=False)
    if cmd == "score":
        T = pd.read_csv(OUT / "chains.csv")
        B = T.loc[T.groupby(["name", "variant"]).logp.idxmax()].pivot(index="name", columns="variant", values=["right", "balanced"])
        B["one"] = T.groupby("name").one.first()
        print(B.round(2).to_string())
        rng = np.random.default_rng(0)
        for lab, k in (("mixed", B["one"] <= 0.8), ("nearly one polarity", B["one"] > 0.8)):
            b = B[k]
            for nm, d in (("against one polarity", b["right"]["frozen"] - b["one"]), ("against the image turned round", b["right"]["frozen"] - b["right"]["image turned round"])):
                q = rng.choice(d.values, (10000, len(d))).mean(1)
                print(f"{lab}, {len(b)} regions: right {b['right']['frozen'].mean():.3f}, one polarity {b['one'].mean():.3f}, {nm} {d.mean():+.3f} [{np.percentile(q, 2.5):+.3f}, {np.percentile(q, 97.5):+.3f}], better in {(d > 0.01).sum()}, worse in {(d < -0.01).sum()}")


if __name__ == "__main__":
    main(sys.argv[1])
