"""How big is SP's V amplitude on the filter magnetograph's (NFI) scale? Measured on truly simultaneous maps.

calibrate.py amp had to use SP maps up to 4 hours from the NFI frame. Here the pairs are chosen for the comparison
alone: every NFI shuttered Fe I 6302, -120 mA frame taken while an SP raster crossed the same patch. No G band is
needed, so there are many more of them, and most show regions that no net is tested on.

    python beyond_afm/solar_magnetograms/sp_scale.py scan 2006-11-01 2007-05-31      # -> data/sp_scale/pairs.json
    python beyond_afm/solar_magnetograms/sp_scale.py fetch
    python beyond_afm/solar_magnetograms/sp_scale.py fit
    python beyond_afm/solar_magnetograms/sp_scale.py shutterless
    python beyond_afm/solar_magnetograms/sp_scale.py factors                        # -> scale.json
"""
import argparse
import datetime as dt
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solar_bright_points")]
OUT = HERE.parent / "data" / "sp_scale"
K0 = 0.5        # SP units that count as 1 percent: what NFI's usual setting measured in December 2006
STEP = 0.32    # arcsec, common grid
SM = 0.8       # arcsec, Gaussian sigma of the comparison
SEARCH = 25.0  # arcsec, pointing offset between the instruments
FINE = 3.0     # arcsec, a single frame's own offset around that
MIN_R = 0.7    # a strip that matches worse is left out
DT = 200.0     # s between the slit and the NFI frame, as in pairs.py
L1 = "https://data.darts.isas.jaxa.jp/pub/hinode/sot/level1"
L2 = "https://data.darts.isas.jaxa.jp/pub/hinode/sot/level2hao"
# layer: its position in the level-2 file, so that only these are downloaded
INDEX = {"StokesV_Magnitude": 34, "Field_Strength": 0, "Field_Inclination": 1, "Stray_Light_Fill_Factor": 11, "Continuum_Intensity": 31}


WANT = {"20111130_133020": 284}  # the offset (mA) that our hour of that day uses, where the raster's middle frame has another


def get(url, *opt):
    """DARTS answers "Too Many Requests" now and then: wait and ask again."""
    for k in range(8):
        b = subprocess.run(["curl", "-s", "-m", "300", *opt, url], capture_output=True).stdout
        if b and not b.lstrip().startswith(b"Too Many"):
            return b
        time.sleep(4 * (k + 1))
    raise RuntimeError(f"no answer from {url}")


def header(url, n=28800):
    from astropy.io import fits
    b = get(url, "-r", f"0-{n - 1}").decode("latin1")
    return fits.Header.fromstring(b.split("END" + " " * 77)[0] + "END" + " " * 77)


def stamp(name):
    return dt.datetime.strptime(re.search(r"(\d{8}_\d{6})", name)[1], "%Y%m%d_%H%M%S")


def nfi_url(n):
    t = stamp(n)
    return f"{L1}/{t:%Y/%m/%d}/{n[:n.index('2')]}/H{t:%H}00/{n}"


def setting(r):
    line = "NaD" if "5896" in r["wave"] else "Fe6302"
    return f"{line} {r['off']:+d} mA, " + ("shutterless" if r["frames"][0].startswith("FGSIV") else "shuttered")


def cmd_scan(a):
    OUT.mkdir(parents=True, exist_ok=True)
    d, d1 = (dt.date.fromisoformat(q) for q in a.days)
    f = OUT / f"pairs_{a.kind}_{a.days[0]}.json"
    P = []
    while d <= d1:
        day = d.strftime("%Y/%m/%d")
        d += dt.timedelta(days=a.every)
        try:
            maps = sorted(set(re.findall(r'href="(\d{8}_\d{6})/"', get(f"{L2}/{day}/SP3D/").decode())))
            hs = set(re.findall(r'href="H(\d\d)00/"', get(f"{L1}/{day}/{a.kind}/").decode())) if maps else set()
        except RuntimeError as e:
            print("#", day, e, flush=True)
            continue
        frames = {}
        for m in maps if hs else []:
            t0 = stamp(m)
            need = {(t0 + dt.timedelta(minutes=q)).strftime("%H") for q in range(0, 100, 20)} & hs
            if not need:
                continue
            try:
                H = header(f"{L2}/{day}/SP3D/{m}/{m}.fits")
                t0, t1 = (dt.datetime.fromisoformat(H[k][:19]) for k in ("TSTART", "TEND"))
                for h in need - set(frames):
                    frames[h] = sorted(set(re.findall(a.kind + r"\d{8}_[0-9.]+\.fits", get(f"{L1}/{day}/{a.kind}/H{h}00/").decode())))
                c = [n for h in sorted(need) for n in frames[h] if t0 <= stamp(n) <= t1]
                if not c:
                    continue
                u = nfi_url(c[len(c) // 2])
                V = header(u)
            except (RuntimeError, KeyError, ValueError) as e:
                print("#", m, repr(e)[:100], flush=True)
                continue
            r = dict(sp=m, t0=str(t0), t1=str(t1), x=float(H["XCEN"]), y=float(H["YCEN"]), rsun=float(H.get("SOLAR_RA", 960)), sp_nx=H["NAXIS1"], sp_ny=H["NAXIS2"],
                     dx=float(H["XSCALE"]), wave=V["WAVE"], off=V["WAVEOFF"], vx=float(V["XCEN"]), vy=float(V["YCEN"]), px=float(V["CDELT1"]),
                     vn=[V["NAXIS1"], V["NAXIS2"]], frames=c)
            P.append(r)
            f.write_text(json.dumps(P, indent=0))
            print(m, r["wave"], r["off"], f"SP {r['x']:.0f},{r['y']:.0f} width {r['sp_nx'] * r['dx']:.0f} V {r['vx']:.0f},{r['vy']:.0f} px {r['px']:.2f} n {len(c)}", flush=True)
        print("#", day, len(maps), len(hs), flush=True)


def pairs():
    """Usable pairs: V of Fe I 6302 or Na D, a raster that moves the slit at least 25 arcsec."""
    P = list({r["sp"]: r for f in sorted(OUT.glob("pairs_*.json")) for r in json.loads(f.read_text())}.values())  # scans may overlap
    for r in P:
        r["mu"] = float(np.sqrt(max(0.0, 1 - (r["x"] ** 2 + r["y"] ** 2) / r["rsun"] ** 2)))
        r["set"] = setting(r)
    return [r for r in P if r["sp_nx"] * r["dx"] > 25]


def choose(P, per_day=2):
    """At most two rasters a day, those with the most NFI frames."""
    by = {}
    for r in P:
        by.setdefault(r["sp"][:8], []).append(r)
    return [r for d in sorted(by) for r in sorted(by[d], key=lambda r: -min(len(r["frames"]), 8))[:per_day]]


def fetch_one(r, n=5):
    from astropy.io import fits
    f = OUT / f"{r['sp']}.npz"
    if f.exists():
        return
    m = r["sp"]
    url = f"{L2}/{m[:4]}/{m[4:6]}/{m[6:8]}/SP3D/{m}/{m}.fits"
    pad = lambda b: -(-b // 2880) * 2880  # noqa: E731
    head = get(url, "-r", "0-28799").decode("latin1")
    end = next(i for i in range(0, len(head), 80) if head[i:i + 8] == "END     ")
    H0, nx, ny = fits.Header.fromstring(head[:end + 80]), r["sp_nx"], r["sp_ny"]
    size = 2880 + pad(nx * ny * 4)  # every layer is one image extension of the raster's size
    L = {}
    for k, i in INDEX.items():
        o = pad(end + 80) + i * size
        b = get(url, "-r", f"{o}-{o + 2880 + nx * ny * 4 - 1}")
        if f"'{k}" not in b[:2880].decode("latin1"):
            raise RuntimeError(f"{m}: layer {k} is not at position {i}")
        L[k] = np.frombuffer(b[2880:], ">f4").reshape(ny, nx).astype(np.float32)
    c, (t0, t1) = r["frames"], (dt.datetime.fromisoformat(r[k]) for k in ("t0", "t1"))
    slit = lambda n: r["x"] + ((stamp(n) - t0) / (t1 - t0) - 0.5) * nx * r["dx"]  # noqa: E731
    c = [q for q in c if abs(slit(q) - r["vx"]) < r["vn"][0] * r["px"] / 2 + 5] or c  # while the slit crosses NFI's field
    pick = [c[i] for i in sorted({int(round(q)) for q in np.linspace(0, len(c) - 1, 2 * n + 1)[1::2]})]  # spread over the raster
    want = WANT.get(m, r["off"])
    V, W = [], []
    for q in pick:
        for q2 in c[c.index(q):c.index(q) + 6]:  # some programs step through several offsets from line centre
            if header(nfi_url(q2)).get("WAVEOFF") == want:
                break
        else:
            continue
        with fits.open(io.BytesIO(get(nfi_url(q2)))) as h:
            V.append(h[0].data.astype(np.float32))
            W.append({k: h[0].header.get(k) for k in ("DATE_OBS", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CDELT1", "CDELT2", "DOPVUSED", "FOCUS", "EXPTIME", "WAVEOFF", "NAXIS1", "NAXIS2")})
    V = [v for v in V if v.shape == V[0].shape]
    np.savez(f, v=np.stack(V), vh=json.dumps(W[:len(V)]), t0=r["t0"], t1=r["t1"], meta=json.dumps(dict({k: q for k, q in r.items() if k != "frames"}, off=want, set=setting(dict(r, off=want)), dy=float(H0["YSCALE"]))), **L)
    print(m, f"mu {r['mu']:.2f}", nx, ny, len(V), V[0].shape, flush=True)


def cmd_fetch(a):
    from concurrent.futures import ThreadPoolExecutor
    P = [r for r in pairs() if r["sp"] in a.only] if a.only else choose(pairs())
    print(len(P), "pairs", flush=True)

    def one(r):
        try:
            fetch_one(r, a.frames)
        except Exception as e:  # noqa: BLE001  one bad file must not stop the rest
            print("#", r["sp"], repr(e)[:150], flush=True)
    with ThreadPoolExecutor(a.streams) as ex:  # DARTS refuses more than two
        list(ex.map(one, P[a.start::a.step]))


def fit_one(f):
    """Put each NFI frame on the raster's grid, keep the strip the slit crossed within DT of it, find the pointing
    offset common to all frames (signed cross-correlation), and return the matched pixels of the whole raster."""
    from pairs import SLESS_I, zero_level
    z = np.load(f)
    r, vh = json.loads(str(z["meta"])), json.loads(str(z["vh"]))
    A, C = z["StokesV_Magnitude"], z["Continuum_Intensity"]
    B = z["Field_Strength"] * np.cos(np.radians(z["Field_Inclination"])) * z["Stray_Light_Fill_Factor"]
    ny, nx = A.shape
    H = dict(dx=r["dx"], dy=r["dy"])
    ok = np.isfinite(A) & np.isfinite(B) & (C > 0)
    cont = C / np.percentile(C[ok], 70)
    # everything on a regular STEP grid whose first pixel is the raster's first pixel
    n1, n0 = int(nx * H["dx"] / STEP), int(ny * H["dy"] / STEP)
    yy, xx = np.meshgrid(np.arange(n0) * STEP / H["dy"], np.arange(n1) * STEP / H["dx"], indexing="ij")
    g = lambda a, o=1: ndimage.map_coordinates(np.where(ok, a, 0), [yy, xx], order=o, mode="nearest")  # noqa: E731
    o2 = g(ok.astype(np.float32)) > 0.999
    A, B, cont = g(A), g(B), g(cont)
    t0, t1 = (dt.datetime.fromisoformat(str(z[k])) for k in ("t0", "t1"))
    tc = (np.arange(n1) + 0.5) / n1 * (t1 - t0).total_seconds()  # slit time of each column
    x0, y0 = r["x"] - nx * H["dx"] / 2, r["y"] - ny * H["dy"] / 2
    pad = int(SEARCH / STEP)
    fr = []
    for v, h in zip(z["v"], vh):
        I, V = v
        t = (dt.datetime.fromisoformat(h["DATE_OBS"][:19]) - t0).total_seconds()
        c = np.flatnonzero(np.abs(tc - t) <= DT)
        if len(c) < 15:
            continue
        if "shutterless" in r.get("set", ""):  # no usable I plane: one constant, as in pairs.v_percent
            I = np.full_like(V, SLESS_I)
        p = 100 * V / np.maximum(I, 0.2 * np.percentile(I, 75))
        p = ndimage.gaussian_filter(p - zero_level(p), STEP / 2 / h["CDELT1"])
        # NFI on the strip's grid with a margin of pad on each side
        X = x0 + (np.arange(c[0] - pad, c[-1] + pad + 1) + 0.5) * STEP
        Y = y0 + (np.arange(-pad, n0 + pad) + 0.5) * STEP
        cc = (X - h["CRVAL1"]) / h["CDELT1"] + h["CRPIX1"] - 1
        rr = (Y - h["CRVAL2"]) / h["CDELT2"] + h["CRPIX2"] - 1
        q = ndimage.map_coordinates(p, np.meshgrid(rr, cc, indexing="ij"), order=1, cval=np.nan)
        q = np.where(np.isfinite(q), q, np.nan)
        if np.isfinite(q).mean() > 0.3:
            fr.append((c, q, h, t))
    if not fr:
        return dict(r, why="no frame inside the raster")
    # offset: maximise the summed covariance over all strips
    num, k = 0, np.arange(-pad, pad + 1)
    s = SM / STEP
    bl = lambda a, m: ndimage.gaussian_filter(np.where(m, a, 0), s) / np.maximum(ndimage.gaussian_filter(m.astype(np.float32), s), 1e-3)  # noqa: E731
    R, W, Rs = 0, 0, []
    for c, q, h, t in fr:
        a, m = A[:, c], o2[:, c]
        mq = np.isfinite(q)
        lim = lambda u, mm: np.clip(u, *np.percentile(u[mm], [1, 99]))  # noqa: E731
        rs = xcorr(lim(bl(q, mq), mq), mq, lim(bl(a, m), m), m)
        Rs.append(rs)
        w = m.sum()
        R, W = R + w * rs, W + w
    R = R / W
    sg = 1 if R.max() > -R.min() else -1
    iy, ix = np.unravel_index(np.argmax(sg * R), R.shape)
    P, S = [], []
    near = int(FINE / STEP)
    for (c, q, h, t), rs in zip(fr, Rs):  # each frame may sit a little off the common offset (tracking drift)
        w = (slice(max(iy - near, 0), iy + near + 1), slice(max(ix - near, 0), ix + near + 1))
        jy, jx = np.unravel_index(np.argmax(sg * rs[w]), rs[w].shape)
        jy, jx = jy + w[0].start, jx + w[1].start
        S.append([round(float(k[jy] * STEP), 1), round(float(k[jx] * STEP), 1), round(float(sg * rs[jy, jx]), 2)])
        if S[-1][2] < MIN_R:
            continue
        q = sg * q[jy:jy + n0, jx:jx + len(c)]
        m = o2[:, c] & np.isfinite(q)
        dark = bl(np.where(np.isfinite(cont[:, c]), cont[:, c], 1), o2[:, c])
        a, v, b = bl(A[:, c], m), bl(np.nan_to_num(q), m), bl(B[:, c], m)
        m = ndimage.binary_erosion(m, iterations=3, border_value=0)
        cl = bl(cont[:, c], m)
        P.append(np.stack([a[m], v[m], b[m], ndimage.minimum_filter(dark, 13)[m], cl[m], np.full(m.sum(), h["DOPVUSED"]), np.full(m.sum(), t)]).astype(np.float32))
    if not P:
        return dict(r, why=f"the maps do not match: {S}")
    D = np.concatenate(P, 1)
    quiet = D[3] > 0.9
    rq = float(np.corrcoef(D[0][quiet], D[1][quiet])[0, 1]) if quiet.sum() > 500 else 0.0
    return dict(r, r=round(rq, 3), r_all=round(float(np.corrcoef(D[0], D[1])[0, 1]), 3), peak=round(float(abs(R[iy, ix])), 2), sign=sg,
                set=r.get("set", "Fe6302 -120 mA, shuttered"), shift=[round(float(k[iy] * STEP), 1), round(float(k[ix] * STEP), 1)], frames=len(P), each=S, dop=[h["DOPVUSED"] for _, _, h, _ in fr], D=D)


def xcorr(Q, Mq, A, Ma):
    """Normalized correlation of the template A (n0 x nc) with Q (bigger by pad on each side), every offset."""
    from scipy.fft import irfft2, next_fast_len, rfft2
    sh = [next_fast_len(n, real=True) for n in Q.shape]
    F = lambda a: rfft2(a.astype(np.float64), sh)  # noqa: E731
    Q, A = np.where(Mq, Q, 0), np.where(Ma, A, 0)
    o = [Q.shape[i] - A.shape[i] + 1 for i in (0, 1)]
    c = lambda p, q: irfft2(F(p) * np.conj(F(q)), sh)[:o[0], :o[1]]  # noqa: E731
    n = np.maximum(c(Mq, Ma), 1e-3)
    sq, sa = c(Q, Ma), c(Mq, A)
    r = (c(Q, A) - sq * sa / n) / np.sqrt(np.maximum(c(Q * Q, Ma) - sq ** 2 / n, 1e-9) * np.maximum(c(Mq, A * A) - sa ** 2 / n, 1e-9))
    r[n < 0.4 * Ma.sum()] = 0
    return r


def ratio(a, v, cont):
    """SP units per percent of NFI over the pixels with clear field that are not umbra (there both signals
    saturate, each in its own way). Ratio of rms values: evolution, noise and residual shifts hit both maps alike."""
    k = 0.5
    for _ in range(12):
        w = (np.abs(a) / k + np.abs(v)) / 2
        q = (w > 0.5) & (w < 5) & (cont > 0.6)
        if q.sum() < 400:
            return np.nan, 0, np.nan
        k = float(np.sqrt((a[q] ** 2).sum() / (v[q] ** 2).sum()))
    return k, int(q.sum()), float((a[q] * v[q]).sum() / np.sqrt((a[q] ** 2).sum() * (v[q] ** 2).sum()))


def cmd_fit(a):
    """One line per raster: k = SP's V amplitude over the local continuum, per percent of NFI V/I."""
    from multiprocessing import Pool
    F = sorted(OUT.glob("2*.npz"))
    with Pool(a.jobs) as p:
        R = p.map(fit_one, F, chunksize=1)
    T = []
    for r in R:
        if "D" not in r:
            print(r["sp"], r["why"][:150])
            continue
        A, v, B, dark, c, dop, t = r.pop("D")
        if "shutterless" in r["set"]:  # that V is not divided by the local intensity: compare where the two agree
            keep = c > 0.9
            A, v, B, dark, c, dop, t = (u[keep] for u in (A, v, B, dark, c, dop, t))
        else:
            A = A / np.clip(c, 0.1, None)
        q = np.abs(v) < 0.3  # zero levels: SP's is true, NFI's is a guess per frame
        v = v - np.median((v - A / 0.5)[q])
        k, n, m = ratio(A, v, c)
        kf = [ratio(A[t == u], v[t == u], c[t == u]) for u in np.unique(t)]
        kf = [x[0] for x in kf if np.isfinite(x[0]) and x[2] > 0.8]
        g = (np.abs(v) > 0.5) & (np.abs(v) < 5) & (c > 0.6)
        r.update(k=k, n=n, match=round(m, 3), k_frames=[round(x, 3) for x in kf], spread=round(float(np.exp(np.std(np.log(kf)))), 2) if kf else None,
                 sp_per_100G=round(float(100 * np.sqrt((A[g] ** 2).sum() / (B[g] ** 2).sum())), 3) if g.sum() > 400 else None)
        T.append({q: r[q] for q in ("sp", "set", "t0", "t1", "x", "y", "mu", "k", "n", "match", "k_frames", "spread", "sp_per_100G", "each")})
    T.sort(key=lambda r: (r["set"], r["sp"]))
    for r in T:
        print(f"{r['set']:28s} {r['sp']} mu {r['mu']:.2f} k {r['k']:.3f} match {r['match']:.2f} n {r['n']:6d} frames {r['k_frames']} SP/100G {r['sp_per_100G']}")
    (OUT / "ratios.json").write_text(json.dumps(T, indent=1))


# shutterless frames and the shuttered frame of the same magnetograph taken closest in time
SLESS_PAIRS = [("FGSIV20070227_053353.8.fits", "FGIV20070227_053440.3.fits"), ("FGSIV20070227_053320.2.fits", "FGIV20070227_053440.3.fits"),
               ("FGSIV20070301_165746.9.fits", "FGIV20070301_165841.4.fits"), ("FGSIV20070301_165542.3.fits", "FGIV20070301_165841.4.fits"),
               ("FGSIV20070302_063638.1.fits", "FGIV20070302_061745.7.fits")]


def cmd_shutterless(a):
    """The shutterless strips are narrow and mostly sunspot surroundings, a poor match for SP. NFI itself took shuttered
    frames less than a minute away: percent (V over the constant SLESS_I) shutterless per percent shuttered."""
    from astropy.io import fits
    from pairs import SLESS_I, zero_level
    good = []
    for fs, fv in SLESS_PAIRS:
        L = []
        for q in (fs, fv):
            f = OUT / "sless" / q
            f.parent.mkdir(parents=True, exist_ok=True)
            if not f.exists():
                f.write_bytes(get(nfi_url(q)))
            L.append((fits.getdata(f).astype(np.float32), fits.getheader(f)))
        ((_, Vs), hs), ((Iv, Vv), hv) = L
        px = 0.16
        def grid(p, h):  # noqa: E306
            p = ndimage.gaussian_filter(p, 0.158 / h["CDELT1"])
            n = [int(p.shape[i] * h["CDELT1"] / px) for i in (0, 1)]
            return ndimage.map_coordinates(p, np.meshgrid(*[np.arange(m) * px / h["CDELT1"] for m in n], indexing="ij"), order=1, mode="nearest")
        ps, pv = 100 * Vs / SLESS_I, 100 * Vv / np.maximum(Iv, 0.2 * np.percentile(Iv, 75))
        S, V, I = grid(ps - zero_level(ps), hs), grid(pv - zero_level(pv), hv), grid(Iv, hv)
        lim = lambda u: np.clip(u, *np.percentile(u, [2, 98]))  # noqa: E731
        m = (slice(8, -8), slice(8, -8))
        r = xcorr(lim(V), np.ones(V.shape, bool), lim(S[m]), np.ones(S[m].shape, bool))
        iy, ix = np.unravel_index(np.argmax(np.abs(r)), r.shape)
        w = (slice(iy, iy + S[m].shape[0]), slice(ix, ix + S[m].shape[1]))
        v, i = V[w], I[w] / np.percentile(I[w], 75)
        for nm, q in (("quiet and plage", ndimage.minimum_filter(ndimage.gaussian_filter(i, 5), 13) > 0.92), ("all but umbra", i > 0.6)):
            y, x = S[m], v
            y, x = (z - np.median(z[q & (np.abs(z) < 0.5)]) for z in (y, x))
            if nm != "quiet and plage":
                x = x * i
            g = q & (np.abs(x) > 0.5) & (np.abs(x) < 8)
            c, k = float(np.corrcoef(y[g], x[g])[0, 1]), float(np.sqrt((y[g] ** 2).sum() / (x[g] ** 2).sum()))
            good += [k] if c > 0.9 else []
            print(fs[5:20], fv[4:19], f"{nm}: n {g.sum()} r {c:.2f} shutterless / shuttered {k:.3f}", flush=True)
    k = float(np.exp(np.mean(np.log(good))))
    (OUT / "shutterless.json").write_text(json.dumps(dict(ratio=k, scatter=float(np.std(np.log(good))), n=len(good))))
    print(f"shutterless / shuttered {k:.3f}, scatter {np.exp(np.std(np.log(good))):.2f}x over {len(good)} comparisons with r > 0.9")


def cmd_factors(a):
    """scale.json: what each hour's measured V is multiplied by. The common scale is SP's: K0 units of its V amplitude
    per local continuum are called 1 percent. For the usual setting log k is a function of time (Gaussian process: a
    drift over months, deviations over days, noise that grows as the match gets worse); the other settings
    have pairs from the days of our hours only, so each gets one weighted mean."""
    import common as C
    from calibrate import program
    T = [r for r in json.loads((OUT / "ratios.json").read_text()) if r["match"] > 0.85 and r["n"] >= 400]
    day = lambda s: dt.datetime.fromisoformat(s[:19]).timestamp() / 86400  # noqa: E731
    noise = lambda r: 0.06 + 1.0 * (1 - r["match"])  # noqa: E731
    U = [r for r in T if r["set"] == "Fe6302 -120 mA, shuttered"]
    t, y, e = (np.array(q) for q in zip(*[(day(r["t0"]), np.log(r["k"]), noise(r)) for r in U]))
    cov = lambda p, q: 0.30 ** 2 * np.exp(-0.5 * ((p[:, None] - q) / 45) ** 2) + 0.10 ** 2 * np.exp(-0.5 * ((p[:, None] - q) / 2) ** 2)  # noqa: E731
    K = cov(t, t) + np.diag(e ** 2)
    one = np.ones(len(t))
    m0 = one @ np.linalg.solve(K, y) / (one @ np.linalg.solve(K, one))

    def at(x, keep=slice(None)):
        c = cov(np.atleast_1d(x), t[keep])
        Kk = K[keep][:, keep]
        v = 0.30 ** 2 + 0.10 ** 2 - np.einsum("ij,ji->i", c, np.linalg.solve(Kk, c.T))
        return float(np.exp(m0 + (c @ np.linalg.solve(Kk, y[keep] - m0))[0])), float(np.sqrt(v[0]))
    # each raster predicted from the others that are more than a day away
    lo = [y[i] - np.log(at(t[i], np.abs(t - t[i]) > 1)[0]) for i in range(len(t))]
    print(f"usual setting: {len(t)} rasters, each predicted from the other days to {np.exp(np.sqrt(np.mean(np.square(lo)))):.2f}x; one constant for all: {np.exp(np.std(y)):.2f}x")
    other = {}
    sl = json.loads((OUT / "shutterless.json").read_text())
    for st in sorted({r["set"] for r in T if "shutterless" not in r["set"]} - {U[0]["set"]}):
        q = [r for r in T if r["set"] == st]
        w = np.array([1 / noise(r) ** 2 for r in q])
        lk = np.log([r["k"] for r in q])
        m = (w * lk).sum() / w.sum()
        other[st] = (float(np.exp(m)), float(np.sqrt((w * (lk - m) ** 2).sum() / w.sum())))
        print(st, len(q), "rasters, k %.3f, scatter %.2fx" % (other[st][0], np.exp(other[st][1])))
    H = {}
    for h in sorted(C.hours() + ["r10_mar04", "r10_jan09"]):
        st = program(h)
        k, s = other[st] if st in other else at(day(C.meta(h)["date"]))
        if "shutterless" in st:
            k, s = k / sl["ratio"], float(np.hypot(s, sl["scatter"]))
        H[h] = dict(set=st, k=round(k, 3), sigma=round(s, 2), factor=round(k / K0, 3), before=json.loads((HERE / "calibration.json").read_text())["hours"][h]["factor"])
        print(h, C.meta(h)["date"][:16], H[h])
    curve = [(str(dt.date(1970, 1, 1) + dt.timedelta(days=int(x))), *(round(q, 4) for q in at(x))) for x in np.arange(int(t.min()), int(t.max()) + 1, 2)]
    g = float(np.median([r["sp_per_100G"] for r in T if r["sp_per_100G"] and r["mu"] > 0.8]))
    (HERE / "scale.json").write_text(json.dumps(dict(sp_units_per_percent=K0, gauss_per_percent=round(100 * K0 / g, 1), hours=H, curve=curve,
                                                     rasters=[{q: r[q] for q in ("sp", "set", "t0", "mu", "k", "match", "n", "sp_per_100G")} for r in T]), indent=1))
    print("gauss per percent", round(100 * K0 / g, 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["scan", "fetch", "fit", "shutterless", "factors"])
    p.add_argument("days", nargs="*")
    p.add_argument("--kind", default="FGIV", choices=["FGIV", "FGSIV"], help="scan: shuttered or shutterless V")
    p.add_argument("--frames", type=int, default=5, help="fetch: NFI frames per raster")
    p.add_argument("--every", type=int, default=1, help="scan: every so many days")
    p.add_argument("--only", nargs="*", help="fetch: these rasters")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--step", type=int, default=1, help="every step-th pair from start")
    p.add_argument("--streams", type=int, default=2)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
