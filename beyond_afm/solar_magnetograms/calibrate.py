"""Put every hour's filter magnetogram (NFI Stokes V) on one physical scale, with the spectro-polarimeter (SP).

The size of NFI's V for the same field depends on how it was taken: the line (Fe I 6302 or Na D), how far from
line centre, shuttered or shutterless, exposure, focus. SP measures the line profile and HAO's MERLIN inversions
(level2hao on DARTS) give the line-of-sight flux density, B cos(inclination) x filling factor, in Mx/cm2 (gauss).
SP mapped nearly every region of our set on the same day, which gives k, gauss per percent of V/I.

  fetch   the SP map nearest in time to each hour (and the next one), five layers kept
  fit     line the two maps up (solar rotation, then a masked cross-correlation of the SIGNED maps smoothed to
          0.8 arcsec sigma), k = rms(B) / rms(V) over the pixels where either is strong, sunspots left out.
          -> calibration.json: one factor per SETTING (line, offset, shutter), the weighted geometric mean over
          its hours of the maps that match (correlation at least MIN_R). Not one per hour: single hours scatter
          by a factor of about 1.4 (the field evolves between the two maps), and some have no usable map.

The factor is a property of the MEASUREMENT. Predictions are never compared with SP to choose anything.

    python beyond_afm/solar_magnetograms/calibrate.py fetch
    python beyond_afm/solar_magnetograms/calibrate.py fit
"""
import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solar_bright_points")]
from pairs import DATA, header, v_percent  # noqa: E402
from magnetograms import KIND  # noqa: E402

SP = DATA.parent / "sp_maps"
OUT = HERE / "calibration.json"
L2 = "https://data.darts.isas.jaxa.jp/pub/hinode/sot/level2hao"
LAYERS = ["Field_Strength", "Field_Inclination", "Stray_Light_Fill_Factor", "Continuum_Intensity", "X_Coordinate", "Y_Coordinate"]
STEP = 0.32   # arcsec, common grid
SM = 0.8      # arcsec, Gaussian sigma of the comparison
MIN_R = 0.6
W_MAX = 3.0  # so that no single hour decides a setting
REF = "Fe6302 -120 mA, shuttered"
MIN_AREA = 120.0  # square arcsec of overlap
OFFSET = (-1.0, -7.0)  # arcsec (y, x) from NFI's pointing to SP's: the median over the hours with r > 0.65 in a +-30 arcsec search
STRONG_G = 100.0


def _ls(url):
    return subprocess.run(["curl", "-s", "-m", "60", url], capture_output=True, text=True, check=True).stdout


def hours():
    return sorted(q.parent.name for q in DATA.glob("*/v_on_g.npz") if not q.parent.name.startswith("sp_"))


def cmd_fetch(a):
    from astropy.io import fits
    SP.mkdir(parents=True, exist_ok=True)
    for h in a.only or hours():
        t = dt.datetime.fromisoformat(header(h)["date"][:19])
        day = t.strftime("%Y/%m/%d")
        scans = [dt.datetime.strptime(s, "%Y%m%d_%H%M%S") for s in
                 sorted(set(re.findall(r'href="(\d{8}_\d{6})/"', _ls(f"{L2}/{day}/SP3D/"))))]
        for s in sorted(scans, key=lambda s: abs((s - t).total_seconds()))[:a.n]:
            nm = s.strftime("%Y%m%d_%H%M%S")
            f = SP / f"{h}__{nm}.npz"
            if f.exists():
                continue
            tmp = SP / "tmp.fits"
            subprocess.run(["curl", "-s", "-f", "-m", "300", "-o", str(tmp), f"{L2}/{day}/SP3D/{nm}/{nm}.fits"], check=True)
            with fits.open(tmp) as H:
                L = {k: H[k].data.astype(np.float32) for k in LAYERS}
                t0, t1 = H[0].header["TSTART"], H[0].header["TEND"]
            tmp.unlink()
            np.savez_compressed(f, t0=t0, t1=t1, **L)
            print(h, nm, L["X_Coordinate"].shape, f"x {np.nanmin(L['X_Coordinate']):.0f}..{np.nanmax(L['X_Coordinate']):.0f}", flush=True)


def one_pass(x, t0, t1, t):
    """Narrow rasters are repeated many times in one file. -> (columns of the pass nearest to time t, its mid time).
    A pass is a run of columns between backward jumps of the slit; a slit column's time is linear in the file."""
    row = np.nanmedian(np.where(x != 0, x, np.nan), 0)
    cut = np.r_[0, np.flatnonzero(np.diff(row) < -2) + 1, len(row)]
    span = (t1 - t0).total_seconds()
    P = [(a, b, t0 + dt.timedelta(seconds=span * (a + b) / 2 / len(row))) for a, b in zip(cut[:-1], cut[1:]) if b - a >= 10]
    if not P:  # passes of a few coarse steps only (2 arcsec apart): too sparse to compare
        return None, None
    a, b, tm = min(P, key=lambda p: abs((p[2] - t).total_seconds()))
    return slice(a, b), tm


def regular(z, cols, box, vamp=None):
    """SP flux density and continuum on a regular grid covering box (x0, x1, y0, y1). -> (B, continuum)"""
    from scipy.interpolate import LinearNDInterpolator
    L = {k: z[k][:, cols] for k in LAYERS}
    x, y = L["X_Coordinate"], L["Y_Coordinate"]
    # despite its name the layer is the MAGNETIC share of the light: 0.99 in sunspots, 0.36 in weak field (nov16)
    B = L["Field_Strength"] * np.cos(np.radians(L["Field_Inclination"])) * L["Stray_Light_Fill_Factor"]
    if vamp is not None:
        B = vamp[:, cols]
    c = L["Continuum_Intensity"]
    good = np.isfinite(B) & (x != 0) & (c > 0)
    c = c / np.percentile(c[good], 70)
    gx, gy = np.arange(box[0], box[1], STEP), np.arange(box[2], box[3], STEP)
    good &= (x > box[0] - 2) & (x < box[1] + 2) & (y > box[2] - 2) & (y < box[3] + 2)
    if good.sum() < 1000:
        return None
    P = np.stack([y[good], x[good]], 1)
    X = np.meshgrid(gy, gx, indexing="ij")
    q = LinearNDInterpolator(P, np.stack([B[good], c[good]], 1))(*X)
    return q[..., 0], q[..., 1]


def smooth(a, ok, s):
    w = ndimage.gaussian_filter(ok.astype(np.float32), s)
    return ndimage.gaussian_filter(np.where(ok, a, 0), s) / np.maximum(w, 1e-3)


def ncc(A, Ma, B, Mb, ky, kx, min_n):
    """Normalized cross-correlation of A with B shifted by each (ky, kx), in px, over valid pixels only."""
    from scipy.fft import irfft2, next_fast_len, rfft2
    sh = [next_fast_len(n + max(abs(ky).max(), abs(kx).max()) + 1, real=True) for n in A.shape]
    F = lambda a: rfft2(a.astype(np.float64), sh)  # noqa: E731
    A, B = np.where(Ma, A, 0), np.where(Mb, B, 0)
    c = lambda p, q: irfft2(F(p) * np.conj(F(q)), sh)  # noqa: E731
    n = np.maximum(c(Ma, Mb), 1e-3)
    sa, sb = c(A, Mb), c(Ma, B)
    r = (c(A, B) - sa * sb / n) / np.sqrt(np.maximum(c(A * A, Mb) - sa ** 2 / n, 1e-9) * np.maximum(c(Ma, B * B) - sb ** 2 / n, 1e-9))
    r[n < min_n] = 0
    return r[np.ix_(ky, kx)]


def fit_one(f, amp=False):
    """k for one SP map: gauss per percent; with amp, StokesV_Magnitude (SP's own V, signed) units per percent."""
    from astropy.io import fits
    h = f.stem.split("__")[0]
    z = np.load(f)
    z = {k: z[k] for k in z.files}
    t0, t1 = (dt.datetime.fromisoformat(str(z[k])[:19]) for k in ("t0", "t1"))
    mu = header(h)["mu"]
    out = dict(hour=h, sp=f.stem.split("__")[1], mu=round(mu, 2), r=0.0)
    # the NFI frame taken closest to the middle of the nearest SP pass
    vfs = sorted((DATA / h / "v").glob("*.fits"))
    tv = [dt.datetime.fromisoformat(fits.getheader(q)["DATE_OBS"][:19]) for q in vfs]
    cols, tm = one_pass(z["X_Coordinate"], t0, t1, tv[len(tv) // 2])
    if cols is None:
        return dict(out, why="coarse raster")
    i = int(np.argmin([abs((t - tm).total_seconds()) for t in tv]))
    vf, gap = vfs[i], (tm - tv[i]).total_seconds() / 3600
    out["gap_h"] = round(gap, 2)
    hv = fits.getheader(vf)
    v, _ = v_percent(vf, KIND[h] == "FGIV")
    rot = 9.7 * gap * mu  # arcsec the region moved west between NFI and SP (to a few arcsec; the search does the rest)
    pad = 30.0
    x0, y0 = (hv[f"CRVAL{q}"] + (1 - hv[f"CRPIX{q}"]) * hv[f"CDELT{q}"] for q in (1, 2))
    box = (x0 + rot - pad, x0 + rot + hv["NAXIS1"] * hv["CDELT1"] + pad, y0 - pad, y0 + hv["NAXIS2"] * hv["CDELT2"] + pad)
    S = regular(z, cols, box, np.load(f.parent / f"vamp_{out['sp']}.npy") if amp else None)
    if S is None:
        return dict(out, why="no overlap")
    b, cont = S
    yy, xx = np.mgrid[0:b.shape[0], 0:b.shape[1]].astype(np.float32) * STEP
    v = ndimage.gaussian_filter(v, STEP / 2 / hv["CDELT1"])
    vg = ndimage.map_coordinates(v, [(yy - pad) / hv["CDELT2"], (xx - pad) / hv["CDELT1"]], order=1, cval=np.nan)
    okb, okv = np.isfinite(b), np.isfinite(vg)
    B, V = smooth(b, okb, SM / STEP), smooth(vg, okv, SM / STEP)
    cl = lambda a, ok: np.clip(a, *np.percentile(a[ok], [1, 99]))  # noqa: E731
    SEARCH = 8.0 if "6302" in hv["WAVE"] and hv["DATE_OBS"] < "2008" else 20.0
    ky, kx = (np.arange(round((q - SEARCH) / STEP), round((q + SEARCH) / STEP) + 1) for q in OFFSET)
    R = ncc(cl(B, okb), okb, cl(V, okv), okv, ky, kx, MIN_AREA / STEP ** 2)
    sg = 1 if R.max() > -R.min() else -1
    iy, ix = np.unravel_index(np.argmax(sg * R), R.shape)
    s = (int(ky[iy]), int(kx[ix]))
    peak = R[iy, ix]
    out["z"] = round(float(abs(peak - np.median(R)) / (1.4826 * np.median(np.abs(R - np.median(R))))), 1)
    V2, o2 = ndimage.shift(sg * V, s, order=0), ndimage.shift(okv.astype(float), s, order=0) > 0.5
    dark = smooth(np.nan_to_num(cont, nan=1), okb, 3) < 0.9  # sunspots and pores out, 2 arcsec around them too
    m = o2 & okb & ~ndimage.binary_dilation(dark, iterations=6)
    out.update(sign=sg, shift=[round(q * STEP, 1) for q in s], area=int(m.sum() * STEP ** 2))
    if out["area"] < MIN_AREA / 2:
        return dict(out, why="overlap too small")
    c = float(np.corrcoef(B[m], V2[m])[0, 1])
    B, V2 = B - np.median(B[m]), V2 - np.median(V2[m])
    kk = B[m].std() / V2[m].std()
    for _ in range(8):  # strong in either map, on the common scale
        q = m & (np.maximum(np.abs(B), kk * np.abs(V2)) > min(np.inf if amp else STRONG_G, np.percentile(np.abs(B[m]), 97)))
        kk = float(np.sqrt((B[q] ** 2).sum() / (V2[q] ** 2).sum()))
    lo = float((B[q] * V2[q]).sum() / (V2[q] ** 2).sum())  # regression of B on V: too small by the noise and mismatch in V
    return dict(out, r=round(c, 3), k=round(kk, 3 if amp else 1), k_reg=round(lo, 3 if amp else 1), n_strong=int(q.sum()))


def cmd_amp(a):
    """SP hours (sp_hours.py) carry SP's own V amplitude as the label: its size per percent of NFI V/I, from the
    maps that also have a shuttered Fe I NFI frame."""
    from multiprocessing import Pool
    F = [f for f in sorted(SP.glob("*__*.npz")) if (SP / f"vamp_{f.stem.split('__')[1]}.npy").exists()]
    with Pool(a.jobs) as p:
        R = [r for r in p.starmap(fit_one, [(f, True) for f in F], chunksize=1)]
    for r in R:
        print(r, flush=True)
    c = [r for r in R if r["r"] >= MIN_R and program(r["hour"]) == REF]
    H = {}
    for h in sorted({r["hour"] for r in c}):
        q = [r for r in c if r["hour"] == h]
        w = np.array([min(r["r"] ** 2 / (1 - r["r"] ** 2), W_MAX) for r in q])
        H[h] = (float((w * np.log([r["k"] for r in q])).sum() / w.sum()), float(w.max()))
    lk, w = np.array(list(H.values())).T
    m = (w * lk).sum() / w.sum()
    d = json.loads(OUT.read_text())
    d["sp_amplitude"] = dict(units_per_percent=round(float(np.exp(m)), 4), hours=len(lk), scatter=round(float(np.exp(np.sqrt((w * (lk - m) ** 2).sum() / w.sum()))), 2), fits=R)
    OUT.write_text(json.dumps(d, indent=1))
    print({k: v for k, v in d["sp_amplitude"].items() if k != "fits"}, {h: round(float(np.exp(v[0])), 3) for h, v in H.items()})


def program(h):
    from astropy.io import fits
    hv = fits.getheader(sorted((DATA / h / "v").glob("*.fits"))[0])
    line = "NaD" if "5896" in hv["WAVE"] else "Fe6302"
    return f"{line} {hv['WAVEOFF']:+d} mA, " + ("shuttered" if KIND[h] == "FGIV" else "shutterless")


def cmd_fit(a):
    from multiprocessing import Pool
    with Pool(a.jobs) as p:
        R = p.map(fit_one, sorted(SP.glob("*__*.npz")), chunksize=1)
    for r in R:
        r["program"] = program(r["hour"])
        print(r, flush=True)
    wt = lambda r: min(r ** 2 / (1 - r ** 2), W_MAX)  # noqa: E731  an rms ratio is as good as its maps match
    H, P = {}, {}
    for h in hours():
        c = [r for r in R if r["hour"] == h and r["r"] >= MIN_R]
        H[h] = dict(program=program(h), maps=len(c))
        if c:
            w = np.array([wt(r["r"]) for r in c])
            H[h].update(k=round(float(np.exp((w * np.log([r["k"] for r in c])).sum() / w.sum())), 1), best_r=max(r["r"] for r in c), weight=float(w.max()))
            P.setdefault(program(h), []).append(h)
    prog = {}
    for p, hs in P.items():
        w, lk = np.array([H[h]["weight"] for h in hs]), np.log([H[h]["k"] for h in hs])
        m = (w * lk).sum() / w.sum()
        prog[p] = dict(k=round(float(np.exp(m)), 1), hours=len(hs), scatter=round(float(np.exp(np.sqrt((w * (lk - m) ** 2).sum() / w.sum()))), 2))
    ref = prog[REF]["k"]
    for h in H:
        H[h]["factor"] = round(prog[H[h]["program"]]["k"] / ref, 3)
    OUT.write_text(json.dumps(dict(reference=REF, gauss_per_percent=ref, programs=prog, hours=H, fits=R), indent=1))
    print("\ngauss per percent, by setting:")
    for p, q in prog.items():
        print(f"  {p:32s} {q['k']:6.0f}  factor {q['k'] / ref:.2f}  from {q['hours']} hours, typical scatter between hours {q['scatter']}x", {h: H[h]["k"] for h in P[p]})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["fetch", "fit", "amp"])
    p.add_argument("--only", nargs="*")
    p.add_argument("--n", type=int, default=2, help="fetch: maps per hour, nearest in time first")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    {"fetch": cmd_fetch, "fit": cmd_fit, "amp": cmd_amp}[a.cmd](a)


if __name__ == "__main__":
    main()
