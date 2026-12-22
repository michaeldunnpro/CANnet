"""Limb hours from the Spectro-Polarimeter (round 11, 2026-12-21).

The NFI magnetograms near the limb are few and often bad, but the SP rasters are many, and HAO's level-2
inversions (MERLIN, on DARTS under level2hao/) give the longitudinal flux density at every slit position.
This module finds SP maps below a chosen mu that overlap, in time and on the Sun, an hour of full-resolution
G band, so that the SP flux can stand in for NFI |V| as the label.

  scan     walk level2hao day by day, read each map's primary header (one 28 kB range request), keep maps
           with mu_min <= mu <= mu_max, then list the G-band FG frames taken during the raster that fall
           inside the map, and for those read the map's true width (many are narrow rasters repeated in
           time). -> sp_scan.csv
  width    add the true width to the rows of an existing sp_scan.csv that have G band.
  fetch    turn one SP map into an hour like more_hours.py's: up to --n G-band frames about a minute apart,
           taken while the slit crossed the chosen 1,024-px window, cropped to it (g/), and the map's Stokes V
           amplitude resampled from the per-pixel solar coordinates onto a regular grid with a plain WCS
           header (v/SP<scan>.0.fits, 2-D, so magnetograms._v_sigma treats it like an FGMG map). The hour
           goes into hours_more.json with kind "SP"; then register, rescore and feats as for any new hour.

    python beyond_afm/solar_bright_points/sp_hours.py scan 2006-11-01 2007-12-31 --mu-max 0.75
    python beyond_afm/solar_bright_points/sp_hours.py fetch --url <level2 map url> --role sp_dec20 --n 6
"""
import argparse
import csv
import datetime as dt
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import more_hours as MH  # noqa: E402

L2 = "https://data.darts.isas.jaxa.jp/pub/hinode/sot/level2hao"
L1 = MH.BASE
OUT = HERE / "sp_scan.csv"


def mu_of(x, y, r):
    rho = np.hypot(x, y) / r
    return float(np.sqrt(max(0.0, 1 - rho ** 2)))


def maps_of_day(day):
    """(url, header) of every level-2 SP map of one day."""
    out = []
    top = MH._ls(f"{L2}/{day}")
    for mode in re.findall(r'href="(SP\dD)/"', top):
        for scan in sorted(set(re.findall(r'href="(\d{8}_\d{6})/"', MH._ls(f"{L2}/{day}/{mode}")))):
            url = f"{L2}/{day}/{mode}/{scan}/{scan}.fits"
            try:
                out.append((url, MH._hdr(url)))
            except Exception as e:  # a header that will not parse: say so and go on
                print("# bad header", url, e, file=sys.stderr)
    return out


def _range(url, a, n):
    import subprocess
    return subprocess.run(["curl", "-s", "-m", "60", "-r", f"{a}-{a + n - 1}", url], capture_output=True).stdout


def map_width(url, H):
    """Arcsec spanned in x by the map's slit positions, from one row of its X_Coordinate layer (range requests:
    a narrow raster repeated many times has as many columns as a wide map). Assumes one-block extension
    headers and the level-2 layer order (35 float layers, uint8, int16, then X_Coordinate); checks the
    header it lands on and returns None if that is not X_Coordinate."""
    nx, ny = int(H["NAXIS1"]), int(H["NAXIS2"])
    pad = lambda b: -(-b // 2880) * 2880  # noqa: E731
    head = _range(url, 0, 28800).decode("latin1")
    end = next(i for i in range(0, len(head), 80) if head[i:i + 8] == "END     ")
    o = pad(end + 80) + 35 * (2880 + pad(nx * ny * 4)) + 2880 + pad(nx * ny) + 2880 + pad(nx * ny * 2)
    h = _range(url, o, 2880).decode("latin1")
    if not h.startswith("XTENSION") or "X_Coordinate" not in h:
        return None
    row = np.frombuffer(_range(url, o + 2880 + (ny // 2) * nx * 4, nx * 4), ">f4")
    return float(row.max() - row.min()) if len(row) == nx else None


def g_frames(day, t0, t1, box):
    """Full-resolution G-band frames between t0 and t1 whose centre lies inside box (x0, x1, y0, y1)."""
    hits = []
    for h in range(t0.hour, t1.hour + 1):
        names = sorted(set(re.findall(r"FG[0-9_.]+\.fits", MH._ls(f"{L1}/{day}/FG/H{h:02d}00"))))
        times = [(f, dt.datetime.strptime(f[2:17], "%Y%m%d_%H%M%S")) for f in names]
        times = [(f, t) for f, t in times if t0 <= t <= t1]
        for f, t in times[:: max(1, len(times) // 6)]:  # peek at a few headers per hour
            H = MH._hdr(f"{L1}/{day}/FG/H{h:02d}00/{f}")
            if H.get("WAVE") != "G band 4305" or round(float(H.get("CDELT1", 0)), 4) != 0.0537:
                continue
            x, y = float(H.get("XCEN", 1e9)), float(H.get("YCEN", 1e9))
            if box[0] <= x <= box[1] and box[2] <= y <= box[3]:
                hits.append((f, t, x, y, H.get("NAXIS1"), H.get("NAXIS2")))
        if hits:
            n_all = len(times)
            return hits, n_all
    return hits, 0


def scan_day(args):
    day, mu_min, mu_max = args
    rows = []
    try:
        maps = maps_of_day(day)
    except Exception as e:
        print("# day failed", day, e, file=sys.stderr)
        return rows
    for url, H in maps:
        if "XCEN" not in H or "TSTART" not in H:
            print("# no pointing in header", url, file=sys.stderr)
            continue
        x, y, r = float(H["XCEN"]), float(H["YCEN"]), float(H.get("SOLAR_RA", 960))
        mu = mu_of(x, y, r)
        if not (mu_min <= mu <= mu_max):
            continue
        t0 = dt.datetime.fromisoformat(H["TSTART"][:19])
        t1 = dt.datetime.fromisoformat(H["TEND"][:19])
        w = H["NAXIS1"] * float(H["XSCALE"]) / 2
        hgt = H["NAXIS2"] * float(H["YSCALE"]) / 2
        try:
            hits, n_all = g_frames(day, t0, t1, (x - w, x + w, y - hgt, y + hgt))
        except Exception as e:
            print("# FG listing failed", url, e, file=sys.stderr)
            hits, n_all = [], 0
        width = None
        if hits:
            try:
                width = map_width(url, H)
            except Exception as e:
                print("# width failed", url, e, file=sys.stderr)
        rows.append(dict(day=day, url=url, xcen=round(x, 1), ycen=round(y, 1), mu=round(mu, 3), width=width, start=H["TSTART"][:19],
                         end=H["TEND"][:19], nx=H["NAXIS1"], xscale=round(float(H["XSCALE"]), 3),
                         g_peeked=len(hits), g_in_span=n_all, g_first=hits[0][0] if hits else ""))
        print(day, url.rsplit("/", 1)[1], f"mu {mu:.2f}", f"G {len(hits)} peeked, {n_all} FG files in span",
              f"width {width:.0f}\"" if width else "", flush=True)
    return rows


def cmd_scan(a):
    d, d1 = dt.date.fromisoformat(a.days[0]), dt.date.fromisoformat(a.days[-1])
    days = []
    while d <= d1:
        days.append(d.strftime("%Y/%m/%d"))
        d += dt.timedelta(days=1)
    with ThreadPoolExecutor(a.threads) as ex:
        rows = sum(ex.map(scan_day, [(x, a.mu_min, a.mu_max) for x in days]), [])
    old = list(csv.DictReader(OUT.open())) if OUT.exists() else []
    seen = {r["url"] for r in rows}
    rows = [r for r in old if r["url"] not in seen] + rows
    if rows:
        with OUT.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[-1]))
            wr.writeheader()
            wr.writerows(rows)
    good = [r for r in rows if int(r["g_peeked"]) > 0]
    print(f"{len(rows)} SP maps in the mu range, {len(good)} with G band inside the map during the raster -> {OUT}")


def fill_nan(R):
    """NaN pixels (outside the raster's hull) take their nearest finite neighbour's value."""
    from scipy import ndimage
    bad = ~np.isfinite(R)
    if bad.any():
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        R = R[tuple(idx)]
    return R


def sp_noise(R):
    """Noise of an SP V-amplitude map: 1.4826 x MAD of the map minus its large-scale level, over the whole map.
    The pixel-to-pixel residual (as magnetograms._v_sigma uses for NFI) is 2 to 3 times smaller on these
    resampled maps and marks most of the field magnetic; the whole-map MAD puts 7 to 10 % of the area above
    5 sigma, as on the NFI limb hours."""
    from scipy import ndimage
    small = ndimage.zoom(R, 0.25, order=1)
    large = ndimage.zoom(ndimage.median_filter(small, 11), np.array(R.shape) / small.shape, order=1)
    x = R - large
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def sp_map(path):
    """Stokes V amplitude of an SP level-2 map on a regular (y, x) grid in arcsec, with a WCS header, and the
    time at which the slit was at each regular-grid column (linear between TSTART and TEND)."""
    from astropy.io import fits
    from scipy.interpolate import griddata
    with fits.open(path) as h:
        H = h[0].header
        V = h["StokesV_Magnitude"].data.astype(np.float32)
        C = h["Continuum_Intensity"].data.astype(np.float32)
        X = h["X_Coordinate"].data.astype(np.float64)
        Y = h["Y_Coordinate"].data.astype(np.float64)
    dx, dy = float(H["XSCALE"]), float(H["YSCALE"])
    xs = np.arange(X.min() + dx, X.max() - dx, dx)
    ys = np.arange(Y.min() + dy, Y.max() - dy, dy)
    gx, gy = np.meshgrid(xs, ys)
    ok = np.isfinite(V)
    R = griddata((X[ok], Y[ok]), V[ok], (gx, gy), method="linear").astype(np.float32)
    R = fill_nan(R)  # a NaN would spread through magnetograms._v_sigma's filters
    ok = np.isfinite(C)
    Ic = fill_nan(griddata((X[ok], Y[ok]), C[ok], (gx, gy), method="linear").astype(np.float32))
    t0 = dt.datetime.fromisoformat(H["TSTART"][:19])
    t1 = dt.datetime.fromisoformat(H["TEND"][:19])
    # slit position (column of the raw map) -> time; the raster steps along the raw columns
    col_x = X.mean(0)
    frac = (np.arange(len(col_x)) + 0.5) / len(col_x)
    order = np.argsort(col_x)
    tx = np.interp(xs, col_x[order], frac[order])
    hv = fits.Header()
    hv["CRPIX1"], hv["CRVAL1"], hv["CDELT1"] = 1.0, float(xs[0]), dx
    hv["CRPIX2"], hv["CRVAL2"], hv["CDELT2"] = 1.0, float(ys[0]), dy
    hv["WAVE"] = "Fe I 6302 SP"
    hv["NOISE"] = (sp_noise(R), "V-amplitude noise used by magnetograms._v_sigma")
    hv["PLANES"] = "continuum I, V amplitude"
    hv["TSTART"], hv["TEND"] = H["TSTART"], H["TEND"]
    hv["COMMENT"] = "HAO level-2 StokesV_Magnitude resampled from X/Y_Coordinate (round 11)"
    return np.stack([Ic, R]), hv, xs, ys, t0, t1, tx


def cmd_fetch(a):
    import json
    import os
    import subprocess
    import tempfile
    from astropy.io import fits
    tmp = Path(tempfile.gettempdir()) / "sp_l2_map.fits"
    subprocess.run(["curl", "-s", "-m", "600", "-o", str(tmp), a.url], check=True)
    try:
        R, hv, xs, ys, t0, t1, tx = sp_map(tmp)
    finally:
        os.remove(tmp)  # the 37 MB download is not kept
    if xs[-1] - xs[0] < a.min_size or ys[-1] - ys[0] < a.min_size:  # a repeated narrow raster, not a map
        raise SystemExit(f"map covers only {xs[-1] - xs[0]:.0f}\" x {ys[-1] - ys[0]:.0f}\"; need {a.min_size}\" each way")
    day = t0.strftime("%Y/%m/%d")
    span = (t1 - t0).total_seconds()
    # G-band frames during the raster, inside the map
    cand = []
    for h in range(t0.hour, t1.hour + 1):
        url = f"{L1}/{day}/FG/H{h:02d}00"
        for f in sorted(set(re.findall(r"FG[0-9_.]+\.fits", MH._ls(url)))):
            t = dt.datetime.strptime(f[2:17], "%Y%m%d_%H%M%S")
            if t0 <= t <= t1:
                cand.append((t, url, f))
    gs, hdrs = [], []
    for t, url, f in cand:
        if gs and (t - gs[-1][0]).total_seconds() < 45:
            continue
        H = MH._hdr(f"{url}/{f}")
        if H.get("WAVE") == "G band 4305" and round(float(H.get("CDELT1", 0)), 4) == 0.0537:
            gs.append((t, url, f))
            hdrs.append(H)
    if not gs:
        raise SystemExit("no full-resolution G band during the raster")
    # the window: inside the map, as close as possible to the slit for each frame; first choose the frame
    # whose own centre the slit crossed closest in time, then keep the --n frames nearest to it in time
    def slit_time(x):
        return t0 + dt.timedelta(seconds=float(np.interp(x, xs, tx)) * span)
    gap = [abs((slit_time(float(H.get("XCEN", 0))) - t).total_seconds()) for (t, _, _), H in zip(gs, hdrs)]
    k = int(np.argmin(gap))
    keep = sorted(np.argsort([abs((g[0] - gs[k][0]).total_seconds()) for g in gs])[:a.n])
    gs = [gs[i] for i in keep]
    d = MH.DATA / a.role
    (d / "g").mkdir(parents=True, exist_ok=True)
    (d / "v").mkdir(parents=True, exist_ok=True)
    win = None
    for t, url, f in gs:
        with MH._get(f"{url}/{f}") as h:
            img, hd = h[0].data, h[0].header
        if win is None:
            gc = (np.array([xs[0], xs[-1]]) - hd["CRVAL1"]) / hd["CDELT1"] + hd["CRPIX1"] - 1
            gr = (np.array([ys[0], ys[-1]]) - hd["CRVAL2"]) / hd["CDELT2"] + hd["CRPIX2"] - 1
            win = MH._window(img, a.window, box=(int(max(0, gr.min())), int(gr.max()), int(max(0, gc.min())), int(gc.max())))
        y0, x0 = win
        ny, nx = min(1024, img.shape[0]), min(1024, img.shape[1])
        if not (d / "g" / f).exists():
            fits.PrimaryHDU(img[y0:y0 + ny, x0:x0 + nx], MH._crop_hdr(hd, y0, x0, ny, nx)).writeto(d / "g" / f)
    scan = Path(a.url).stem
    vname = f"SP{scan}.0.fits"
    fits.PrimaryHDU(R, hv).writeto(d / "v" / vname, overwrite=True)
    g0 = fits.getheader(d / "g" / gs[0][2])
    xc = float(g0["CRVAL1"] + (g0["NAXIS1"] / 2 + 0.5 - g0["CRPIX1"]) * g0["CDELT1"])
    yc = float(g0["CRVAL2"] + (g0["NAXIS2"] / 2 + 0.5 - g0["CRPIX2"]) * g0["CDELT2"])
    slit_dt = [abs((slit_time(xc) - t).total_seconds()) for t, _, _ in gs]
    reg = json.loads(MH.REG.read_text()) if MH.REG.exists() else {}
    reg[a.role] = dict(day=day, hour=gs[0][0].hour, kind="SP", sun=a.sun, n=len(gs), window=list(map(int, win)),
                       xcen=round(xc, 1), ycen=round(yc, 1), line="Fe I 6302", sp_map=a.url,
                       slit_gap_s=[int(x) for x in slit_dt],
                       note=f"SP level-2 V amplitude as the label, raster {scan}; {a.note}".strip())
    MH.REG.write_text(json.dumps(reg, indent=1))
    print(f"{a.role}: {len(gs)} G frames {gs[0][2][11:17]}..{gs[-1][2][11:17]}, window {win}, centre ({xc:.0f}, {yc:.0f}), "
          f"mu {mu_of(xc, yc, 960 * 1.0):.2f}; slit passed the window centre {min(slit_dt):.0f} to {max(slit_dt):.0f} s "
          f"from the frames", flush=True)


def cmd_remap(a):
    """Rebuild the V file of an SP hour that is already fetched (same G frames), e.g. after sp_map changed."""
    import json
    import os
    import subprocess
    import tempfile
    from astropy.io import fits
    url = json.loads(MH.REG.read_text())[a.role]["sp_map"]
    tmp = Path(tempfile.gettempdir()) / "sp_l2_map.fits"
    subprocess.run(["curl", "-s", "-m", "600", "-o", str(tmp), url], check=True)
    try:
        R, hv, *_ = sp_map(tmp)
    finally:
        os.remove(tmp)
    fits.PrimaryHDU(R, hv).writeto(MH.DATA / a.role / "v" / f"SP{Path(url).stem}.0.fits", overwrite=True)
    print(f"{a.role}: V file rebuilt, planes {R.shape}, noise {hv['NOISE']:.4f}", flush=True)


def cmd_width(a):
    rows = list(csv.DictReader(OUT.open()))
    todo = [r for r in rows if int(r["g_peeked"]) > 0 and not r.get("width")]

    def one(r):
        try:
            return map_width(r["url"], MH._hdr(r["url"]))
        except Exception as e:
            print("# width failed", r["url"], e, file=sys.stderr)
            return None
    with ThreadPoolExecutor(a.threads) as ex:
        for r, w in zip(todo, ex.map(one, todo)):
            r["width"] = "" if w is None else round(w, 1)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with OUT.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    wide = [r for r in rows if r.get("width") not in (None, "") and float(r["width"]) >= a.min_size]
    for r in sorted(wide, key=lambda r: float(r["mu"])):
        print(r["day"], r["url"].rsplit("/", 1)[1], "mu", r["mu"], "width", r["width"], "G", r["g_peeked"], r["g_in_span"])
    print(f"{len(wide)} maps at least {a.min_size}\" wide with G band")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["scan", "fetch", "width", "remap"])
    p.add_argument("--url")
    p.add_argument("--role")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--window", default="active", choices=["active", "quiet", "centre"])
    p.add_argument("--sun", default="active", choices=["active", "quiet"])
    p.add_argument("--note", default="")
    p.add_argument("--min-size", type=float, default=50.0, help="fetch: arcsec the map must span each way")
    p.add_argument("days", nargs="*")
    p.add_argument("--mu-min", type=float, default=0.3)
    p.add_argument("--mu-max", type=float, default=0.75)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args(argv)
    {"scan": cmd_scan, "fetch": cmd_fetch, "width": cmd_width, "remap": cmd_remap}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
