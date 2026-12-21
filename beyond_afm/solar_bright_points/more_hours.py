"""More Hinode hours for the quiet-Sun / active-region experts (round 8, 2026-12-21).

Disk is tight, so these hours are kept small: a few consecutive G-band frames about a minute apart,
each cropped on download to a 1024 x 1024 window, and the nearest NFI Stokes I+V frame cropped to the
same patch of Sun (headers updated, so magnetograms.py registers them as usual). Binned V (0.16"/px)
is accepted here: the label is |V| within 2 G-band px after resampling, so it is coarser than on the
full-resolution hours.

The hours are listed in HOURS below (and in hours_more.json once fetched); real_backgrounds.SETS,
magnetograms.KIND, magnetic_sets.THRESH, magnetic_rescore.SETS and decide_more.EXTRA pick them up.

    python beyond_afm/solar_bright_points/more_hours.py scan 2007-05-01 2007-05-03
    python beyond_afm/solar_bright_points/more_hours.py fetch --only ar_may01
"""
import argparse
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = "https://data.darts.isas.jaxa.jp/pub/hinode/sot/level1"
DATA = REPO / "beyond_afm" / "data" / "hinode_sets"
REG = HERE / "hours_more.json"

# role -> day, hour (UT), NFI product, kind of Sun, window rule ("quiet": fewest dark pixels,
# "active": most dark + most |V|), frames wanted
HOURS = {
    "quiet_jan02": dict(day="2007/01/02", hour=6, kind="FGIV", sun="quiet", window="quiet", n=8, note="quiet, disc centre"),
    "ar_nov10": dict(day="2006/11/10", hour=12, kind="FGIV", sun="active", window="active", n=8, note="NOAA 10923, 6 days before nov16"),
    "ar_feb01": dict(day="2007/02/01", hour=4, kind="FGIV", sun="active", window="active", n=8, note="near disc centre"),
    "ar_may15": dict(day="2007/05/15", hour=4, kind="FGSIV", sun="active", window="active", n=8, note="west, (683, -130)"),
    "ar_feb24": dict(day="2007/02/24", hour=11, kind="FGIV", sun="active", window="active", n=8, note="west, (500, -79)"),
}


def registry():
    """The fetched hours: role -> dict(day, hour, kind, line, sun, n, window); hours marked "skip" left out."""
    reg = json.loads(REG.read_text()) if REG.exists() else {}
    return {r: c for r, c in reg.items() if not c.get("skip")}


def _ls(url):
    return subprocess.run(["curl", "-s", "-m", "60", url + "/"], capture_output=True, text=True).stdout


def _hdr(url):
    from astropy.io import fits
    b = subprocess.run(["curl", "-s", "-m", "60", "-r", "0-28799", url], capture_output=True).stdout.decode("latin1")
    return fits.Header.fromstring(b[:28800].split("END" + " " * 77)[0] + "END" + " " * 77)


def _get(url):
    from astropy.io import fits
    b = subprocess.run(["curl", "-s", "-m", "300", url], capture_output=True, check=True).stdout
    return fits.open(io.BytesIO(b))


def tsec(name):
    m = re.search(r"\d{8}_(\d\d)(\d\d)(\d\d\.\d)", name)
    return 3600 * int(m[1]) + 60 * int(m[2]) + float(m[3])


def cmd_scan(a):
    """Every hour of the given days with full-resolution G band (0.0537"/px) and an NFI I+V product."""
    import datetime as dt
    d, d1 = dt.date.fromisoformat(a.days[0]), dt.date.fromisoformat(a.days[-1])
    while d <= d1:
        day = d.strftime("%Y/%m/%d")
        d += dt.timedelta(days=a.step)
        top = _ls(f"{BASE}/{day}")
        kinds = [k for k in ("FGIV", "FGSIV") if f'href="{k}/"' in top]
        if not kinds or 'href="FG/"' not in top:
            continue
        fgh = sorted(set(re.findall(r'href="(H\d{4})/"', _ls(f"{BASE}/{day}/FG"))))
        for k in kinds:
            for h in sorted(set(re.findall(r'href="(H\d{4})/"', _ls(f"{BASE}/{day}/{k}"))) & set(fgh)):
                names = sorted(set(re.findall(r"FG[0-9_.]+\.fits", _ls(f"{BASE}/{day}/FG/{h}"))))
                if len(names) < 8:
                    continue
                gs = []
                for f in names[:a.peek]:
                    H = _hdr(f"{BASE}/{day}/FG/{h}/{f}")
                    if H.get("WAVE") == "G band 4305" and round(float(H.get("CDELT1", 0)), 4) == 0.0537:
                        gs.append((f, H))
                if len(gs) < 2:
                    continue
                cad = np.median(np.diff([tsec(f) for f, _ in gs]))
                H = gs[0][1]
                vn = sorted(set(re.findall(k + r"[0-9_.]+\.fits", _ls(f"{BASE}/{day}/{k}/{h}"))))
                V = _hdr(f"{BASE}/{day}/{k}/{h}/{vn[0]}") if vn else {}
                print(day, h, k, "G", H.get("NAXIS1"), H.get("NAXIS2"), "xc/yc", round(float(H.get("XCEN", 0))),
                      round(float(H.get("YCEN", 0))), f"cad {cad:.0f}s G {len(gs)}/{min(a.peek, len(names))}",
                      "| V", V.get("WAVE"), V.get("NAXIS1"), V.get("NAXIS2"), round(float(V.get("CDELT1", 0)), 3),
                      "n_v", len(vn), flush=True)


def _crop_hdr(h, y0, x0, ny, nx):
    h = h.copy()
    h["CRPIX1"] = h["CRPIX1"] - x0
    h["CRPIX2"] = h["CRPIX2"] - y0
    h["NAXIS1"], h["NAXIS2"] = nx, ny
    return h


def _window(g, rule, size=1024):
    """Top-left corner of the size x size window: 'quiet' = fewest dark (pore/spot) pixels and least
    small-scale brightening; 'active' = most dark pixels, then most network brightening; else centre."""
    from scipy import ndimage
    ny, nx = g.shape
    if ny <= size and nx <= size:
        return 0, 0
    sm = ndimage.gaussian_filter(g.astype(np.float32), 8)
    ref = np.percentile(sm, 70)
    dark = (sm < 0.85 * ref).astype(np.float32)
    bright = np.clip(ndimage.gaussian_filter(g.astype(np.float32), 1.5) - ndimage.gaussian_filter(g.astype(np.float32), 6), 0, None)
    bright = (bright > np.percentile(bright, 99)).astype(np.float32)
    best, arg = None, ((ny - size) // 2, (nx - size) // 2)
    for y0 in range(0, ny - size + 1, 128):
        for x0 in range(0, nx - size + 1, 128):
            dk = dark[y0:y0 + size, x0:x0 + size].mean()
            br = bright[y0:y0 + size, x0:x0 + size].mean()
            if rule == "quiet":
                sc = -(dk * 10 + br)
            elif rule == "active":
                sc = min(dk, 0.35) * 10 + br  # some spot, not a frame filled by it
            else:
                continue
            if best is None or sc > best:
                best, arg = sc, (y0, x0)
    return arg


def cmd_fetch(a):
    from astropy.io import fits
    reg = registry()
    for role, c in HOURS.items():
        if a.only and role not in a.only:
            continue
        day, hour, kind = c["day"], c["hour"], c["kind"]
        url = f"{BASE}/{day}/FG/H{hour:02d}00"
        names = sorted(set(re.findall(r"FG[0-9_.]+\.fits", _ls(url))))
        start = [i for i, f in enumerate(names) if tsec(f) >= tsec(names[0]) + 60 * c.get("skip_min", 0)][0]
        gs = []
        for f in names[start:]:
            H = _hdr(f"{url}/{f}")
            if H.get("WAVE") == "G band 4305" and round(float(H.get("CDELT1", 0)), 4) == 0.0537:
                if gs and tsec(f) - tsec(gs[-1]) < 45:  # keep about one frame a minute
                    continue
                gs.append(f)
            if len(gs) >= c["n"]:
                break
        d = DATA / role
        (d / "g").mkdir(parents=True, exist_ok=True)
        (d / "v").mkdir(parents=True, exist_ok=True)
        win = None
        for f in gs:
            if (d / "g" / f).exists():
                continue
            with _get(f"{url}/{f}") as h:
                img, hd = h[0].data, h[0].header
            if win is None:
                win = _window(img, c["window"])
            y0, x0 = win
            ny, nx = min(1024, img.shape[0]), min(1024, img.shape[1])
            fits.PrimaryHDU(img[y0:y0 + ny, x0:x0 + nx], _crop_hdr(hd, y0, x0, ny, nx)).writeto(d / "g" / f)
        vurl = f"{BASE}/{day}/{kind}/H{hour:02d}00"
        vn = sorted(set(re.findall(kind + r"[0-9_.]+\.fits", _ls(vurl))))
        want = sorted({min(vn, key=lambda v: abs(tsec(v) - tsec(g))) for g in gs})
        hg = fits.getheader(d / "g" / gs[0])
        for v in want:
            if (d / "v" / v).exists():
                continue
            with _get(f"{vurl}/{v}") as h:
                cube, hv = h[0].data, h[0].header
            # V pixels covering the G window (plus 3 arcsec), from the two headers' solar coordinates
            def vpix(xs, ys):
                return ((ys - hv["CRVAL2"]) / hv["CDELT2"] + hv["CRPIX2"] - 1, (xs - hv["CRVAL1"]) / hv["CDELT1"] + hv["CRPIX1"] - 1)
            gx = hg["CRVAL1"] + (np.array([0, hg["NAXIS1"]]) + 1 - hg["CRPIX1"]) * hg["CDELT1"]
            gy = hg["CRVAL2"] + (np.array([0, hg["NAXIS2"]]) + 1 - hg["CRPIX2"]) * hg["CDELT2"]
            ry, rx = vpix(np.array([gx.min() - 3, gx.max() + 3]), np.array([gy.min() - 3, gy.max() + 3]))
            ny, nx = cube.shape[-2:]
            r0, r1 = int(max(0, np.floor(min(ry)))), int(min(ny, np.ceil(max(ry)) + 1))
            c0, c1 = int(max(0, np.floor(min(rx)))), int(min(nx, np.ceil(max(rx)) + 1))
            if r1 <= r0 or c1 <= c0:
                print(f"{role}: V frame {v} does not cover the G window", flush=True)
                continue
            fits.PrimaryHDU(cube[..., r0:r1, c0:c1], _crop_hdr(hv, r0, c0, r1 - r0, c1 - c0)).writeto(d / "v" / v)
        g0 = fits.getheader(d / "g" / gs[0])
        reg[role] = dict(day=day, hour=hour, kind=kind, sun=c["sun"], n=len(gs), window=list(map(int, win or (0, 0))),
                         xcen=round(float(g0["CRVAL1"] + (g0["NAXIS1"] / 2 + 0.5 - g0["CRPIX1"]) * g0["CDELT1"]), 1),
                         ycen=round(float(g0["CRVAL2"] + (g0["NAXIS2"] / 2 + 0.5 - g0["CRPIX2"]) * g0["CDELT2"]), 1),
                         line=c.get("line", "Fe I 6302"), note=c.get("note", c["sun"]))
        REG.write_text(json.dumps(reg, indent=1))
        print(f"{role}: {len(gs)} G frames ({gs[0][10:16]}..{gs[-1][10:16]}), window {win}, {len(want)} {kind} frames; "
              f"centre ({reg[role]['xcen']}, {reg[role]['ycen']})", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["scan", "fetch"])
    p.add_argument("days", nargs="*")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--peek", type=int, default=12)
    p.add_argument("--only", nargs="*")
    a = p.parse_args(argv)
    {"scan": cmd_scan, "fetch": cmd_fetch}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
