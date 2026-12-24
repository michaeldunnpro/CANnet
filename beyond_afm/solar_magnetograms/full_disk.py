"""Which polarity lies where, from a full-disk H-alpha image: a network taught with SOHO/MDI, for views too narrow to tell.

    python beyond_afm/solar_magnetograms/full_disk.py list [2]     days for teaching, none within 14 days of any view used before
    python beyond_afm/solar_magnetograms/full_disk.py get          their images on one grid, into STORE (about 2 GB, not kept)

H-alpha: Kanzelhoehe Observatory, University of Graz, Austria (cesar.kso.ac.at), one image near each magnetogram.
Grid: the disk seen from Earth, north up, west right, STEP solar radii per pixel, so that the Sun is always 800 pixels wide.
"""
import datetime as dt
import gzip
import io
import json
import re
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

import dot_mdi as X
import dot_mdi_list as DL

STORE = Path("/dev/shm/fd")
LIST = X.DATA / "full_disk_days.json"
VIEWS = X.DATA / "full_disk_views.json"  # every view used before: name -> day, second, latitude, longitude, region
STEP, HALF = 1 / 400, 410
VSO = "https://sdac.virtualsolar.org/cgi/vsoi"
BODY = ('<?xml version="1.0"?><soap:Envelope xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/" xmlns:v="http://virtualsolar.org/VSO/VSOi">'
        "<soap:Body><v:Query><body><version>1.0</version><block><time><start>{}</start><end>{}</end></time><provider>KSO</provider>"
        "<wave><wavemin>6562</wavemin><wavemax>6564</wavemax><waveunit>Angstrom</waveunit></wave></block></body></v:Query></soap:Body></soap:Envelope>")


def images(a, b):
    """Kanzelhoehe's H-alpha images between two times: (time, address)."""
    q = BODY.format(f"{a:%Y%m%d%H%M%S}", f"{b:%Y%m%d%H%M%S}").encode()
    for k in range(4):
        r = subprocess.run(["curl", "-s", "-m", "80", "-H", "Content-Type: text/xml", "-H", 'SOAPAction: "http://virtualsolar.org/VSO/VSOi#Query"', "--data-binary", "@-", VSO],
                           input=q, capture_output=True).stdout.decode()
        if "QueryResponse" in r:
            break
        time.sleep(3 * k + 2)
    out = []
    for u in set(re.findall(r"<fileid[^>]*>(https://cesar[^<]*)", r)):
        m = re.search(r"(\d{8})_(\d{6})", u.split("/")[-1])
        if m and "/halpha3a/" not in u:  # listed, but those files are not open
            out.append((dt.datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S"), u))
    return sorted(out)


def one_day(d):
    M = [m for m in DL.mdi(f"{d:%Y%m%d}") if 6 * 3600 < m["sec"] < 16 * 3600]
    if not M:
        return None
    H = images(dt.datetime(d.year, d.month, d.day, 5), dt.datetime(d.year, d.month, d.day, 17))
    if not H:
        return None
    s = lambda t: t.hour * 3600 + t.minute * 60 + t.second  # noqa: E731
    gap, i, j = min((abs(m["sec"] - s(h[0])), i, j) for i, m in enumerate(M) for j, h in enumerate(H))
    return None if gap > 1800 else dict(day=f"{d:%Y%m%d}", gap=gap, sec=s(H[j][0]), ha=H[j][1], mdi=M[i])


def listing(first=0):
    """Every fifth day; first=2 adds the days between, to the list there is."""
    used = {dt.datetime.strptime(v[0], "%Y%m%d").date() for v in json.loads(VIEWS.read_text()).values()} | {dt.date(2007, 5, 12), dt.date(2007, 8, 27), dt.date(2008, 10, 15)}
    days = [dt.date(2000, 1, 3) + dt.timedelta(5 * i + first) for i in range(824)]
    days = [d for d in days if min(abs((d - u).days) for u in used) > 14 and not dt.date(2008, 1, 1) < d < dt.date(2009, 9, 1)]  # hardly a sunspot then
    with ThreadPoolExecutor(4) as p:
        T = [t for t in p.map(one_day, days) if t]
    old = json.loads(LIST.read_text()) if first else []
    LIST.write_text(json.dumps(old + T, indent=0))
    print(len(days), "days asked,", len(T), "with both, median gap", np.median([t["gap"] for t in T]), "s")


def fetch(u):
    for k in range(4):
        r = subprocess.run(["curl", "-sS", "-f", "-m", "120", u], capture_output=True)
        if r.returncode == 0:
            return r.stdout
        time.sleep(5 * k + 3)
    raise RuntimeError(f"no answer from {u}: {r.stderr.decode()[:100]}")


TURN = 1
GRID = np.mgrid[-HALF:HALF, -HALF:HALF] * STEP + STEP / 2  # north, west


def halpha(b):
    """Kanzelhoehe file -> brightness on the grid over the usual one at that distance from the centre; header"""
    from astropy.io import fits
    with fits.open(io.BytesIO(gzip.decompress(b))) as z:
        a, h = z[0].data.astype(np.float32), z[0].header
    x0, y0, R = h["CENTER_X"] - 1, h["CENTER_Y"] - 1, h["SOLAR_R"]
    t = np.radians(h["ANGLE"])  # the camera is not turned to solar north
    y, x = R * (np.cos(t) * GRID[0] + TURN * np.sin(t) * GRID[1]), R * (np.cos(t) * GRID[1] - TURN * np.sin(t) * GRID[0])
    q = ndimage.map_coordinates(ndimage.gaussian_filter(a, .5), [y0 + y, x0 + x], order=1)
    r = np.hypot(*GRID)
    k = np.minimum((r * 40).astype(int), 39)
    med = np.array([np.median(q[k == i]) for i in range(40)])
    q = q / np.maximum(np.interp(r, (np.arange(40) + .5) / 40, med), 1)
    q /= ndimage.gaussian_filter(np.where(r < .98, np.clip(q, .7, 1.3), 1), 80)  # thin cloud, uneven light
    return np.where(r < .98, q, 0).astype(np.float32), h


def field(b, m):
    from astropy.io import fits
    with fits.open(io.BytesIO(b)) as z:
        a = np.nan_to_num(np.asarray(z[-1].data, np.float32))
    ro, k = np.radians(float(m["CROTA2"])), float(m["RSUN_OBS"]) / float(m["CDELT1"])
    a = ndimage.gaussian_filter(a, .6)
    y, x = GRID * k
    v = ndimage.map_coordinates(a, [float(m["CRPIX2"]) - 1 + np.cos(ro) * y - np.sin(ro) * x, float(m["CRPIX1"]) - 1 + np.cos(ro) * x + np.sin(ro) * y], order=1)
    return np.where(np.hypot(*GRID) < .98, v, 0).astype(np.float32)


def agree(ha, v):
    """Bright plage against |field|, smoothed, inside 0.8 radii"""
    k = np.hypot(*GRID) < .8
    a, b = ndimage.gaussian_filter(ha, 4)[k], ndimage.gaussian_filter(np.minimum(np.abs(v), 300), 4)[k]
    return float(np.corrcoef(a, b)[0, 1])


def get_one(t):
    warnings.filterwarnings("ignore")
    o = STORE / f"{t['day']}.npz"
    if o.exists():
        return t["day"], None
    try:
        ha, h = halpha(fetch(t["ha"]))
        v = field(X.download(t["mdi"]["url"]), t["mdi"])
        r = agree(ha, v)
        np.savez(o, ha=ha.astype(np.float16), v=v.astype(np.float16), r=r, b0=float(t["mdi"]["CRLT_OBS"]))
        return t["day"], r
    except (RuntimeError, OSError, ValueError, KeyError, EOFError) as e:
        return t["day"], repr(e)[:80]


def main(a):
    if a[0] == "list":
        listing(int(a[1]) if len(a) > 1 else 0)
    if a[0] == "get":
        STORE.mkdir(exist_ok=True)
        T = json.loads(LIST.read_text())
        with ThreadPoolExecutor(3) as p:
            for i, q in enumerate(p.map(get_one, T)):
                print(i, *q, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
