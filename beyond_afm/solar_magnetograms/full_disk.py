"""Which polarity lies where, from a full-disk H-alpha image: a network taught with SOHO/MDI, for views too narrow to tell.

    python beyond_afm/solar_magnetograms/full_disk.py every [first [last]]     every day of 2000 to 2010 with field, none within 14 days of any view used before:
                                                                               images on one grid, into STORE (about 4 GB, not kept), and the list of them

    python beyond_afm/solar_magnetograms/full_disk.py more                     1996 to 1999 and Nov 2010 to 2026 as well: the observatory's one image per day, every third day,
                                                                               field from SOHO/MDI, after 2010 from SDO/HMI (another 4 GB)

H-alpha: Kanzelhoehe Observatory, University of Graz, Austria (cesar.kso.ac.at), one image near each magnetogram.
Grid: the disk seen from Earth, north up, west right, STEP solar radii per pixel, so that the Sun is always 800 pixels wide.
"""
import datetime as dt
import functools
import gzip
import io
import json
import random
import re
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy import ndimage

import closed_sites
import dot_mdi as X
import dot_mdi_list as DL

STORE = Path("/dev/shm/fd")
LIST = X.DATA / "full_disk_days.json"
VIEWS = X.DATA / "full_disk_views.json"  # every view used before: name -> day, second, latitude, longitude, region
STEP, HALF, GOOD = 1 / 400, 410, 0.3
VSO = "https://sdac.virtualsolar.org/cgi/vsoi"
BODY = ('<?xml version="1.0"?><soap:Envelope xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/" xmlns:v="http://virtualsolar.org/VSO/VSOi">'
        "<soap:Body><v:Query><body><version>1.0</version><block><time><start>{}</start><end>{}</end></time><provider>KSO</provider>"
        "<wave><wavemin>6562</wavemin><wavemax>6564</wavemax><waveunit>Angstrom</waveunit></wave></block></body></v:Query></soap:Body></soap:Envelope>")


def images(a, b):
    """Kanzelhoehe's H-alpha images between two times: (time, address)."""
    closed_sites.check(VSO)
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


KSO, SOHO = threading.Semaphore(3), threading.Semaphore(3)  # no more than three requests at a time to each


LISTS = ThreadPoolExecutor(3)


@functools.lru_cache(None)
def block(n):
    """SOHO's list for ten days, on its way: as quick as for one"""
    return LISTS.submit(DL.mdi, f"{dt.date.fromordinal(n * 10):%Y%m%d}", 10)


def pairs(d):
    """Magnetograms of a day, each with the H-alpha image nearest to it, closest first."""
    M = [m for m in block(d.toordinal() // 10).result() if m["day"] == f"{d:%Y%m%d}" and 6 * 3600 < m["sec"] < 16 * 3600]
    o = dt.datetime(d.year, d.month, d.day)
    out = []
    for lo, hi in ((8.5, 11), (5, 8.5), (11, 17)):
        N = [m for m in M if lo * 3600 <= m["sec"] < hi * 3600]
        H = images(o + dt.timedelta(hours=lo - .4), o + dt.timedelta(hours=hi + .4)) if N else []
        for m in N if H else []:
            t, u = min(H, key=lambda h: abs((h[0] - o).total_seconds() - m["sec"]))
            gap = abs((t - o).total_seconds() - m["sec"])
            if gap < 1500:
                out.append((gap, dict(day=f"{d:%Y%m%d}", gap=gap, ha=u, mdi=m)))
        if len(out) > 1:
            break
    return [t for _, t in sorted(out, key=lambda q: q[0])[:3]]


def active(v):
    """Is there field worth a tile (full_disk_net.py)?"""
    y, x = GRID
    w = np.minimum(np.abs(v), 500) * (np.hypot(x, y) < .85) * (np.abs(v) > 60)
    return ndimage.uniform_filter(w, 41)[::8, ::8].max() > 4


def every_one(d, cpu):
    """The first pair of the day whose bright H-alpha lies where the field is; cloudy ones are passed over."""
    warnings.filterwarnings("ignore")
    f, best = STORE / f"{d:%Y%m%d}.npy", None
    try:
        for t in pairs(d):
            with SOHO:
                b = X.download(t["mdi"]["url"])
            v = cpu.submit(field, b, t["mdi"]).result()
            if not active(v):
                return dict(day=f"{d:%Y%m%d}", drop="no field")
            with KSO:
                b = fetch(t["ha"])
            ha = cpu.submit(halpha, b).result()[0]
            r = agree(ha, v)
            if best is None or r > best[0]:
                best = r, ha, v, t
            if r > GOOD:
                break
        if best is None:
            return dict(day=f"{d:%Y%m%d}", drop="no pair")
        r, ha, v, t = best
        if r > GOOD:
            np.save(f, np.stack([ha, v]).astype(np.float16))
        return dict(t, r=round(r, 3), b0=float(t["mdi"]["CRLT_OBS"]))
    except (RuntimeError, OSError, ValueError, KeyError, EOFError, TypeError) as e:
        return dict(day=f"{d:%Y%m%d}", drop=repr(e)[:80])


def every(first="20000101", last="20101031"):
    used = {dt.datetime.strptime(v[0], "%Y%m%d").date() for v in json.loads(VIEWS.read_text()).values()} | {dt.date(2007, 5, 12), dt.date(2007, 8, 27), dt.date(2008, 10, 15)}
    a, b = (dt.datetime.strptime(q, "%Y%m%d").date() for q in (first, last))
    days = [a + dt.timedelta(i) for i in range((b - a).days + 1)]
    days = [d for d in days if min(abs((d - u).days) for u in used) > 14 and not dt.date(2008, 1, 1) < d < dt.date(2009, 9, 1)]  # hardly a sunspot then
    STORE.mkdir(exist_ok=True)
    old = {t["day"]: t for t in json.loads(LIST.read_text())} if LIST.exists() else {}
    old = {k: t for k, t in old.items() if t.get("drop") in ("no pair", "no field") or "r" in t and (t["r"] <= GOOD or (STORE / f"{k}.npy").exists())}
    days = [d for d in days if f"{d:%Y%m%d}" not in old]
    B = {}
    for d in days:
        B.setdefault(d.toordinal() // 10, []).append(d)
    B = list(B.values())
    random.Random(0).shuffle(B)  # so that a run cut short has some of every year
    days = [d for b in B for d in b]
    print(len(old), "there already,", len(days), "days to ask", flush=True)
    with ThreadPoolExecutor(14) as p, ProcessPoolExecutor(3, get_context("spawn")) as cpu:
        for b in B:
            block(b[0].toordinal() // 10)
        for i, t in enumerate(as_completed([p.submit(every_one, d, cpu) for d in days])):
            t = t.result()
            old[t["day"]] = t
            if i % 20 == 0:
                print(i, t["day"], t.get("drop") or t["r"], flush=True)
                LIST.write_text(json.dumps([old[k] for k in sorted(old)], indent=0))
    LIST.write_text(json.dumps([old[k] for k in sorted(old)], indent=0))
    T = list(old.values())
    print("kept", sum(t.get("r", 0) > GOOD for t in T), "no match", sum(t.get("r", 9) <= GOOD for t in T), "dropped", {w: sum(t.get("drop", "")[:9] == w for t in T) for w in {t["drop"][:9] for t in T if "drop" in t}})


def fetch(u):
    closed_sites.check(u)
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
    a = a[0] if a.ndim == 3 else a  # the film scans of early 2000 hold a second plane
    x0, y0, R = h["CENTER_X"] - 1, h["CENTER_Y"] - 1, h["SOLAR_R"]
    t = np.radians(h["ANGLE"])  # the camera is not turned to solar north
    y, x = R * (np.cos(t) * GRID[0] + TURN * np.sin(t) * GRID[1]), R * (np.cos(t) * GRID[1] - TURN * np.sin(t) * GRID[0])
    q = ndimage.map_coordinates(ndimage.gaussian_filter(a, .5 * max(R / 480, 1)), [y0 + y, x0 + x], order=1)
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
    if a.shape[0] > 2000:  # HMI: four times finer than MDI, and reads 1.4 times less field (Liu et al. 2012)
        a = 1.4 * a.reshape(2048, 2, 2048, 2).mean((1, 3))
        k, m = k / 2, dict(m, CRPIX1=(float(m["CRPIX1"]) + .5) / 2, CRPIX2=(float(m["CRPIX2"]) + .5) / 2)
        a = ndimage.gaussian_filter(a, 1.2)
    else:
        a = ndimage.gaussian_filter(a, .6)
    y, x = GRID * k
    v = ndimage.map_coordinates(a, [float(m["CRPIX2"]) - 1 + np.cos(ro) * y - np.sin(ro) * x, float(m["CRPIX1"]) - 1 + np.cos(ro) * x + np.sin(ro) * y], order=1)
    return np.where(np.hypot(*GRID) < .98, v, 0).astype(np.float32)


def agree(ha, v):
    """Bright plage against |field|, smoothed, inside 0.8 radii"""
    k = np.hypot(*GRID) < .8
    a, b = ndimage.gaussian_filter(ha, 4)[k], ndimage.gaussian_filter(np.minimum(np.abs(v), 300), 4)[k]
    return float(np.corrcoef(a, b)[0, 1])


def synoptic(y):
    """The observatory's image of each day of a year: date -> time, address"""
    d = f"https://cesar.kso.ac.at/{'hafilm' if y < 2000 else 'halpha3s'}/FITS/synoptic/{y}/"
    out = {}
    for f in re.findall(r'href="(kanz_halph_fd_(\d{8})_(\d{6})[^"]*fts[^"]*)"', fetch(d).decode()):
        out[dt.datetime.strptime(f[1], "%Y%m%d").date()] = (dt.datetime.strptime(f[1] + f[2], "%Y%m%d%H%M%S"), d + f[0])
    return out


def hmi(t):
    u = f"{DL.JSOC}/cgi-bin/ajax/jsoc_info?op=rs_list&ds=hmi.M_720s%5B{t:%Y.%m.%d_%H:%M:%S}_TAI/12m%5D&key=QUALITY,CRPIX1,CRPIX2,CDELT1,CROTA2,CRLT_OBS,RSUN_OBS&seg=magnetogram"
    j = json.loads(X.download(u))
    if not j.get("count") or not j["segments"][0]["values"][0].endswith(".fits"):
        return None
    m = {k["name"]: k["values"][0] for k in j["keywords"]}
    return dict(m, sec=t.hour * 3600 + t.minute * 60 + t.second, url=DL.JSOC + j["segments"][0]["values"][0])


def more_one(t, u, cpu, only_images=False):
    day = f"{t:%Y%m%d}"
    h, sec = STORE / f"h_{day}.npy", t.hour * 3600 + t.minute * 60 + t.second
    try:
        if not h.exists():
            with KSO:
                b = fetch(u)
            np.save(h, cpu.submit(halpha, b).result()[0].astype(np.float16))
        if only_images:
            return None
        with SOHO:
            if t.year < 2000:
                M = [m for m in DL.mdi(day) if abs(m["sec"] - sec) < 2400]
                m = min(M, key=lambda m: abs(m["sec"] - sec)) if M else None
            else:
                m = hmi(t)
            b = X.download(m["url"]) if m else None
        if m is None:
            return dict(day=day, drop="no pair")
        v = cpu.submit(field, b, m).result()
        if not active(v):
            h.unlink()
            return dict(day=day, drop="no field")
        ha = np.load(h)
        r = agree(ha.astype(np.float32), v)
        if r > GOOD:
            np.save(STORE / f"{day}.npy", np.stack([ha, v.astype(np.float16)]))
        h.unlink()
        return dict(day=day, gap=abs(m["sec"] - sec), ha=u, mdi=m, r=round(r, 3), b0=float(m["CRLT_OBS"]))
    except (RuntimeError, OSError, ValueError, KeyError, EOFError, TypeError) as e:
        return dict(day=day, drop=repr(e)[:80])


def more(only_images=""):
    used = {dt.datetime.strptime(v[0], "%Y%m%d").date() for v in json.loads(VIEWS.read_text()).values()}
    old = {t["day"]: t for t in json.loads(LIST.read_text())}
    J, last = [], dt.date(1990, 1, 1)
    for y in (*range(1996, 2000), *range(2010, 2027)):
        for d, (t, u) in sorted(synoptic(y).items()):
            if d >= dt.date(2010, 11, 1) or dt.date(1996, 5, 1) <= d < dt.date(2000, 1, 1):
                if (d - last).days >= 3 and min(abs((d - k).days) for k in used) > 14 and not dt.date(2018, 6, 1) < d < dt.date(2020, 10, 1):  # hardly a sunspot then
                    J.append((t, u))
                    last = d
    keep = lambda q: q.get("drop") in ("no pair", "no field") or "r" in q and (q["r"] <= GOOD or (STORE / f"{q['day']}.npy").exists())  # noqa: E731
    J = [j for j in J if not keep(old.get(f"{j[0]:%Y%m%d}", {}))]
    random.Random(0).shuffle(J)
    print(len(J), "days to ask", flush=True)
    with ThreadPoolExecutor(6) as p, ProcessPoolExecutor(2, get_context("spawn")) as cpu:
        for i, q in enumerate(as_completed([p.submit(more_one, *j, cpu, bool(only_images)) for j in J])):
            q = q.result()
            if q:
                old[q["day"]] = q
            if i % 20 == 0:
                print(i, q and (q["day"], q.get("drop") or q["r"]), flush=True)
                LIST.write_text(json.dumps([old[k] for k in sorted(old)], indent=0))
    LIST.write_text(json.dumps([old[k] for k in sorted(old)], indent=0))
    print("done")


def main(a):
    dict(every=every, more=more)[a[0]](*a[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
