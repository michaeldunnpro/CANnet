"""Which other everyday images help the network of full_disk_net.py? All from one open archive, Mitaka (Tokyo), 2015 to 2026.

    python beyond_afm/solar_magnetograms/full_disk_tokyo.py list            days with a magnetic map -> data/full_disk_tokyo.json
    python beyond_afm/solar_magnetograms/full_disk_tokyo.py get [N]         images of the days on the grid -> STORE/DAY.npy (N seconds at most, then call again)
    python beyond_afm/solar_magnetograms/full_disk_tokyo.py between [N]     H-alpha alone for every other day within 5 days of a held-out one -> STORE/between/DAY.npy

The Solar Flare Telescope takes, on the same day: H-alpha, the wings of the line (+-0.5 angstrom), calcium K, white light (530 nm) and maps of the circular polarisation of the iron
line at 1564.8 nm, which is the field. Used are the observatory's own pictures (JPEG), as for the old film. In the magnetic picture one step of grey is about one gauss at 4.6 arcsec
(checked with its FITS files of 3 April 2017), full at 127; white is plus. The maps have the sky's north up, the other pictures the Sun's north: turned here by the known angle, which
the bright patches confirm to half a degree. Older images of the same kinds: H-alpha 1957 to 1992, calcium 1917 to 1974, white light 1918 to 1998.
Credit: NAOJ.
"""
import datetime as dt
import io
import json
import re
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image

import closed_sites
import full_disk as D
import full_disk_before_1974 as B

BASE, STORE, LIST = "https://solarwww.mtk.nao.ac.jp/mitaka_solar", Path("/dev/shm/tokyo"), D.X.DATA / "full_disk_tokyo.json"
KINDS = ("ha", "wing", "calcium", "white", "field")
USUAL = dict(ha=(.9115, .906), wing=(.911, .9025), calcium=(.5, .4975), white=(.4995, .4955))  # radius of the disk in pixels per arcsec, before and after April 2023
GATE = threading.Semaphore(3)


def fetch(u):
    closed_sites.check(u)
    for k in range(3):
        with GATE:
            r = subprocess.run(["curl", "-sSL", "-m", "60", "-w", "%{http_code}", u], capture_output=True)
        if r.stdout[-3:] == b"200":
            return r.stdout[:-3]
        if r.stdout[-3:] == b"404":
            return b""
        time.sleep(3 * k + 2)
    raise RuntimeError(f"no answer from {u}")


def names(u):
    return re.findall(r'href="([^"?/][^"]*)"', fetch(u).decode("latin1"))


def use(d):
    """The split of full_disk_net.days: every fifth stretch of 28 days is held out, its middle 14 days are scored, a week on either side is left out"""
    s, k = divmod(d.toordinal(), 28)
    s %= 5
    return ("check" if 7 <= k < 21 else "") if s == 0 else "" if (s == 1 and k < 7) or (s == 4 and k >= 21) else "teach"


def listing():
    with ThreadPoolExecutor(3) as p:
        A = [re.findall(r"(\d{8})/", " ".join(q)) for q in p.map(names, [f"{BASE}/mag-mtkft2/image/{y}/" for y in range(2015, 2027)])]
        C = {d for q in p.map(names, [f"{BASE}/gb-cg-cak-mtkft4/image/{y}/" for y in range(2015, 2027)]) for d in re.findall(r"(\d{8})/", " ".join(q))}
    T = [d for q in A for d in sorted(set(q)) if d in C and d >= "20150701"]
    U = {d: use(dt.datetime.strptime(d, "%Y%m%d").date()) for d in T}
    teach = [d for d in T if U[d] == "teach"]
    out = [d for d in T if U[d] == "check"] + [teach[k] for k in np.random.default_rng(0).permutation(len(teach))]  # so that one can stop at any time
    LIST.write_text(json.dumps([dict(day=d, use=U[d]) for d in out], indent=0))
    print(len(T), "days with maps and calcium,", sum(u == "check" for u in U.values()), "held out,", len(teach), "to teach")


def when(f):
    t = re.search(r"(\d{8})[T_](\d{6})", f)
    return dt.datetime.strptime(t[1] + t[2], "%Y%m%d%H%M%S")


def files(day):
    """Addresses of a day's pictures: the most complete magnetic map and what lies nearest to the middle of its scan"""
    y = day[:4]
    m, h, g = f"{BASE}/mag-mtkft2/image/{y}/{day}/", f"{BASE}/ha-mtkft1/image/{y}/{day}/today/", f"{BASE}/gb-cg-cak-mtkft4/image/{y}/{day}/"
    M = re.findall(r'href="(stokesimg[^"]*_15648wV_\d\.jpg)"[^\n]*\s(\d+)K', fetch(m).decode("latin1"))
    if not M:
        return None
    M = [max(M, key=lambda q: int(q[1]))[0]]  # the largest file is the most complete scan
    t = when(M[0]) + dt.timedelta(minutes=70)
    near = lambda u, L, pat: min((u + f for f in L if re.search(pat, f)), key=lambda f: abs(when(f.rsplit("/", 1)[1]) - t), default=None)  # noqa: E731
    H, G = names(h), names(g)
    out = dict(ha=near(h, H, r"_i_000_\w_today"), wing=near(h, H, r"_i_050_\w_today"), calcium=near(g, G, r"_cak_fd_.*_i\.jpg"), white=near(g, G, r"_contgr_fd_.*_i\.jpg"), field=m + M[0])
    return out if all(out.values()) else None


def grey(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), np.float32).mean(2)


def disk(k, b, t):
    """A picture with sky added round it, so that the sky fills more than half, and its disk"""
    a = grey(b)
    a = np.pad(a, 300, constant_values=np.median(a[:40, :40]))
    E = [q for q in B.disks(a) if q["off"] < .01 and q["kept"] >= .5]
    if len(E) != 1:  # flares and prominences at the limb: the disk's usual place, which hardly moves
        n = a.shape[0] / 2
        m = np.s_[int(n) - 300:int(n) + 300]
        E = [dict(y=n, x=n, r=USUAL[k][t > dt.datetime(2023, 4, 1)] * radius(t), grey=float(np.median(a[m, m])), off=-1, kept=0)]
    return a, E[0]


def lay(day, urls, raw):
    """All pictures of a day on the grid (north up, solar radii): four brightnesses over the usual one times 100, and the field plus 128"""
    warnings.filterwarnings("ignore")
    out, info = [], dict(day=day)
    t0 = when(urls["ha"].rsplit("/", 1)[1])
    for k in KINDS[:4]:
        a, e = disk(k, raw[k], t0)
        info[k] = dict(url=urls[k], **{q: round(v, 4) for q, v in e.items()})
        out.append(np.clip(B.grid(a, e, 0) * 100, 0, 255))
    a = grey(raw["field"])
    if a.shape != (600, 600):
        return dict(day=day, drop="other size of map")
    info["field"] = dict(url=urls["field"])
    info["time"] = str(t0)
    y, x = D.GRID
    r, p = radius(t0) / 3.705, np.radians(tilt(t0))
    v = D.ndimage.map_coordinates(D.ndimage.gaussian_filter(a, .5), [298 - r * (y * np.cos(p) + x * np.sin(p)), 300 + r * (x * np.cos(p) - y * np.sin(p))], order=1)
    out.append(np.where(np.hypot(y, x) < .98, np.clip(v, 0, 255), 128))
    info["fit"] = [fit(out[i], out[4]) for i in (0, 2)]
    info["covered"] = round(float((D.ndimage.uniform_filter(abs(out[4] - 128), 15) > 1)[np.hypot(y, x) < .93].mean()), 3)
    np.save(STORE / f"{day}.npy", np.stack(out).round().astype(np.uint8))
    return info


def radius(t):
    """Radius of the Sun as seen from Earth, arcsec"""
    n = (t - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400
    g = np.radians(357.529 + .98560028 * n)
    return 959.63 / (1.00014 - .01671 * np.cos(g) - .00014 * np.cos(2 * g))


def tilt(t):
    """Angle of the Sun's north pole east of the sky's north, degrees (Meeus)"""
    c = ((t - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400) / 36525
    g, node = np.radians(357.529 + 35999.05 * c), np.radians(75.76 + 1.397 * c)
    s, e, i = np.radians(280.466 + 36000.77 * c + 1.9146 * np.sin(g) + .02 * np.sin(2 * g)), np.radians(23.439), np.radians(7.25)
    return float(np.degrees(np.arctan(-np.cos(s) * np.tan(e)) + np.arctan(-np.cos(s - node) * np.tan(i))))


def fit(a, v):
    """Turn (degrees) and shift (grid steps north, west) that lay the unsigned field best on the bright patches, with the correlation: a check only"""
    q = lambda k: D.ndimage.gaussian_filter(k, 5)[::4, ::4]  # noqa: E731
    r, t = np.hypot(*D.GRID)[::4, ::4], np.linspace(-6, 6, 13)
    c, w, k = q(np.clip(a, 100, 140)), np.minimum(q(np.minimum(abs(v - 128), 100)), 40), r < .85
    best = max((float(np.corrcoef(D.ndimage.shift(w1, (i, j), order=1)[k], c[k])[0, 1]), float(b), 4 * i, 4 * j) for b in t for w1 in [D.ndimage.rotate(w, b, reshape=False, order=1)]
               for i in (-1, 0, 1) for j in (-1, 0, 1))
    return [round(z, 2) for z in best]


def get(seconds=100):
    STORE.mkdir(exist_ok=True)
    f, t0 = STORE / "log.json", time.time()
    log = json.loads(f.read_text()) if f.exists() else {}
    todo = [q["day"] for q in json.loads(LIST.read_text()) if "clear disk" in log.get(q["day"], {"drop": "clear disk"}).get("drop", "")]

    def one(day):
        if time.time() - t0 > float(seconds):
            return None
        u = files(day)
        if not u:
            return dict(day=day, drop="not all kinds")
        raw = {k: fetch(v) for k, v in u.items()}
        return cpu.submit(lay, day, u, raw).result() if all(raw.values()) else dict(day=day, drop="file missing")

    def safe(day):
        try:
            return one(day)
        except (OSError, ValueError, RuntimeError, IndexError, np.linalg.LinAlgError) as e:
            return dict(day=day, drop=repr(e)[:80])
    with ThreadPoolExecutor(6) as p, ProcessPoolExecutor(3, get_context("spawn")) as cpu:
        for q in p.map(safe, todo):
            if q:
                log[q["day"]] = q
    f.write_text(json.dumps(log, indent=0))
    d = [q["drop"] for q in log.values() if "drop" in q]
    print(len(log) - len(d), "days ready,", len(d), "dropped", {k: d.count(k) for k in set(d)}, "left", len(set(todo) - set(log)), f"{time.time() - t0:.0f} s")


def alone(day, u, b):
    warnings.filterwarnings("ignore")
    t = when(u.rsplit("/", 1)[1])
    np.save(STORE / "between" / f"{day}.npy", np.clip(B.grid(*disk("ha", b, t), 0) * 100, 0, 255).round().astype(np.uint8))
    return dict(day=day, time=str(t), url=u)


def between(seconds=100):
    (STORE / "between").mkdir(exist_ok=True)
    f, t0, L = STORE / "between.json", time.time(), json.loads((STORE / "log.json").read_text())
    log = json.loads(f.read_text()) if f.exists() else {}
    C = [dt.datetime.strptime(d, "%Y%m%d") for d, q in L.items() if "drop" not in q and use(dt.datetime.strptime(d, "%Y%m%d").date()) == "check"]
    todo = sorted({f"{c + dt.timedelta(days=k):%Y%m%d}" for c in C for k in range(-5, 6)} - {d for d, q in L.items() if "drop" not in q} - set(log))

    def one(day):
        if time.time() - t0 > float(seconds):
            return None
        u, noon = f"{BASE}/ha-mtkft1/image/{day[:4]}/{day}/today/", dt.datetime.strptime(day, "%Y%m%d") + dt.timedelta(hours=2)
        q = min((q for q in names(u) if re.search(r"_i_000_\w_today", q)), key=lambda q: abs(when(q) - noon), default=None)
        b = fetch(u + q) if q else b""
        return cpu.submit(alone, day, u + q, b).result() if b else dict(day=day, drop="none")
    with ThreadPoolExecutor(3) as p, ProcessPoolExecutor(1, get_context("spawn")) as cpu:
        for q in p.map(one, todo):
            if q:
                log[q["day"]] = q
    f.write_text(json.dumps(log, indent=0))
    print(sum("drop" not in q for q in log.values()), "days ready,", sum("drop" in q for q in log.values()), "without H-alpha, left", len(set(todo) - set(log)), f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    dict(list=listing, get=get, between=between)[sys.argv[1]](*sys.argv[2:])
