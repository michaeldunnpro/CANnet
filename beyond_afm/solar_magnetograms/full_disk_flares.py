"""Does the network's failure on a region say anything about flares? It has learned how ordinary regions look, so where it is wrong the region is unusual.

    python beyond_afm/solar_magnetograms/full_disk_flares.py maps          the held-out days of full_disk_net.py again: image, log odds, measured field -> STORE/DAY.npz
    python beyond_afm/solar_magnetograms/full_disk_flares.py lists         NOAA's regions (area, magnetic class) and X-ray flares of those days -> data/full_disk_flares_lists.json
    python beyond_afm/solar_magnetograms/full_disk_flares.py regions       a row per region and day -> data/full_disk_flares_regions.csv

Lists as kept by the Kanzelhoehe Observatory (cesar.kso.ac.at/database). X-ray classes before 2018 are divided by 0.7, so that all years share today's scale.
"""
import csv
import datetime as dt
import html
import json
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import full_disk as D

STORE = Path("/dev/shm/flares")
LISTS, OUT = D.X.DATA / "full_disk_flares_lists.json", D.X.DATA / "full_disk_flares_regions.csv"
SITE = "https://cesar.kso.ac.at/database/"
halves = lambda a: a.reshape(D.HALF, 2, D.HALF, 2).mean((1, 3))  # noqa: E731


def held_out():
    out = []
    for t in json.loads(D.LIST.read_text()):
        s, k = divmod(dt.datetime.strptime(t["day"], "%Y%m%d").toordinal(), 28)
        if t.get("r", 0) > D.GOOD and s % 5 == 0 and 7 <= k < 21 and "/hafilma/" not in t["ha"]:
            out.append(t)
    return out


def start():
    global NETS
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    import full_disk_net as N
    NETS = N.nets()


def one(t, a, b):
    import full_disk_map as M
    ha, _ = D.halpha(a)
    v = D.field(b, t["mdi"])
    o = M.log_odds(ha, dt.datetime.strptime(t["day"], "%Y%m%d"), t["b0"], NETS)
    np.savez_compressed(STORE / f"{t['day']}.npz", ha=halves(ha).astype(np.float16), odds=o.astype(np.float16), field=halves(v).astype(np.float16), b0=t["b0"], sec=t["mdi"]["sec"])
    return t["day"]


def maps(workers=2):
    T = [t for t in held_out() if not (STORE / f"{t['day']}.npz").exists()]
    print(len(T), "days", flush=True)
    with ThreadPoolExecutor(1) as kso, ThreadPoolExecutor(3) as soho, ProcessPoolExecutor(int(workers), get_context("spawn"), start) as cpu:
        A = [(t, kso.submit(D.fetch, t["ha"]), soho.submit(D.X.download, t["mdi"]["url"])) for t in T]
        J = []
        for i, (t, a, b) in enumerate(A):
            A[i] = None  # so that the files do not pile up
            try:
                J.append(cpu.submit(one, t, a.result(), b.result()))
            except (RuntimeError, OSError) as e:
                print(t["day"], repr(e)[:80], flush=True)
            if len(J) > 8:
                print(J.pop(0).result(), end=" ", flush=True)
        for j in J:
            j.result()
    print("done")


def lists():
    """Month by month, only the months with a held-out day"""
    get = lambda q: D.fetch(SITE + q).decode("latin1")  # noqa: E731
    months = sorted({t["day"][:6] for t in held_out()})
    R, F = [], []
    for m in months:
        a = dt.date(int(m[:4]), int(m[4:]), 1)
        b = (a + dt.timedelta(40)).replace(day=3)
        for q in re.findall(r"(\d{4}-\d\d-\d\d); *(\d+); *([^;]*); *(\d*); *(\d*); *([NS]\d+); *([EW]\d+); *(\d*); *([^;]*);", get(f"swpc_reg_res.php?sdate={a}&edate={b}&nn=on&ty=on&ar=on&le=on&la=on&lo=on&cm=on&ma=on&csv=on")):
            R.append([q[0], q[1], q[2].strip(), q[3], q[5], q[6], q[8].strip()])
        t = re.sub(r"<[^>]+>", "", re.sub(r"</t[dh]>", "|", get(f"swpc_flares_res.php?type=xray&sdate={a}&edate={b}&xtype=xc&sort=date%2B")))
        for q in re.findall(r"(\d{4}-\d\d-\d\d)\|(\d\d:\d\d)\|(\d\d:\d\d)?\|(\d\d:\d\d)?\|([NS]\d+)?\|([EW]\d+)?\|(\d*)\|([CMX]\d+\.?\d*)\|", re.sub(r"\s*\n\s*", "", html.unescape(t))):
            F.append([q[0], q[1], q[6], q[7]])
        print(m, len(R), len(F), flush=True)
    LISTS.write_text(json.dumps(dict(regions=sorted({tuple(r) for r in R}), flares=sorted({tuple(f) for f in F}))))


def size(c):
    return float(c[1:]) * dict(C=1, M=10, X=100)[c[0]]  # in units of C1


def edge(v, least):
    """Nearness to where strong plus and minus touch"""
    p, m = (D.ndimage.binary_dilation(k * v > least) for k in (1, -1))
    return D.ndimage.gaussian_filter((p & m).astype(np.float32), 1.8) * 1.8 * 2.5066


def regions():
    """Per region within .8 solar radii: flux, share of it the network gets wrong, flux at the border between strong plus and minus (after
    Schrijver 2007), the same from H-alpha alone (_ha), and the largest X-ray flare of the 24 hours after the magnetogram"""
    L = json.loads(LISTS.read_text())
    T = json.loads((D.X.DATA / "full_disk_brightness.json").read_text())
    y, x = (halves(g) for g in D.GRID)
    r = np.hypot(x, y)
    E = {}
    for d, t, n, c in L["flares"]:
        if n:
            w = dt.datetime.strptime(d + t, "%Y-%m-%d%H:%M")
            E.setdefault(int(n) % 10000, []).append((w, size(c) / (.7 if w.year < 2018 else 1)))
    rows = []
    for f in sorted(STORE.glob("[12]*.npz")):
        z, day = np.load(f), f.stem
        v, o, b0, sec = z["field"].astype(np.float32), z["odds"].astype(np.float32), np.radians(float(z["b0"])), float(z["sec"])
        t = dt.datetime.strptime(day, "%Y%m%d") + dt.timedelta(seconds=sec)
        w = np.sqrt(np.maximum(1 - x * x - y * y, 0))
        lat = np.degrees(np.arcsin(np.clip(y * np.cos(b0) + w * np.sin(b0), -1, 1)))
        lon = np.degrees(np.arctan2(x, w * np.cos(b0) - y * np.sin(b0)))
        Q = []
        for d, n, kind, area, la, lo, mag in L["regions"]:
            if d.replace("-", "") == day:  # where it was at 0 UT
                la, lo = (int(q[1:]) * (1 if q[0] in "NW" else -1) for q in (la, lo))
                Q.append((int(n) % 10000, kind, int(area or 0), mag, la, lo + (13.3 - 2.4 * np.sin(np.radians(la)) ** 2) * sec / 86400))
        if not Q:
            continue
        far = np.stack([np.hypot((lat - q[4]) / 7, (lon - q[5]) / 11) for q in Q])
        near = far.argmin(0)
        a, ha = np.abs(v), z["ha"].astype(np.float32)
        guess = np.interp(D.ndimage.gaussian_filter(ha, 1), T["brightness"], T["field"]).astype(np.float32) * np.tanh(o / 2)  # the map from H-alpha alone
        border, border_ha = edge(v, 150), edge(guess, 60)
        for k, q in enumerate(Q):
            box = (near == k) & (far[k] < 1) & (r < .95)
            c = np.hypot(np.sin(np.radians(q[4]) - b0), np.sin(np.radians(q[5])) * np.cos(np.radians(q[4])))
            g = (a * (a > 30) / np.maximum(w, .3) * box)
            if c > .8 or g.sum() == 0:
                continue
            big = max([s for u, s in E.get(q[0], []) if t < u <= t + dt.timedelta(1)], default=0)
            before = max([s for u, s in E.get(q[0], []) if t - dt.timedelta(1) < u <= t], default=0)
            h = np.abs(guess) * (np.abs(guess) > 30) / np.maximum(w, .3) * box
            rows.append(dict(day=day, stretch=t.toordinal() // 28, region=q[0], kind=q[1], area=q[2], mag=q[3], flux=round(float(g.sum()) * 1.21e-3, 2), wrong=round(float((g * ((o > 0) != (v > 0))).sum() / g.sum()), 4),
                             border=round(float((g * border).sum()) * 1.21e-3, 3), radius=round(float(c), 3), flare=round(big, 1), before=round(before, 1),
                             flux_ha=round(float(h.sum()) * 1.21e-3, 2), border_ha=round(float((h * border_ha).sum()) * 1.21e-3, 3), bright_ha=int(((ha > 1.5) & box).sum()),
                             unsure_ha=round(float((h * (np.abs(o) < 1)).sum() / max(h.sum(), 1e-6)), 4)))
    with OUT.open("w", newline="") as f:
        q = csv.DictWriter(f, rows[0])
        q.writeheader()
        q.writerows(rows)
    print(len(rows), "regions on", len({q["day"] for q in rows}), "days; M1 or larger within a day:", sum(q["flare"] >= 10 for q in rows))


if __name__ == "__main__":
    dict(maps=maps, lists=lists, regions=regions)[sys.argv[1]](*sys.argv[2:])
