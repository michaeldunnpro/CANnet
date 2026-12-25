"""Plus and minus on the whole Sun through a day, from every H-alpha image: does the map follow real changes, or does it flicker?

    python beyond_afm/solar_magnetograms/full_disk_film.py days                          the held-out days of 2000 to 2009 with a long run of images, best first
    python beyond_afm/solar_magnetograms/full_disk_film.py film MINUTES DAY [DAY ...]    one image per MINUTES, and every minute of half an hour at midday -> STORE/film_DAY.npz:
                                                                                         images, log odds for plus, SOHO's maps
    python beyond_afm/solar_magnetograms/full_disk_film.py births                        regions born between a day's first and last map of SOHO, on all held-out days, and
                                                                                         the same places in H-alpha, an image every three minutes -> STORE/births.json

Kanzelhoehe Observatory kept about an image a minute then and has opened them; SOHO/MDI measured the field every 96 minutes. Days are the "check"
days of full_disk_net.py, so the network has seen no day within a week of them. SOHO's maps are read only for the comparison.
"""
import datetime as dt
import json
import re
import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import full_disk as D

STORE, STEP = Path("/dev/shm/film"), 2 * D.STEP
Y, X = (g.reshape(D.HALF, 2, D.HALF, 2).mean((1, 3)) for g in D.GRID)  # north, west, a value per two pixels, in solar radii


def held_out(day):
    s, k = divmod(dt.datetime.strptime(day, "%Y%m%d").toordinal(), 28)
    return s % 5 == 0 and 7 <= k < 21


def seconds(f):
    return int(f[9:11]) * 3600 + int(f[11:13]) * 60 + int(f[13:15])


def frames(folder):
    return sorted(set(re.findall(r'href="(\d{8}_\d{6}\.fts\.gz)"', D.fetch(folder).decode())))


def days():
    T = [t for t in json.loads(D.LIST.read_text()) if t.get("r", 0) > D.GOOD and "2000" <= t["day"][:4] <= "2009" and held_out(t["day"]) and "/halpha" in t["ha"]]
    out = {}
    with ThreadPoolExecutor(3) as p:
        for t, F in zip(T, p.map(lambda t: frames(t["ha"].rsplit("/", 1)[0] + "/"), T)):
            s = np.unique([seconds(f) // 300 for f in F])  # five-minute slots with an image
            out[t["day"]] = dict(folder=t["ha"].rsplit("/", 1)[0] + "/", slots=len(s), images=len(F), gap=float(np.median(np.diff([seconds(f) for f in F]))) if len(F) > 1 else 0)
    (STORE / "days.json").write_text(json.dumps(out, indent=0))
    for d, q in sorted(out.items(), key=lambda q: -q[1]["slots"]):
        print(d, dt.datetime.strptime(d, "%Y%m%d").toordinal() // 28, q["slots"], q["images"], q["gap"])


def line_centre(folder, names):
    """First image of the slot taken in the centre of the line: from 2001 to 2005 every other one is of the line's wings, told only by the header."""
    for f in names[:5]:
        b = D.fetch(folder + f)
        m = re.search(rb"FILTER  = *(-?[\d.]+)", zlib.decompressobj(31).decompress(b, 20000))
        if not m or float(m[1]) == 0:
            return f, b


def start():
    global NETS
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    import full_disk_net as N
    NETS = N.nets()


def turn(b0, hours, then=None):
    """Where a place on the grid is `hours` later (Snodgrass rotation, seen from Earth): row, column, is it in view; then: tilt of the axis at that time, where it has changed"""
    b, z = np.radians(b0), np.sqrt(np.maximum(1 - X**2 - Y**2, 0))
    s = np.clip(Y * np.cos(b) + z * np.sin(b), -1, 1)
    la, lo = np.arcsin(s), np.arctan2(X, z * np.cos(b) - Y * np.sin(b))
    lo = lo + np.radians(14.713 - 2.396 * s**2 - 1.787 * s**4 - .9856) * hours / 24
    b = b if then is None else np.radians(then)
    y, x = np.sin(la) * np.cos(b) - np.cos(la) * np.cos(lo) * np.sin(b), np.cos(la) * np.sin(lo)
    return y / STEP + D.HALF / 2 - .5, x / STEP + D.HALF / 2 - .5, np.sin(la) * np.sin(b) + np.cos(la) * np.cos(lo) * np.cos(b) > .1


def back(a, b0, hours, then=None):
    y, x, seen = turn(b0, hours, then)
    return np.where(seen, D.ndimage.map_coordinates(np.asarray(a, np.float32), [y, x], order=1), 0).astype(np.float32)


def halves(a):
    return a.reshape(D.HALF, 2, D.HALF, 2).mean((1, 3))


def measured(b, m, b0, noon):
    warnings.filterwarnings("ignore")
    return back(halves(D.field(b, m)), b0, m["sec"] / 3600 - noon)


def image(b, sec, b0, noon, when=None):
    """H-alpha turned to noon; with a date also the network's log odds"""
    warnings.filterwarnings("ignore")
    try:
        ha, _ = D.halpha(b)
    except (KeyError, ValueError, OSError, EOFError):
        return None
    o = None
    if when:
        import full_disk_map as M
        M.STRIDE = 64
        o = back(M.log_odds(ha, when, b0, NETS), b0, sec / 3600 - noon)
    return sec, back(halves(ha), b0, sec / 3600 - noon), o


def new_field(V):
    """Patches with hardly any field on the first map and plenty on the last"""
    g = lambda a, s: D.ndimage.gaussian_filter(np.abs(a), s)  # noqa: E731
    lab, n = D.ndimage.label((g(V[-1], 3) - g(V[0], 3) > 8) & (g(V[0], 4) < 14) & (np.hypot(X, Y) < .8))
    return [lab == k for k in range(1, n + 1) if (lab == k).sum() >= 15]


def births(*D_):
    L, out, f = json.loads((STORE / "days.json").read_text()), {}, STORE / "births.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    with ThreadPoolExecutor(2) as net, ThreadPoolExecutor(2) as soho, ProcessPoolExecutor(2, get_context("spawn"), start) as cpu:
        for day in D_ or sorted(L, key=lambda d: -L[d]["slots"]):
            if day in out or L[day]["slots"] < 40:
                continue
            A = frames(L[day]["folder"])
            a, b = seconds(A[0]), seconds(A[-1])
            M = [m for m in D.DL.mdi(day) if a - 1200 < m["sec"] < b + 1200]
            if len(M) < 4 or M[-1]["sec"] - M[0]["sec"] < 4.5 * 3600:
                out[day] = dict(maps=len(M))
                continue
            b0, noon, kept = float(M[0]["CRLT_OBS"]), (M[0]["sec"] + M[-1]["sec"]) / 7200, STORE / f"soho_{day}.npy"
            if not kept.exists():
                V = [cpu.submit(measured, q, m, b0, noon) for q, m in zip(soho.map(lambda m: D.X.download(m["url"]), M), M)]
                np.save(kept, np.array([v.result() for v in V], np.float16))
            V = np.load(kept).astype(np.float32)
            P, grown = [], []
            for p in new_field(V):
                m = D.ndimage.binary_dilation(p, iterations=5)
                q = [round(float((np.abs(v) * (np.abs(v) > 40) * m).sum()) * 1.21e-3, 2) for v in V]
                grown.append(round(q[-1] - q[0], 2))
                if grown[-1] >= 2:  # 2e20 Mx, a very small sunspot region
                    P.append((p, m, q))
            out[day] = dict(maps=len(M), hours=(M[-1]["sec"] - M[0]["sec"]) / 3600, soho=[m["sec"] / 3600 for m in M], grown=grown, births=[])
            if P:
                slots, when = {}, dt.datetime.strptime(day, "%Y%m%d")
                for q in A:
                    slots.setdefault(seconds(q) // 180, []).append(q)
                G = [q for q in net.map(lambda q: line_centre(L[day]["folder"], q), slots.values()) if q]
                end = [i for i, q in enumerate(G) if abs(seconds(q[0]) - M[-1]["sec"]) < 2400]
                end = set(end[::max(len(end) // 6, 1)])
                I = [q for q in [j.result() for j in [cpu.submit(image, b, seconds(n), b0, noon, when if i in end else None) for i, (n, b) in enumerate(G)]] if q]
                O = [q[2] for q in I if q[2] is not None]
                for p, m, flux in P:
                    y, x = D.ndimage.center_of_mass(p)
                    w = np.abs(V[-1]) * (np.abs(V[-1]) > 30) * m
                    out[day]["births"].append(dict(
                        y=round((y - D.HALF / 2 + .5) * STEP, 3), x=round((x - D.HALF / 2 + .5) * STEP, 3), size=int(p.sum()), box=int(m.sum()), hour=[round(q[0] / 3600, 4) for q in I],
                        bright=[int(((q[1] > 1.12) & m).sum()) for q in I], flux=flux,
                        right=round(float((w * ((np.mean(O, 0) > 0) == (V[-1] > 0))).sum() / w.sum()), 3) if O else None))
            f.write_text(json.dumps(out))
            print(day, len(M), "maps", grown, [(q["x"], q["y"], q["size"], q["flux"][0], q["flux"][-1], q["bright"][0], q["bright"][-1], q["right"]) for q in out[day]["births"]], flush=True)


def one(b, when, b0):
    import full_disk_map as M
    M.STRIDE = 64  # a third fewer tiles each way than for a single map
    try:
        ha, _ = D.halpha(b)
    except (KeyError, ValueError, OSError, EOFError):
        return None
    return np.clip(ha * 100, 0, 255).round().astype(np.uint8), M.log_odds(ha, when, b0, NETS).astype(np.float16)


def film(minutes, *D_):
    L, t0 = json.loads((STORE / "days.json").read_text()), time.time()
    with ThreadPoolExecutor(3) as net, ThreadPoolExecutor(3) as soho, ProcessPoolExecutor(3, get_context("spawn"), start) as cpu:
        for day in D_:
            A, slots = frames(L[day]["folder"]), {}
            noon = np.median([seconds(f) for f in A])
            for f in A:
                w = 60 if abs(seconds(f) - noon) < 900 else round(60 * float(minutes))
                slots.setdefault((w, seconds(f) // w), []).append(f)
            F = [q[0] for q in slots.values()]
            when = dt.datetime.strptime(day, "%Y%m%d")
            M = [m for m in D.DL.mdi(day) if seconds(F[0]) - 6000 < m["sec"] < seconds(F[-1]) + 6000]
            V = list(soho.map(lambda m: D.X.download(m["url"]), M))
            b0 = float(M[0]["CRLT_OBS"])
            G = net.map(lambda q: line_centre(L[day]["folder"], q), slots.values())
            J = [(seconds(q[0]), cpu.submit(one, q[1], when, b0)) for q in G if q]
            V = [cpu.submit(D.field, b, m) for b, m in zip(V, M)]
            R = [(s, *q) for s, q in ((s, j.result()) for s, j in J) if q]
            V = np.array([halves(v.result()) for v in V], np.float16)
            np.savez(STORE / f"film_{day}.npz", sec=np.array([r[0] for r in R]), ha=np.array([r[1] for r in R]), odds=np.array([r[2] for r in R]), mdi=V, mdi_sec=np.array([m["sec"] for m in M]), b0=b0)
            print(day, len(F), "images,", len(R), "good,", len(V), "maps of SOHO,", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    dict(days=days, film=film, births=births)[sys.argv[1]](*sys.argv[2:])
