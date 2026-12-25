"""Do images a little off the centre of the H-alpha line help to tell plus from minus? Kanzelhoehe's own wing images, 2003 to 2005, with SOHO's magnetograms.

The observatory's camera of those years took, every quarter of an hour or so, images on both sides of the line within some seconds of one in its centre (FILTER in the header, in steps of the filter: 0 centre,
140 one side, -160 or later -350 the other). Seen there: threads and filaments that move, and the ground below them.

    python beyond_afm/solar_magnetograms/full_disk_wings.py get          centre, both sides and magnetogram of each day -> /dev/shm/wings, three files at a time from each site

H-alpha: Kanzelhoehe Observatory, University of Graz, Austria. Field: SOHO/MDI (SOHO is a project of ESA and NASA).
"""
import datetime as dt
import gzip
import io
import json
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import dot_mdi as X
import dot_mdi_list as DL
import full_disk as D
import full_disk_map as M

STORE = Path("/dev/shm/wings")


def days():
    return [t for t in json.loads(D.LIST.read_text()) if t.get("r", 0) > D.GOOD and "20030501" < t["day"] < "20050901" and "/halpha1a" in t["ha"]]


def step(b):
    """Where in the line: steps of the filter, None if the file does not say"""
    from astropy.io import fits
    with fits.open(io.BytesIO(gzip.decompress(b))) as z:
        return z[0].header.get("FILTER")


def picture(b):
    warnings.filterwarnings("ignore")
    return np.clip(np.round(D.halpha(b)[0] * 100), 0, 255).astype(np.uint8)


def bursts(names):
    """Groups of images within 40 s of each other: (time of day in seconds, names, with the one before and after)"""
    s = [int(n[9:11]) * 3600 + int(n[11:13]) * 60 + int(n[13:15]) for n in names]
    out, k = [], 1
    while k < len(s) - 1:
        if s[k + 1] - s[k - 1] < 40:
            e = k + 1
            while e + 1 < len(s) and s[e + 1] - s[e] < 20 and e - k < 5:
                e += 1
            out.append((s[k], names[max(k - 2, 0):e + 2]))
            k = e
        k += 1
    return out


def one(t, cpu):
    f = STORE / f"{t['day']}.npz"
    if f.exists():
        return "there"
    try:
        d = t["ha"].rsplit("/", 1)[0] + "/"
        with D.KSO:
            L = sorted(set(re.findall(r'href="(\d{8}_\d{6}[^"?/]*fts[^"]*)"', D.fetch(d).decode())))
        got = None
        for s, names in sorted(bursts(L), key=lambda q: abs(q[0] - t["mdi"]["sec"]))[:2]:
            if abs(s - t["mdi"]["sec"]) > 5400:
                break
            B = {}
            for n in names:
                with D.KSO:
                    b = D.fetch(d + n)
                w = step(b)
                if w is None:
                    return "header silent"
                w = "centre" if w == 0 else "red" if 100 <= w <= 200 else "blue" if w < -100 else None
                if w and w not in B:
                    B[w] = b, n
                if len(B) == 3:
                    break
            if len(B) == 3:
                got = B, s
                break
        if not got:
            return "no burst"
        B, s = got
        m = t["mdi"]
        if abs(s - m["sec"]) > 3000:  # another magnetogram of the day is nearer
            m = min((q for q in DL.mdi(t["day"])), key=lambda q: abs(q["sec"] - s))
        with D.SOHO:
            b = X.download(m["url"])
        P = {k: cpu.submit(picture, q[0]) for k, q in B.items()}
        v = np.round(M.halves(cpu.submit(D.field, b, m).result())).astype(np.int16)
        P = {k: p.result() for k, p in P.items()}
        r = D.agree(P["centre"].astype(np.float32) / 100, np.repeat(np.repeat(v, 2, 0), 2, 1).astype(np.float32))
        n = B["centre"][1]
        np.savez(f, **P, field=v, time=f"{dt.datetime.strptime(n[:15], '%Y%m%d_%H%M%S')}", gap=s - m["sec"], r=r, blue_step=step(B["blue"][0]))
        return f"{r:.2f}"
    except (RuntimeError, OSError, ValueError, KeyError, EOFError, TypeError) as e:
        return repr(e)[:80]


def get():
    STORE.mkdir(exist_ok=True)
    T, t0 = days(), dt.datetime.now()
    T = [T[k] for k in np.random.default_rng(0).permutation(len(T))]
    print(len(T), "days", flush=True)
    why = {}
    with ThreadPoolExecutor(5) as p, ProcessPoolExecutor(1, get_context("spawn")) as cpu:
        for k, r in enumerate(p.map(lambda t: one(t, cpu), T)):
            why[r if not r[:1].isdigit() else "fine"] = why.get(r if not r[:1].isdigit() else "fine", 0) + 1
            if k % 20 == 0:
                print(k, T[k]["day"], r, why, (dt.datetime.now() - t0).seconds, "s", flush=True)
    print("done", why)


if __name__ == "__main__":
    dict(get=get)[sys.argv[1]](*sys.argv[2:])
