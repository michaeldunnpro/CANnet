"""Two observatories' film together, 1974 to 1992: Kanzelhoehe (Austria, about 8 h UT) and Mitaka (Tokyo, about 1 h UT), against Kitt Peak's magnetograms.

    python beyond_afm/solar_magnetograms/full_disk_two_films.py get        Kanzelhoehe's film round the days of full_disk_teach_film.py, two files at a time -> STORE
    python beyond_afm/solar_magnetograms/full_disk_two_films.py tokyo      Mitaka's film onto the grid
    python beyond_afm/solar_magnetograms/full_disk_two_films.py lay        Kitt Peak's field on it

On the same 105 days the network of full_disk_net.py is right for .783 of the field on Kanzelhoehe's film and .723 on Mitaka's.

H-alpha: Kanzelhoehe Observatory, University of Graz, Austria; credit NAOJ. NSO/Kitt Peak data used here are produced cooperatively by NSF/NOAO, NASA/GSFC, and NOAA/SEL.
"""
import datetime as dt
import json
import re
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import closed_sites
import dot_mdi
import full_disk as D
import full_disk_align as A
import full_disk_before_1974 as B
import full_disk_days as Y
import full_disk_film as F
import full_disk_map as M
import full_disk_net as N
import full_disk_old_film as O
import full_disk_strength as W
import full_disk_teach_film as T

STORE, PAIRS, TOKYO = T.STORE / "kso", Path("/dev/shm/kso_pairs"), T.STORE / "tokyo"
MAPS, NETS, DAYS, LEAST = Path("/dev/shm/two_maps"), D.X.DATA / "full_disk_two_films", 3, .15
KSO = "https://cesar.kso.ac.at/hafilm/FITS/synoptic/"


def once(u):
    """One file or page, no second try; a pause after each"""
    closed_sites.check(u)
    r = subprocess.run(["curl", "-sS", "-f", "-m", "300", "-A", "Python script fetching a list of files, two at a time", u], capture_output=True)
    time.sleep(.5)
    if r.returncode:
        raise RuntimeError(f"{u}: {r.stderr.decode()[:120]}")
    return r.stdout


def number(day):
    return dt.datetime.strptime(day, "%Y%m%d").toordinal()


@cache
def film_list():
    """Date -> time and file name of the day's image"""
    f = STORE / "list.json"
    if not f.exists():
        STORE.mkdir(exist_ok=True)
        L = {}
        for y in range(1974, 1993):
            for n, d, s in re.findall(r'href="(kanz_halph_fd_(\d{8})_(\d{6})[^"/]*fts[^"/]*)"', once(f"{KSO}{y}/").decode("latin1")):
                L[d] = (str(dt.datetime.strptime(d + s, "%Y%m%d%H%M%S")), n)
        f.write_text(json.dumps(L))
    return json.loads(f.read_text())


def keep(b, day):
    """The image on the grid, in steps of .01 of the usual brightness"""
    warnings.filterwarnings("ignore")
    try:
        ha = D.halpha(b)[0]
    except (KeyError, ValueError, OSError, TypeError, IndexError, EOFError) as e:
        return repr(e)[:80]
    np.savez_compressed(STORE / f"{day}.npz", ha=np.clip(np.round(ha * 100), 0, 255).astype(np.uint8))


def read(day):
    return np.load(STORE / f"{day}.npz")["ha"].astype(np.float32) / 100


def wanted():
    """Days in the order in which they are needed: teaching days of the list with 3 days on either side, the other teaching days, days kept aside with 3 days on either side, neighbours of the other teaching days"""
    use, first, L = {f.stem: "teach" if number(f.stem) // 28 % 5 else "check" for f in sorted((T.STORE / "field").glob("19*.npy"))}, T.listed(), film_list()
    near = lambda d, n: [f"{dt.datetime.strptime(d, '%Y%m%d') + dt.timedelta(days=k):%Y%m%d}" for k in sorted(range(-n, n + 1), key=abs)]  # noqa: E731
    P = [[d for d in use if use[d] == "teach" and d in first], [d for d in use if use[d] == "check"], [d for d in use if use[d] == "teach" and d not in first]]
    out = [k for d in P[0] for k in near(d, 3)] + [k for d in P[2] for k in near(d, 0)] + [k for d in P[1] for k in near(d, 3)] + [k for d in P[2] for k in near(d, 1)]
    return [d for d in dict.fromkeys(out) if d in L]


def get():
    L, W = film_list(), wanted()
    W = [d for d in W if not (STORE / f"{d}.npz").exists()]
    print(len(L), "days of film,", len(W), "to fetch", flush=True)
    bad = {}

    def one(d):
        b = once(f"{KSO}{d[:4]}/{L[d][1]}")
        return d, len(b), cpu.submit(keep, b, d).result()
    with ThreadPoolExecutor(2) as p, ProcessPoolExecutor(2) as cpu:
        for i, r in enumerate(p.submit(one, d) for d in W):
            try:
                d, n, why = r.result()
            except RuntimeError:
                p.shutdown(wait=False, cancel_futures=True)
                raise
            if why:
                bad[d] = why
            if i % 50 == 0:
                print(i, len(W), d, n, why, flush=True)
    print("done; not readable:", bad)


def tokyo_one(n):
    """An image of Mitaka on the grid, turned to solar north by date"""
    warnings.filterwarnings("ignore")
    f = TOKYO / f"{n}.npz"
    if f.exists():
        return
    a = np.asarray(Image.open(T.STORE / "film" / f"{n}.jpg").convert("L"), np.float32)
    G = [d for d in B.disks(a) if 40 <= d["grey"] <= 235]
    ha = np.mean([B.grid(a, d, dot_mdi.tilt(f"{Y.seen(n):%Y%m%d}")) for d in G], 0) if G else np.zeros((1, 1))
    np.savez_compressed(f, ha=np.clip(np.round(ha * 100), 0, 255).astype(np.uint8))


def tokyo():
    TOKYO.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as p:
        list(p.map(tokyo_one, sorted(f.stem for f in (T.STORE / "film").glob("hm*.jpg")), chunksize=8))


def image(n):
    """Brightness on the grid and time; n: a date (Kanzelhoehe) or hmYYMMDDhhmm (Mitaka)"""
    if n.startswith("hm"):
        return np.load(TOKYO / f"{n}.npz")["ha"].astype(np.float32) / 100, Y.seen(n)
    return read(n), dt.datetime.fromisoformat(film_list()[n][0])


def onto(main, t, ha, u):
    """Turn of another image, degrees, that lays its bright and dark patterns best on those of the main one, and how well; no magnetogram used"""
    y, x, on = F.turn(M.tilt(u), (t - u).total_seconds() / 3600)
    m = ndimage.map_coordinates(Y.soft(main), [(2 * y[::2, ::2] + .5) / 4, (2 * x[::2, ::2] + .5) / 4], order=1)
    k, s = on[::2, ::2] & (np.hypot(*D.GRID)[::4, ::4] < .85), Y.soft(ha)
    r = {g: np.corrcoef(O.spin(s, g)[k], m[k])[0, 1] for g in range(-24, 25, 2)}
    g = max(r, key=r.get)
    r |= {h: np.corrcoef(O.spin(s, h)[k], m[k])[0, 1] for h in (g - 1.5, g - 1, g - .5, g + .5, g + 1, g + 1.5)}
    g = max(r, key=r.get)
    return g, float(r[g])


def lay_one(q):
    """Kitt Peak's field of a day on Kanzelhoehe's film of that or the next day, by its strength alone (full_disk_old_film.lay, then a common shift)"""
    warnings.filterwarnings("ignore")
    day, film = q
    (ha, t), w = image(film), dt.datetime.fromisoformat(times()[day])
    v, b0, hours = np.load(T.STORE / "field" / f"{day}.npy"), M.tilt(t), (w - t).total_seconds() / 3600
    v, turn, shift, clear = O.lay(ha, v, b0, hours)
    big = np.repeat(np.repeat(v, 2, 0), 2, 1)
    out = dict(day=day, film=film, time=str(t), b0=b0, hours=round(hours, 2), turn=turn, shift=shift, clear=round(clear, 3), r=round(D.agree(ha, big), 3))
    why = "no match" if not out["r"] > D.GOOD else "no clear match" if not clear > .1 else "no active region" if not D.active(big) else ""
    if why:
        return out | dict(drop=why)
    np.save(PAIRS / f"{day}_{film}.npy", A.lay(F.halves(ha), v, "shift").astype(np.float16))
    return out


def times():
    """Day -> time of Kitt Peak's magnetogram"""
    W = {d: q["when"] for d, q in json.loads((T.STORE / "days.json").read_text()).items()}
    return W | {d: t for d, t in json.loads((T.STORE / "when.json").read_text()).items() if t}


def lay():
    PAIRS.mkdir(exist_ok=True)
    f = STORE / "laid.json"
    R = json.loads(f.read_text()) if f.exists() else []
    R = {(q["day"], q["film"]): q for q in R if "drop" in q or (PAIRS / f"{q['day']}_{q['film']}.npy").exists()}
    todo = [(d, n) for d in sorted(times()) for n in (d, f"{dt.datetime.strptime(d, '%Y%m%d') + dt.timedelta(1):%Y%m%d}") if (d, n) not in R and (STORE / f"{n}.npz").exists()]
    with ProcessPoolExecutor(4) as p:
        R |= {(q["day"], q["film"]): q for q in p.map(lay_one, todo, chunksize=4)}
    f.write_text(json.dumps([R[k] for k in sorted(R)], indent=0))
    for u in ("teach", "check"):
        Q = [q for q in R.values() if use(q["day"]) == u]
        ok = {q["day"] for q in Q if "drop" not in q}
        print(u, len(Q), "images of", len({q["day"] for q in Q}), "days, laid", sum("drop" not in q for q in Q), "of", len(ok), {w: sum(q.get("drop") == w for q in Q) for w in {q["drop"] for q in Q if "drop" in q}})


def gather():
    """All teaching images with their field, both observatories, as two arrays for full_disk_strength.Tiles"""
    Q = [dict(day=d, film=q["film"], time=q["time"], b0=q["b0"], kind="hm") for d, L in T.pairs("teach").items() for q in L]
    Q += [dict(day=q["day"], film=q["film"], time=q["time"], b0=q["b0"], kind="kso") for q in json.loads((STORE / "laid.json").read_text()) if "drop" not in q and use(q["day"]) == "teach"]
    out = Path(W.SET)
    out.mkdir(exist_ok=True)
    ha = np.lib.format.open_memmap(out / "ha.npy", "w+", np.uint8, (len(Q), 820, 820))
    v = np.lib.format.open_memmap(out / "field.npy", "w+", np.float16, (len(Q), 410, 410))
    with ProcessPoolExecutor(4) as p:
        for k, (a, b) in enumerate(p.map(pair, Q, chunksize=8)):
            ha[k], v[k] = a, b
    (out / "list.json").write_text(json.dumps(Q))
    print(len(Q), "images:", {k: (sum(q["kind"] == k for q in Q), len({q["day"] for q in Q if q["kind"] == k})) for k in ("hm", "kso")}, len({q["day"] for q in Q}), "days")


def pair(q):
    if q["kind"] == "kso":
        return np.round(image(q["film"])[0] * 100).astype(np.uint8), np.load(PAIRS / f"{q['day']}_{q['film']}.npy")
    ha, v = np.load(T.STORE / "pairs" / f"{q['day']}_{q['film']}.npy").astype(np.float32)
    return np.clip(np.round(ha * 100), 0, 255).astype(np.uint8), A.lay(F.halves(ha), F.halves(v), "shift").astype(np.float16)


def teach(name, seed, steps, fold=""):
    """fold 1 to 4: without that fold's stretches, and without days within two weeks of the days it is scored on"""
    left = [number(d) for d, u in T.listed().items() if u == "teach" and fold and number(d) // 28 % 5 == int(fold)]
    keep = lambda d: not (fold and number(d) // 28 % 5 == int(fold)) and all(abs(number(d) - k) >= 14 for k in left)  # noqa: E731
    NETS.mkdir(exist_ok=True)
    W.train(f"{name}_s{seed}" + (f"_without{fold}" if fold else ""), int(seed), int(steps), keep, NETS / (f"{name}_s{seed}.pt" if not fold else f"fold{fold}_{name}_s{seed}.pt"))


def use(day):
    return "teach" if number(day) // 28 % 5 else "check"


def others(day):
    """Images of both observatories within DAYS days: names"""
    L, t = film_list(), dt.datetime.strptime(day, "%Y%m%d")
    near = [f"{t + dt.timedelta(days=k):%Y%m%d}" for k in range(-DAYS, DAYS + 1)]
    out = [d for d in near if (STORE / f"{d}.npz").exists() and d in L]
    S = {}
    for f in near + [f"{t + dt.timedelta(days=DAYS + 1):%Y%m%d}"]:
        for n in mitaka().get(f[2:], []):
            S.setdefault(f, []).append(n)
    return out + [max(Q, key=lambda n: (TOKYO / f"{n}.npz").stat().st_size) for Q in S.values()]


@cache
def mitaka():
    """Date in Japan, YYMMDD -> images there"""
    S = {}
    for f in TOKYO.glob("hm*.npz"):
        if f.stat().st_size > 5000:
            S.setdefault(f.stem[2:8], []).append(f.stem)
    return S


@cache
def mains():
    """Day -> name of the image on which Kitt Peak's field was laid, file of the field, tilt. Kanzelhoehe first, Mitaka where that failed"""
    out = {}
    for d, Q in {**T.pairs("teach"), **T.pairs("check")}.items():
        out[d] = Q[0]["film"], T.file(Q[0]), "hm"
    for q in json.loads((STORE / "laid.json").read_text()):
        if "drop" not in q and (q["film"] == q["day"] or out.get(q["day"], ("", "", ""))[2] != "kso"):
            out[q["day"]] = q["film"], PAIRS / f"{q['day']}_{q['film']}.npy", "kso"
    return out


def truth(day):
    """Image, time, field on it (410 x 410)"""
    n, f, k = mains()[day]
    if k == "kso":
        return *image(n), np.load(f).astype(np.float32)
    ha, v = np.load(f).astype(np.float32)
    return ha, Y.seen(n), A.lay(F.halves(ha), F.halves(v), "shift")


def nets(name):
    if name == "before":
        return N.nets()
    if name == "film":
        return T.nets("film")
    return [W.load(f) for f in sorted(NETS.glob(f"{name}_s*.pt"))]


def map_one(q):
    import torch
    torch.set_num_threads(1)
    name, L = q
    net, out = nets(name), MAPS / name
    for n in L:
        if not (out / f"{n}.npy").exists():
            ha, t = image(n)
            np.save(out / f"{n}.npy", W.maps(ha, t, M.tilt(t), net).astype(np.float16))


def maps(name, which="list"):
    """which: list (teaching days of the list), check (days kept aside)"""
    (MAPS / name).mkdir(exist_ok=True, parents=True)
    todo = {n for d in chosen(which) for n in [mains()[d][0], *others(d)]}
    todo = sorted(n for n in todo if not (MAPS / name / f"{n}.npy").exists())
    print(name, which, len(todo), "images", flush=True)
    with ProcessPoolExecutor(4, get_context("spawn")) as p:
        list(p.map(map_one, [(name, todo[k::40]) for k in range(40) if todo[k::40]]))


def chosen(which):
    return [d for d in sorted(mains()) if use(d) == "check" and which == "check" or use(d) == "teach" and which == "list" and d in T.listed()]


def join_one(day):
    """Turn and match of every other image against the main one, kept in STORE/onto"""
    f = STORE / "onto" / f"{day}.json"
    got = json.loads(f.read_text()) if f.exists() else {}
    m = mains()[day][0]
    if got.get("main") != m:
        got = {"main": m}
    todo = [n for n in others(day) if n != m and n not in got]
    if todo:
        ha, t = image(m)
        for n in todo:
            got[n] = onto(ha, t, *image(n))
        f.write_text(json.dumps(got))
    return got


def together(day, name, least=LEAST):
    """Maps of all images of a day on the frame of the main one: main map, then (observatory, days apart, match, map, where seen)"""
    ha, t, v = truth(day)
    m = mains()[day][0]
    o, out = np.load(MAPS / name / f"{m}.npy").astype(np.float32), []
    for n, q in join_one(day).items():
        if n != "main" and q[1] >= least:
            u = image_time(n)
            p, h = np.load(MAPS / name / f"{n}.npy").astype(np.float32), (u - t).total_seconds() / 3600
            back = lambda a: F.back(O.spin(a, q[0]), M.tilt(t), h)  # noqa: B023, E731
            out.append(("hm" if n.startswith("hm") else "kso", h / 24, q[1], np.stack([back(a) for a in p]) if p.ndim == 3 else back(p), F.back(np.ones_like(v), M.tilt(t), h)))
    return ha, t, v, o, out


def image_time(n):
    return Y.seen(n) if n.startswith("hm") else dt.datetime.fromisoformat(film_list()[n][0])


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    dict(get=get, tokyo=tokyo, lay=lay, gather=gather, teach=teach, maps=maps)[sys.argv[1]](*sys.argv[2:])
