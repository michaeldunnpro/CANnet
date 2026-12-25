"""Two observatories' film together, 1974 to 1992: Kanzelhoehe (Austria, about 8 h UT) and Mitaka (Tokyo, about 1 h UT), against Kitt Peak's magnetograms.
A network for the sign and the strength of the field (full_disk_strength.py), and the mean of its maps over both observatories and the days around.

    python beyond_afm/solar_magnetograms/full_disk_two_films.py get                 Kanzelhoehe's film round the days of full_disk_teach_film.py, two files at a time -> STORE
    python beyond_afm/solar_magnetograms/full_disk_two_films.py fresh               days for the last score (then get once more)
    python beyond_afm/solar_magnetograms/full_disk_two_films.py tokyo               Mitaka's film onto the grid
    python beyond_afm/solar_magnetograms/full_disk_two_films.py lay                 Kitt Peak's field on Kanzelhoehe's film
    python beyond_afm/solar_magnetograms/full_disk_two_films.py gather              teaching set, both films
    python beyond_afm/solar_magnetograms/full_disk_two_films.py teach both 0 2500 1          (folds 1 to 4) without a quarter of the teaching stretches
    python beyond_afm/solar_magnetograms/full_disk_two_films.py again both          the field laid once more, by the strength these networks see
    python beyond_afm/solar_magnetograms/full_disk_two_films.py teach sharp 0 2000 1 both    (folds 1 to 4) and taught on with that
    python beyond_afm/solar_magnetograms/full_disk_two_films.py folds sharp         maps of teaching days, each by the network that was not taught on its stretch
    python beyond_afm/solar_magnetograms/full_disk_two_films.py tell list before both sharp  choices are made here
    python beyond_afm/solar_magnetograms/full_disk_two_films.py maps sharp check    (and fresh) maps of the days kept aside, by all four networks
    python beyond_afm/solar_magnetograms/full_disk_two_films.py score sharp         once

On 125 teaching days, each mapped by the network that was not taught on its stretch: full_disk_net.py's network .801 (mean of both films and of the days around), "both" .824, "sharp" .828,
overlap of active regions .43 (brightness), .68, .69. So "sharp" goes to the last score.

PROTOCOL, written before any of these networks was used on a day kept aside.
- Kept aside: every fifth stretch of 28 days (ordinal // 28 % 5 == 0), as in full_disk_teach_film.py. All choices (weights HM and FADE, how the field is laid, which networks) were
  made on teaching days, each mapped by the network that was not taught on its stretch.
- Main score: days never scored before, in the middle fortnight of those stretches: the days fetched by fresh, and those of full_disk_teach_film.py's list for which only
  Kanzelhoehe's film takes the field. Then the 89 days scored in full_disk_teach_film.py, beside what was reached there.
- Measure: share of the measured field above 30 G within .95 radii whose plus or minus is right, mean over a stretch's days, then over stretches; 95 % interval by drawing stretches.
  "Above .8" is shown if the lower end of the interval is above .8 on the days never scored before.
- The field is laid on the film without its sign: turn and shift by brightness, then one common shift to where the predicted strength fits best. The share without that last shift is given too.
- A magnetogram whose neighbours within 5 days (two or more) say the opposite has its sign turned over: swapped(). The network has no say in that.
- Areas: active regions as measured (mean strength over about 40 arcsec above 40 G, within .9 radii) against the same from the predicted strength: overlap (Dice) and area ratio, beside
  the strength read off the brightness of the film as before.

MORE DAYS (asked for after that score):

    python beyond_afm/solar_magnetograms/full_disk_two_films.py more                every other day of the teaching stretches with Kanzelhoehe's film (then lay)
    python beyond_afm/solar_magnetograms/full_disk_two_films.py more check          the days left in the middle fortnights of the stretches kept aside (then tokyo, lay)
    python beyond_afm/solar_magnetograms/full_disk_two_films.py extend sharp        the new days into the teaching set
    python beyond_afm/solar_magnetograms/full_disk_two_films.py teach more 0 4000 1 sharp more       (folds 1 to 4) taught on with them
    python beyond_afm/solar_magnetograms/full_disk_two_films.py compare more sharp  both sets of networks on every day kept aside

Rules, written before "more" was used on a day kept aside: whether it is better than "sharp" is judged first on the 125 teaching days (tell list sharp more); then once on all days kept aside, by the
difference of the share with the right sign (mean of maps, everything as in the protocol above) by stretches, with its 95 % interval. The level is read on the days never scored before; they lie a day
or two from days scored before, in the same stretches, so they are no new test of what holds at other times.

H-alpha: Kanzelhoehe Observatory, University of Graz, Austria; credit NAOJ. NSO/Kitt Peak data used here are produced cooperatively by NSF/NOAO, NASA/GSFC, and NOAA/SEL.
"""
import csv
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
TABLE, MORE = (Path(__file__).parent / f"full_disk_{n}.csv" for n in ("two_films", "two_films_more"))
HM, FADE = .25, 4  # weight of Mitaka's maps against Kanzelhoehe's; days over which a map's weight falls to 1/e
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


def fresh():
    """Days that no choice and no score has touched, in the stretches never taught on: up to two in the middle fortnight of each, as far as can be from the days scored before. Kitt Peak's files and both films"""
    f, L = STORE / "fresh.json", film_list()
    if not f.exists():
        have = {number(p.stem) for p in (T.STORE / "field").glob("19*.npy")}
        K, days = json.loads((T.STORE / "kitt_peak.json").read_text()), {}
        for n, folder in K.items():
            s, k = divmod(number("19" + n[:6]), 28)
            if s % 5 == 0 and 7 <= k < 21 and "19" + n[:6] in L and number("19" + n[:6]) not in have:
                days.setdefault(s, {})[number("19" + n[:6])] = (folder, n)
        out = {}
        for s, Q in sorted(days.items()):
            got = [d for d in have if d // 28 == s]
            for _ in range(2):
                left = {d: min([abs(d - g) for g in got] or [99]) for d in Q}
                d = max(left, key=lambda d: (left[d], -d))
                if left[d] >= 2:
                    got.append(d)
                    out["19" + Q[d][1][:6]] = Q[d]
        f.write_text(json.dumps(out))
    C, when = json.loads(f.read_text()), T.STORE / "when.json"
    todo = [d for d in C if d not in times()]
    print(len(C), "fresh days in", len({number(d) // 28 for d in C}), "stretches,", len(todo), "to fetch", flush=True)
    with ThreadPoolExecutor(2) as p:
        for d, b in zip(todo, p.map(lambda d: T.kitt_peak(f"{O.KP}512_cdrom/512_{C[d][0]}/{C[d][1]}"), todo)):
            try:
                v, t = O.measured(b, d)
            except (ValueError, KeyError, TypeError, StopIteration) as e:
                print(d, repr(e)[:100], flush=True)
                v, t = None, ""
            if t:
                np.save(T.STORE / "field" / f"{d}.npy", v.astype(np.float32))
            when.write_text(json.dumps(json.loads(when.read_text()) | {d: str(t)}))
    mitaka_round(C)
    print("done", flush=True)


def mitaka_round(days):
    """Mitaka's film within DAYS days of these, one image a day, three requests at a time"""
    with ThreadPoolExecutor(3) as p:
        S = T.film_list(p)
        near = {f"{dt.datetime.strptime(d, '%Y%m%d') + dt.timedelta(days=k):%y%m%d}" for d in days for k in range(-DAYS, DAYS + 2)}
        want = [n for k in sorted(near) if not any((T.STORE / "film" / f"{n}.jpg").exists() for n in S.get(k, [])) for n in sorted(S.get(k, []), key=lambda n: abs(int(n[8:10]) - 10))[:1]]
        print(len(want), "images of Mitaka", flush=True)
        for n, b in zip(want, p.map(lambda n: Y.read(f"{Y.URL}/19{n[2:4]}/{n}.jpg"), want)):
            if b:
                (T.STORE / "film" / f"{n}.jpg").write_bytes(b)


def field(day):
    """Kitt Peak's field of a day as measured, 410 x 410"""
    return np.load(T.STORE / "field" / f"{day}.npy").astype(np.float32)


def more(which="teach"):
    """teach: all other days of the teaching stretches with a magnetogram and Kanzelhoehe's film of the same day, a week either side of the stretches kept aside left out.
    check: the days of the middle fortnights of the stretches kept aside that were left, with both films within DAYS days"""
    K, L = json.loads((T.STORE / "kitt_peak.json").read_text()), film_list()
    side = lambda d: d // 28 % 5 == 1 and d % 28 < 7 or d // 28 % 5 == 4 and d % 28 >= 21  # noqa: E731
    good = (lambda d: d // 28 % 5 and not side(d)) if which == "teach" else (lambda d: d // 28 % 5 == 0 and 7 <= d % 28 < 21)
    C = {"19" + n[:6]: (folder, n) for n, folder in K.items() if "19" + n[:6] in L and good(number("19" + n[:6]))}
    order = sorted(C, key=lambda d: (number(d) % 3, d))  # every third day first, so that a run that is cut short has days from all years
    fields_, films = [d for d in order if d not in fetched()], order
    if which == "check":
        films = sorted({x for d in order for k in range(-DAYS, DAYS + 1) for x in [f"{dt.datetime.strptime(d, '%Y%m%d') + dt.timedelta(days=k):%Y%m%d}"] if x in L})
        mitaka_round(order)
    films = [d for d in films if not (STORE / f"{d}.npz").exists()]
    print(len(C), "days;", len(fields_), "magnetograms and", len(films), "images to fetch", flush=True)
    f = T.STORE / "when_more.json"
    W_ = json.loads(f.read_text()) if f.exists() else {}

    def magnetogram(d):
        b = T.kitt_peak(f"{O.KP}512_cdrom/512_{C[d][0]}/{C[d][1]}")
        return d, *cpu.submit(measured, b, d).result()

    def film(d):
        return d, cpu.submit(keep, once(f"{KSO}{d[:4]}/{L[d][1]}"), d).result()
    with ThreadPoolExecutor(2) as p, ThreadPoolExecutor(2) as q, ProcessPoolExecutor(4) as cpu:
        A_, B_ = [p.submit(magnetogram, d) for d in fields_], [q.submit(film, d) for d in films]
        try:
            for i, r in enumerate(A_):
                d, t, why = r.result()
                W_[d] = t
                if why:
                    print(d, why, flush=True)
                if i % 50 == 49:
                    f.write_text(json.dumps(W_))
                    print(i + 1, "magnetograms,", sum(x.done() for x in B_), "images", flush=True)
            f.write_text(json.dumps(W_))
            bad = [r.result() for r in B_]
        except RuntimeError:
            p.shutdown(wait=False, cancel_futures=True), q.shutdown(wait=False, cancel_futures=True)
            raise
    print("done; not readable:", [r for r in bad if r[1]], flush=True)


def measured(b, d):
    warnings.filterwarnings("ignore")
    try:
        v, t = O.measured(b, d)
    except (ValueError, KeyError, TypeError, StopIteration, OSError, EOFError, IndexError) as e:
        return "", repr(e)[:80]
    np.save(T.STORE / "field" / f"{d}.npy", v.astype(np.float16))
    return str(t), ""


def fetched():
    """Days whose magnetogram was fetched, with those whose header gives no time"""
    f = T.STORE / "when_more.json"
    return set(json.loads((T.STORE / "days.json").read_text())) | set(json.loads((T.STORE / "when.json").read_text())) | set(json.loads(f.read_text()) if f.exists() else {})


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
    v, b0, hours = field(day), M.tilt(t), (w - t).total_seconds() / 3600
    v, turn, shift, clear = O.lay(ha, v, b0, hours)
    big = np.repeat(np.repeat(v, 2, 0), 2, 1)
    out = dict(day=day, film=film, time=str(t), b0=b0, hours=round(hours, 2), turn=turn, shift=shift, clear=round(clear, 3), r=round(D.agree(ha, big), 3))
    why = "no match" if not out["r"] > D.GOOD else "no clear match" if not clear > .1 else "no active region" if not D.active(big) else ""
    if why:
        return out | dict(drop=why)
    np.save(PAIRS / f"{day}_{film}.npy", A.lay(F.halves(ha), v, "shift").astype(np.float16))
    return out


@cache
def times():
    """Day -> time of Kitt Peak's magnetogram"""
    out = {d: q["when"] for d, q in json.loads((T.STORE / "days.json").read_text()).items()}
    for n in ("when.json", "when_more.json"):
        if (T.STORE / n).exists():
            out |= {d: t for d, t in json.loads((T.STORE / n).read_text()).items() if t}
    return out


def lay():
    PAIRS.mkdir(exist_ok=True)
    f = STORE / "laid.json"
    R = json.loads(f.read_text()) if f.exists() else []
    R = {(q["day"], q["film"]): q for q in R if "drop" in q or (PAIRS / f"{q['day']}_{q['film']}.npy").exists()}
    f_ = T.STORE / "when_more.json"
    later = set(json.loads(f_.read_text())) if f_.exists() else set()  # these with the film of the same day alone
    todo = [(d, n) for d in sorted(times()) for n in (d, f"{dt.datetime.strptime(d, '%Y%m%d') + dt.timedelta(1):%Y%m%d}")[:1 if d in later else 2] if (d, n) not in R and (STORE / f"{n}.npz").exists()]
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


def look_again(q):
    """A few teaching images: the maps of the network that was not taught on their stretch (or, taught on all, of any), and the field laid once more by the strength it sees"""
    import torch
    torch.set_num_threads(1)
    name, fold, ks = q
    Q, ha, v = json.loads((Path(W.SET) / "list.json").read_text()), np.load(f"{W.SET}/ha.npy", mmap_mode="r"), np.load(f"{W.SET}/field.npy", mmap_mode="r")
    net, out = nets(name, fold), []
    for k in ks:
        p = W.maps(ha[k].astype(np.float32) / 100, dt.datetime.fromisoformat(Q[k]["time"]), Q[k]["b0"], net, stride=80)
        out.append((k, p.astype(np.float16), A.lay_by_strength(100 * np.exp(np.clip(p[1], -6, 4)), v[k].astype(np.float32), "all").astype(np.float16)))
    return out


def again(name):
    """Maps of all teaching images -> SET/name.npy; field laid again -> SET/field_again.npy"""
    Q = json.loads((Path(W.SET) / "list.json").read_text())
    maps_ = np.lib.format.open_memmap(f"{W.SET}/{name}.npy", "w+", np.float16, (len(Q), 2, 410, 410))
    v = np.lib.format.open_memmap(f"{W.SET}/field_again.npy", "w+", np.float16, (len(Q), 410, 410))
    todo = {f: [k for k, q in enumerate(Q) if number(q["day"]) // 28 % 5 == f] for f in (1, 2, 3, 4)}
    n, t0 = 0, time.time()
    with ProcessPoolExecutor(4, get_context("spawn")) as p:
        for out in p.map(look_again, [(name, f, L[i:i + 12]) for f, L in todo.items() for i in range(0, len(L), 12)]):
            for k, m, u in out:
                maps_[k], v[k] = m, u
            n += len(out)
            if n // 12 % 10 == 0:
                print(n, len(Q), f"{time.time() - t0:.0f} s", flush=True)
    print("done")


def look_new(q):
    import torch
    torch.set_num_threads(1)
    name, fold, L = q
    net, out = nets(name, fold), []
    for i, day in L:
        ha, t = image(day)
        v = np.load(PAIRS / f"{day}_{day}.npy").astype(np.float32) * (-1 if swapped(day) else 1)
        p = W.maps(ha, t, M.tilt(t), net, stride=80)
        out.append((i, np.round(ha * 100).astype(np.uint8), A.lay_by_strength(100 * np.exp(np.clip(p[1], -6, 4)), v, "all").astype(np.float16)))
    return out


def extend(name):
    """The days of more added to the teaching set, their field laid by the strength that the network not taught on their stretch sees; signs that neighbours say are swapped turned over, in the older part too"""
    out = Path(W.SET)
    Q = json.loads((out / "list.json").read_text())
    there = {(q["day"], q["film"]) for q in Q}
    new = [q for q in json.loads((STORE / "laid.json").read_text()) if "drop" not in q and use(q["day"]) == "teach" and q["film"] == q["day"] and (q["day"], q["film"]) not in there]
    n = len(Q)
    big = {k: np.lib.format.open_memmap(out / f"{k}_more.npy", "w+", a.dtype, (n + len(new), *a.shape[1:])) for k in ("ha", "field_again") for a in [np.load(out / f"{k}.npy", mmap_mode="r")]}
    for k, b in big.items():
        a = np.load(out / f"{k}.npy", mmap_mode="r")
        for i in range(0, n, 100):
            b[i:min(i + 100, n)] = a[i:i + 100]
    todo = {f: [(n + i, q["day"]) for i, q in enumerate(new) if number(q["day"]) // 28 % 5 == f] for f in (1, 2, 3, 4)}
    done, t0 = 0, time.time()
    with ProcessPoolExecutor(4, get_context("spawn")) as p:
        turned = [d for d, x in zip(sorted({q["day"] for q in Q}), p.map(swapped, sorted({q["day"] for q in Q}), chunksize=8)) if x]
        for i, q in enumerate(Q):
            if q["day"] in turned:
                big["field_again"][i] *= -1
        for r in p.map(look_new, [(name, f, L[i:i + 12]) for f, L in todo.items() for i in range(0, len(L), 12)]):
            for i, a, v in r:
                big["ha"][i], big["field_again"][i] = a, v
            done += len(r)
            if done // 12 % 10 == 0:
                print(done, len(new), f"{time.time() - t0:.0f} s", flush=True)
        turned += [d for d, x in zip([q["day"] for q in new], p.map(swapped, [q["day"] for q in new], chunksize=8)) if x]
    Q += [dict(day=q["day"], film=q["film"], time=q["time"], b0=q["b0"], kind="kso") for q in new]
    (out / "list_more.json").write_text(json.dumps(Q))
    print("done:", len(Q), "images of", len({q["day"] for q in Q}), "days, from Kanzelhoehe", sum(q["kind"] == "kso" for q in Q), "; signs turned over:", turned)


def teach(name, seed, steps, fold="", start="", more=""):
    """start: name of the networks to go on from, now with the field laid by strength; fold 1 to 4: without that fold's stretches, and without days within two weeks of the days it is scored on"""
    left = [number(d) for d, u in T.listed().items() if u == "teach" and fold and number(d) // 28 % 5 == int(fold)]
    keep = lambda d: not (fold and number(d) // 28 % 5 == int(fold)) and all(abs(number(d) - k) >= 14 for k in left)  # noqa: E731
    NETS.mkdir(exist_ok=True)
    f = lambda n: NETS / (f"{n}_s{seed}.pt" if not fold else f"fold{fold}_{n}_s{seed}.pt")  # noqa: E731
    how = dict(start=f(start), field="field_again", top=1.5e-3, more="_more" if more else "") if start else {}
    W.train(f"{name}_s{seed}" + (f"_without{fold}" if fold else ""), int(seed), int(steps), keep, f(name), **how)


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


def nets(name, fold=None):
    if fold:
        return [W.load(NETS / f"fold{fold}_{name}_s0.pt")]
    if name == "before":
        return N.nets()
    if name == "film":
        return T.nets("film")
    return [W.load(NETS / f"fold{f}_{name}_s0.pt") for f in (1, 2, 3, 4)]  # none of the four was taught on the days kept aside


def map_one(q):
    import torch
    torch.set_num_threads(1)
    name, L, fold = q
    net, out = nets(name, fold), MAPS / name
    for n in L:
        if not (out / f"{n}.npy").exists():
            ha, t = image(n)
            k = t.toordinal() % 4  # two of the four networks for each image, in turn: the mean over days is then a mean over all four
            np.save(out / f"{n}.npy", W.maps(ha, t, M.tilt(t), net if len(net) < 4 else [net[k], net[k - 2]], rule=N.cycle if name in ('before', 'film') else W.leading).astype(np.float16))


def maps(name, which="list"):
    """which: list (teaching days of the list), check (days kept aside)"""
    (MAPS / name).mkdir(exist_ok=True, parents=True)
    todo = {n for d in chosen(which) for n in [mains()[d][0], *others(d)]}
    todo = sorted(n for n in todo if not (MAPS / name / f"{n}.npy").exists())
    print(name, which, len(todo), "images", flush=True)
    with ProcessPoolExecutor(4, get_context("spawn")) as p:
        list(p.map(map_one, [(name, todo[k::40], None) for k in range(40) if todo[k::40]]))


def chosen(which):
    new = set(json.loads((STORE / "fresh.json").read_text()))
    if which == "fresh":
        return [d for d in sorted(mains()) if d in new]
    return [d for d in sorted(mains()) if use(d) == "check" and which == "check" and d not in new or use(d) == "teach" and which == "list" and d in T.listed()]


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


def folds(name):
    """Maps of the teaching days of the list, each by the network that was not taught on its stretch"""
    out = MAPS / name
    out.mkdir(exist_ok=True, parents=True)
    todo = {}
    for d in chosen("list"):
        for n in [mains()[d][0], *others(d)]:
            if not (out / f"{n}.npy").exists():
                todo.setdefault(n, number(d) // 28 % 5)
    parts = [(name, L[k::12], f) for f in (1, 2, 3, 4) for L in [sorted(n for n in todo if todo[n] == f)] for k in range(12) if L[k::12]]
    print(name, len(todo), "images", flush=True)
    with ProcessPoolExecutor(4, get_context("spawn")) as p:
        list(p.map(map_one, parts))


def mean(day, name, hm=HM, fade=FADE):
    """Main image, time, field, then log odds for plus and strength (gauss) of the main image alone and averaged over both observatories and the days around it.
    A place counts by how squarely it was seen: the cosine of its distance from the middle of the disk at the time"""
    ha, t, v, o, L = together(day, name)
    split = lambda p, h: (p[0], 100 * np.exp(np.clip(p[1], -6, 4))) if p.ndim == 3 else (p, h)  # noqa: E731
    o, s = split(o, M.usual_strength(ha))
    square = np.sqrt(np.maximum(1 - A.R**2, 1e-4)).astype(np.float32)
    w = square * (1. if mains()[day][2] == "kso" else hm)
    O_, S_, W_ = w * o, w * s, w.copy()
    for k, days, _, p, see in L:
        q = (1. if k == "kso" else hm) * np.exp(-abs(days) / fade) * F.back(square, M.tilt(t), 24 * days) * (see > .5)
        p = split(p, s)
        O_, S_, W_ = O_ + q * p[0], S_ + q * p[1], W_ + q
    return ha, t, v, (o, s), (O_ / W_, S_ / W_)


def right(o, v, k=1):
    w = np.abs(v) * (np.abs(v) > 30) * (A.R < M.EDGE) * k
    return float((w * ((o > 0) == (v > 0))).sum() / max(w.sum(), 1))


def areas(s, v):
    """Active regions within .9 radii (mean strength over about 40 arcsec above 40 G): predicted over measured area, overlap (Dice), overlap when as much area is drawn as measured"""
    k = A.R < .9
    m, p = A.G(np.abs(v) * (A.R < .97), 4), A.G(s * (A.R < .97), 4)
    r, q = (m > 40) & k, (p > 40) & k
    e = (p >= np.sort(p[k])[-max(int(r.sum()), 1)]) & k
    dice = lambda a, b: float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))  # noqa: E731
    return dict(area=float(r[k].mean()), area_ratio=float(q.sum() / max(r.sum(), 1)), overlap=dice(r, q), overlap_equal=dice(r, e))


@cache
def swapped(day):
    """True where Kitt Peak's file has plus and minus the wrong way round: its other magnetograms within 5 days, two or more, say the opposite. The network is not asked"""
    t, r = dt.datetime.fromisoformat(times()[day]), []
    k, b0 = A.R < .8, M.tilt(t)
    read_ = lambda d: A.G(np.nan_to_num(field(d)) * (A.R < .95), 6)  # noqa: E731
    for d, w in times().items():
        h = (dt.datetime.fromisoformat(w) - t).total_seconds() / 3600
        if d != day and abs(h) <= 125 and (T.STORE / "field" / f"{d}.npy").exists():
            r.append(np.corrcoef(F.back(read_(d), b0, h)[k], read_(day)[k])[0, 1])
    return len(r) > 1 and float(np.median(r)) < -.5


def beside(day):
    """How the signed field of a day goes with that of every other day within 5 days, both blurred, inside .8 radii"""
    t, k = dt.datetime.fromisoformat(times()[day]), A.R < .8
    read_ = lambda d: A.G(np.nan_to_num(field(d)) * (A.R < .95), 6)  # noqa: E731
    me, out = read_(day)[k], []
    for d, w in times().items():
        h = (dt.datetime.fromisoformat(w) - t).total_seconds() / 3600
        if d != day and abs(h) <= 125:
            out.append((abs(h), d, float(np.corrcoef(F.back(read_(d), M.tilt(t), h)[k], me)[0, 1])))
    return day, sorted(out)


def swaps():
    """All magnetograms here: those that contradict most others within 5 days, or the two nearest"""
    with ProcessPoolExecutor(4) as p:
        S = dict(p.map(beside, sorted(times()), chunksize=8))
    most = {d for d, r in S.items() if len(r) > 1 and np.median([x[2] for x in r]) < -.5}  # finds 1 and 2 July 1983, which bear each other out
    two = {d: [x for x in r if x[1] not in most][:2] for d, r in S.items()}
    near = {d: float(np.mean([x[2] for x in r])) for d, r in two.items() if len(r) == 2}
    bad = {d: two[d] for d, c in near.items() if d in most or c < -.4 and not any(near.get(x[1], 0) < c for x in two[d])}  # of two that contradict each other, the one that contradicts more
    print(len(S), "magnetograms,", sum(len(r) > 1 for r in S.values()), "with two others near")
    with (Path(__file__).parent / "kitt_peak_swapped.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("file", "day", "neighbour", "correlation", "neighbour", "correlation"))
        for d, r in sorted(bad.items()):
            w.writerow((f"{d[2:]}MA.Z", d, *(x for _, n, c in r for x in (n, round(c, 2)))))


def rate(q):
    day, name = q
    ha, t, v, one, all_ = mean(day, name)
    v = -v if swapped(day) else v
    as_laid = right(all_[0], v)
    if name not in ("before", "film"):  # the field moved as a whole to where the predicted strength fits best, never by its sign
        v = A.lay_by_strength(all_[1], v)
    reg = A.G(np.abs(v) * (A.R < .97), 4) > 40
    out = dict(day=day, name=name, main=mains()[day][2], swapped=swapped(day), stretch=number(day) // 28)
    out["mean right, field laid by brightness"] = as_laid
    out |= {f"brightness {k}": x for k, x in areas(M.usual_strength(ha), v).items()}
    for lab, (o, s) in (("one", one), ("mean", all_)):
        out |= {f"{lab} right": right(o, v), f"{lab} right in regions": right(o, v, reg), f"{lab} right outside": right(o, v, ~reg)} | {f"{lab} {k}": x for k, x in areas(s, v).items()}
    return out


def tell(which, *names):
    (STORE / "onto").mkdir(exist_ok=True)
    D_ = [d for d in chosen(which) if all((MAPS / a / f"{n}.npy").exists() for a in names for n in [mains()[d][0], *others(d)])]
    with ProcessPoolExecutor(4) as p:
        list(p.map(join_one, D_))
        R = list(p.map(rate, [(d, a) for a in names for d in D_], chunksize=2))
    print(which, len(D_), "days")
    for lab in [k for k in R[0] if isinstance(R[0][k], float)]:
        f = np.median if "ratio" in lab else np.mean
        print(f"{lab:24s}", {a: round(float(f([r[lab] for r in R if r["name"] == a])), 3) for a in names})
    return R


def yesterday(day):
    """The way of full_disk_teach_film.py on a day kept aside: its network, Mitaka's film alone, its own laying of the field, mean over the days around"""
    main, other = T.aside()[day]
    ha, v = np.load(T.file(main)).astype(np.float32)
    get_map = lambda q: np.load(T.STORE / "maps" / "film" / f"{q['day']}_{q['film']}.npy").astype(np.float32)  # noqa: E731
    t, v, s = dt.datetime.fromisoformat(main["time"]), F.halves(v), get_map(main)
    v, w = -v if swapped(day) else v, np.ones_like(s)
    for q in other:
        h = (dt.datetime.fromisoformat(q["time"]) - t).total_seconds() / 3600
        s, w = s + F.back(get_map(q), main["b0"], h), w + F.back(np.ones_like(v), main["b0"], h)
    return dict(day=day, right=right(s / w, v)) | areas(M.usual_strength(ha), v)


def score(name):
    """Once, on the days kept aside: those never scored before, and those of full_disk_teach_film.py"""
    (STORE / "onto").mkdir(exist_ok=True)
    old = [d for d in chosen("check") if d in T.aside()]
    new = sorted(set(chosen("check") + chosen("fresh")) - set(old))
    with ProcessPoolExecutor(4) as p:
        list(p.map(join_one, old + new, chunksize=2))
        out = list(p.map(rate, [(d, name) for d in old + new], chunksize=2))
        for r, y in zip(out, p.map(yesterday, old)):
            r |= {f"yesterday {k}": x for k, x in y.items() if k != "day"}
    for r in out:
        r["set"] = "old" if r["day"] in old else "new"
    tell_score("days never scored before", [r for r in out if r["set"] == "new"])
    tell_score("the days of full_disk_teach_film.py", [r for r in out if r["set"] == "old"])
    keys = list(dict.fromkeys(k for r in out for k in r))
    with TABLE.open("w", newline="") as f:
        w = csv.DictWriter(f, keys, lineterminator="\n")
        w.writeheader()
        w.writerows({k: round(x, 4) if isinstance(x, float) else x for k, x in r.items()} for r in out)


def compare(new, old):
    """Two sets of networks on every day of the stretches kept aside: those scored before (TABLE) and those never scored"""
    before = {r["day"] for r in csv.DictReader(TABLE.open())}
    days = sorted(d for d in mains() if use(d) == "check")
    with ProcessPoolExecutor(4) as p:
        list(p.map(join_one, days, chunksize=2))
        R = list(p.map(rate, [(d, n) for n in (new, old) for d in days], chunksize=2))
    A_, B_ = ({r["day"]: r for r in R if r["name"] == n} for n in (new, old))
    keep_ = ("day", "stretch", "main", "swapped", "one right", "mean right", "mean right in regions", "mean right outside", "mean area", "mean area_ratio", "mean overlap", "mean overlap_equal")
    out = [{k: A_[d][k] for k in keep_} | {f"{old} {k}": B_[d][k] for k in keep_[4:]} | dict(scored_before=d in before) for d in days]
    with MORE.open("w", newline="") as f:
        w = csv.DictWriter(f, out[0], lineterminator="\n")
        w.writeheader()
        w.writerows({k: round(x, 4) if isinstance(x, float) else x for k, x in r.items()} for r in out)
    for lab, Q in (("all days", out), ("never scored before", [r for r in out if not r["scored_before"]]), ("scored before", [r for r in out if r["scored_before"]])):
        S = sorted({r["stretch"] for r in Q})
        J = np.random.default_rng(0).integers(0, len(S), (4000, len(S)))
        print(f"\n{lab}: {len(Q)} days in {len(S)} stretches; signs turned over on", [r["day"] for r in Q if r["swapped"]])
        for k in ("one right", "mean right", "mean right in regions", "mean right outside", "mean overlap", "mean overlap_equal"):
            m = np.array([[np.mean([r[c] for r in Q if r["stretch"] == s]) for c in (k, f"{old} {k}")] for s in S])
            ci = lambda e: f"{e.mean():.3f} [{np.quantile(e[J].mean(1), .025):+.3f}, {np.quantile(e[J].mean(1), .975):+.3f}]"  # noqa: B023, E731
            print(f"   {k:24s} {new} {ci(m[:, 0])}  {old} {ci(m[:, 1])}  difference {ci(m[:, 0] - m[:, 1])}, better in {(m[:, 0] > m[:, 1]).sum()} of {len(S)}")


def tell_score(lab, R):
    S = sorted({r["stretch"] for r in R})
    J = np.random.default_rng(0).integers(0, len(S), (4000, len(S)))
    by = lambda f: np.array([np.mean([f(r) for r in R if r["stretch"] == s]) for s in S])  # noqa: E731
    ci = lambda e, g=".3f": f"{e.mean():{g}} [{np.quantile(e[J].mean(1), .025):{g}}, {np.quantile(e[J].mean(1), .975):{g}}]"  # noqa: E731
    print(f"\n{lab}: {len(R)} days in {len(S)} stretches, main image from Kanzelhoehe on {sum(r['main'] == 'kso' for r in R)}; plus and minus swapped by Kitt Peak on", [r["day"] for r in R if r["swapped"]])
    for k in ("yesterday right", "one right", "mean right, field laid by brightness", "mean right", "mean right in regions", "mean right outside", "yesterday overlap", "brightness overlap", "one overlap", "mean overlap", "mean overlap_equal"):
        if k in R[0]:
            print(f"   {k:24s}", ci(by(lambda r: r[k])))
    print("    median of predicted over measured area: brightness %.2f, network %.2f" % tuple(np.median([r[k] for r in R]) for k in ("brightness area_ratio", "mean area_ratio")))
    print("    days at .8 or more: %.2f" % np.mean([r["mean right"] >= .8 for r in R]), "stretches %.2f" % (by(lambda r: r["mean right"]) >= .8).mean())
    for a, b in (("mean right", "one right"), ("mean right", "yesterday right"), ("mean overlap", "brightness overlap"), ("mean overlap", "yesterday overlap")):
        if b in R[0]:
            e = by(lambda r: r[a] - r[b])
            print(f"   {a} minus {b}: {ci(e, '+.3f')}, better in {(e > 0).sum()} of {len(e)}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    dict(get=get, fresh=fresh, more=more, tokyo=tokyo, lay=lay, gather=gather, again=again, extend=extend, teach=teach, maps=maps, folds=folds, tell=tell, score=score, compare=compare, swaps=swaps)[sys.argv[1]](*sys.argv[2:])
