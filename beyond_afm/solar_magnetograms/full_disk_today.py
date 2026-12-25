"""The strength of the field learnt on today's images as well: Kanzelhoehe's camera since November 2010 against SDO/HMI, networks of full_disk_strength.py with two answers (sign and strength).

    python beyond_afm/solar_magnetograms/full_disk_today.py get                     images and magnetograms, days kept aside first, two files at a time from each site -> STORE
    python beyond_afm/solar_magnetograms/full_disk_today.py gather                  teaching set
    python beyond_afm/solar_magnetograms/full_disk_today.py teach disk 0 3000       (and 1) going on from full_disk_net.py's networks, taught on 1996 to 2026 for the sign alone
    python beyond_afm/solar_magnetograms/full_disk_today.py teach film 0 3000       (and 1) going on from the networks taught on film for sign and strength
    python beyond_afm/solar_magnetograms/full_disk_today.py maps choose             maps of the days for choosing, all networks
    python beyond_afm/solar_magnetograms/full_disk_today.py tell choose             choices are made here
    python beyond_afm/solar_magnetograms/full_disk_today.py maps test
    python beyond_afm/solar_magnetograms/full_disk_today.py tell test now film      once
    python beyond_afm/solar_magnetograms/full_disk_today.py sun YYYYMMDD            any day since November 2010 -> its map from the images up to 3 days before and after, no magnetogram needed

CHOSEN on 43 days in 12 stretches: "film" (sum of the two main scores 1.607; "now+film" 1.605, "disk" 1.587, "now" 1.434, "old film" 1.399). It goes to the last score: tell test now film.

PROTOCOL, written before any of these maps was scored.
- Versions: "now" (full_disk_net.py's networks for the sign, the usual field at that brightness for the strength), "old film" (networks taught on film for both, as they are), "disk" and "film" (both
  answers taught on here, going on from the first or the second), "now+disk" and "now+film" (log odds for the sign averaged with those of "now", strength from the new networks).
- Kept aside, as for full_disk_net.py: the middle fortnight of every fifth stretch of 28 days, 14 days or more from any day taught. One such stretch in three is for choosing, the others are for one
  last score. The days are those of the list; full_disk_net.py's sign was scored on them before, the strength never, but for 1 November 2026, which is therefore among the days for choosing.
- Chosen: the version with the highest sum of the two main scores on the days for choosing. Main scores: share of the measured field above 30 G within .95 radii whose plus or minus is right, and
  overlap (Dice) of active regions (mean strength over about 40 arcsec above 40 G, within .9 radii); both of the mean over the images up to 3 days before and after, weights as for film.
- Last score, once: the chosen version against "now", means over a stretch's days and then over stretches, 95 % interval by drawing stretches. The new strength is adopted if the interval of the
  difference in overlap lies above 0; the new sign only if that of the share right has its lower end above -.005, otherwise the sign stays with full_disk_net.py's networks.
- Added when "now" and "old film" had been scored on the days for choosing, before anything was taught here and before the test days: places seen beyond .95 radii do not count in the mean (there
  "now" read off strong field at the dark edge), and the overlap of the chosen version is compared with that of "now" from the day's image alone as well, whichever of the two is better.
- Days without an active region have no overlap to score and are left out.

H-alpha: Kanzelhoehe Observatory, University of Graz, Austria. Field: SDO/HMI, courtesy of NASA/SDO and the HMI science team, times 1.4 (SOHO/MDI's scale, full_disk.field).
"""
import csv
import datetime as dt
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import full_disk as D
import full_disk_align as A
import full_disk_film as F
import full_disk_map as M
import full_disk_net as N
import full_disk_strength as W
import full_disk_two_films as Q

STORE, MAPS = D.X.DATA / "full_disk_today", D.X.DATA / "full_disk_today" / "maps"
NETS, NEAR, TEACH = D.X.DATA / "full_disk_today_net", 3, 480  # days either side in the mean; days to teach on, about half of those listed
SUREST = .975  # no place is surer than this
JSOC, FILES = "http://jsoc.stanford.edu", "https://jsoc1.stanford.edu"  # the first sends every file request on to the second


@cache
def days():
    """Days of full_disk.py's list since November 2010 -> use: teach; choose or test in the middle fortnight of every fifth stretch of 28 days, one stretch in three for choosing; as full_disk_net.days"""
    out = {}
    for t in json.loads(D.LIST.read_text()):
        if t["day"] > "20101101" and t.get("r", 0) > D.GOOD:
            s, k = divmod(Q.number(t["day"]), 28)
            if s % 5 == 0 and 7 <= k < 21:
                out[t["day"]] = "choose" if s % 15 == 0 or t["day"] == "20261101" else "test"  # 1 November 2026 was looked at before
            elif s % 5 and not (s % 5 == 1 and k < 7) and not (s % 5 == 4 and k >= 21):
                out[t["day"]] = "teach"
    return out


@cache
def images():
    """Date -> time and address of the observatory's image of that day"""
    f = STORE / "images.json"
    if not f.exists():
        STORE.mkdir(exist_ok=True)
        f.write_text(json.dumps({f"{d:%Y%m%d}": (str(t), u) for y in range(2010, 2027) for d, (t, u) in D.synoptic(y).items()}))
    return json.loads(f.read_text())


def around(day):
    d = dt.datetime.strptime(day, "%Y%m%d")
    return [n for n in (f"{d + dt.timedelta(k):%Y%m%d}" for k in range(-NEAR, NEAR + 1)) if n in images()]


def picture(b, day):
    warnings.filterwarnings("ignore")
    try:
        ha = D.halpha(b)[0]
    except (KeyError, ValueError, OSError, TypeError, IndexError, EOFError) as e:
        return repr(e)[:80]
    np.save(STORE / f"h_{day}.npy", np.clip(np.round(ha * 100), 0, 255).astype(np.uint8))


def magnetogram(b, m, day):
    warnings.filterwarnings("ignore")
    try:
        v = D.field(b, m)
    except (KeyError, ValueError, OSError, TypeError) as e:
        return repr(e)[:80]
    np.save(STORE / f"v_{day}.npy", np.round(M.halves(v)).astype(np.int16))


def get_images(L, cpu):
    def one(day):
        return day, cpu.submit(picture, Q.once(images()[day][1]), day).result()
    return run(one, L, "image")


def get_fields(L, cpu):
    def one(day):
        t = dt.datetime.fromisoformat(images()[day][0])
        j = json.loads(Q.once(f"{JSOC}/cgi-bin/ajax/jsoc_info?op=rs_list&ds=hmi.M_720s%5B{t:%Y.%m.%d_%H:%M:%S}_TAI/12m%5D&key=QUALITY,CRPIX1,CRPIX2,CDELT1,CROTA2,CRLT_OBS,RSUN_OBS&seg=magnetogram"))
        m = {k["name"]: k["values"][0] for k in j.get("keywords", [])}
        if not j.get("count") or "MISSING" in m.values() or not j["segments"][0]["values"][0].endswith(".fits"):
            return day, "none at that time"
        return day, cpu.submit(magnetogram, Q.once(FILES + j["segments"][0]["values"][0]), m, day).result()
    return run(one, L, "magnetogram")


def run(one, L, what):
    """Two at a time; a file that does not come is left out, eight in a row and all stops"""
    bad, row, t0 = {}, 0, dt.datetime.now()
    with ThreadPoolExecutor(2) as p:
        for i, (day, r) in enumerate((d, p.submit(one, d)) for d in L):
            try:
                why = r.result()[1]
                row = 0
            except RuntimeError as e:
                why, row = str(e)[-100:], row + 1
            if why:
                bad[day] = why
            if row == 8:
                p.shutdown(wait=False, cancel_futures=True)
                raise SystemExit(f"{what}: eight failures in a row, stopped: {why}")
            if i % 25 == 0:
                print(what, i, "of", len(L), day, why, (dt.datetime.now() - t0).seconds, "s", flush=True)
    print(what, "done; not there:", bad, flush=True)


def get():
    images()
    U, rng = days(), np.random.default_rng(0)
    kept, teach = [d for d in U if U[d] != "teach"], [d for d in U if U[d] == "teach"]
    teach = [teach[k] for k in rng.permutation(len(teach))[:TEACH]]
    H = [d for d in dict.fromkeys(kept + teach + [n for d in kept for n in around(d)]) if d in images() and not (STORE / f"h_{d}.npy").exists()]
    V = [d for d in kept + teach if d in images() and not (STORE / f"v_{d}.npy").exists()]
    print(len(H), "images,", len(V), "magnetograms to fetch", flush=True)
    with ProcessPoolExecutor(3, get_context("spawn")) as cpu, ThreadPoolExecutor(2) as p:
        for r in [p.submit(get_images, H, cpu), p.submit(get_fields, V, cpu)]:
            r.result()


def ready(use):
    return [d for d in sorted(days()) if days()[d] == use and (STORE / f"h_{d}.npy").exists() and (STORE / f"v_{d}.npy").exists()]


def time(day):
    return dt.datetime.fromisoformat(images()[day][0])


def read(day):
    return np.load(STORE / f"h_{day}.npy").astype(np.float32) / 100


def field(day):
    return np.load(STORE / f"v_{day}.npy").astype(np.float32)


def gather():
    """Teaching set as full_disk_strength.Tiles reads it"""
    L = ready("teach")
    Path(W.SET).mkdir(exist_ok=True)
    np.save(f"{W.SET}/ha_today.npy", np.stack([np.load(STORE / f"h_{d}.npy") for d in L]))
    np.save(f"{W.SET}/field_today.npy", np.stack([np.load(STORE / f"v_{d}.npy") for d in L]))
    Path(f"{W.SET}/list_today.json").write_text(json.dumps([dict(day=d, time=str(time(d)), b0=M.tilt(time(d)), kind="hmi") for d in L]))
    print(len(L), "days", L[0], "to", L[-1])


def teach(name, seed, steps):
    NETS.mkdir(exist_ok=True)
    start = Q.NETS / f"fold{int(seed) + 1}_more_s0.pt" if name == "film" else None
    W.train(f"{name} {seed}", int(seed), int(steps), lambda d: True, NETS / f"{name}_s{seed}.pt", start=start, more="_today")


NAMES = ("now", "old film", "disk", "film")  # full_disk_net.py with brightness for the strength; the networks taught on film as they are; both taught on here


def map_one(q):
    import torch
    torch.set_num_threads(1)
    name, L = q
    net = N.nets() if name == "now" else [W.load(f) for f in ([Q.NETS / f"fold{k}_more_s0.pt" for k in (1, 2)] if name == "old film" else [NETS / f"{name}_s{k}.pt" for k in (0, 1)])]
    for n in L:
        ha, t = read(n), time(n)
        o = M.log_odds(ha, t, M.tilt(t), net) if name == "now" else W.maps(ha, t, M.tilt(t), net)
        np.save(MAPS / name / f"{n}.npy", o.astype(np.float16))


def maps(use, *names):
    for name in names or NAMES:
        (MAPS / name).mkdir(exist_ok=True, parents=True)
        L = sorted({n for d in ready(use) for n in around(d) if (STORE / f"h_{n}.npy").exists() and not (MAPS / name / f"{n}.npy").exists()})
        with ProcessPoolExecutor(4, get_context("spawn")) as p:
            list(p.map(map_one, [(name, L[k::16]) for k in range(16) if L[k::16]]))
        print(name, use, len(L), "images", flush=True)


def matches(day):
    """How well the bright and dark patterns of the images around a day go with its own, turned to its time"""
    L = [n for n in around(day) if n != day and (STORE / f"h_{n}.npy").exists()]
    f = STORE / "near" / f"{day}.json"  # slow to work out and asked for by every comparison
    if f.exists() and list(out := json.loads(f.read_text())) == L:
        return out
    me, t, k, out = A.flat(M.halves(read(day))), time(day), A.R < .8, {}
    for n in L:
        q = F.back(A.flat(M.halves(read(n))), M.tilt(t), (time(n) - t).total_seconds() / 3600)
        out[n] = float(np.corrcoef(A.G(q, 1)[k], A.G(me, 1)[k])[0, 1])
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(out))
    return out


def mean(day, name, near, tail=""):
    """tail: end of the names of the maps, for those of full_disk_added.py that also start from another day. Log odds for plus and strength (gauss) of the day's image and averaged with those of the days around it, weights as for film (full_disk_two_films.mean)"""
    t, square = time(day), np.sqrt(np.maximum(1 - A.R**2, 1e-4)).astype(np.float32)

    def one(n):
        o = np.load(MAPS / name / f"{n}{tail}.npy").astype(np.float32)
        return (o, M.usual_strength(read(n))) if o.ndim == 2 else (o[0], 100 * np.exp(np.clip(o[1], -6, 4)))
    me = one(day)
    O_, S_, W_ = square * me[0], square * me[1], square.copy()
    for n, r in near.items():
        if r >= Q.LEAST:
            h = (time(n) - t).total_seconds() / 3600
            w = np.exp(-abs(h) / 24 / Q.FADE) * F.back(square, M.tilt(t), h) * (F.back((A.R < .95).astype(np.float32), M.tilt(t), h) > .99)  # the last bit of the disk has no brightness to go by
            o, s = (F.back(a, M.tilt(t), h) for a in one(n))
            O_, S_, W_ = O_ + w * o, S_ + w * s, W_ + w
    return me, (O_ / W_, S_ / W_)


def rate(q):
    """All scores of a day: plus and minus from one version, strength from another"""
    day, names = q
    v, near, P = field(day), matches(day), {}
    reg, out = A.G(np.abs(v) * (A.R < .97), 4) > 40, []
    for n in names:
        for part in n.split("+"):
            if part not in P:
                P[part] = mean(day, part, near)
        parts = [P[x] for x in n.split("+")]
        r = dict(day=day, name=n, stretch=Q.number(day) // 28, others=sum(x >= Q.LEAST for x in near.values()))
        for i, lab in enumerate(("one", "mean")):
            o, s = np.mean([p[i][0] for p in parts], 0), parts[-1][i][1]  # "now+disk": both signs averaged, strength of the last
            r |= {f"{lab} right": Q.right(o, v), f"{lab} right in regions": Q.right(o, v, reg), f"{lab} right outside": Q.right(o, v, ~reg)} | {f"{lab} {k}": x for k, x in Q.areas(s, v).items()}
            k = A.R < .9
            r[f"{lab} strength r"] = float(np.corrcoef(A.G(s, 2)[k], A.G(np.abs(v), 2)[k])[0, 1])
        out.append(r)
    return out


def tell(use, *names):
    """Every version by stretches, and its difference from the first with 95 % interval"""
    names = names or ("now", "old film", "disk", "film", "now+disk", "now+film")
    L = [d for d in ready(use) if A.G(np.abs(field(d)) * (A.R < .97), 4)[A.R < .9].max() > 40]
    with ProcessPoolExecutor(4) as p:
        R = [r for q in p.map(rate, [(d, names) for d in L]) for r in q]
    S = sorted({r["stretch"] for r in R})
    J = np.random.default_rng(0).integers(0, len(S), (4000, len(S)))
    ci = lambda e, g: f"{e.mean():{g}} [{np.quantile(e[J].mean(1), .025):{g}}, {np.quantile(e[J].mean(1), .975):{g}}]"  # noqa: E731
    print(use, len(L), "days in", len(S), "stretches,", sum(r["others"] for r in R) / len(R), "other images a day")
    for k in [k for k in R[0] if k.startswith(("one", "mean")) and k not in ("one area", "mean area")]:
        by = {n: np.array([np.mean([r[k] for r in R if r["stretch"] == s and r["name"] == n]) for s in S]) for n in names}
        print(k)
        for n in names:
            e = by[n] - by[names[0]]
            print(f"   {n:10s} {ci(by[n], '.3f')}" + ("" if n == names[0] else f"  against {names[0]} {ci(e, '+.3f')}, better in {(e > 0).sum()} of {len(S)}"))
    if use == "test":
        with (Path(__file__).parent / "full_disk_today.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, R[0], lineterminator="\n")
            w.writeheader()
            w.writerows({k: round(x, 4) if isinstance(x, float) else x for k, x in r.items()} for r in R)


def chance(o):
    """How likely plus or minus is right, from the log odds. On the days for choosing the network's own odds proved true up to .97, above that they promise too much"""
    return np.minimum(1 / (1 + np.exp(-np.abs(o))), SUREST)


def sun(day):
    """A day's map by the new networks: field in gauss (plus and minus), log odds, how likely plus or minus is right (sure) and strength, 410 x 410, north up, west right -> STORE/sun_DAY.npz"""
    STORE.mkdir(exist_ok=True)
    y = dt.datetime.strptime(day, "%Y%m%d")
    if day not in images():
        (STORE / "images.json").write_text(json.dumps(images() | {f"{d:%Y%m%d}": (str(t), u) for d, (t, u) in D.synoptic(y.year).items()}))
        images.cache_clear()
    L = [n for n in around(day) if (STORE / f"h_{n}.npy").exists() or picture(Q.once(images()[n][1]), n) is None]
    if day not in L:
        raise SystemExit(f"{day}: no image")
    (MAPS / "film").mkdir(exist_ok=True, parents=True)
    map_one(("film", [n for n in L if not (MAPS / "film" / f"{n}.npy").exists()]))
    near = matches(day)
    o, s = mean(day, "film", near)[1]
    np.savez_compressed(STORE / f"sun_{day}.npz", field=(s * np.tanh(o / 2)).astype(np.float32), odds=o.astype(np.float32), sure=chance(o).astype(np.float32), strength=s.astype(np.float32), ha=M.halves(read(day)), time=str(time(day)))
    print(STORE / f"sun_{day}.npz", "from", 1 + sum(x >= Q.LEAST for x in near.values()), "images")


def main(a):
    dict(get=get, gather=gather, teach=teach, maps=maps, tell=tell, sun=sun)[a[0]](*a[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
