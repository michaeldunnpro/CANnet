"""What more could be given to the network of full_disk_today.py? Three trials on today's images.

1. Certainty: how often the map is right where the network says it is sure.
2. Other light: Kanzelhoehe's own calcium K images and white-light pictures of the same day, turned to the time of its H-alpha image. (Mitaka's archive, which also has the wings
   of H-alpha, is switched off from 25 December 2026 to 4 January 2027.)
3. Older magnetogram: one of 1 to 10 days before, turned to the day. No longer from images alone.

    python beyond_afm/solar_magnetograms/full_disk_added.py fields             SDO/HMI for fresh days of the stretches kept aside, and for a day or two before some teaching days (two at a time)
    python beyond_afm/solar_magnetograms/full_disk_added.py pictures           calcium and white light for every day that has an H-alpha image (two at a time)

    python beyond_afm/solar_magnetograms/full_disk_added.py gather WHAT        teaching sets (older, light) in /dev/shm
    python beyond_afm/solar_magnetograms/full_disk_added.py teach NAME SEED    NAME: plain, older, light or both
    python beyond_afm/solar_magnetograms/full_disk_added.py maps USE NAMES...  maps of all images that the days for USE (choose, test) need
    python beyond_afm/solar_magnetograms/full_disk_added.py sure USE NAME AGES how often the map is right by how sure it is; AGES, such as 2-3, for older and both
    python beyond_afm/solar_magnetograms/full_disk_added.py sun DAY [OLDER]    the map of any day since August 2010 (YYYYMMDD), with SDO's magnetogram of an OLDER day if one is given
    python beyond_afm/solar_magnetograms/full_disk_added.py tell USE NAMES...  scores and gains of plain, light and film (the networks in use)
    python beyond_afm/solar_magnetograms/full_disk_added.py aged USE NAME      scores and gains of older or both by the age of the magnetogram

How it is judged, written down on 25 December 2026 before any of these networks was taught or scored:

- Four kinds of networks, two of each, all taught on from the ones in use (full_disk_today_net/film_s0, s1) by the same 2,000 steps on the same days, none in the stretches kept aside:
  plain (H-alpha only, so that further teaching alone is not taken for a gain), light (calcium and white light as well), older (a magnetogram 1 to 10 days old as well), both.
  Added when light had been scored on the days for choosing, before any score on the test days: even, as light but with the contrast of the calcium images, which changed with camera and
  filter, brought to one scale (light draws regions 1.2 to 1.5 times too large in 2013 to 2017).
  CHOSEN on 87 days in 12 stretches: "plain+light", signs averaged over the two kinds, strength from light (share right .822, overlap .826; plain .822 .807, light .820 .826, plain+even .822
  .827). On days without a calcium image (6 % of them, most in 2012) the plain networks' map stands in for that of light, and older's for that of both; the overlap of the one stretch
  concerned was .72 with light as it is and .79 with plain; overlap with the stand-in .832. Even the scale of calcium brought nothing and is dropped.
  In teaching each addition is left out at random, so that one network also serves days without it.
- Choices (which addition is used, one image or the mean of the images within 3 days, how sure is turned into a chance) are made on the 12 stretches for choosing only.
- Then each question is asked once on the 24 test stretches. First of all on their fresh days, whose magnetograms were fetched for this and never looked at; then on all their test days,
  90 of which have already been used once, for the choice of the network in use.
- Scores as in full_disk_today.py: share of the field above 30 G within .95 radii with the right plus or minus, overlap (Dice) of active regions. Means over the days of a stretch, then over
  stretches; differences paired, 95 % intervals from drawing stretches anew.
- An older magnetogram is judged by its age (1, 2 to 3, 4 to 6, 7 to 10 days; the youngest there is in each class), against the plain network, against the old magnetogram turned to the day
  by itself (with the network where it saw nothing), and against the simple rule of full_disk_limits.py that adds the two.
  CHOSEN on 87 days in 12 stretches: "joined", the average of the answers of the network with the older magnetogram (the day's image) and of the plain one (mean over the images within 3
  days). Share right and overlap by age: joined .933 .844, .902 .822, .856 .808, .830 .824; the first alone .940 .830, .905 .811, .853 .789, .823 .808; plain .838 .819, .824 .798, .808 .804,
  .817 .818. The first alone with the mean over images as well (2 to 3 days old): .909 .816, three to five times the work.
- Certainty: a table on the choosing days (field-weighted share right against the size of the log odds) says how sure each place is; on the test days it is asked whether what is called 90 %
  sure is right in 90 %, and how much of the field that is.

LAST SCORE, once, 90 fresh days in 24 stretches (README has all): calcium and white light share right .850 to .851, overlap .780 to .816 (+.035 [+.019, +.054]); with a magnetogram 2 to 3 days
old as well share right .851 to .924 (+.073 [+.062, +.085]), 4 to 6 days .848 to .893, 7 to 10 days .857 to .864; places called 80 % sure or more are right for .955 and hold .65 of the field.

Images: Kanzelhoehe Observatory, University of Graz, Austria. Field: courtesy of NASA/SDO and the HMI science team.
"""
import csv
import datetime as dt
import io
import json
import re
import sys
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import full_disk as D
import full_disk_align as A
import full_disk_before_1974 as B
import full_disk_film as F
import full_disk_map as M
import full_disk_strength as W
import full_disk_today as K
import full_disk_two_films as Q

KSO, KINDS = "https://cesar.kso.ac.at", ("calcium", "white")
NETS = D.X.DATA / "full_disk_added_net"
WIDE = dict(plain=0, light=4, even=4, older=4, both=8)
OLDEST, NONE = 10, -32768  # days; marks places that an older magnetogram did not see
FRESH, BEFORE = 4, 110  # fresh days per stretch; teaching days that get a magnetogram of 1 or 2 days before


def middle(day):
    s, k = divmod(Q.number(day), 28)
    return s % 5 == 0 and 7 <= k < 21


def use(day):
    """choose or test, for any day in the middle fortnight of a stretch kept aside, as in full_disk_today.days"""
    return "choose" if Q.number(day) // 28 % 15 == 0 or day == "20261101" else "test"


def shift(day, n):
    return f"{dt.datetime.strptime(day, '%Y%m%d') + dt.timedelta(n):%Y%m%d}"


@cache
def fresh():
    """Days never scored: images are here (they were fetched as neighbours), the magnetogram was not. Up to FRESH in a stretch, drawn by lot"""
    f = K.STORE / "fresh.json"
    if not f.exists():
        S = {}
        for p in sorted(K.STORE.glob("h_*.npy")):
            d = p.stem[2:]
            if middle(d) and d not in K.days():
                S.setdefault(Q.number(d) // 28, []).append(d)
        rng = np.random.default_rng(0)
        f.write_text(json.dumps(sorted(d for L in S.values() for d in rng.permutation(L)[:FRESH].tolist())))
    return json.loads(f.read_text())


def fields():
    teach = K.ready("teach")
    rng = np.random.default_rng(1)
    have = lambda d: (K.STORE / f"v_{d}.npy").exists()  # noqa: E731
    more = [shift(teach[k], -int(rng.integers(1, 3))) for k in rng.permutation(len(teach))[:BEFORE]]
    L = [d for d in dict.fromkeys(rng.permutation(fresh()).tolist() + more) if d in K.images() and not have(d)]
    print(len(fresh()), "fresh days,", len(L), "magnetograms to fetch", flush=True)
    with ProcessPoolExecutor(2, get_context("spawn")) as cpu:
        K.get_fields(L, cpu)


@cache
def listed():
    """Day -> addresses of the observatory's calcium images and, as pictures, white-light images of that day"""
    f = K.STORE / "listed.json"
    if not f.exists():
        def year(q):
            y, k = q
            if k == "calcium":
                u = f"{KSO}/caiis/FITS/synoptic/{y}/"
                return [(k, d, u + n) for n, d in re.findall(r'href="(kanz_caiik_fd_(\d{8})_\d{6}[^"]*)"', Q.once(u).decode("latin1"))]
            s = Q.once(f"{KSO}/synoptic/con_days.php?year={y}").decode("latin1")
            return [(k, d, KSO + n) for n, d in sorted(set(re.findall(r'"(/phokads/JPEG/synoptic/\d{4}/kanz_bband_fd_(\d{8})_\d{4,6}\.jpg)"', s)))]
        out = {}
        with ThreadPoolExecutor(2) as p:
            for k, d, u in (q for L in p.map(year, [(y, k) for y in range(2010, 2027) for k in KINDS]) for q in L):
                out.setdefault(d, {}).setdefault(k, []).append(u)
        f.write_text(json.dumps(out))
    return json.loads(f.read_text())


def when(u):
    d, h = re.search(r"_(\d{8})_(\d{4,6})", u).groups()
    return dt.datetime.strptime(d + h.ljust(6, "0"), "%Y%m%d%H%M%S")


def white(b):
    """The observatory's white-light picture (north up, west right, a strip with words on top) -> brightness on the grid over the usual one at that distance from the centre"""
    a = np.asarray(Image.open(io.BytesIO(b)).convert("L"), np.float32)
    a[:a.shape[0] - a.shape[1]] = 0
    n = a.shape[1] // 2
    on = a > .3 * np.median(a[n - 200:n + 200, n - 200:n + 200])
    L, m = ndimage.label(ndimage.binary_opening(on, iterations=2))
    on = ndimage.binary_fill_holes(L == 1 + np.argmax(ndimage.sum(on, L, range(1, m + 1))))
    (y, x), r = ndimage.center_of_mass(on), np.sqrt(on.sum() / np.pi)
    if not .85 * n < r < n or np.hypot(y - (a.shape[0] - n), x - n) > .05 * n:
        raise ValueError(f"no whole disk: {y:.0f} {x:.0f} {r:.0f}")
    return B.grid(a, dict(y=y, x=x, r=r), 0)


def lay(day, urls, raw):
    """The day's other pictures turned to the time of its H-alpha image: brightness over the usual one times 100, a value per two pixels, 0 where missing"""
    warnings.filterwarnings("ignore")
    t, out, info = K.time(day), np.zeros((len(KINDS), 410, 410), np.uint8), dict(day=day)
    for i, k in enumerate(KINDS):
        if k in raw:
            try:
                q = M.halves(D.halpha(raw[k])[0] if k == "calcium" else white(raw[k]))
            except (KeyError, ValueError, OSError, TypeError, IndexError, EOFError) as e:
                info[k] = repr(e)[:80]
                continue
            h = (when(urls[k]) - t).total_seconds() / 3600
            out[i] = np.clip(np.round(100 * F.back(q, M.tilt(t), h)), 0, 255)
            info[k] = round(h, 2)
            if k == "calcium":  # its bright places are those of H-alpha
                info["match"] = round(float(np.corrcoef(*[A.G(A.flat(x), 2)[A.R < .8] for x in (out[i] / 100, M.halves(K.read(day)))])[0, 1]), 3)
    np.savez_compressed(K.STORE / f"c_{day}.npz", a=out)
    return info


def pictures():
    """Days to teach on first, then days to choose by, then all others"""
    f = K.STORE / "added.json"
    log = json.loads(f.read_text()) if f.exists() else {}
    H, wait = [p.stem[2:] for p in sorted(K.STORE.glob("h_*.npy"))], deque()
    rank = lambda d: (0 if K.days().get(d) == "teach" else 1 if middle(d) and use(d) == "choose" else 2)  # noqa: E731
    L = sorted((d for d in H if not (K.STORE / f"c_{d}.npz").exists()), key=rank)
    print(len(H), "days,", len(L), "to fetch,", sum(d not in listed() for d in L), "without any picture", flush=True)

    def one(day):
        t = K.time(day)
        u = {k: min(v, key=lambda q: abs(when(q) - t)) for k, v in listed().get(day, {}).items()}
        wait.append(cpu.submit(lay, day, u, {k: Q.once(v) for k, v in u.items()}))
        while len(wait) > 6 or wait and wait[0].done():  # the site is not kept waiting for the arithmetic, nor the memory filled
            r = wait.popleft().result()
            log[r["day"]] = r
        return day, None if all(k in u for k in KINDS) else "only " + " ".join(u)
    with ProcessPoolExecutor(2, get_context("spawn")) as cpu:
        K.run(one, L, "pictures")
    log |= {(r := w.result())["day"]: r for w in wait}
    f.write_text(json.dumps(log, indent=0))


def even(a):
    """Factor that brings a calcium image to the usual contrast: the scatter of the quiet network round its neighbourhood is a third as large in 2011 and 2012 as in 2014, and the calcium
    brightness of 100 G with it (as measured on the teaching days)"""
    b = a[0] - A.G(a[0], 6)
    lo, hi = np.percentile(b[A.R < .7], (16, 84))
    return float(np.clip(.054 / max(hi - lo, 1e-3), .5, 4)) if a[0].max() > 0 else 1.


def light(day, factor=None):
    """Four inputs, a value per two pixels: calcium, white light, and where each is there"""
    f = K.STORE / f"c_{day}.npz"
    a = np.load(f)["a"].astype(np.float32) / 100 if f.exists() else np.zeros((2, 410, 410), np.float32)
    return light_inputs(a, factor(a) if factor else 1)


def light_inputs(a, f=1):
    on = a > 0
    return np.stack([np.clip((a[0] - 1) * 3 * f, -3, 3) * on[0], np.clip((a[1] - 1) * 8, -4, 2) * on[1], on[0], on[1]]).astype(np.float32)


def ages(day):
    """Older magnetograms at hand: day -> its age"""
    n = Q.number(day)
    return {e: n - Q.number(e) for e in measured() if 1 <= n - Q.number(e) <= OLDEST}


@cache
def measured():
    return sorted(p.stem[2:] for p in K.STORE.glob("v_*.npy"))


def carried(day, e):
    """Magnetogram of day e turned to the time of another day's image, in gauss; NONE where it did not see"""
    t, u = K.time(day), K.time(e)
    q = (M.tilt(t), (u - t).total_seconds() / 3600, M.tilt(u))
    return np.where(F.back((A.R < .9).astype(np.float32), *q) > .99, np.round(F.back(K.field(e), *q)), NONE).astype(np.int16)


def older_inputs(v, age):
    """Four inputs: field (first one holds plus and minus), its size, where it was seen, its age there"""
    on = v != NONE
    u = np.arcsinh(np.where(on, v, 0) / np.float32(50))
    return np.stack([u, np.abs(u), on, on * np.float32(age / OLDEST)]).astype(np.float32)


def gather(what):
    if not Path(f"{W.SET}/list_today.json").exists():  # else a network may be reading it
        K.gather()
    L = [t["day"] for t in json.loads(Path(f"{W.SET}/list_today.json").read_text())]
    if what == "light":
        np.save(f"{W.SET}/light_today.npy", np.stack([np.load(f)["a"] if (f := K.STORE / f"c_{d}.npz").exists() else np.zeros((2, 410, 410), np.uint8) for d in L]))
        print(sum((K.STORE / f"c_{d}.npz").exists() for d in L), "of", len(L), "days with other pictures")
    else:
        P = [(k, d, e, a) for k, d in enumerate(L) for e, a in ages(d).items()]
        with ProcessPoolExecutor(3, get_context("spawn")) as p:
            np.save(f"{W.SET}/older_today.npy", np.stack(list(p.map(carried, [q[1] for q in P], [q[2] for q in P], chunksize=16))))
        Path(f"{W.SET}/older_today.json").write_text(json.dumps([(q[0], q[3]) for q in P]))
        print(len(P), "older magnetograms for", len({q[0] for q in P}), "of", len(L), "days; by age", np.bincount([q[3] for q in P])[1:])


class Tiles(W.Tiles):
    def __init__(self, name):
        super().__init__(lambda d: True, more="_today")
        self.light = np.load(f"{W.SET}/light_today.npy", mmap_mode="r") if name in ("light", "even", "both") else None
        self.even = [even(a.astype(np.float32) / 100) for a in self.light] if name == "even" else None
        self.older = np.load(f"{W.SET}/older_today.npy", mmap_mode="r") if name in ("older", "both") else None
        self.pairs = {}
        if self.older is not None:
            for i, (k, a) in enumerate(json.loads(Path(f"{W.SET}/older_today.json").read_text())):
                self.pairs.setdefault(k, []).append((i, a))

    def extra(self, k, cut, lead, rng):
        out = []
        if self.light is not None:
            a = self.light[k].astype(np.float32) / 100 * (rng.random(2) > .15)[:, None, None]
            q = light_inputs(a, self.even[k] if self.even else 1)
            q[0] *= rng.uniform(.8, 1.25)
            out += [cut(x) for x in q]
        if self.older is not None:
            if k in self.pairs and rng.random() > .25:
                i, a = self.pairs[k][rng.integers(len(self.pairs[k]))]
                q = older_inputs(self.older[i], a)
                q[0] *= lead
                out += [cut(x) for x in q]
            else:
                out += [np.zeros_like(cut(self.v[k]))] * 4
        return np.stack(out).astype(np.float32) if out else None


def teach(name, seed, steps=2000):
    NETS.mkdir(exist_ok=True)
    W.train(f"{name} {seed}", int(seed), int(steps), None, NETS / f"{name}_s{seed}.pt", start=K.NETS / f"film_s{seed}.pt", tiles=Tiles(name), wide=WIDE[name])


CLASSES = ((1, 1), (2, 3), (4, 6), (7, 10))


def scored(which):
    """Days for choose or test, fresh ones and those used before, with a region on them (as full_disk_today.tell)"""
    L = sorted(set(K.ready(which)) | {d for d in fresh() if use(d) == which and d in measured()})
    return [d for d in L if A.G(np.abs(K.field(d)) * (A.R < .97), 4)[A.R < .9].max() > 40]


def near_by(day):
    return [n for n in K.around(day) if (K.STORE / f"h_{n}.npy").exists()]


def youngest(day):
    """For each class of ages the youngest older magnetogram: (class, day, age)"""
    q = sorted((a, e) for e, a in ages(day).items())
    return [(c, *next((e, a) for a, e in q if c[0] <= a <= c[1])) for c in CLASSES if any(c[0] <= a <= c[1] for a, e in q)]


def map_some(q):
    import torch
    torch.set_num_threads(1)
    name, L = q
    net = [W.load((K.NETS if name == "film" else NETS) / f"{name}_s{k}.pt") for k in (0, 1)]
    for n, e in L:
        t, E = K.time(n), []
        if name in ("light", "even", "both"):
            E.append(light(n, even if name == "even" else None))
        if name in ("older", "both"):
            E.append(older_inputs(carried(n, e), Q.number(n) - Q.number(e)))
        o = W.maps(K.read(n), t, M.tilt(t), net, extra=np.concatenate(E) if E else None, signed={"older": (0,), "both": (4,)}.get(name, ()))
        np.save(file(name, n, e), o.astype(np.float16))


def file(name, n, e=None):
    return K.MAPS / name / (f"{n}_{e}.npy" if e else f"{n}.npy")


def has_calcium(n):
    f = K.STORE / f"c_{n}.npz"
    return f.exists() and np.load(f)["a"][0].max() > 0


def maps(which, *names):
    """older and both: of the day's own image only; older+ and both+: of the images around it as well, for magnetograms 2 to 3 days old"""
    for name in names:
        name, around = name.rstrip("+"), name.endswith("+")
        (K.MAPS / name).mkdir(exist_ok=True, parents=True)
        if name in ("older", "both"):
            L = {(n, e) for d in scored(which) for c, e, _ in youngest(d) for n in (near_by(d) if around and c == (2, 3) else [d]) if 1 <= Q.number(n) - Q.number(e) <= OLDEST}
        else:
            L = {(n, None) for d in scored(which) for n in near_by(d)}
        other = dict(light="plain", even="plain", both="older").get(name)
        gone = [q for q in L if other and not has_calcium(q[0])]
        for q in gone:  # the map of the network without calcium stands in, drawn before
            np.save(file(name, *q), np.load(file(other, *q)))
        L = sorted((n, e) for n, e in L if not file(name, n, e).exists())
        print(name, which, len(L), "maps to draw,", len(gone), "taken from", other)
        t0 = dt.datetime.now()
        with ProcessPoolExecutor(4, get_context("spawn")) as p:
            for i, _ in enumerate(p.map(map_some, [(name, L[k:k + 12]) for k in range(0, len(L), 12)])):
                if i % 10 == 0:
                    print(name, which, min(12 * i + 12, len(L)), "of", len(L), (dt.datetime.now() - t0).seconds, "s", flush=True)


def compare(R, names, keys, what):
    """Means over stretches of rows with day, name and scores, and differences from the first name with 95 % intervals"""
    S = sorted({r["stretch"] for r in R})
    J = np.random.default_rng(0).integers(0, len(S), (4000, len(S)))
    ci = lambda e, g: f"{e.mean():{g}} [{np.quantile(e[J].mean(1), .025):{g}}, {np.quantile(e[J].mean(1), .975):{g}}]"  # noqa: E731
    print(f"{what}: {len({r['day'] for r in R})} days in {len(S)} stretches")
    for k in keys:
        by = {n: np.array([np.mean([r[k] for r in R if r["stretch"] == s and r["name"] == n]) for s in S]) for n in names}
        print("  " + k)
        for n in names:
            e = by[n] - by[names[0]]
            print(f"     {n:8s} {ci(by[n], '.3f')}" + ("" if n == names[0] else f"  against {names[0]} {ci(e, '+.3f')}, better in {(e > 0).sum()} of {len(S)}"), flush=True)


def save(R, f):
    with (Path(__file__).parent / f).open("w", newline="") as g:
        w = csv.DictWriter(g, R[0], lineterminator="\n")
        w.writeheader()
        w.writerows({k: round(x, 4) if isinstance(x, float) else x for k, x in r.items()} for r in R)


def tell(which, *names):
    """Networks that need no older magnetogram"""
    with ProcessPoolExecutor(4) as p:
        R = [dict(r, fresh=r["day"] in fresh()) for q in p.map(K.rate, [(d, names) for d in scored(which)]) for r in q]
    keys = ("mean right", "mean right in regions", "mean right outside", "mean overlap", "mean overlap_equal", "mean strength r", "one right", "one overlap")
    for L, what in (([r for r in R if r["fresh"]], f"{which}, fresh days"), (R, f"{which}, all days")):
        compare(L, names, keys, what)
    if which == "test":
        save(R, "full_disk_added.csv")


def rate_older(q):
    """A day with each class of older magnetogram: the network without it, the old field by itself, the simple rule, the taught network with one image and with the mean"""
    day, name = q
    v, near, out = K.field(day), K.matches(day), []
    base = K.mean(day, "plain" if name == "older" else "light", near)[1]
    for c, e, a in youngest(day):
        u = carried(day, e)
        see, u = u != NONE, np.where(u != NONE, u, 0).astype(np.float32)
        u15 = np.where(see, A.G(u, 1.5), 0)
        some = {n: r for n, r in near.items() if 1 <= Q.number(n) - Q.number(e) <= OLDEST}
        whole = all((K.MAPS / name / f"{n}_{e}.npy").exists() for n in some)
        one, many = K.mean(day, name, some if whole else {}, f"_{e}")
        P = dict(without=base, old=(np.where(see, u15, base[0]), np.where(see, np.abs(u), base[1])), rule=(base[0] + np.clip(u15 / 15, -3, 3), np.where(see, (np.abs(u) + base[1]) / 2, base[1])), one=one, joined=((one[0] + base[0]) / 2, (one[1] + base[1]) / 2)) | (dict(mean=many) if whole else {})
        for n, (o, s) in P.items():
            out.append(dict(day=day, stretch=Q.number(day) // 28, name=n, ages=f"{c[0]}-{c[1]}", age=a, seen=float((see * np.abs(v) * (np.abs(v) > 30) * (A.R < M.EDGE)).sum() / (np.abs(v) * (np.abs(v) > 30) * (A.R < M.EDGE)).sum()),
                            right=Q.right(o, v), right_seen=Q.right(o, v, see), right_unseen=Q.right(o, v, ~see), overlap=Q.areas(s, v)["overlap"], fresh=day in fresh()))
    return out


def aged(which, name="older"):
    with ProcessPoolExecutor(4) as p:
        R = [r for q in p.map(rate_older, [(d, name) for d in scored(which)]) for r in q]
    names = ("without", "old", "rule", "one", "mean", "joined")
    for L, what in (([r for r in R if r["fresh"]], f"{which}, fresh days"), (R, f"{which}, all days")):
        for c in CLASSES:
            q = [r for r in L if r["ages"] == f"{c[0]}-{c[1]}"]
            if len({r["stretch"] for r in q}) > 2:
                print(f"\n{name}, magnetogram {c[0]} to {c[1]} days old, seen part of the field {np.mean([r['seen'] for r in q]):.2f}")
                n_days = len({r["day"] for r in q})
                full = [n for n in names if sum(r["name"] == n for r in q) == n_days]
                compare(q, full, ("right", "right_seen", "right_unseen", "overlap"), what)
    if which == "test":
        save(R, f"full_disk_added_{name}.csv")


def answer(day, name, e=None):
    """Log odds and strength as chosen. name: one kind of network, two joined by + (signs averaged, strength of the last), or, with an older magnetogram of day e, older or both"""
    near = K.matches(day)
    if e:
        one, base = K.mean(day, name, {}, f"_{e}")[0], K.mean(day, "plain" if name == "older" else "light", near)[1]
        return (one[0] + base[0]) / 2, (one[1] + base[1]) / 2
    P = [K.mean(day, n, near)[1] for n in name.split("+")]
    return np.mean([o for o, _ in P], 0), P[-1][1]


def sure_one(q):
    day, name, e = q
    v, o = K.field(day), answer(day, name, e)[0]
    k = (np.abs(v) > 30) & (A.R < M.EDGE)
    return Q.number(day) // 28, K.chance(o[k]), np.abs(v[k]), (o > 0)[k] == (v > 0)[k]


def sure(which, name="film", ages=None):
    """ages: for older and both, the class of ages, such as 2-3"""
    L = [(d, None) for d in scored(which)] if ages is None else [(d, e) for d in scored(which) for c, e, _ in youngest(d) if ages == f"{c[0]}-{c[1]}"]
    with ProcessPoolExecutor(4) as p:
        R = list(p.map(sure_one, [(d, name, e) for d, e in L]))
    for only, what in ((True, "fresh days"), (False, "all days")):
        q = [r for (d, _), r in zip(L, R) if not only or d in fresh()]
        T = sorted({r[0] for r in q})
        J = np.random.default_rng(0).integers(0, len(T), (4000, len(T)))

        def part(lo, hi):
            """Share of the field that is given such a chance, how much of that is right, and the chance promised: means over the days of a stretch, then ratio of sums over stretches"""
            g = lambda c, w, r: np.array([(w * (k := (c >= lo) & (c < hi))).sum(), (w * k * r).sum(), (w * k * c).sum()]) / w.sum()  # noqa: E731
            m = np.array([np.mean([g(*r[1:]) for r in q if r[0] == s], 0) for s in T])
            b = m[J].mean(1)
            return m.mean(0), np.quantile(b[:, 1] / b[:, 0], (.025, .975))
        print(f"{name}, {which}, {what}: {len(q)} in {len(T)} stretches")
        for lo, hi in ((.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, .95), (.95, 1), (.8, 1), (.9, 1), (.5, 1)):
            m, c = part(lo, hi)
            print(f"   said {lo:.2f} to {hi:.2f} (mean {m[2] / m[0]:.3f}): right {m[1] / m[0]:.3f} [{c[0]:.3f}, {c[1]:.3f}], {m[0]:.2f} of the field")


def sun(day, older=None):
    """A day's map from the images of Kanzelhoehe up to 3 days before and after (H-alpha, calcium, white light) and, if a day is given for it, SDO's magnetogram of 1 to 10 days before.
    -> STORE/added_DAY.npz as full_disk_today.py's sun: field in gauss, log odds, how likely plus or minus is right (sure), strength; 410 x 410, north up, west right"""
    K.STORE.mkdir(exist_ok=True)
    f = K.STORE / "listed.json"
    if day not in K.images() or day not in listed():
        y = dt.datetime.strptime(day, "%Y%m%d").year
        (K.STORE / "images.json").write_text(json.dumps(K.images() | {f"{d:%Y%m%d}": (str(t), u) for d, (t, u) in D.synoptic(y).items()}))
        f.unlink(missing_ok=True)
        K.images.cache_clear(), listed.cache_clear()
    L = [n for n in K.around(day) if (K.STORE / f"h_{n}.npy").exists() or K.picture(Q.once(K.images()[n][1]), n) is None]
    if day not in L:
        raise SystemExit(f"{day}: no H-alpha image")
    for n in L:
        if not (K.STORE / f"c_{n}.npz").exists():
            u = {k: min(v, key=lambda q: abs(when(q) - K.time(n))) for k, v in listed().get(n, {}).items()}  # noqa: B023
            lay(n, u, {k: Q.once(v) for k, v in u.items()})
    for name in ("plain", "light"):
        (K.MAPS / name).mkdir(exist_ok=True, parents=True)
        todo = [(n, None) for n in L if not file(name, n).exists()]
        for n, _ in [q for q in todo if name == "light" and not has_calcium(q[0])]:
            np.save(file(name, n), np.load(file("plain", n)))
        map_some((name, [q for q in todo if not file(name, *q).exists()]))
    name = "both" if has_calcium(day) else "older"
    if older:
        if not 1 <= Q.number(day) - Q.number(older) <= OLDEST:
            raise SystemExit("the older magnetogram has to be 1 to 10 days older")
        if not (K.STORE / f"v_{older}.npy").exists():
            with ProcessPoolExecutor(1, get_context("spawn")) as cpu:
                K.get_fields([older], cpu)
        (K.MAPS / name).mkdir(exist_ok=True, parents=True)
        if not file(name, day, older).exists():
            map_some((name, [(day, older)]))
    o, s = answer(day, name, older) if older else answer(day, "plain+light")
    f = K.STORE / f"added_{day}.npz"
    np.savez_compressed(f, field=(s * np.tanh(o / 2)).astype(np.float32), odds=o.astype(np.float32), sure=K.chance(o).astype(np.float32), strength=s.astype(np.float32), ha=M.halves(K.read(day)), time=str(K.time(day)))
    print(f, "from", len(L), "days of images" + (f" and the magnetogram of {older}" if older else ""))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    dict(fields=fields, pictures=pictures, gather=gather, teach=teach, maps=maps, tell=tell, aged=aged, sure=sure, sun=sun)[sys.argv[1]](*sys.argv[2:])
