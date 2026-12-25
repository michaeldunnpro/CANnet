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
    python beyond_afm/solar_magnetograms/full_disk_added.py sure USE NAME      how often the map is right by how sure it is
    python beyond_afm/solar_magnetograms/full_disk_added.py tell USE NAMES...  scores and gains

How it is judged, written down on 25 December 2026 before any of these networks was taught or scored:

- Four kinds of networks, two of each, all taught on from the ones in use (full_disk_today_net/film_s0, s1) by the same 2,000 steps on the same days, none in the stretches kept aside:
  plain (H-alpha only, so that further teaching alone is not taken for a gain), light (calcium and white light as well), older (a magnetogram 1 to 10 days old as well), both.
  In teaching each addition is left out at random, so that one network also serves days without it.
- Choices (which addition is used, one image or the mean of the images within 3 days, how sure is turned into a chance) are made on the 12 stretches for choosing only.
- Then each question is asked once on the 24 test stretches. First of all on their fresh days, whose magnetograms were fetched for this and never looked at; then on all their test days,
  90 of which have already been used once, for the choice of the network in use.
- Scores as in full_disk_today.py: share of the field above 30 G within .95 radii with the right plus or minus, overlap (Dice) of active regions. Means over the days of a stretch, then over
  stretches; differences paired, 95 % intervals from drawing stretches anew.
- An older magnetogram is judged by its age (1, 2 to 3, 4 to 6, 7 to 10 days; the youngest there is in each class), against the plain network, against the old magnetogram turned to the day
  by itself (with the network where it saw nothing), and against the simple rule of full_disk_limits.py that adds the two.
- Certainty: a table on the choosing days (field-weighted share right against the size of the log odds) says how sure each place is; on the test days it is asked whether what is called 90 %
  sure is right in 90 %, and how much of the field that is.

Images: Kanzelhoehe Observatory, University of Graz, Austria. Field: courtesy of NASA/SDO and the HMI science team.
"""
import datetime as dt
import io
import json
import re
import sys
import warnings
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
NETS = D.STORE.parent / "full_disk_added_net"
WIDE = dict(plain=0, light=4, older=4, both=8)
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
    H = [p.stem[2:] for p in sorted(K.STORE.glob("h_*.npy"))]
    rank = lambda d: (0 if K.days().get(d) == "teach" else 1 if middle(d) and use(d) == "choose" else 2)  # noqa: E731
    L = sorted((d for d in H if d not in log), key=rank)
    print(len(H), "days,", len(L), "to fetch,", sum(d not in listed() for d in L), "without any picture", flush=True)

    def one(day):
        t = K.time(day)
        u = {k: min(v, key=lambda q: abs(when(q) - t)) for k, v in listed().get(day, {}).items()}
        log[day] = cpu.submit(lay, day, u, {k: Q.once(v) for k, v in u.items()}).result()
        if len(log) % 10 == 0:
            f.write_text(json.dumps(dict(log), indent=0))
        return day, None if all(k in u for k in KINDS) else "only " + " ".join(u)
    with ProcessPoolExecutor(2, get_context("spawn")) as cpu:
        K.run(one, L, "pictures")
    f.write_text(json.dumps(log, indent=0))


def light(day):
    """Four inputs, a value per two pixels: calcium, white light, and where each is there"""
    f = K.STORE / f"c_{day}.npz"
    a = np.load(f)["a"].astype(np.float32) / 100 if f.exists() else np.zeros((2, 410, 410), np.float32)
    return light_inputs(a)


def light_inputs(a):
    on = a > 0
    return np.stack([np.clip((a[0] - 1) * 3, -3, 3) * on[0], np.clip((a[1] - 1) * 8, -4, 2) * on[1], on[0], on[1]]).astype(np.float32)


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
    if what == "older":
        K.gather()
    L = [t["day"] for t in json.loads(Path(f"{W.SET}/list_today.json").read_text())]
    if what == "light":
        np.save(f"{W.SET}/light_today.npy", np.stack([np.load(f)["a"] if (f := K.STORE / f"c_{d}.npz").exists() else np.zeros((2, 410, 410), np.uint8) for d in L]))
        print(sum((K.STORE / f"c_{d}.npz").exists() for d in L), "of", len(L), "days with other pictures")
    else:
        P = [(k, d, e, a) for k, d in enumerate(L) for e, a in ages(d).items()]
        with ProcessPoolExecutor(2, get_context("spawn")) as p:
            np.save(f"{W.SET}/older_today.npy", np.stack(list(p.map(carried, [q[1] for q in P], [q[2] for q in P], chunksize=16))))
        Path(f"{W.SET}/older_today.json").write_text(json.dumps([(q[0], q[3]) for q in P]))
        print(len(P), "older magnetograms for", len({q[0] for q in P}), "of", len(L), "days; by age", np.bincount([q[3] for q in P])[1:])


class Tiles(W.Tiles):
    def __init__(self, name):
        super().__init__(lambda d: True, more="_today")
        self.light = np.load(f"{W.SET}/light_today.npy", mmap_mode="r") if name in ("light", "both") else None
        self.older = np.load(f"{W.SET}/older_today.npy", mmap_mode="r") if name in ("older", "both") else None
        self.pairs = {}
        if self.older is not None:
            for i, (k, a) in enumerate(json.loads(Path(f"{W.SET}/older_today.json").read_text())):
                self.pairs.setdefault(k, []).append((i, a))

    def extra(self, k, cut, lead, rng):
        out = []
        if self.light is not None:
            a = self.light[k].astype(np.float32) / 100 * (rng.random(2) > .15)[:, None, None]
            q = light_inputs(a)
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


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    dict(fields=fields, pictures=pictures, gather=gather, teach=teach)[sys.argv[1]](*sys.argv[2:])
