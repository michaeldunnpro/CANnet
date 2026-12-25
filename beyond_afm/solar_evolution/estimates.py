"""The hand-over: the only file here that knows the identification network. One H-alpha image in, one estimated map out, each day by itself.

The network (solar_magnetograms/full_disk_strength.py, weights full_disk_added_net/plain_s0 and s1) sees a single H-alpha image of the Sun and nothing else: no other day, no other light, no
magnetogram. What it says of a day is written to data/solar_evolution/estimates/DAY.npz: 410 x 410, north up, west right, log odds for plus and log strength (100 gauss, along the line of sight).
Everything else in this folder reads those files and days.json (time of each) through maps.py, and never an image.

    python beyond_afm/solar_evolution/estimates.py draw DAYS...       maps for days since August 2010 (YYYYMMDD, or a file with a list); fetches images that are missing, two at a time
    python beyond_afm/solar_evolution/estimates.py past               maps of the months round the days for scoring, for history.py; the images are not kept
    python beyond_afm/solar_evolution/estimates.py months DAY         the same for one day, every third day of the 68 days before it
    python beyond_afm/solar_evolution/estimates.py teach PART SEED    the same network taught without one part (a, b) of its teaching days

Why a and b: the network has seen the magnetograms of its teaching days, so its maps are too good there (.883 of the field right on one image, .831 on days kept aside). A model that learnt from
those would trust the network too much. So its teaching days are drawn by networks that were taught without them: two halves by stretches of 28 days, stretch % 5 in (1, 2) and in (3, 4).
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solar_magnetograms"))
import full_disk_added as Z  # noqa: E402
import full_disk_map as M  # noqa: E402
import full_disk_strength as W  # noqa: E402
import full_disk_today as K  # noqa: E402
import full_disk_two_films as Q  # noqa: E402
from maps import HERE, MAPS, PAST, write  # noqa: E402

NETS = HERE / "net_without"
PART = {1: "a", 2: "a", 3: "b", 4: "b"}


def part(day):
    return PART.get(Q.number(day) // 28 % 5)


def teach(p, seed, steps=2500):
    NETS.mkdir(parents=True, exist_ok=True)
    W.train(f"without {p} {seed}", int(seed), int(steps), lambda d: part(d) != p, NETS / f"{p}_s{seed}.pt", start=Q.NETS / f"fold{int(seed) + 1}_more_s0.pt", more="_today")


def some(q):
    import torch
    torch.set_num_threads(1)
    p, L = q
    net = [W.load(NETS / f"{p}_s{k}.pt" if p else Z.NETS / f"plain_s{k}.pt") for k in (0, 1)]
    for n in L:
        t = K.time(n)
        f = Z.file("plain", n)
        write(n, np.load(f) if not p and f.exists() else W.maps(K.read(n), t, M.tilt(t), net))


def _past(q):
    """From the file of one image straight to its map, the image is not kept"""
    import torch
    torch.set_num_threads(1)
    n, b = q
    global LOADED
    p = part(n)
    try:
        LOADED = {} if "LOADED" not in globals() else LOADED
        LOADED[p] = LOADED.get(p) or [W.load(NETS / f"{p}_s{k}.pt" if p else Z.NETS / f"plain_s{k}.pt") for k in (0, 1)]
        t = K.time(n)
        ha = np.clip(np.round(K.D.halpha(b)[0] * 100), 0, 255).astype(np.float32) / 100
        write(n, W.maps(ha, t, M.tilt(t), LOADED[p]), PAST)
    except (KeyError, ValueError, OSError, TypeError, IndexError, EOFError) as e:
        return f"{n} {e!r}"[:80]


def past(before=62, after=34, every=3, cpus=3):
    """history.py's further days: every third day in the two rotations before and the one after each day for choosing or testing -> data/solar_evolution/past, two files at a time"""
    import truth as T
    scored = [T.number(d) for d in T.measured() if T.number(d) // 28 % 5 == 0 and 7 <= T.number(d) % 28 < 21]  # as in evaluate.kind
    fill({k for d in scored for k in range(d - int(before), d + int(after) + 1)}, int(every), int(cpus))


def months(day, before=68):
    fill(range(Q.number(day) - int(before), Q.number(day) - 11), 3, 3)


def fill(U, every, cpus):
    """Maps for days (numbers) that have none within `every` days"""
    import datetime as dt
    import time
    from concurrent.futures import ThreadPoolExecutor

    PAST.mkdir(exist_ok=True)
    name = lambda k: f"{dt.date.fromordinal(k):%Y%m%d}"  # noqa: E731
    have = {Q.number(p.stem) for f in (MAPS, PAST) for p in f.glob("*.npz")}
    L, near = [], sorted(have)
    for k in sorted(U):
        if name(k) in K.images() and k not in have and min((abs(k - x) for x in near[max(np.searchsorted(near, k) - 1, 0):][:2]), default=99) >= every - 1 and (not L or k - L[-1] >= every):
            L.append(k)
    L = [name(k) for k in np.random.default_rng(0).permutation(L)]
    print(len(L), "images to fetch", flush=True)
    t0, bad = time.time(), []
    with ThreadPoolExecutor(2) as net, ProcessPoolExecutor(cpus, get_context("spawn")) as cpu:
        def one(n):
            try:
                b = Q.once(K.images()[n][1])
            except RuntimeError as e:
                return f"{n} {e}"[-80:]
            return cpu.submit(_past, (n, b)).result()
        for i, r in enumerate(net.map(one, L)):
            bad += [r] if r else []
            if i % 50 == 0:
                print(i, len(bad), bad[-1:], f"{time.time() - t0:.0f} s", flush=True)
    print("done", len(bad), "not there", flush=True)


def index():
    """Time of every map there is"""
    (HERE / "days.json").write_text(json.dumps({n: str(K.time(n)) for n in sorted(p.stem for p in MAPS.glob("*.npz"))}))


def draw(*days, cpus=4, fetch=True):
    MAPS.mkdir(parents=True, exist_ok=True)
    L = [d for a in days for d in (Path(a).read_text().split() if Path(a).exists() else [a])]
    L = [d for d in L if d in K.images() and not (MAPS / f"{d}.npz").exists()]
    with ProcessPoolExecutor(int(cpus), get_context("spawn")) as p:
        if fetch:
            K.get_images([d for d in L if not (K.STORE / f"h_{d}.npy").exists()], p)
        L = [d for d in L if (K.STORE / f"h_{d}.npy").exists()]
        list(p.map(some, [(k, L_[i:i + 12]) for k in (None, "a", "b") if (L_ := [d for d in L if part(d) == k]) for i in range(0, len(L_), 12)]))
    index()
    print(len(L), "maps drawn,", len(list(MAPS.glob("*.npz"))), "in all")


if __name__ == "__main__":
    dict(draw=draw, teach=teach, past=past, months=months)[sys.argv[1]](*sys.argv[2:])
