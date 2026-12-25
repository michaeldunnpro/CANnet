"""The hand-over: the only file here that knows the identification network. One H-alpha image in, one estimated map out, each day by itself.

The network (solar_magnetograms/full_disk_strength.py, weights full_disk_added_net/plain_s0 and s1) sees a single H-alpha image of the Sun and nothing else: no other day, no other light, no
magnetogram. What it says of a day is written to data/solar_evolution/estimates/DAY.npz: 410 x 410, north up, west right, log odds for plus and log strength (100 gauss, along the line of sight).
Everything else in this folder reads those files and days.json (time of each) through maps.py, and never an image.

    python beyond_afm/solar_evolution/estimates.py draw DAYS...       maps for days since August 2010 (YYYYMMDD, or a file with a list); fetches images that are missing, two at a time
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
from maps import HERE, MAPS, write  # noqa: E402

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
    dict(draw=draw, teach=teach)[sys.argv[1]](*sys.argv[2:])
