"""The mean of the maps of neighbouring days, tried on the film of 1957 to 1973: does it lift the share of sunspots with the right plus or minus?

    python beyond_afm/solar_magnetograms/full_disk_days.py get       H-alpha of up to DAYS days before and after each of the 25 days of before_1974_spots.txt
    python beyond_afm/solar_magnetograms/full_disk_days.py lay       onto the grid -> STORE/around
    python beyond_afm/solar_magnetograms/full_disk_days.py score [ha]    -> data/full_disk_days_1957_1973.csv

Fixed before any score of this kind was seen on film (on the unseen days of 2015 to 2026 the mean had helped, see full_disk_extra.py; the same 541 spots were scored once before,
with single images, in full_disk_before_1974.py):
- One image a day, the one nearest to the hour of the middle image, from the days within 3 days of it, as in full_disk_extra.py. The network is the current one, unchanged.
- Film is turned by an unknown angle. The turn of each neighbour is the one, within 30 degrees of upright, that lays its bright and dark patterns best on those of the middle image,
  turned with the Sun. No spot and no polarity is used. A neighbour counts if that correlation is at least LEAST.
- Log odds are averaged with equal weights, places out of view left out. Spots, times and shares as in full_disk_before_1974.py. Intervals by drawing days.
"""
import csv
import datetime as dt
import re
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context

import numpy as np
from PIL import Image
from scipy import ndimage

import closed_sites
import dot_mdi
import full_disk as D
import full_disk_before_1974 as B
import full_disk_film as F

DAYS, LEAST = 3, .15
FILM, OUT = B.STORE / "around", D.X.DATA / "full_disk_days_1957_1973.csv"
URL = "https://solarwww.mtk.nao.ac.jp/mitaka_solar/ha-fulldisk/largeimg_p"


def seen(name):
    """Time of a film image, UT; the names carry Japan's time"""
    return dt.datetime.strptime("19" + name[2:12], "%Y%m%d%H%M") - dt.timedelta(hours=9)


def read(u):
    closed_sites.check(u)
    return subprocess.run(["curl", "-sSfL", "-m", "60", u], capture_output=True).stdout


def get():
    FILM.mkdir(exist_ok=True, parents=True)
    Q = B.days()
    years = sorted({q["seen"].year for q in Q})
    with ThreadPoolExecutor(3) as p:
        L = [n for t in p.map(lambda y: read(f"{URL}/{y}/"), years) for n in sorted(set(re.findall(r'href="(hm\d{10})\.jpg"', t.decode("latin1"))))]
        want = []
        for q in Q:
            for k in range(-DAYS, DAYS + 1):
                t = q["seen"] + dt.timedelta(days=k)
                n = min(L, key=lambda n: abs(seen(n) - t))
                if k and abs(seen(n) - t) < dt.timedelta(hours=12):
                    want.append((q["day"], n))
        for (day, n), b in zip(want, p.map(lambda w: read(f"{URL}/19{w[1][2:4]}/{w[1]}.jpg"), want)):
            if b:
                (FILM / f"{day}_{n}.jpg").write_bytes(b)
    print(len(want), "images round", len({d for d, _ in want}), "days")


def soft(ha):
    return ndimage.gaussian_filter(np.where(np.hypot(*D.GRID) < .97, np.clip(ha, .6, 1.5) - 1, 0), 4)[::4, ::4]


def lay_one(f):
    import full_disk_map as M
    warnings.filterwarnings("ignore")
    day, n = f.stem.split("_")
    with np.load(B.STORE / f"{day}.npz") as z:
        mid, when = z["ha"], dt.datetime.fromisoformat(str(z["when"]))
    t, a = seen(n), np.asarray(Image.open(f).convert("L"), np.float32)
    G = [d for d in B.disks(a) if 40 <= d["grey"] <= 235]
    if not G:
        return day, n, 0, 0, 0
    P, hours = dot_mdi.tilt(f"{t:%Y%m%d}"), (t - when).total_seconds() / 3600
    # the middle image as it would look at the neighbour's time
    y, x, on = F.turn(M.tilt(t), -hours)
    m = soft(mid)
    m = ndimage.map_coordinates(m, [(2 * y[::2, ::2] + .5) / 4, (2 * x[::2, ::2] + .5) / 4], order=1)
    k = on[::2, ::2] & (np.hypot(*D.GRID)[::4, ::4] < .85)
    s = soft(np.mean([B.grid(a, d, P) for d in G], 0))
    T = np.arange(-30, 30.1, .5)
    r = [np.corrcoef(ndimage.rotate(s, -t1, reshape=False, order=1)[k], m[k])[0, 1] for t1 in T]
    turn = -float(T[int(np.argmax(r))])
    ha = np.mean([B.grid(a, d, P + turn) for d in G], 0).astype(np.float32)
    check = np.corrcoef(soft(ha)[k], m[k])[0, 1]
    np.savez_compressed(f.with_suffix(".npz"), ha=ha, b0=M.tilt(t), hours=hours, r=check, turn=turn)
    return day, n, turn, round(float(max(r)), 3), round(float(check), 3)


def lay():
    with ProcessPoolExecutor(3) as p:
        for q in p.map(lay_one, sorted(FILM.glob("*.jpg"))):
            print(*q, flush=True)


def network(day):
    import full_disk_map as M
    import full_disk_net as N
    with np.load(B.STORE / f"{day}.npz") as z:
        when, b0, S = dt.datetime.fromisoformat(str(z["when"])), float(z["b0"]), z["spots"]
        maps, W = [M.log_odds(z["ha"], when, b0, B.NETS)], [np.ones((D.HALF, D.HALF), np.float32)]
    for f in sorted(FILM.glob(f"{day}_*.npz")):
        with np.load(f) as z:
            if z["r"] >= LEAST:
                o = M.log_odds(z["ha"], when + dt.timedelta(hours=float(z["hours"])), float(z["b0"]), B.NETS)
                maps.append(F.back(o, b0, float(z["hours"])))
                W.append(F.back(np.ones_like(o), b0, float(z["hours"])))
    y, x = (M.halves(g) for g in D.GRID)
    mean = sum(maps) / np.maximum(sum(W), 1e-6)
    said = lambda o: [round(float(o[np.hypot(y - n, x - w) < B.NEAR].mean()), 3) for n, w in S[:, :2]]  # noqa: E731
    lead = N.cycle(when, N.latitude(S[:, 0], S[:, 1], b0))
    middle = np.array([S[S[:, 4] == g, 1].mean() for g in S[:, 4]])
    return [dict(day=day, images=len(maps), measured=int(s[2]), strength=s[3] * 100, one=a, mean=b, leading=int(c), cut=int(c if s[1] >= m - 1e-9 else -c))
            for s, a, b, c, m in zip(S, said(maps[0]), said(mean), lead, middle)]


def start(arm):
    B.start()
    if arm:
        import full_disk_extra as X
        B.NETS = X.nets(arm)


def score(arm=""):
    """arm: "ha" takes the networks taught on with Tokyo's H-alpha of 2015 to 2026 (full_disk_extra.py), a third look at the same spots"""
    with ProcessPoolExecutor(4, get_context("spawn"), start, (arm,)) as p:
        T = [t for r in p.map(network, [q["day"] for q in B.days()]) for t in r]
    with open(OUT.with_stem(OUT.stem + ("_" + arm if arm else "")), "w", newline="") as f:
        w = csv.DictWriter(f, T[0])
        w.writeheader()
        w.writerows(T)
    m, day = np.array([t["measured"] for t in T]), np.array([t["day"] for t in T])
    ok = {k: np.sign([t[k] for t in T]) == m for k in ("one", "mean", "leading", "cut")}
    names, rng = np.unique(day), np.random.default_rng(0)
    N = np.array([(day == d).sum() for d in names])
    R = {k: np.array([v[day == d].sum() for d in names]) for k, v in ok.items()}
    J = rng.integers(0, len(names), (4000, len(names)))
    ci = lambda a: "[%+.3f, %+.3f]" % tuple(np.quantile(a[J].sum(1) / N[J].sum(1), (.025, .975)))  # noqa: E731
    print(len(T), "spots,", len(names), "days, images a day", {str(d): next(t["images"] for t in T if t["day"] == d) for d in names})
    for k in R:
        print(f"{k:8s} {R[k].sum() / N.sum():.3f} {ci(R[k])}")
    for a, b in (("mean", "one"), ("mean", "cut"), ("one", "cut")):
        print(f"{a} minus {b}: {(R[a] - R[b]).sum() / N.sum():+.3f} {ci(R[a] - R[b])}, days better {(R[a] > R[b]).sum()}, worse {(R[a] < R[b]).sum()}")
    for k in ("one", "mean"):
        s = np.abs([t[k] for t in T]) > np.log(9)
        print(k, f"more than 90 % sure: {s.sum()} spots, {ok[k][s].mean():.3f} right")


if __name__ == "__main__":
    dict(get=get, lay=lay, score=score)[sys.argv[1]](*sys.argv[2:])
