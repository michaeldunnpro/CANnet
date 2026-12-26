"""Maps of the magnetic field for the days of 1974 to 1992 on which Kitt Peak has no magnetogram, from H-alpha film alone

    python beyond_afm/solar_history/gap_days.py maps [FOLDER]     -> one file a year: signed strength (gauss) and chance of plus (percent), 205 x 205 points, north up, west right
    python beyond_afm/solar_history/gap_days.py check             the same maps against Kitt Peak's magnetograms of the day before or after, carried by the Sun's rotation

A day's map is the mean of the network's maps ("more" of full_disk_two_films.py, each by the network that was not taught on that stretch) of Kanzelhoehe's film within 3 days, carried to the day's image; where only
Mitaka has film, Mitaka's. A map counts by how squarely a place was seen and by how near in time it is (falling to 1/e in 4 days), as in full_disk_two_films.mean.
Kitt Peak has a file for 4,669 days between February 1974 and April 1993; other observatories measured the field in those years too (Mount Wilson, and Stanford from 1976 on, coarser), so these are first maps only beside Kitt Peak's.
"""
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solar_magnetograms"))
import full_disk_film as B  # noqa: E402
import full_disk_map as M  # noqa: E402
import full_disk_two_films as F  # noqa: E402

OUT = Path("/dev/shm/gap_days")
SQUARE = np.sqrt(np.maximum(1 - F.A.R**2, 1e-4)).astype(np.float32)


def measured():
    return {"19" + n[:6] for n in json.loads((F.T.STORE / "kitt_peak.json").read_text())}


def films():
    """Day -> images there with a map"""
    out = {}
    for p in sorted((F.MAPS / "more").glob("*.npy")):
        out.setdefault("19" + p.stem[2:8] if p.stem.startswith("hm") else p.stem, []).append(p.stem)
    return out


def mean(day, L=None):
    """Chance of plus, strength and time"""
    L = L or films()
    main = min(L[day])  # a date (Kanzelhoehe) sorts before hm
    t, tokyo, d0 = F.image_time(main), main.startswith("hm"), dt.datetime.strptime(day, "%Y%m%d")
    o = s = w = 0
    for k in range(-F.DAYS, F.DAYS + 1):
        for n in L.get(f"{d0 + dt.timedelta(days=k):%Y%m%d}", []):
            if n.startswith("hm") == tokyo:
                p, h = np.load(F.MAPS / "more" / f"{n}.npy").astype(np.float32), (F.image_time(n) - t).total_seconds() / 3600
                q = np.exp(-abs(h) / 24 / F.FADE) * B.back(SQUARE * (F.A.R < .98), M.tilt(t), h)
                o, s, w = o + q * B.back(p[0], M.tilt(t), h), s + q * B.back(100 * np.exp(np.clip(p[1], -6, 4)), M.tilt(t), h), w + q
    w = np.maximum(w, 1e-6)
    return 1 / (1 + np.exp(-o / w)), s / w, t


def one(q):
    day, L = q
    p, s, t = mean(day, L)
    v = np.where(F.A.R < .97, s * np.sign(p - .5), 0).reshape(205, 2, 205, 2).mean((1, 3))
    return day, str(t), np.round(v).astype(np.int16), np.round(100 * np.where(F.A.R < .97, p, .5).reshape(205, 2, 205, 2).mean((1, 3))).astype(np.uint8)


def maps(folder=OUT):
    L, have = films(), measured()
    D = [d for d in L if d not in have]
    with ProcessPoolExecutor(4) as p:
        R = list(p.map(one, [(d, {k: v for k, v in L.items() if abs(F.number(k) - F.number(d)) <= 3}) for d in D], chunksize=8))
    Path(folder).mkdir(exist_ok=True, parents=True)
    for y in sorted({r[0][:4] for r in R}):
        Q = [r for r in R if r[0][:4] == y]
        np.savez_compressed(Path(folder) / f"field_from_film_{y}.npz", day=[r[0] for r in Q], time=[r[1] for r in Q], field=np.stack([r[2] for r in Q]), plus=np.stack([r[3] for r in Q]))
    print(len(R), "days without a magnetogram of Kitt Peak now have a map")


def against(q):
    day, L = q
    p, s, t = mean(day, L)
    best = []
    for d, w in F.times().items():
        h = (dt.datetime.fromisoformat(w) - t).total_seconds() / 3600
        if abs(h) < 40 and (F.T.STORE / "field" / f"{d}.npy").exists():
            best.append((abs(h), h, d))
    if not best:
        return None
    _, h, d = min(best)
    v = B.back(np.nan_to_num(F.field(d)), M.tilt(t), h) * (-1 if F.swapped(d) else 1)
    v = F.A.lay_by_strength(s, v, "all")
    k = np.where(np.hypot(B.X, B.Y) < .9, 1, 0)
    return F.number(day) // 28, F.right(p - .5, v, k), float(np.corrcoef(F.A.G(s, 4)[k > 0], F.A.G(np.abs(v), 4)[k > 0])[0, 1]), abs(h)


def check():
    L, have = films(), measured()
    D = [d for d in L if d not in have]
    with ProcessPoolExecutor(4) as p:
        R = np.array([r for r in p.map(against, [(d, {k: v for k, v in L.items() if abs(F.number(k) - F.number(d)) <= 3}) for d in D], chunksize=8) if r])
    g = np.array([R[R[:, 0] == u].mean(0) for u in np.unique(R[:, 0])])
    b = np.percentile(g[np.random.default_rng(0).integers(len(g), size=(5000, len(g))), 1].mean(1), [2.5, 97.5])
    print(len(R), "of", len(D), "days have a magnetogram within 40 hours:", f"plus and minus right in {g[:, 1].mean():.3f} [{b[0]:.3f}, {b[1]:.3f}] of the field, strength r {np.median(R[:, 2]):.2f}, {len(g)} stretches, median {np.median(R[:, 3]):.0f} hours apart")


if __name__ == "__main__":
    dict(maps=maps, check=check)[sys.argv[1]](*sys.argv[2:])
