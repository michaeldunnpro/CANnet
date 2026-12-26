"""Maps of the magnetic field for 1948 to 1966, before daily magnetograms: the identification network run on the McMath-Hulbert Observatory's H-alpha film

    python beyond_afm/solar_history/old_maps.py maps              every fetched day of old_film.py -> /dev/shm/old_maps/full/DAY.npy
    python beyond_afm/solar_history/old_maps.py check             the maps against what is known of those days, once -> old_maps.json
    python beyond_afm/solar_history/old_maps.py years [FOLDER]    -> one file a year: signed strength (gauss) and chance of plus (percent), 205 x 205 points, north up, west right

The network is that for the film of 1974 to 1992 ("more" of full_disk_two_films.py, two of its four copies a day in turn), one image at a time, H-alpha alone. Nothing is taught here and nothing is adjusted to this film: its
contrast happens to lie near that of the film the network knows (98th percentile of the brightness 1.03 to 1.19 on five days, 1.06 on the Kanzelhoehe film). The images are laid on the Sun by old_film.py: edge by the scan, north by date.
Days whose picture lies wrongly (old_film.py, "no") are left out.

RULES, written on 26 December 2026 before any of these maps was looked at.
1. Plus and minus: the sunspot polarities that people at Mount Wilson measured and drew, read off for full_disk_before_1974.py, on the days that have a McMath picture too (up to 7 days, 141 spots). Spots are turned with the Sun to
   the time of the picture; the map's sign is that of its mean odds within .015 radii. The mean of the share right among leading and among following spots, for which "everything leads" gets .5, has to lie above .5 with its whole
   95 % interval (days drawn anew). Beside it: "everything leads", and each group cut in half, the western half leading, which needs the spots and the groups that people drew.
2. Strength: calcium K of the same minute is light the network never sees. r of the map's strength with calcium's brightness, both blurred over 4 of 205 pixels, within .8 radii; .6 on the median day would do. As a yardstick the
   same for Kanzelhoehe since 2010 is given in the README of solar_magnetograms.
3. Reported without a rule: agreement of the map's sides with those of the network that sees calcium alone (calcium_side.py), weighted by calcium, where that one is at least 80 % sure.
"""
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import calcium_side as C
import numpy as np
import old_film as O
from PIL import Image
from scipy import ndimage

import full_disk as D  # noqa: E402
import full_disk_before_1974 as B  # noqa: E402
import full_disk_strength as W  # noqa: E402
import full_disk_two_films as F  # noqa: E402
import physics as P  # noqa: E402

G, R, MAPS, OUT = ndimage.gaussian_filter, np.hypot(*D.GRID), Path("/dev/shm/old_maps/full"), Path("/dev/shm/old_maps/years")


def when(name):
    return dt.datetime.strptime("".join(name.split("_")[3:5])[:12], "%Y%m%d%H%M")


def image(day):
    """H-alpha on the network's grid, brightness over the usual one at that distance from the middle, as full_disk.halpha; time"""
    n = O.pair(day)[1]
    a, t = np.asarray(Image.open(O.STORE / n).convert("L"), np.float32), when(n)
    c, E, ok, miss = O.edge(a)
    w, V = np.linalg.eigh(E)
    g, (y, x) = np.radians(180 + O.pole(t)), D.GRID
    u = V @ np.diag(1 / np.sqrt(w)) @ V.T @ np.stack([(np.cos(g) * x - np.sin(g) * y).ravel(), (np.sin(g) * x + np.cos(g) * y).ravel()])
    q = ndimage.map_coordinates(G(a, .5), [c[0] + u[1], c[1] + u[0]], order=1, mode="nearest").reshape(R.shape)
    k = np.minimum((R * 40).astype(int), 39)
    q = q / np.maximum(np.interp(R, (np.arange(40) + .5) / 40, [np.median(q[k == i]) for i in range(40)]), 1)
    q /= G(np.where(R < .98, np.clip(q, .7, 1.3), 1), 80)
    return np.where(R < .98, q, 0).astype(np.float32), t


def drawn():
    return {q["day"].replace("-", ""): q for q in B.days()}


def there(day):
    return bool(O.pair(day)) and all((O.STORE / n).exists() for n in O.pair(day)[1:])


def order():
    days = [d for d in sorted(O.table("days")) if (q := O.pair(d)) and q[0] <= 60]
    return [days[j] for j in np.random.default_rng(0).permutation(len(days))]


def start():
    global NET
    import torch
    torch.set_num_threads(1)
    NET = F.nets("more")


def one(day):
    try:
        if "no" in O.pictures_of(day)[2]:
            return 0
        ha, t = image(day)
    except (OSError, ValueError, np.linalg.LinAlgError):
        return 0
    k = t.toordinal() % 4
    np.save(MAPS / f"{day}.npy", W.maps(ha, t, O.M.tilt(t), [NET[k], NET[k - 2]], stride=80).astype(np.float16))
    return 1


def maps():
    MAPS.mkdir(exist_ok=True, parents=True)
    L = [d for d in dict.fromkeys([d for d in drawn() if d in O.table("days")] + order()) if there(d) and not (MAPS / f"{d}.npy").exists()]
    with ProcessPoolExecutor(4, get_context("spawn"), start) as p:
        for i, _ in enumerate(p.map(one, L)):
            if i % 20 == 0:
                print(i, "of", len(L), dt.datetime.now().strftime("%H:%M"), flush=True)
    print("done", len(list(MAPS.glob("*.npy"))), flush=True)


def spots(day):
    """Per spot: measured sign, the network's, the leading one, the one of its half of the group"""
    q, o, t = drawn()[day], np.load(MAPS / f"{day}.npy")[0].astype(np.float32), when(O.pair(day)[1])
    S, _ = B.spots(q, O.M.tilt(q["drawn"]))
    n, w, seen = B.later(S[:, 0], S[:, 1], O.M.tilt(t), (t - q["drawn"]).total_seconds() / 3600)
    use = seen & (np.hypot(n, w) < B.EDGE) & (np.hypot(S[:, 0], S[:, 1]) < B.EDGE)
    y, x = (g.reshape(410, 2, 410, 2).mean((1, 3)) for g in D.GRID)
    lead = W.leading(t, np.degrees(np.arcsin(np.clip(n * np.cos(b := np.radians(O.M.tilt(t))) + np.sqrt(np.maximum(1 - n**2 - w**2, 0)) * np.sin(b), -1, 1))))
    return [dict(measured=int(S[i, 2]), odds=float(o[np.hypot(y - n[i], x - w[i]) < B.NEAR].mean()), leading=int(lead[i]), cut=int(lead[i] if w[i] >= w[use & (S[:, 4] == S[i, 4])].mean() - 1e-9 else -lead[i])) for i in np.flatnonzero(use)]


def light(day):
    """r of the map's strength with calcium; agreement of the sides with the network that sees calcium alone, and what "everything leads" would get"""
    C.torch.set_num_threads(1)
    I, t, _ = O.pictures_of(day)
    p, c = np.load(MAPS / f"{day}.npy").astype(np.float32), C.half(np.clip(I[1], 0, None))
    s, r = C.half(100 * np.exp(np.clip(p[1], -6, 4))), C.half(P.R)
    k = r < .8
    side, lead = C.sides(C.half(I[1]), t, C.nets()), C.half(p[0]) * W.leading(t, C.globe(O.M.tilt(t))[0])
    w = c * (r < .75) * (np.abs(side) > .6) * (G(c, .5) > np.percentile(G(c, .5)[k], 97))
    return day, float(np.corrcoef(G(s, 4)[k], G(c, 4)[k])[0, 1]), *(float((w * q).sum() / max(w.sum(), 1e-6)) for q in ((side > 0) == (lead > 0), side > 0))


def check():
    T = {d: spots(d) for d in drawn() if (MAPS / f"{d}.npy").exists()}
    share, out, L = B.share, {}, sorted(T)
    A, rng = share([t for d in L for t in T[d]]), np.random.default_rng(0)
    draws = [share([t for i in rng.integers(len(L), size=len(L)) for t in T[L[i]]]) for _ in range(4000)]
    out["spots"] = {n: [[round(float(x), 3) for x in (A[n][i], *np.nanpercentile([q[n][i] for q in draws], [2.5, 97.5]))] for i in (0, 1)] for n in A}
    out["spots by day"] = {d: [len(T[d]), *(round(q[0], 2) for q in share(T[d]).values())] for d in L}
    with ProcessPoolExecutor(4) as p:
        Q = list(p.map(light, sorted(f.stem for f in MAPS.glob("*.npy")), chunksize=8))
    a = np.array([q[1:] for q in Q])
    out["days"], out["strength against calcium, r: 10th, 50th, 90th percentile"] = len(Q), [round(float(x), 3) for x in np.nanpercentile(a[:, 0], [10, 50, 90])]
    out["sides as the calcium network; if everything led"] = [round(float(x), 3) for x in np.nanmean(a[:, 1:], 0)]
    print(json.dumps(out, indent=1))
    Path(__file__).with_name("old_maps.json").write_text(json.dumps(out, indent=0))


def small(day):
    p = np.load(MAPS / f"{day}.npy").astype(np.float32)
    o, s = C.half(p[0]), C.half(100 * np.exp(np.clip(p[1], -6, 4)))
    k = C.half(P.R) < .97
    return day, str(when(O.pair(day)[1])), np.round(np.where(k, s * np.sign(o), 0)).astype(np.int16), np.round(100 / (1 + np.exp(-np.where(k, o, 0)))).astype(np.uint8)


def years(folder=OUT):
    Path(folder).mkdir(exist_ok=True, parents=True)
    Q = [small(f.stem) for f in sorted(MAPS.glob("*.npy"))]
    for y in sorted({q[0][:4] for q in Q}):
        q = [r for r in Q if r[0][:4] == y]
        np.savez_compressed(Path(folder) / f"field_from_film_{y}.npz", day=[r[0] for r in q], time=[r[1] for r in q], field=np.stack([r[2] for r in q]), plus=np.stack([r[3] for r in q]))
    print(len(Q), "days")


if __name__ == "__main__":
    dict(maps=maps, check=check, years=years)[sys.argv[1]](*sys.argv[2:])
