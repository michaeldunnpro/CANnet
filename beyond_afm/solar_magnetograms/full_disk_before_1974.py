"""Do the maps from H-alpha hold before 1974, when nobody kept daily magnetograms? Checked with the sunspot polarities measured at Mount Wilson.

    python beyond_afm/solar_magnetograms/full_disk_before_1974.py get          the 25 H-alpha images and drawings of before_1974_spots.txt -> data/before_1974
    python beyond_afm/solar_magnetograms/full_disk_before_1974.py lay          disk, turn and time of each image, from brightness alone -> STORE/DAY.npz
    python beyond_afm/solar_magnetograms/full_disk_before_1974.py score        the network's map and the share of spots with the right plus or minus -> data/full_disk_before_1974.csv

Fixed before any score was seen (the polarities were read off the drawings before that too):
- Network and tiles are those of full_disk_map.py. Nothing is taught here; the network knows 1996 to 2026 only.
- An image holds one or two exposures. Those with a middle grey of 40 to 235 are used, each brought to the grid as full_disk.halpha does for Kanzelhoehe, then their mean.
- Celestial north is up and west right in the images; the Sun's axis is turned by the angle for the date. What is left, 20 degrees at most, is chosen by how far
  H-alpha is from its usual brightness around the spots, up (plage) or down (spots themselves), which cannot favour either sign. Damaged film stays in.
  (Tried over the full circle and mirrored, 23 of 25 days fit best within 2.5 degrees of upright, 19 October 1971 at 19, and only 17 April 1967, with 4 spots, elsewhere.)
- The drawing is about 8 hours older. Each spot is turned with the Sun to the time of the image. Spots count if inside .95 solar radii at both times.
- The network's sign for a spot is that of its mean log odds within .015 solar radii.
- Which sign leads (Hale's law): the rule of full_disk_net.cycle, with cycle 20 starting .6 years before the minimum of October 1964 at high latitudes and .4 years after it
  near the equator, like the others.
- Main score: share of all spots with the measured sign. Second: the mean of the share among spots of the leading and of the following sign, so that "all leading" gets .5.
  Also weighted by strength, for spots of 1000 gauss and more, and where the network is sure. Intervals by drawing days.
- To compare: "all leading" (Hale's law alone), and Hale's law with each group of the drawing cut in half, west leading, east following. The second needs the spots and the
  groups that people drew; the network gets neither.

H-alpha: Mitaka, Tokyo. Credit: NAOJ. Polarities: synoptic program at the 150-Foot Solar Tower, Mount Wilson, operated by UCLA with funding from NASA, ONR and NSF, under
agreement with the Mt. Wilson Institute; drawings kept by the Internet Archive.
"""
import csv
import datetime as dt
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import closed_sites
import dot_mdi
import full_disk as D

HERE = Path(__file__).resolve().parent
RAW, STORE, OUT = D.X.DATA / "before_1974", Path("/dev/shm/before_1974"), D.X.DATA / "full_disk_before_1974.csv"
NAME = "mount-wilson-observatory_150-foot-solar-tower_drawing_"
EDGE, NEAR = .95, .015


def days():
    """The readings: per day the time of the drawing, the image, the limb and centre of the drawing, and its groups"""
    out = []
    for q in (HERE / "before_1974_spots.txt").read_text().splitlines():
        if q[:1] == "#" or not q.strip():
            continue
        if " : " not in q:
            (d, t, film), g = q.split(" | ")[0].split(), q.split(" | ")[1].split()
            j = dt.datetime.strptime("19" + film[2:], "%Y%m%d%H%M")
            out.append(dict(day=d, drawn=dt.datetime.fromisoformat(f"{d} {t}"), film=film, seen=j - dt.timedelta(hours=9), limb=[float(g[k]) for k in (1, 2, 4, 5)], groups=[]))
        else:
            a, b = q.split(" : ")
            n, *p = a.split()
            out[-1]["groups"].append(dict(no=n, at=[None if k == "-" else float(k) for k in p], spots=[s.split() for s in b.split(", ")]))
    return out


def place(lat, west, b0):
    """Latitude and distance from the central meridian -> north, west in solar radii"""
    a, o, b = np.radians(lat), np.radians(west), np.radians(b0)
    return np.sin(a) * np.cos(b) - np.cos(a) * np.cos(o) * np.sin(b), np.cos(a) * np.sin(o)


def later(n, w, b0, hours):
    """The same places `hours` later (Snodgrass rotation, seen from Earth), and are they in view"""
    b, z = np.radians(b0), np.sqrt(np.maximum(1 - n**2 - w**2, 0))
    s = np.clip(n * np.cos(b) + z * np.sin(b), -1, 1)
    a, o = np.arcsin(s), np.arctan2(w, z * np.cos(b) - n * np.sin(b)) + np.radians(14.713 - 2.396 * s**2 - 1.787 * s**4 - .9856) * hours / 24
    return np.sin(a) * np.cos(b) - np.cos(a) * np.cos(o) * np.sin(b), np.cos(a) * np.sin(o), np.sin(a) * np.sin(b) + np.cos(a) * np.cos(o) * np.cos(b) > .1


def spots(q, b0):
    """Spots of a day: north and west in solar radii when drawn, sign, strength (hundreds of gauss, nan if not written), group; how well the drawing's own coordinates fit"""
    from scipy.optimize import least_squares
    A, (left, right, x0, y0) = [], q["limb"]
    for g in q["groups"]:
        n, w = place(*g["at"][:2], b0)
        A += [(1, 0, -w, g["at"][2])] * (g["at"][2] is not None) + [(0, 1, -n, g["at"][3])] * (g["at"][3] is not None)
    A += [(1, 0, -1, left), (1, 0, 1, right), (1, 0, 0, x0), (0, 1, 0, y0)]
    A = np.array(A, float)
    x, y, r = least_squares(lambda p: A[:, :3] @ p - A[:, 3], [1000, 600, 985], loss="soft_l1", f_scale=8).x
    out = []
    for g in q["groups"]:
        for s, *p in g["spots"]:
            n, w = place(*g["at"][:2], b0) if p == ["@"] else ((y - float(p[1])) / r, (x - float(p[0])) / r)
            out.append((n, w, 1 if s[0] == "R" else -1, float(s[1:] or "nan"), int(g["no"])))
    return np.array(out), dict(x=x, y=y, r=r, off=float(np.median(np.abs(A[:-4, :3] @ [x, y, r] - A[:-4, 3])) / r))


def disks(a):
    """Centre, radius and middle grey of each disk of the Sun in a picture: a circle through the steepest fall of brightness on rays from inside"""
    s = ndimage.gaussian_filter(a, 2)
    lab, n = ndimage.label(s > np.median(s) + 8)
    out = []
    for k, b in enumerate(ndimage.find_objects(lab), 1):
        h, w = b[0].stop - b[0].start, b[1].stop - b[1].start
        if min(h, w) < 450 or (lab[b] == k).mean() < .6:
            continue
        y, x, r = b[0].start + h / 2, b[1].start + w / 2, max(h, w) / 2
        for reach in (.12, .05, .03, .03):
            t, d = np.radians(np.arange(0, 360, .5)), np.arange(1 - reach, 1 + reach, .001)
            v = ndimage.map_coordinates(s, [y + r * np.outer(np.sin(t), d), x + r * np.outer(np.cos(t), d)], order=1, mode="constant")
            i = np.argmin(np.diff(v, axis=1), 1)
            p, q = y + r * np.sin(t) * d[i], x + r * np.cos(t) * d[i]
            keep = np.ones(len(t), bool)
            for _ in range(5):
                c = np.linalg.lstsq(np.c_[2 * p, 2 * q, np.ones(len(p))][keep], (p**2 + q**2)[keep], rcond=None)[0]
                y1, x1, r1 = c[0], c[1], np.sqrt(c[2] + c[0]**2 + c[1]**2)
                e = np.hypot(p - y1, q - x1) - r1
                keep = np.abs(e) < max(3 * np.median(np.abs(e)), 1.5)
            y, x, r = y1, x1, r1
        yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
        out.append(dict(y=y, x=x, r=r, grey=float(np.median(a[np.hypot(yy - y, xx - x) < .9 * r])), off=float(np.sqrt(np.mean(e[keep]**2)) / r), kept=float(keep.mean())))
    return out


def grid(a, d, turn):
    """A disk of a picture -> brightness on the grid over the usual one at that distance from the centre, as full_disk.halpha; turn: solar north, degrees east of the top"""
    t = np.radians(turn)
    up, west = np.cos(t) * D.GRID[0] + np.sin(t) * D.GRID[1], np.cos(t) * D.GRID[1] - np.sin(t) * D.GRID[0]
    q = ndimage.map_coordinates(ndimage.gaussian_filter(a, .5), [d["y"] - d["r"] * up, d["x"] + d["r"] * west], order=1)
    r = np.hypot(*D.GRID)
    k = np.minimum((r * 40).astype(int), 39)
    q = q / np.maximum(np.interp(r, (np.arange(40) + .5) / 40, [np.median(q[k == i]) for i in range(40)]), 1)
    q /= ndimage.gaussian_filter(np.where(r < .98, np.clip(q, .7, 1.3), 1), 80)
    return np.where(r < .98, q, 0).astype(np.float32)


def around(a, n, w, turn, mirror=1):
    """Mean of a map at the spots if the film were turned by that much"""
    t = np.radians(turn)
    y, x = np.cos(t) * n + np.sin(t) * w, (np.cos(t) * w - np.sin(t) * n) * mirror
    return float(np.mean(ndimage.map_coordinates(a, [y / D.STEP + D.HALF - .5, x / D.STEP + D.HALF - .5], order=1)))


def lay_day(q):
    import full_disk_map as M
    a = np.asarray(Image.open(RAW / f"{q['film']}.jpg").convert("L"), np.float32)
    P, b0 = dot_mdi.tilt(f"{q['seen']:%Y%m%d}"), M.tilt(q["seen"])
    S, fit = spots(q, M.tilt(q["drawn"]))
    hours = (q["seen"] - q["drawn"]).total_seconds() / 3600
    n, w, seen = later(S[:, 0], S[:, 1], b0, hours)
    use = seen & (np.hypot(n, w) < EDGE) & (np.hypot(S[:, 0], S[:, 1]) < EDGE)
    E = disks(a)
    G = [d for d in E if 40 <= d["grey"] <= 235]
    soft = np.mean([grid(a, d, P) for d in G], 0)
    soft = ndimage.gaussian_filter(np.where(np.hypot(*D.GRID) < .97, np.abs(np.clip(soft, .4, 1.6) - 1), 0), 5)
    T = np.arange(-180, 180, 1)
    round_ = {m: np.array([around(soft, n[use], w[use], t, m) for t in T]) for m in (1, -1)}
    t = np.arange(-20, 20.1, .5)
    turn = float(t[np.argmax([around(soft, n[use], w[use], k) for k in t])])
    ha = np.mean([grid(a, d, P + turn) for d in G], 0).astype(np.float32)
    best = max((v.max(), int(T[v.argmax()]), m) for m, v in round_.items())
    np.savez_compressed(STORE / f"{q['day']}.npz", ha=ha, spots=np.c_[n, w, S[:, 2:]][use], b0=b0, when=str(q["seen"]), turn=turn, P=P)
    return (q["day"], f"P {P:.1f} hours {hours:.1f} drawing off {fit['off']:.4f}", "disks", [f"{d['x']:.0f},{d['y']:.0f} r {d['r']:.1f} grey {d['grey']:.0f} off {d['off']:.4f} {d['kept']:.2f}" for d in E],
          f"turn {turn} activity {around(soft, n[use], w[use], turn):.3f}; anywhere: {best[0]:.3f} at {best[1]}{' mirrored' if best[2] < 0 else ''}", f"spots {use.sum()} of {len(S)}")


def lay():
    STORE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as p:
        for r in p.map(lay_day, days()):
            print(*r, flush=True)


def start():
    global NETS
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    import full_disk_net as N
    NETS = N.nets()


def network(day):
    """Map of a day and, per spot, what the network says and what Hale's law says"""
    import full_disk_map as M
    import full_disk_net as N
    with np.load(STORE / f"{day}.npz") as z:
        z = dict(z)
    when, b0, S = dt.datetime.fromisoformat(str(z["when"])), float(z["b0"]), z["spots"]
    o = M.log_odds(z["ha"], when, b0, NETS)
    y, x = (M.halves(g) for g in D.GRID)
    said = [o[np.hypot(y - n, x - w) < NEAR].mean() for n, w in S[:, :2]]
    lead = N.cycle(when, N.latitude(S[:, 0], S[:, 1], b0))
    middle = np.array([S[S[:, 4] == g, 1].mean() for g in S[:, 4]])
    np.savez_compressed(STORE / f"{day}_map.npz", odds=o.astype(np.float16))
    return [dict(day=day, group=int(s[4]), north=round(s[0], 4), west=round(s[1], 4), measured=int(s[2]), strength=s[3] * 100, odds=round(float(a), 3), leading=int(b), cut=int(b if s[1] >= m - 1e-9 else -b))
            for s, a, b, m in zip(S, said, lead, middle)]


def share(T, w=None):
    """Shares right for the network, all leading, and groups cut in half"""
    m, w = np.array([t["measured"] for t in T]), np.ones(len(T)) if w is None else w
    lead = m == [t["leading"] for t in T]
    out = {}
    for k, v in (("network", np.sign([t["odds"] for t in T])), ("all leading", [t["leading"] for t in T]), ("groups cut in half", [t["cut"] for t in T])):
        ok = m == np.array(v)
        out[k] = (float((ok * w).sum() / w.sum()), float(np.mean([(ok * w)[q].sum() / w[q].sum() if q.any() else np.nan for q in (lead, ~lead)])))
    return out


def score():
    with ProcessPoolExecutor(4, get_context("spawn"), start) as p:
        T = [t for r in p.map(network, [q["day"] for q in days()]) for t in r]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, T[0])
        w.writeheader()
        w.writerows(T)
    tell()


def tell():
    T = [{k: v if k == "day" else float(v) for k, v in t.items()} for t in csv.DictReader(open(OUT))]
    G = {}
    for t in T:
        G.setdefault(t["day"], []).append(t)
    names, rng = sorted(G), np.random.default_rng(0)
    B = [share([t for i in rng.integers(0, len(names), len(names)) for t in G[names[i]]]) for _ in range(4000)]
    R = share(T)
    show = lambda a: "[%.3f, %.3f]" % tuple(np.nanpercentile(a, [2.5, 97.5]))  # noqa: E731
    print(len(T), "spots,", len(names), "days: share right | mean of leading and following")
    for k, (a, b) in R.items():
        print(f"  {k}: {a:.3f} {show([q[k][0] for q in B])} | {b:.3f} {show([q[k][1] for q in B])}")
    for k in ("all leading", "groups cut in half"):
        print(f"  network minus {k}:", *(f"{R['network'][i] - R[k][i]:+.3f} {show([q['network'][i] - q[k][i] for q in B])}" for i in (0, 1)))
    s = np.array([t["strength"] for t in T])
    k = np.isfinite(s)
    print("  weighted by strength:", share([t for t, q in zip(T, k) if q], s[k]))
    sure = np.array([1 / (1 + np.exp(-abs(t["odds"]))) for t in T])
    for lab, k in (("1000 gauss and more", s >= 1000), ("under 1000 gauss", s < 1000), ("sure 0.7", sure > .7), ("sure 0.9", sure > .9), ("1957-62", np.array([t["day"] < "1963" for t in T])),
                   ("1966-73", np.array([t["day"] > "1963" for t in T]))):
        print(f"  {lab}: {k.sum()} spots", {a: tuple(round(v, 3) for v in b) for a, b in share([t for t, q in zip(T, k) if q]).items()})
    print("  by day:", {d: (len(G[d]), *(round(v[0], 2) for v in share(G[d]).values())) for d in names})


def get():
    RAW.mkdir(exist_ok=True)
    for q in days():
        d, y = q["day"], q["seen"].year
        f, a = f"{q['film']}.jpg", f"{NAME}{d}"
        for name, urls in ((f, [f"https://solarwww.mtk.nao.ac.jp/mitaka_solar/ha-fulldisk/largeimg_p/{y}/{f}"]), (a + ".jpg", [f"https://archive.org/download/{a}/{a}.{e}" for e in ("jpg", "JPG")])):
            for u in urls:
                if not (RAW / name).exists():
                    closed_sites.check(u)
                    subprocess.run(["curl", "-sSfL", "-m", "120", "-o", str(RAW / name), u])


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    dict(get=get, lay=lay, score=score, tell=tell)[sys.argv[1]](*sys.argv[2:])
