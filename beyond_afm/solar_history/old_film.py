"""lead_follow.py's question put to film from before daily magnetograms: the McMath-Hulbert Observatory's spectroheliograms of 1948 to 1966, H-alpha and calcium K taken in the same minute.

    python beyond_afm/solar_history/old_film.py list          which days have both lines, and where the plages stood -> data/mcmath/days.json, plages.json
    python beyond_afm/solar_history/old_film.py get [PART]    the pictures, about 100 kB each, two at a time -> data/mcmath/*.jpg
    python beyond_afm/solar_history/old_film.py lay           all fetched days on the Sun, and rows for the fit -> /dev/shm/calcium_side/film.pkl; how well they lie, nothing about the question
    python beyond_afm/solar_history/old_film.py test          the question, once
    python beyond_afm/solar_history/old_film.py years FOLDER  the usable days as laid on the Sun, 8 bit, one file a year
    python beyond_afm/solar_history/old_film.py curves        after the test: the difference across the disk, for the figure

Source: NOAA's National Centers for Environmental Information (former NGDC), scans of prints; positions of plages by the McMath-Hulbert Observatory from the same calcium pictures (NOAA/NASA data rescue).

Laying. The disk's edge is found in the scan as an ellipse (a circle first where brightness falls outwards all round, then the edge near it). The prints turned out to have celestial south at the top and west on the left, so
the Sun's north pole stands at 180 degrees plus its position angle of the day. On a sample of 160 days the observatory's own list of plages, used only as a check, agrees: 116 days with a clear answer have a median error of 0
degrees and a scatter of 3, six are turned or misdated. Such days go: days with three or more plages listed whose agreement with calcium is below .2, and days whose H-alpha agrees with calcium by less than .1.
The scan's stripes, rows and columns of the disk that are bright or dark as a whole, are taken out before the turn. H-alpha is then moved onto calcium by a shift of at most 8 pixels.

The question is asked as in calcium_side.py: calcium as the ruler for the strength, sides from the network that sees calcium alone (mean of both networks), nothing changed for the film.

RULES, written on 26 December 2026 before the fit was run on any film of these years.
1. All days fetched by then count (they are fetched in no order, spread evenly over 1948 to 1966).
2. The effect is there if the slope is above 0 with its whole 95 % interval. A slope below 0 with its whole interval would speak against the effect being a lasting property of the Sun; anything else is no answer.
3. Beside it, without a rule: the years to 1953, 1954 to 1960 and 1961 to 1966; and the size against recent years, which the film's grain, its filter band and overconfident sides may all lower.
Also the part of the sides that rests on the shape of the regions alone (calcium_side.py), without a rule.
"""
import datetime as dt
import json
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache
from pathlib import Path

import calcium_side as C
import numpy as np
from PIL import Image
from scipy import ndimage

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("solar_evolution", "solar_magnetograms")]
import full_disk_map as M  # noqa: E402
import full_disk_two_films as Q  # noqa: E402
import physics as P  # noqa: E402

SUN, STORE = "https://www.ngdc.noaa.gov/stp/space-weather/solar-data", Path(__file__).resolve().parents[1] / "data" / "mcmath"
CH, G = dict(ha=("h-alpha", "halph"), ca=("calcium", "caiik")), ndimage.gaussian_filter


def pictures(q):
    c, y, m = q
    try:
        s = Q.once(f"{SUN}/solar-imagery/chromosphere/{CH[c][0]}/mcmath/{y}/{m:02}/").decode("latin-1")
    except RuntimeError:
        return []
    return [(c, *f) for f in sorted(set(re.findall(rf'href="(mcma_{CH[c][1]}_fp_(\d{{8}})_(\w{{4}})[^"/]*\.jpg)"', s)))]


def positions(y):
    """Day -> [latitude, longitude (west positive), area, brightness] of each plage"""
    out, d = {}, f"{SUN}/solar-features/solar-calcium/DATA/McMath/{y}/"
    names = sorted(set(re.findall(r'href="(mcma\w*\.\w+)"', Q.once(d).decode("latin-1"))))
    print(y, names, flush=True)
    for s in Q.once(d + names[-1]).decode("latin-1").splitlines() if names else []:  # none for 1965 and 1966
        r = re.match(r"12(\d{6}) (.{4})  .{9}([NS])([ \d]\d)([EW])([ \d]\d)([ \d]{5})  ([ \d]{2})", s)
        if r:
            d, _, ns, lat, ew, lon, area, b = r.groups()
            out.setdefault("19" + d, []).append([int(lat) * (1 if ns == "N" else -1), int(lon) * (1 if ew == "W" else -1), int(area.strip() or 0), int(b.strip() or 0) / 10])
    return out


def list_():
    STORE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as p:
        plages = {d: v for r in p.map(positions, range(1948, 1967)) for d, v in r.items()}
        (STORE / "plages.json").write_text(json.dumps(plages))
        got = [f for r in p.map(pictures, [(c, y, m) for y in range(1948, 1967) for m in range(1, 13) for c in CH]) for f in r]
    days = {}
    for c, name, day, hour in got:
        days.setdefault(day, {}).setdefault(c, []).append([hour, name])
    (STORE / "days.json").write_text(json.dumps(days))
    both = [d for d, q in days.items() if len(q) == 2]
    print(len(got), "pictures,", len(both), "days with both lines,", sum(d in plages for d in both), "of them with plages listed;", {y: sum(d[:4] == str(y) for d in both) for y in range(1948, 1967)})


@cache
def table(name):
    return json.loads((STORE / f"{name}.json").read_text())


def pair(day):
    """The two pictures of a day taken nearest to each other in time: (minutes apart, H-alpha, calcium)"""
    q = table("days")[day]
    at = lambda h: int(h[:2]) * 60 + int(h[2:]) if h.isdigit() else None  # noqa: E731
    both = [(abs(at(a[0]) - at(b[0])), a[1], b[1]) for a in q.get("ha", []) for b in q.get("ca", []) if at(a[0]) is not None and at(b[0]) is not None]
    return min(both, default=None)


def get(part="0/1"):
    i, n = map(int, part.split("/"))
    days = [d for d in sorted(json.loads((STORE / "days.json").read_text())) if (q := pair(d)) and q[0] <= 60]
    for k, d in enumerate([days[j] for j in np.random.default_rng(0).permutation(len(days))][i::n]):  # in no order, so that any part of them covers all years
        for c, name in zip(("ha", "ca"), pair(d)[1:]):
            if not (STORE / name).exists():
                try:
                    (STORE / name).write_bytes(Q.once(f"{SUN}/solar-imagery/chromosphere/{CH[c][0]}/mcmath/{d[:4]}/{d[4:6]}/{name}"))
                except RuntimeError as e:
                    print(d, repr(e)[:150], flush=True)
        if k % 50 == 0:
            print(k, "of", len(days) // n, d, flush=True)


def edge(a):
    """Ellipse of the disk's edge in a scan: middle, matrix, share of the directions that agree, their scatter in pixels"""
    h, w = a.shape
    lab = ndimage.label(G(a, 1.5) > 225)[0]
    frame = [i + 1 for i, q in enumerate(ndimage.find_objects(lab)) if max(q[0].stop - q[0].start, q[1].stop - q[1].start) > .7 * max(a.shape)]
    paper = ndimage.binary_dilation(np.isin(lab, frame), iterations=9)
    b = G(a, 2)
    gy, gx = np.gradient(G(b, 2)[::4, ::4])
    off = ndimage.binary_dilation(paper, iterations=9)[::4, ::4]
    gy[off] = gx[off] = 0
    th = np.radians(np.arange(0, 360, 5))
    cy, cx, r = np.meshgrid(np.arange(-14, 15, 2) + h / 8, np.arange(-14, 15, 2) + w / 8, np.arange(60, 94, 1.5), indexing="ij")
    yi, xi = (np.clip(np.round(c[..., None] + r[..., None] * f(th)).astype(int), 0, n - 1) for c, f, n in ((cy, np.sin, gx.shape[0]), (cx, np.cos, gx.shape[1])))
    f, top = -(gy[yi, xi] * np.sin(th) + gx[yi, xi] * np.cos(th)), np.percentile(np.hypot(gx, gy), 96)
    k = np.unravel_index(np.clip(f, -top, top).mean(-1).argmax(), cy.shape)
    c, near = np.array([cy[k], cx[k]]) * 4, np.full(120, r[k] * 4)
    b, th, r = np.where(paper, np.nan, b), np.radians(np.arange(0, 360, 3)), np.arange(180, 430.)
    at = r[3:-3]
    for reach in (16, 10, 7, 5):
        rr, tt = np.meshgrid(r, th)
        p = ndimage.map_coordinates(b, [c[0] + rr * np.sin(tt), c[1] + rr * np.cos(tt)], order=1, cval=np.nan)
        g = np.nan_to_num(p[:, 6:] - p[:, :-6]) * np.exp(-((at[None] - near[:, None]) / reach) ** 2)
        d, e = -g.min(1), at[g.argmin(1)]
        ok, y, x = d > .3 * np.median(d), e * np.sin(th), e * np.cos(th)
        for _ in range(8):
            A = np.c_[x, y, x**2 - y**2, 2 * x * y, np.ones_like(x)]
            q = np.linalg.lstsq(A[ok], (x**2 + y**2)[ok], rcond=None)[0]
            miss = np.abs(x**2 + y**2 - A @ q) / 600
            new = (miss < max(2.5 * np.median(miss[ok]), 1.5)) & (d > .15 * np.median(d))
            if (new == ok).all():
                break
            ok = new
        E = np.array([[1 - q[2], -q[3]], [-q[3], 1 + q[2]]])
        m = np.linalg.solve(2 * E, q[:2])
        c, E = c + m[::-1], E / (q[4] + m @ E @ m)
        near = 1 / np.sqrt(np.cos(th) ** 2 * E[0, 0] + 2 * np.cos(th) * np.sin(th) * E[0, 1] + np.sin(th) ** 2 * E[1, 1])
    return c, E, float(ok.mean()), float(np.median(miss[ok]))


def disk(a, c, E):
    """The scan with a round disk of 200 pixels a radius (410 x 410), as it lies in the scan"""
    w, V = np.linalg.eigh(E)
    S = V @ np.diag(1 / np.sqrt(w)) @ V.T
    y, x = (np.mgrid[:410, :410] - 204.5) / 200.
    u = S @ np.stack([x.ravel(), y.ravel()])
    return ndimage.map_coordinates(G(a, .4 / np.sqrt(w.mean()) / 200), [c[0] + u[1], c[1] + u[0]], order=1, mode="nearest").reshape(410, 410)


def flat(d):
    """Brightness less its surroundings, undisturbed Sun = 1 at every distance from the middle; then without the scan's stripes"""
    q, e = np.where(P.R < .99, d, np.nan), np.linspace(0, .99, 50)
    m = np.array([np.nanmedian(q[(P.R >= lo) & (P.R < hi)]) for lo, hi in zip(e[:-1], e[1:])])
    a = np.where(P.R < .99, d / np.interp(P.R, (e[1:] + e[:-1]) / 2, m), 1)
    f = np.where(P.R < .93, a - ndimage.zoom(ndimage.median_filter(a[::5, ::5], 21), 5, order=1)[:410, :410], np.nan)
    for ax in (1, 0):
        m, n = np.nanmedian(f, axis=ax, keepdims=True), np.isfinite(f).sum(ax, keepdims=True)
        m = np.where(n > 60, np.nan_to_num(m), 0)
        f = f - (m - ndimage.median_filter(m, size=(15, 1) if ax == 1 else (1, 15)))
    return np.nan_to_num(f)


def pole(t):
    """Position angle of the Sun's north pole, degrees, east positive (Meeus, Astronomical Algorithms, chapter 29)"""
    n = (t - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400
    g = np.radians(357.529 + .98560028 * n)
    s = 280.459 + .98564736 * n + 1.915 * np.sin(g) + .02 * np.sin(2 * g)
    k = 73.6667 + 1.3958333 * (n / 36525 + 1.5)
    return float(np.degrees(np.arctan(-np.cos(np.radians(s)) * np.tan(np.radians(23.44))) + np.arctan(-np.cos(np.radians(s - k)) * np.tan(np.radians(7.25)))))


def turned(d, g):
    c, s = np.cos(np.radians(g)), np.sin(np.radians(g))
    return ndimage.map_coordinates(d, [(s * P.X + c * P.Y) * 200 + 204.5, (c * P.X - s * P.Y) * 200 + 204.5], order=1)


def listed(day, t):
    """The observatory's list of plages as a map, and their number"""
    lat, lon, _ = P.places(M.tilt(t))
    out, L = np.zeros((410, 410)), table("plages").get(day, [])
    for a, o, area, bright in L:
        a, o = np.radians(a), np.radians(o)
        d = np.arccos(np.clip(np.sin(lat) * np.sin(a) + np.cos(lat) * np.cos(a) * np.cos(lon - o), -1, 1))
        out = np.maximum(out, np.exp(-(d / (np.sqrt(1e-6 * max(area, 200)) + .02)) ** 2 / 2) * max(bright, 1) / 3)
    return np.where(P.R < .97, out, 0), len(L)


def pictures_of(day):
    """H-alpha and calcium on the Sun, north up and west right; time; how well they lie"""
    names = pair(day)[1:]
    t, out = dt.datetime.strptime("".join(names[1].split("_")[3:5])[:12], "%Y%m%d%H%M"), []
    for n in names:
        a = np.asarray(Image.open(STORE / n).convert("L"), np.float32)
        c, E, ok, miss = edge(a)
        r = 1 / np.sqrt(np.linalg.eigvalsh(E))
        if ok < .7 or miss > 1.2 or r[0] / r[1] > 1.07 or not 250 < r.mean() < 380:
            return None, t, dict(no="edge")
        out.append(turned(flat(disk(a, c, E)), 180 + pole(t)))
    h, c = out
    A, B = ((G(q, 1) - G(q, 8)) * (P.R < .85) for q in (h, np.clip(c, 0, None)))
    x = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(B) * np.conj(np.fft.rfft2(A)), h.shape))[197:214, 197:214]
    k = np.unravel_index(x.argmax(), x.shape)
    T, n = listed(day, t)
    m = P.R < .9
    how = dict(shift=[int(q) - 8 for q in k], ha=float(x.max() / np.sqrt((A**2).sum() * (B**2).sum())), plages=n, agree=float(np.corrcoef(G(np.clip(c, 0, None), 3)[m], T[m])[0, 1]) if n else None)
    if how["ha"] < .1:
        how["no"] = "H-alpha unlike calcium"
    elif n >= 3 and how["agree"] < .2:
        how["no"] = "calcium unlike the list"
    return (np.roll(h, how["shift"], (0, 1)), c), t, how


def one(day):
    C.torch.set_num_threads(1)
    try:
        I, t, how = pictures_of(day)
    except (OSError, ValueError, np.linalg.LinAlgError) as e:
        return day, None, dict(no=repr(e)[:60])
    if "no" in how:
        return day, None, how
    N, h = C.nets(), np.where(P.R < .93, I[0], np.nan)
    a = C.places(h, I[1], t, N)
    return day, None if a is None else (day, C.number(day), a), how


def lay():
    there = {f.name for f in STORE.glob("*.jpg")}
    D = [d for d in sorted(table("days")) if (q := pair(d)) and q[0] <= 60 and q[1] in there and q[2] in there]
    with ProcessPoolExecutor(4) as p:
        R = list(p.map(one, D, chunksize=8))
    why = {}
    for d, a, how in R:
        why.setdefault(how.get("no", "used" if a else "no plage"), []).append(d)
    (STORE / "laid.json").write_text(json.dumps({d: how for d, _, how in R}))
    C.SET.mkdir(exist_ok=True)
    (C.SET / "film.pkl").write_bytes(pickle.dumps([a for _, a, _ in R if a]))
    print(len(D), "days:", {k: len(v) for k, v in why.items()}, "places", sum(len(a[2]) for _, a, _ in R if a))


def test():
    D, out = pickle.loads((C.SET / "film.pkl").read_bytes()), {}
    O = C.left(D)
    sets = {"all days": lambda q: True, "to 1953": lambda q: q[0] < "1954", "1954 to 1960": lambda q: "1954" <= q[0] < "1961", "1961 to 1966": lambda q: q[0] > "1961"}
    for n, use in sets.items():
        out[n] = C.effect([o for q, o in zip(D, O) if use(q)], C.SIDE)
        C.tell(n, out[n])
    out["the part that rests on shape"] = C.effect(O, C.SHAPE)
    C.tell("the part that rests on shape", out["the part that rests on shape"])
    out["days"] = len(D)
    Path(__file__).with_name("old_film.json").write_text(json.dumps(out, indent=0))


def curves():
    """After the test, for the figure: the difference in bands of longitude on this film and since 2010, both with the sides that calcium alone gives"""
    D, N = pickle.loads((C.SET / "film.pkl").read_bytes()), C.recent()
    out = {"1948 to 1966": C.across(C.left(D), C.SIDE), "since 2010": C.across(C.left(N), C.SIDE), "since 2010, sides as measured": C.across(C.left(N), C.TRUE)}
    print(json.dumps(out))
    Path(__file__).with_name("old_film_curves.json").write_text(json.dumps(out, indent=0))


SCALE = dict(ha=(-.4, .6), ca=(-.5, 1.5))  # what 0 and 255 stand for in the files of `years`


def small(day):
    I, t, how = pictures_of(day)
    return day, str(t), how["shift"], [np.round(255 * np.clip((a - lo) / (hi - lo), 0, 1)).astype(np.uint8) for a, (lo, hi) in zip(I, SCALE.values())]


def years(folder):
    """The usable days as laid, one file a year: H-alpha and calcium, 410 x 410, north up (first row south), west right, 200 pixels a solar radius, brightness less its surroundings (undisturbed Sun = 0 before scaling)"""
    out = Path(folder)
    out.mkdir(exist_ok=True, parents=True)
    D = sorted(d for d, how in json.loads((STORE / "laid.json").read_text()).items() if "no" not in how)
    with ProcessPoolExecutor(4) as p:
        for y in sorted({d[:4] for d in D}):
            if (out / f"pictures_{y}.npz").exists():
                continue
            Q = list(p.map(small, [d for d in D if d[:4] == y], chunksize=4))
            np.savez_compressed(out / f"pictures_{y}.npz", day=[q[0] for q in Q], time=[q[1] for q in Q], shift=[q[2] for q in Q], ha=np.stack([q[3][0] for q in Q]), ca=np.stack([q[3][1] for q in Q]), **{f"scale_{c}": v for c, v in SCALE.items()})
            print(y, len(Q), flush=True)


if __name__ == "__main__":
    dict(list=list_, get=get, lay=lay, test=test, curves=curves, years=years)[sys.argv[1]](*sys.argv[2:])
