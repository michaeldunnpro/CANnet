"""H-alpha plates of Kodaikanal (India), September 1920 to September 1924: 1,000 previews of 800 pixels, fetched by Michael from kso.iiap.res.in

    python beyond_afm/solar_history/kodaikanal.py lay FOLDER              edge, marks and quality of every plate -> data/kodaikanal/laid.json
    python beyond_afm/solar_history/kodaikanal.py maps FOLDER [SHARD OF]    the network on the best plate of each day -> data/kodaikanal/maps/YYYYMMDD.npy
    python beyond_afm/solar_history/kodaikanal.py score FOLDER              rule 1 (kodaikanal_spots.txt)
    python beyond_afm/solar_history/kodaikanal.py join OUT                  maps in the form of old_maps.py -> OUT/field_from_film_YEAR.npz, for show/; rule 2: show/butterfly.py OUT GREENWICH

Laying. The edge is an ellipse: a circle where brightness falls outwards all round, then the edge near it. The observers scratched marks beside the edge: two dots at the north pole and one at the south; the scans are mirrored
(Greenwich's sunspot groups fall on bright plage that way round and in none of the three others). Where the dots are not found, the median of the nine nearest plates' dots is used;
that is often wrong, so `join` leaves such plates out unless they were checked against Greenwich's groups (CHECKED).

The network is that of old_maps.py, unchanged. Many plates have much less contrast than the film it knows, so each is stretched about its usual brightness until its fine texture (quarter-width of the 1.5 to 10 pixel band within .8 radii)
is that of the McMath-Hulbert prints (.011), by a factor of 1 to 3. Set before any map was looked at.

RULES, written on 26 December 2026 before any map was looked at.
1. Plus and minus: spots with a polarity on Mount Wilson's drawings, on days with several groups. As in old_maps.py: the mean of the share right among leading and among following spots has to lie above .5 with its whole 95 % interval (days drawn anew).
2. Place: over all days, r of the maps' strength by latitude and rotation with the square root of Greenwich's spot area, as show/butterfly.py; no rule.
3. The same maps without the stretch are given beside them for the days of rule 1, no rule."""
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

G, HOME = ndimage.gaussian_filter, Path(__file__).resolve().parents[1] / "data" / "kodaikanal"


OFF = {1920: 54, 1921: 53, 1922: 51, 1923: 51, 1924: 48}    # usual angle of the northern mark less the Sun's tilt in the sky, read off the marks themselves
TURNED = {"1921-10-24": -50}                                   # plates without marks laid by Greenwich's groups instead: degrees added to the neighbours' angle
CHECKED = {"1920-10-12", "1921-06-29", *TURNED}                 # plates without marks whose bright regions lie on Greenwich's groups
SPOTS = Path(__file__).with_name("kodaikanal_spots.txt")
Yg, Xg = (np.mgrid[:410, :410] - 204.5) / 200.


def when(f):
    """The time in the name, taken as Indian, in universal time"""
    return dt.datetime.strptime(Path(f).name[3:18], "%Y%m%dT%H%M%S") - dt.timedelta(hours=5.5)


def read(f):
    a = np.asarray(Image.open(f).convert("L"), np.float32)
    return a


def edge(a, rays=180):
    """Middle (row, column), matrix of the ellipse, share of rays that agree, scatter in pixels, sign (+1: Sun brighter than its surroundings)"""
    b = G(a, 2)
    gy, gx = np.gradient(G(b, 3)[::4, ::4])
    top = np.percentile(np.hypot(gy, gx), 95)
    n, th = np.maximum(np.hypot(gy, gx), top), np.radians(np.arange(0, 360, 6))
    gy, gx = gy / n, gx / n
    best = (0,)
    for r in np.arange(50, 88, 1.):
        s, c = np.sin(th) * r, np.cos(th) * r
        cy, cx = np.meshgrid(np.arange(60, 140, 2), np.arange(60, 140, 2), indexing="ij")
        yi, xi = np.round(cy[..., None] + s).astype(int), np.round(cx[..., None] + c).astype(int)
        ok = (yi >= 0) & (yi < 200) & (xi >= 0) & (xi < 200)
        yi, xi = yi.clip(0, 199), xi.clip(0, 199)
        f = (-(gy[yi, xi] * np.sin(th) + gx[yi, xi] * np.cos(th)) * ok).mean(-1)
        for sign in (1, -1):
            k = np.unravel_index((sign * f).argmax(), f.shape)
            if sign * f[k] > best[0]:
                best = (float(sign * f[k]), cy[k] * 4., cx[k] * 4., r * 4., sign)
    _, y0, x0, r0, sign = best
    c, near, th = np.array([y0, x0]), np.full(rays, r0), np.radians(np.arange(rays) * 360 / rays)
    r = np.arange(170, 390.)
    for reach in (14, 9, 6, 4):
        rr, tt = np.meshgrid(r, th)
        p = ndimage.map_coordinates(b, [c[0] + rr * np.sin(tt), c[1] + rr * np.cos(tt)], order=1, cval=np.nan)
        g = -sign * np.nan_to_num(p[:, 6:] - p[:, :-6]) * np.exp(-((r[3:-3][None] - near[:, None]) / reach) ** 2)
        d, e = g.max(1), r[3:-3][g.argmax(1)]
        ok, y, x = d > .3 * np.median(d), e * np.sin(th), e * np.cos(th)
        for _ in range(8):
            A = np.c_[x, y, x**2 - y**2, 2 * x * y, np.ones_like(x)]
            q = np.linalg.lstsq(A[ok], (x**2 + y**2)[ok], rcond=None)[0]
            miss = np.abs(x**2 + y**2 - A @ q) / (2 * r0)
            new = (miss < max(2.5 * np.median(miss[ok]), 1.5)) & (d > .15 * np.median(d))
            if (new == ok).all():
                break
            ok = new
        E = np.array([[1 - q[2], -q[3]], [-q[3], 1 + q[2]]])
        m = np.linalg.solve(2 * E, q[:2])
        c, E = c + m[::-1], E / (q[4] + m @ E @ m)
        near = 1 / np.sqrt(np.cos(th) ** 2 * E[0, 0] + 2 * np.cos(th) * np.sin(th) * E[0, 1] + np.sin(th) ** 2 * E[1, 1])
    return c, E, float(ok.mean()), float(np.median(miss[ok])), sign


def root(E):
    w, V = np.linalg.eigh(E)
    return V @ np.diag(1 / np.sqrt(w)) @ V.T


def around(a, c, E, x, y, order=1):
    """Brightness at places given in solar radii from the middle, right and down"""
    u = root(E) @ np.stack([np.ravel(x), np.ravel(y)])
    return ndimage.map_coordinates(a, [c[0] + u[1], c[1] + u[0]], order=order, cval=0).reshape(np.shape(x))


def dots(a, c, E):
    """Bright specks between 1.03 and 1.22 radii: angle clockwise from the picture's top, radius, height"""
    import cv2
    g = G(a, 1)
    h = g - cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), 21)
    th, r = np.radians(np.arange(0, 360, .5)), np.arange(1.03, 1.22, .0025)
    p = around(h, c, E, np.sin(th)[:, None] * r, -np.cos(th)[:, None] * r)
    lab, n = ndimage.label(p > max(12, 6 * np.median(np.abs(p)) * 1.48))
    out = []
    for i, s in enumerate(ndimage.find_objects(lab), 1):
        m = lab[s] == i
        if m.sum() > 1 and (s[1].stop - s[1].start) * .0025 < .06 and (s[0].stop - s[0].start) < 10:
            out.append((float((s[0].start + s[0].stop - 1) / 4), float(r[(s[1].start + s[1].stop - 1) // 2]), float(p[s][m].max())))
    return out


def pole(D):
    """Two dots on one ray, one of 1.02 to 1.09 apart from the other, better if a third lies opposite: angle and height of the third"""
    best = None
    for a, r, v in D:
        for b, s, u in D:
            if .02 < s - r < .09 and abs(a - b) <= 1.5 and min(u, v) > 35:
                far = max([w for e, q, w in D if abs((e - a) % 360 - 180) < 4 and q < 1.1] or [0])
                k = (far > 25, min(u, v) + far)
                if best is None or k > best[0]:
                    best = (k, (a + b) / 2, far)
    return best and best[1:]


def one(f):
    """Edge, marks and quality of a plate, or None where no edge could be laid"""
    a = read(f)
    try:
        c, E, ok, miss, sign = edge(a)
        r = 1 / np.sqrt(np.linalg.eigvalsh(E))
        inside = around(np.ones_like(a), c, E, Xg * .97, Yg * .97, 0)[np.hypot(Xg, Yg) < 1].mean()
        return dict(f=Path(f).name, c=c.tolist(), E=E.tolist(), ok=ok, miss=miss, ratio=float(r.min() / r.max()), r=float(r.mean()), inside=float(inside), pole=pole(dots(a, c, E)))
    except (np.linalg.LinAlgError, ValueError):
        return None


def table():
    """Plates with a good edge, one a day, with `g`, the angle of north clockwise from the picture's top"""
    import old_film as O
    turn = lambda a: (a + 180) % 360 - 180
    Q = [q for q in json.loads((HOME / "laid.json").read_text()) if q["ok"] > .7 and q["miss"] < 1.2 and q["ratio"] > .93]
    for q in Q:
        q["t"], q["c"], q["E"] = when(q["f"]), np.array(q["c"]), np.array(q["E"])
        q["P"] = O.pole(q["t"])
        q["own"] = turn(q["pole"][0] - q["P"]) if q["pole"] else None
    known = [(q["t"].timestamp(), q["own"]) for q in Q if q["pole"] and q["pole"][1] > 25 and abs(q["own"] - OFF[q["t"].year]) < 14]
    T, A = np.array(known).T
    days = {}
    for q in Q:
        near = float(np.median(A[np.argsort(np.abs(T - q["t"].timestamp()))[:9]]))
        q["known"] = q["own"] is not None and abs(q["own"] - near) < 12
        q["g"] = q["P"] + (q["own"] if q["known"] else near)
        if not q["known"]:
            q["g"] += TURNED.get(str(q["t"].date()), 0)
        q["sure"] = q["known"] or str(q["t"].date()) in CHECKED
        days.setdefault(q["t"].date(), []).append(q)
    return [max(v, key=lambda q: (q["inside"] > .98, q["known"], q["ok"])) for v in days.values()]


def picture(folder, q):
    """Laid on the network's grid (full_disk.py), over the usual brightness at each distance from the middle and over its slow changes"""
    import full_disk as D
    y, x = D.GRID
    R, g = np.hypot(y, x), np.radians(q["g"])
    X, Y = -np.cos(g) * x + np.sin(g) * y, -np.sin(g) * x - np.cos(g) * y       # mirrored
    u = root(q["E"]) @ np.stack([X.ravel(), Y.ravel()])
    p = ndimage.map_coordinates(G(read(Path(folder) / q["f"]), .5), [q["c"][0] + u[1], q["c"][1] + u[0]], order=1, mode="nearest").reshape(R.shape)
    k = np.minimum((R * 40).astype(int), 39)
    p = p / np.maximum(np.interp(R, (np.arange(40) + .5) / 40, [np.median(p[k == i]) for i in range(40)]), 1)
    p /= G(np.where(R < .98, np.clip(p, .7, 1.3), 1), 40)
    return np.where(R < .98, p, 0).astype(np.float32)


def stretch(p):
    import full_disk as D
    v = (G(p, 1.5) - G(p, 10))[np.hypot(*D.GRID) < .8]
    return float(np.clip(.011 / (np.subtract(*np.percentile(v, [75, 25])) / 1.349), 1, 3))


def maps(folder, shard, of):
    """Log odds of plus, log of strength over 100 gauss; for the days of rule 1 also without the stretch"""
    import torch
    import full_disk_strength as W
    import full_disk_two_films as F
    import old_maps as M
    torch.set_num_threads(1)
    nets, out, test = F.nets("more"), HOME / "maps", {s.split(" | ")[0] for s in SPOTS.read_text().splitlines()}
    out.mkdir(parents=True, exist_ok=True)
    for q in sorted(table(), key=lambda q: str(q["t"].date()) not in test)[shard::of]:
        t, k = q["t"], q["t"].toordinal() % 4
        d = t.strftime("%Y%m%d")
        for name in ("", "raw_"):
            if (name and str(t.date()) not in test) or (out / f"{name}{d}.npy").exists():
                continue
            p = picture(folder, q)
            s = 1. if name else stretch(p)
            np.save(out / f"{name}{d}.npy", W.maps(np.where(p > 0, np.maximum(1 + (p - 1) * s, .01), 0).astype(np.float32), t, M.O.M.tilt(t), [nets[k], nets[k - 2]], stride=80).astype(np.float16))


def spots():
    """day of the plate -> time of the drawing, sign and place (north, west, in radii) of each spot"""
    out = {}
    for s in SPOTS.read_text().splitlines():
        if s[0] != "#":
            h, v = s.split(" : ")
            d, w, m = h.split(" | ")
            day, ut = w.split()
            cx, cy, r = map(float, m.split())
            v = [z.split() for z in v.split(", ")]
            out[d] = dt.datetime.fromisoformat(day) + dt.timedelta(hours=float(ut)), np.array([[1 if a[0] == "R" else -1, (cy - float(y)) / r, (cx - float(x)) / r] for a, x, y in v])
    return out


def answers(when_, name=""):
    """day -> rows of sign on the drawing, log odds of plus on the map, sign that leads there; north, west"""
    import full_disk as D
    import full_disk_before_1974 as B
    import full_disk_strength as W
    import old_maps as M
    y, x = (g.reshape(410, 2, 410, 2).mean((1, 3)) for g in D.GRID)
    out = {}
    for d, (t0, S) in spots().items():
        t = when_[d]
        b = M.O.M.tilt(t)
        n, w, seen = B.later(S[:, 1], S[:, 2], b, (t - t0).total_seconds() / 3600)
        o, z, b = np.load(HOME / "maps" / f"{name}{d.replace('-', '')}.npy")[0].astype(np.float32), np.sqrt(np.maximum(1 - n**2 - w**2, 0)), np.radians(b)
        lead = W.leading(t, np.degrees(np.arcsin(n * np.cos(b) + z * np.sin(b))))
        out[d] = np.array([(S[i, 0], o[np.hypot(y - n[i], x - w[i]) < .015].mean(), lead[i], n[i], w[i]) for i in range(len(S)) if seen[i] and np.hypot(n[i], w[i]) < .93])
    return out


def share(A):
    """All, mean of leading and following, share of spots that lead, leading, following"""
    ok, le = np.sign(A[:, 1]) == A[:, 0], A[:, 0] == A[:, 2]
    a, b = (ok[k].mean() if k.any() else np.nan for k in (le, ~le))
    return ok.mean(), (a + b) / 2, le.mean(), a, b


def score():
    when_, rng = {str(q["t"].date()): q["t"] for q in table()}, np.random.default_rng(0)
    for name in ("", "raw_"):
        T = answers(when_, name)
        K = sorted(T)
        draws = np.array([share(np.concatenate([T[K[i]] for i in rng.integers(len(K), size=len(K))]))[:2] for _ in range(4000)])
        A = np.concatenate([T[d] for d in K])
        print("without the stretch" if name else "stretched", len(A), "spots; all, mean of both kinds, share leading, leading, following", np.round(share(A), 3), "95 %", np.nanpercentile(draws, [2.5, 97.5], 0).T.round(3).tolist())
        print({d: (len(T[d]), round(float(share(T[d])[0]), 2)) for d in K})


def join(folder):
    """The maps a year in one file, as old_maps.py writes them"""
    import calcium_side as C
    import physics as P
    by = {}
    for q in sorted((q for q in table() if q["sure"]), key=lambda q: q["t"]):
        f = HOME / "maps" / f"{q['t']:%Y%m%d}.npy"
        if f.exists():
            o, s = np.load(f).astype(np.float32)
            o, s, k = C.half(o), C.half(100 * np.exp(np.clip(s, -6, 4))), C.half(P.R) < .97
            by.setdefault(q["t"].year, []).append((f.stem, str(q["t"]), np.round(np.where(k, s * np.sign(o), 0)).astype(np.int16), np.round(100 / (1 + np.exp(-np.where(k, o, 0)))).astype(np.uint8)))
    Path(folder).mkdir(parents=True, exist_ok=True)
    for y, L in by.items():
        np.savez_compressed(Path(folder) / f"field_from_film_{y}.npz", **{n: np.array(v) for n, v in zip(("day", "time", "field", "plus"), zip(*L))})
    print(sum(map(len, by.values())), "days")


if __name__ == "__main__":
    what, folder, *rest = sys.argv[1:]
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("solar_history", "solar_magnetograms", "solar_evolution")]
    if what == "lay":
        HOME.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(4) as p:
            (HOME / "laid.json").write_text(json.dumps([q for q in p.map(one, sorted(Path(folder).glob("HA_*.jpg")), chunksize=8) if q]))
    elif what == "maps":
        maps(folder, *(map(int, rest) if rest else (0, 1)))
    elif what == "score":
        score()
    else:                                                                         # join
        join(folder)
