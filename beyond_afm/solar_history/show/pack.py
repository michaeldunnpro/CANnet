"""Pictures for the page that flips through the days: one image a month, a row a day, H-alpha | calcium | predicted field

    python beyond_afm/solar_history/show/pack.py MAPS PICTURES GREENWICH OUT [YEAR ...]     -> OUT/m/YYYYMM.webp
    python beyond_afm/solar_history/show/pack.py MAPS PICTURES GREENWICH OUT days           -> OUT/days.json, one record a day: day, time, Greenwich's sunspot groups [east-west, south-north, area]

Pictures: pictures_YEAR.npz with the prints laid on the Sun (old_film.py). Everything out to .93 radii. Contrast is stretched day by day, so brightness cannot be compared between days.
Field: strength x (2 x chance of plus - 1), red plus, blue minus, full colour at 60 gauss."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import matplotlib
from common import dt, greenwich, np, places, sun

CELL, EDGE, FULL = 300, .93, 60
CM = (matplotlib.colormaps["RdBu_r"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def cut(a, scale):
    """Square round the disk out to EDGE, north up, CELL pixels"""
    s, m = CELL / (2 * EDGE * scale), (len(a) - 1) / 2
    M = np.float32([[s, 0, CELL / 2 - .5 - s * m], [0, -s, CELL / 2 - .5 + s * m]])
    return cv2.warpAffine(a.astype(np.float32), M, (CELL, CELL), flags=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)


def year(job):
    maps, pictures, out, y = job
    z, p = np.load(f"{maps}/field_from_film_{y}.npz"), np.load(f"{pictures}/pictures_{y}.npz")
    F, P, H, C, S = z["field"], z["plus"], p["ha"], p["ca"], p["shift"]
    assert (z["day"] == p["day"]).all()
    v = (np.mgrid[:CELL, :CELL] - CELL / 2 + .5) / (CELL / 2)
    inside, rows = np.hypot(*v) < 1, {}
    for i, d in enumerate(z["day"]):
        ha, ca = cut(H[i], 200), cut(C[i], 200)
        f = cut(np.roll(F[i] * np.abs(2 * P[i] / 100. - 1), np.round(S[i] / 2).astype(int), (0, 1)), 100)
        g = []
        for a, lo, hi in ((ha, 1, 99.7), (ca, 2, 99.3)):
            lo, hi = np.percentile(a[inside], [lo, hi])
            g.append(np.repeat(np.clip((a - lo) / max(hi - lo, 20) * 255, 0, 255).astype(np.uint8)[..., None], 3, 2))
        g.append(CM[np.clip((f / FULL + 1) * 127.5, 0, 255).astype(np.uint8)])
        rows.setdefault(str(d)[:6], []).append(np.where(inside[..., None], np.stack(g), np.array([[[[128]]], [[[90]]], [[[246]]]], np.uint8)).transpose(1, 0, 2, 3).reshape(CELL, 3 * CELL, 3))
    for m, r in rows.items():
        cv2.imwrite(f"{out}/m/{m}.webp", np.concatenate(r)[..., ::-1], [cv2.IMWRITE_WEBP_QUALITY, 45])
    return y, len(z["day"])


def days(maps, gw, out):
    by, L = {}, []
    for r in greenwich(gw):
        by.setdefault(r[0].date(), []).append(r)
    for f in sorted(Path(maps).glob("field_from_film_*.npz")):
        z = np.load(f)
        for d, t in zip(z["day"], z["time"]):
            t = dt.datetime.fromisoformat(str(t))
            b, q = np.radians(sun(t)[0]), []
            for T, area, _, lat, cmd in by.get(t.date(), []):
                a, l = np.radians(lat), np.radians(cmd + (t - T).total_seconds() / 86400 * (14.38 - 1.95 * np.sin(np.radians(lat)) ** 2 - 2.17 * np.sin(np.radians(lat)) ** 4 - .9856))
                x, y, c = np.cos(a) * np.sin(l), np.sin(a) * np.cos(b) - np.cos(a) * np.cos(l) * np.sin(b), np.sin(a) * np.sin(b) + np.cos(a) * np.cos(l) * np.cos(b)
                if c > 0 and np.hypot(x, y) < EDGE:
                    q.append([round(float(x), 3), round(float(y), 3), int(area)])
            L.append(dict(day=str(d), time=t.strftime("%H:%M"), spots=q))
    Path(out, "days.json").write_text("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in L) + "\n]\n")
    print(len(L), "days")


if __name__ == "__main__":
    maps, pictures, gw, out, *what = sys.argv[1:]
    Path(out, "m").mkdir(parents=True, exist_ok=True)
    if what == ["days"]:
        days(maps, gw, out)
    else:
        with ProcessPoolExecutor(4) as e:
            for r in e.map(year, [(maps, pictures, out, y) for y in what or range(1948, 1967)]):
                print(*r, flush=True)
