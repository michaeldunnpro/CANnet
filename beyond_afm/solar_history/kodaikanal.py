"""H-alpha plates of Kodaikanal (India), September 1920 to September 1924: 1,000 previews of 800 pixels, fetched by Michael from kso.iiap.res.in

    python beyond_afm/solar_history/kodaikanal.py lay FOLDER GREENWICH     edge, marks and quality of every plate -> data/kodaikanal/laid.json

Laying. The edge is an ellipse: a circle where brightness falls outwards all round, then the edge near it. The observers scratched marks beside the edge: two dots at the north pole and one at the south; the scans are mirrored
(Greenwich's sunspot groups fall on bright plage that way round and in none of the three others). Where the dots are not found, the median of the nine nearest plates' dots is used.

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


def when(f):
    return dt.datetime.strptime(Path(f).name[3:18], "%Y%m%dT%H%M%S")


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


def one(f):
    a = read(f)
    c, E, ok, miss, sign = edge(a)
    r = 1 / np.sqrt(np.linalg.eigvalsh(E))
    return Path(f).name, dict(c=[round(float(q), 2) for q in c], E=E.tolist(), ok=round(ok, 3), miss=round(miss, 2), sign=sign, r=[round(float(q), 1) for q in r])


if __name__ == "__main__":
    F = sorted(Path(sys.argv[2]).glob("HA_*.jpg"))
    HOME.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as p:
        out = dict(p.map(one, F, chunksize=8))
    (HOME / "laid.json").write_text(json.dumps(out))
