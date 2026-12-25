"""How real field moves and lasts: pairs of SDO's magnetograms 1 to 10 days apart, turned to the same moment by physics.py. Only days on which the identification network was taught.

    python beyond_afm/solar_evolution/measure.py     -> constants.json (spreading D in km2/s, chance of a change of sign per day, memory of strength), and what is left of the motion
"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

import physics as P
import truth as T

WIDTHS, LAGS = (0, 1, 1.5, 2, 3, 4, 5, 6.5, 8), range(1, 11)


def pair(q):
    a, b = q
    n = T.number(b) - T.number(a)
    days = -(T.time(b) - T.time(a)).total_seconds() / 86400
    (u,), mu = P.carry(T.field(a)[None], T.tilt(b), days, T.tilt(a), .9)
    v, now = T.field(b), np.sqrt(np.maximum(1 - P.R**2, 0))
    u = np.where(mu > 0, u / P.upright(mu) * P.upright(now), 0)
    on = ndimage.binary_erosion(mu > 0, iterations=12) & (P.R < .85)
    w = np.abs(v) * (np.abs(v) > 30) * on
    if w.sum() < 1e5:
        return None
    same, r = [], []
    for s in WIDTHS:
        g = ndimage.gaussian_filter(u, s) if s else u
        same.append((w * ((g > 0) == (v > 0))).sum() / w.sum())
        c = np.clip(v, -500, 500)
        r.append(np.corrcoef(g[on], c[on])[0, 1])
    lat = np.abs(np.degrees(P.places(T.tilt(b))[0]))
    left = []  # east-west and north-south shift that fits best, by latitude
    g = ndimage.gaussian_filter(u, 2) * on
    f = ndimage.gaussian_filter(np.clip(v, -500, 500), 2) * on
    for lo, hi in ((0, 15), (15, 30)):
        k = (lat >= lo) & (lat < hi) & on & (np.abs(P.X) < .6)
        c = np.array([[(np.roll(g, (i, j), (0, 1)) * f)[k].sum() for j in range(-6, 7)] for i in range(-3, 4)])
        i, j = np.unravel_index(c.argmax(), c.shape)
        top = lambda a, b, c: (a - c) / 2 / (a - 2 * b + c)  # noqa: E731
        left.append((i - 3 + top(*c[i - 1:i + 2, j]), j - 6 + top(*c[i, j - 1:j + 2])) if 0 < i < 6 and 0 < j < 12 else (np.nan, np.nan))
    strength = [np.abs(ndimage.gaussian_filter(np.abs(x), 3))[on].mean() for x in (u, v)]
    return n, same, r, left, strength


def main():
    warnings.filterwarnings("ignore")
    L = [d for d in T.measured() if T.taught(d) or T.taught(T.next_taught(d))]
    Q = [(a, b) for b in L for a in L if 1 <= T.number(b) - T.number(a) <= 10]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        Q = [r for r in p.map(pair, Q, chunksize=8) if r]
    out, D, F = {}, [], []
    print("days pairs | best width (pixels) for the pattern, km2/s | sign the same at width 0, 1.5, 3, best | motion left: rows, columns in 0-15 and 15-30 degrees")
    for n in LAGS:
        q = [r for r in Q if r[0] == n]
        if len(q) < 8:
            continue
        same, r = np.mean([x[1] for x in q], 0), np.mean([x[2] for x in q], 0)
        c = np.polyfit(WIDTHS[max(r.argmax() - 1, 0):r.argmax() + 2], r[max(r.argmax() - 1, 0):r.argmax() + 2], 2)
        s = float(-c[1] / 2 / c[0]) if c[0] < 0 else WIDTHS[r.argmax()]
        d = (s * P.KM) ** 2 / 2 / n / 86400
        flip = -np.log(2 * same.max() - 1) / 2 / n
        D.append((n, d, len(q))), F.append((n, float(flip), len(q)))
        print(n, len(q), f"| {s:.1f} {d:.0f} | {same[0]:.3f} {same[2]:.3f} {same[4]:.3f} {same.max():.3f} (width {WIDTHS[same.argmax()]}), a day {flip:.4f} | r {r.max():.2f} |", np.nanmedian([x[3] for x in q], 0).round(2).tolist())
        out[n] = dict(pairs=len(q), width=s, same=[round(float(x), 4) for x in same])
    Path(__file__).with_name("constants.json").write_text(json.dumps(dict(lags=out, D=D, flip=F), indent=0))


if __name__ == "__main__":
    main()
