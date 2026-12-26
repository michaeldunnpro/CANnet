"""Why is the leading side of a region fainter in H-alpha in the east and the following side in the west (lead_follow.py)? The thread idea, tested on sharp images.

H-alpha shows gas strung along the magnetic field. Seen along the threads, one looks between them down to the bright plage; seen from the side, they stand in front of one another and hide it, like a wood. The field of a
region arches from one side over to the other, so on both sides it leans inwards. In the east the following side then leans towards us and the leading side away from us; in the west it is the other way round.
(Before this test the guess in README.md was the opposite, threads leaning outwards and hanging over their own plage or beyond it. The days for exploring spoke against that.)

    python beyond_afm/solar_history/meudon.py sharp, get      first: the images, cut out region by region
    python beyond_afm/solar_history/lean.py look              days for exploring: 28-day stretches with an even number, Kanzelhoehe
    python beyond_afm/solar_history/lean.py test              the odd stretches, Kanzelhoehe, once
    python beyond_afm/solar_history/lean.py meudon            Meudon, all stretches, once
    python beyond_afm/solar_history/lean.py curves            after the tests: brightness against the lean, for the figure

How. Each region on a grid of .1 degree of latitude and as many kilometres of longitude (1,215 km), 18 degrees wide. The field above the magnetogram is worked out as that of magnets under the surface without currents
(potential field), at 3, 6, 12 and 20 thousand km. `lean` = 2 (b.l)(up.l) bz, where b is the direction of the field across, l the direction to us: above 0 where the upward line of force leans towards us, whatever its sign.
Brightness in plage (50 to 400 gauss, away from spots) is fitted within each region, all at once, by the strength of the field at the place and around it, the angle of view, and the terms in question.
The same lean is worked out from the field with all minus signs dropped. That one leans outwards from every patch and knows nothing of which patch is plus and which minus. It takes along whatever comes from the gas lying higher
than the magnets, from slips between image and magnetogram and from a wrong size of the Sun, none of which knows the signs. It is in the fit at all four heights, with the uprightness of both fields. What the lean of the true
field adds beside that must come from where the lines of force really go. Numbers are per cent of the mean brightness of plage; 95 % intervals by drawing stretches anew.

SEEN on the even stretches, 466 regions, 57 stretches: sign x sine of longitude +17.9 [+11.9, +23.7]; lean at 12 thousand km +52.9 [+41.8, +64.8], its west-east part +60.8 [+49.0, +72.8], its north-south part +28.7
[+13.1, +46.3]; with the lean in the fit sign x sine falls to +10.0 [+4.6, +15.3].

RULES, written on 26 December 2026 before the odd stretches and before any of Meudon's images were looked at.
1. The effect is there in sharp images: sign x sine above 0 with its whole interval.
2. Gas along the field, seen end-on or from the side: the lean at 12 thousand km above 0 with its whole interval; the west-east part and the north-south part each as well. The north-south part has nothing to do with leading and
   following, east and west or the Sun's turning; no explanation that rests on these can make it.
3. That is what makes the leading side fainter: with the lean in the fit sign x sine falls by a third or more, and the fall is above 0 with its whole interval. How much is left is reported.
4. Meudon, another telescope with a band three times as narrow: rules 1 to 3 again, in the middle of the line.
5. Not moving gas: gas moving along the line of sight shifts the line, which makes one edge brighter and the other darker. Half the difference red less violet at .5 Angstrom has a coefficient of the lean and of sign x sine less
   than half as large as the middle of the line, in units of undisturbed brightness.
Reported beside it, without a rule: calcium K, the other heights, and regions within 15 degrees of the middle meridian.
"""
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import meudon as Q
import numpy as np
from scipy import ndimage

import full_disk_strength as W  # noqa: E402

G, CH, SIDE, STEP, HEIGHTS, SPLIT = ndimage.gaussian_filter, ("kanz", "ha", "violet", "red", "ca"), 180, .1, (3, 6, 12, 20), 12
KM, TERMS = np.radians(STEP) * 696, 14


def above(source, h):
    """Potential field (west, north, up) h thousand km above a map of the upright field"""
    n = SIDE
    f = np.fft.fft2(np.pad(source, n // 2))
    ky, kx = np.fft.fftfreq(2 * n)[:, None] * 2 * np.pi / KM, np.fft.fftfreq(2 * n)[None] * 2 * np.pi / KM
    k = np.hypot(kx, ky)
    e, k1, s = np.exp(-k * h) * f, np.where(k > 0, k, 1), np.s_[n // 2:n // 2 + n, n // 2:n // 2 + n]
    return [np.fft.ifft2(q * e).real[s] for q in (-1j * kx / k1, -1j * ky / k1, np.ones_like(k))]


def region(f):
    """Rows, a third of the places of plage: 14 terms of strength and view, leading (+1) or following (-1), then for the true field and for the one without signs, at four heights: lean west-east, lean north-south, upright"""
    z = np.load(f)
    t, b0, la0, lo0 = dt.datetime.fromisoformat(str(z["time"])), np.radians(float(z["b0"])), float(z["lat"]), float(z["lon"])
    j, i = np.mgrid[:SIDE, :SIDE] - (SIDE - 1) / 2
    lat, lon = np.radians(la0 + j * STEP), np.radians(lo0) + np.radians(i * STEP) / np.cos(np.radians(la0))
    x, y = np.cos(lat) * np.sin(lon), np.sin(lat) * np.cos(b0) - np.cos(lat) * np.cos(lon) * np.sin(b0)
    mu = np.sin(lat) * np.sin(b0) + np.cos(lat) * np.cos(lon) * np.cos(b0)
    west, north = -np.sin(lon) * np.cos(b0), np.cos(lat) * np.sin(b0) - np.sin(lat) * np.cos(lon) * np.cos(b0)  # direction to us, with mu upwards
    u, w = (x - float(z["x"])) * Q.RS + Q.HALF - .5, (y - float(z["y"])) * Q.RS + Q.HALF - .5
    seen = (u > 6) & (u < 253) & (w > 6) & (w < 253) & (mu > .5)
    get = lambda a: ndimage.map_coordinates(a.astype(np.float32), [w, u], order=1, mode="nearest")  # noqa: E731
    v = np.where(seen, get(z["v"]), 0)
    up, L = v / np.maximum(mu, .5), []
    for source in (up, np.abs(up)):
        for h in HEIGHTS:
            bw, bn, bz = above(source, h)
            b2 = bw**2 + bn**2 + bz**2 + 1e-3
            L += [2 * bw * west * bz * mu / b2, 2 * bn * north * bz * mu / b2, bz**2 / b2]
    a, s = np.abs(v), G(v, 1.)
    q, lead = np.abs(s), np.sign(s) * W.leading(t, np.array([la0]))[0]
    lab, c = ndimage.label(G(a, 12) > 25)[0], SIDE // 2
    me = np.unique(lab[c - 12:c + 12, c - 12:c + 12])
    k = seen & np.isin(lab, me[me > 0]) & (ndimage.distance_transform_edt(G(a, 2) < 700) > 7) & (q > 50) & (q < 400)
    k[:8] = k[-8:] = k[:, :8] = k[:, -8:] = False
    if min((k & (lead > 0)).sum(), (k & (lead < 0)).sum()) < 200:
        return None
    m = np.log(q + 1e-9)
    n2, n5, n12 = (np.log(G(a, r) + 5) for r in (2, 5, 12))
    X = np.stack([np.ones_like(m), m, m**2, m**3, n2, n5, n12, n2 * m, n5**2, n5 * m, mu, mu**2, mu * m, mu * n5, lead, *L], -1)[k][::3].astype(np.float32)
    return t.toordinal() // 28, la0, lo0, X, {c: get(z[c])[k][::3].astype(np.float32) / 1000 for c in CH if c in z.files}, f.name


def rows(folder, odd=None):
    F = [f for f in sorted(folder.glob("*.npz")) if odd is None or dt.datetime.strptime(f.name[:8], "%Y%m%d").toordinal() // 28 % 2 == odd]
    with ProcessPoolExecutor(3) as p:
        R = [r for r in p.map(region, F, chunksize=4) if r]
    print(len(F), "cutouts,", len(R), "regions with enough plage of both signs,", len({r[0] for r in R}), "stretches")
    return R


def part(X, field, h, c):
    return X[:, TERMS + 1 + SPLIT * field + 3 * HEIGHTS.index(h) + c]


def beside(X):
    """What is in every fit: strength and view, the lean without signs, both uprightnesses"""
    return np.concatenate([X[:, 1:TERMS], np.stack([part(X, 1, h, 0) + part(X, 1, h, 1) for h in HEIGHTS] + [part(X, f, h, 2) for f in (0, 1) for h in HEIGHTS], -1)], 1)


def fits(R, light, columns, use=lambda r: True, draws=2000):
    """columns: name -> function of (rows, sine of longitude). Coefficients and their draws in units of undisturbed brightness, mean excess of plage, regions, stretches"""
    M, s, n = {}, 0, 0
    for r in R:
        y = light(r[4])
        if y is None or not use(r):
            continue
        X, y = r[3].astype(float), y.astype(float)
        A, w = np.concatenate([np.stack([f(X, np.sin(np.radians(r[2]))) for f in columns.values()], -1), beside(X)], 1), min(len(y), 1500) / len(y)
        s, n = s + w * (y - 1).sum(), n + w * len(y)
        A, y = A - A.mean(0), y - y.mean()
        a, b, k = M.get(r[0], (0, 0, 0))
        M[r[0]] = a + w * A.T @ A, b + w * A.T @ y, k + 1
    A, b = (np.stack([q[i] for q in M.values()]) for i in (0, 1))
    i, e = np.random.default_rng(0).integers(len(M), size=(draws, len(M))), 1e-9 * np.diag(np.diag(A.sum(0)))
    c, m = np.linalg.solve(A.sum(0) + e, b.sum(0)), len(columns)
    return dict(zip(columns, c[:m])), dict(zip(columns, np.concatenate([np.linalg.solve(A[j].sum(1) + e, b[j].sum(1)[..., None])[:, :m, 0] for j in np.array_split(i, 20)]).T)), s / n, sum(q[2] for q in M.values()), len(M)


LEAN = dict(lean=lambda X, s: part(X, 0, 12, 0) + part(X, 0, 12, 1))
PARTS = {"west-east": lambda X, s: part(X, 0, 12, 0), "north-south": lambda X, s: part(X, 0, 12, 1)}
SIGN = {"sign": lambda X, s: X[:, TERMS], "sign x sine": lambda X, s: X[:, TERMS] * s}


def tell(R, name, light, unit=None):
    """The fits of the rules for one kind of light; per cent of `unit` (its own mean excess)"""
    out, keep = {}, {}
    near = lambda r: abs(r[2]) < 15  # noqa: E731
    for what, columns, use in (("sign", SIGN, None), ("lean", LEAN, None), ("parts", PARTS, None), ("lean and sign", LEAN | SIGN, None), ("near the middle", PARTS, near)) + tuple(
            (f"lean at {h}", {"lean": lambda X, s, h=h: part(X, 0, h, 0) + part(X, 0, h, 1)}, None) for h in HEIGHTS if h != 12):
        c, B, m, n, k = fits(R, light, columns, use or (lambda r: True))
        m = unit or m
        for q in columns:
            lo, hi = np.percentile(B[q], [2.5, 97.5]) / m
            out[f"{what}: {q}"], keep[what, q] = [round(100 * float(x), 1) for x in (c[q] / m, lo, hi)], (c[q], B[q])
            print(f"{name:10}{what:17}{q:12} {100 * c[q] / m:+6.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]   {n} regions, {k} stretches, excess {m:.3f}")
    a, b = keep["sign", "sign x sine"], keep["lean and sign", "sign x sine"]  # the same draws
    fall = np.percentile((a[1] - b[1]) / m, [2.5, 97.5])
    out["fall of sign x sine"], out["share that falls"], out["excess"] = [round(100 * float(x), 1) for x in ((a[0] - b[0]) / m, *fall)], round(float(1 - b[0] / a[0]), 3), round(float(m), 4)
    print(f"{name:10}sign x sine falls by {100 * (a[0] - b[0]) / m:+.1f} [{100 * fall[0]:+.1f}, {100 * fall[1]:+.1f}], a share of {1 - b[0] / a[0]:.2f}")
    return out


def save(name, out):
    Path(__file__).with_name(f"lean_{name}.json").write_text(json.dumps(out, indent=0))


def curves(R, light, bins=9):
    """For the figure: brightness of plage against the lean, west-east and north-south apart, all else in the fit taken out; per cent of the mean excess. Regions weigh as in the fits"""
    out, L = {}, []
    c, _, m, *_ = fits(R, light, PARTS, draws=2)
    M = {}
    for r in R:  # the same fit once more, for the coefficients of all terms
        y = light(r[4])
        if y is not None:
            X = r[3].astype(float)
            A, w, y = np.concatenate([np.stack([f(X, 0) for f in PARTS.values()], -1), beside(X)], 1), min(len(y), 1500) / len(y), y.astype(float)
            A, y = A - A.mean(0), y - y.mean()
            a, b = M.get(0, (0, 0))
            M[0] = a + w * A.T @ A, b + w * A.T @ y
            L.append((r[0], A.astype(np.float32), y.astype(np.float32), w))
    A, b = M[0]
    full = np.linalg.solve(A + 1e-9 * np.diag(np.diag(A)), b)
    S, W_ = np.concatenate([np.full(len(q[2]), q[0]) for q in L]), np.concatenate([np.full(len(q[2]), q[3]) for q in L])
    A, y = np.concatenate([q[1] for q in L]), np.concatenate([q[2] for q in L])
    e, U = y - A @ full.astype(np.float32), np.unique(S)
    i = np.random.default_rng(0).integers(len(U), size=(1000, len(U)))
    for j, n in enumerate(PARTS):
        x, z = A[:, j], (e + A[:, j] * full[j]) / m * 100
        b = np.digitize(x, np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]))
        T = np.array([[[(W_ * q)[(S == u) & (b == k)].sum() for q in (np.ones_like(x), x, z)] for k in range(bins)] for u in U])
        B = T[i].sum(1)
        out[n] = dict(lean=(T.sum(0)[:, 1] / T.sum(0)[:, 0]).round(4).tolist(), light=(T.sum(0)[:, 2] / T.sum(0)[:, 0]).round(2).tolist(), interval=np.percentile(B[..., 2] / B[..., 0], [2.5, 97.5], 0).round(2).tolist())
    return out


def draw():
    """After the tests: the curves of the figure, Kanzelhoehe's odd stretches and Meudon"""
    save("curves", {"Kanzelhoehe": curves(rows(Q.SHARP, 1), lambda q: q.get("kanz")), "Meudon": curves(rows(Q.OUT), lambda q: q.get("ha"))})


def look():
    save("look", tell(rows(Q.SHARP, 0), "H-alpha", lambda q: q.get("kanz")))


def test():
    save("test", tell(rows(Q.SHARP, 1), "H-alpha", lambda q: q.get("kanz")))


def meudon():
    R = rows(Q.OUT)
    out = dict(middle=tell(R, "middle", lambda q: q.get("ha")))
    m = out["middle"]["excess"]
    for name, light in dict(mean=lambda q: (q["red"] + q["violet"]) / 2, moving=lambda q: 1 + (q["red"] - q["violet"]) / 2, calcium=lambda q: q.get("ca")).items():
        out[name] = tell(R, name, light, None if name == "calcium" else m)  # in units of the middle of the line
    save("meudon", out)


if __name__ == "__main__":
    dict(look=look, test=test, meudon=meudon, curves=draw)[sys.argv[1]]()
