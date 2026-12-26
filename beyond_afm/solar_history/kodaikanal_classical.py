"""How far does a method without a network get on the Kodaikanal plates of 1920 to 1924? Bright regions cut out by hand-made rules, plus and minus by Hale's law

    python beyond_afm/solar_history/kodaikanal_classical.py small FOLDER     plates as laid for the network, 410 x 410 -> data/kodaikanal/small.npy
    python beyond_afm/solar_history/kodaikanal_classical.py choose GREENWICH every setting against Greenwich's spots -> kodaikanal_classical.json
    python beyond_afm/solar_history/kodaikanal_classical.py score GREENWICH  the best one and the network on the same spots

It starts from the same laid and flattened plates as the network. Ways: bright = above K times the plate's own scatter (robust, within .9 radii),
  level    one threshold over the plate
  grow     threshold K, then outwards as far as the picture stays above K / 2
  local    after taking off the brightness of the surroundings (blur of 20 pixels, a tenth of a radius)
  log      blobs: Laplacian of Gaussian, 5 pixels, above K times its own scatter
  otsu     the threshold that parts the bright half of the histogram best (K times as strict)
Holes are filled, patches below a least size dropped, and, if wanted, long thin patches too (stripes: longer than five times their width).
A segmentation has no plus and minus. The sunspot rule adds them: patches closer than twice REACH make a region, and in each the western half gets the sign that leads there (the rule that the network is given too), the eastern half the other.

RULE, written on 26 December 2026 before any of this was run. The setting is the one with the highest r of bright area by latitude and rotation with the square root of Greenwich's spot area (show/butterfly.py), on this very film: an advantage
that the network did not have. REACH is the one with the most of the 95 spots right, again in its favour. A spot belongs to the nearest region within 10 pixels; a spot outside every region counts as wrong, and the share among the others is given
beside it. Network minus classical: days drawn anew, 95 %.

Changed after the first run: (1) the best settings lay at the edge of what was tried, so MORE adds stricter thresholds and smaller patches; (2) its picture of 24 October 1921 showed a plate laid 50 degrees wrong, because no marks were found on it.
Held against Greenwich's groups, plates with marks are right on 37 of 38 busy days, those without on only 17 of 29. So the choice, and every r, is now made on the plates with marks alone, and that plate was turned."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import kodaikanal as K
import numpy as np
from scipy import ndimage

G, SMALL, OUT = ndimage.gaussian_filter, K.HOME / "small.npy", Path(__file__).with_suffix(".json")
V = (np.arange(410) - 204.5) / 200
R = np.hypot(V[:, None], V)
IN, REACH = R < .9, (4, 8, 12, 16)
SETTINGS = [(w, k, a, thin) for w, ks in (("level", (2, 3, 4, 5, 6)), ("grow", (3, 4, 5, 6, 8)), ("local", (2, 3, 4, 5, 6)), ("log", (3, 4, 6, 8)), ("otsu", (1, 1.5, 2))) for k in ks for a in (30, 100, 300) for thin in (False, True)]
MORE = [(w, k, a, True) for w, ks in (("local", (6, 8, 10, 13)), ("log", (5, 6, 8, 10, 13)), ("otsu", (2, 3))) for k in ks for a in (10, 20, 30)]


def scatter(p):
    a, m, b = np.percentile(p[IN], [16, 50, 84])
    return m, max(m - a, 1e-4)                             # the dark side only, so that plage does not count


def bright(p, way, k):
    p = G(np.where(R < .97, p, 1), 1)
    if way == "local":
        p = p - G(p, 20)
    if way == "log":
        p = -ndimage.gaussian_laplace(p, 5)
    m, s = scatter(p)
    if way == "otsu":
        v = np.sort(p[IN & (p > m)])
        c, n = np.cumsum(v), np.arange(1, len(v) + 1)
        a, b = c[:-1] / n[:-1], (c[-1] - c[:-1]) / (len(v) - n[:-1])
        return IN & (p > m + k * (v[(n[:-1] * (len(v) - n[:-1]) * (b - a) ** 2).argmax()] - m))
    if way == "grow":
        lab, n = ndimage.label(IN & (p > m + k / 2 * s))
        keep = np.zeros(n + 1, bool)
        keep[np.unique(lab[IN & (p > m + k * s)])] = True
        keep[0] = False
        return keep[lab]
    return IN & (p > m + k * s)


def tidy(b, least, thin):
    lab, n = ndimage.label(ndimage.binary_fill_holes(b))
    if not n:
        return b
    size = np.bincount(lab.ravel(), minlength=n + 1)
    keep = size >= least
    keep[0] = False
    if thin:
        for i, s in enumerate(ndimage.find_objects(lab), 1):
            if keep[i]:
                e = np.linalg.eigvalsh(np.cov(np.argwhere(lab[s] == i).T) + np.eye(2) / 12)
                keep[i] = e[1] < 25 * e[0]
    return keep[lab]


def cells(b0):
    """Row of latitude (degrees from 60 south) of each point, -1 outside 50 degrees of the middle and .9 radii"""
    b, z = np.radians(b0), np.sqrt(np.maximum(1 - R**2, 0))
    y, x = V[:, None], V[None]                              # rows from south, columns from east
    lat = np.degrees(np.arcsin(np.clip(y * np.cos(b) + z * np.sin(b), -1, 1)))
    lon = np.degrees(np.arctan2(x * np.ones_like(y), z * np.cos(b) - y * np.sin(b)))
    return np.where(IN & (np.abs(lon) < 50) & (np.abs(lat) < 60), np.floor(lat).astype(int) + 60, -1), lat


def rows(q):
    i, b0 = q
    p, (c, _) = np.load(SMALL, mmap_mode="r")[i].astype(np.float32), cells(b0)
    first = {}
    out = [np.bincount(c[c >= 0], minlength=120)]
    for w, k, a, thin in SETTINGS:
        if (w, k) not in first:
            first[w, k] = bright(p, w, k)
        m = tidy(first[w, k], a, thin)
        out.append(np.bincount(c[(c >= 0) & m], minlength=120))
    return np.array(out, np.int32)


def signs(m, t, b0, reach):
    """Region number and sign of every point within `reach` of a patch"""
    import full_disk_strength as W
    d, near = ndimage.distance_transform_edt(~m, return_indices=True)
    lab, n = ndimage.label(d <= reach)
    out, lead = np.zeros(m.shape, int), W.leading(t, cells(b0)[1])
    for i, s in enumerate(ndimage.find_objects(lab), 1):
        k = lab[s] == i
        x = np.broadcast_to(np.arange(410), m.shape)[s]
        if not (k & m[s]).any():
            continue
        west = x >= x[k & m[s]].mean()
        out[s] = np.where(k, np.where(west, 1, -1) * lead[s], out[s])
    return out


def small(folder, q):
    return K.picture(folder, q).reshape(410, 2, 410, 2).mean((1, 3)).astype(np.float16)


def places(gw):
    """Greenwich's spots by latitude and rotation"""
    import importlib.util
    f = Path(__file__).parent / "show"
    old = sys.modules.pop("common", None)
    sys.path.insert(0, str(f))
    s = importlib.util.spec_from_file_location("butterfly", f / "butterfly.py")
    Y = importlib.util.module_from_spec(s)
    s.loader.exec_module(Y)
    sys.path.remove(str(f))
    sys.modules.pop("common")
    if old:
        sys.modules["common"] = old
    Y.START = 1920
    return Y, [r for r in Y.greenwich(gw) if r[0].year >= 1920]


def main(what, arg):
    import old_maps as M
    from functools import partial
    Q = K.table()
    tilt = [M.O.M.tilt(q["t"]) for q in Q]
    if what == "small":
        with ProcessPoolExecutor(4) as e:
            np.save(SMALL, np.array(list(e.map(partial(small, arg), Q, chunksize=8))))
        return
    Y, spots = places(arg)
    if what == "choose":
        SETTINGS.extend(o for o in MORE if o not in SETTINGS)
        with ProcessPoolExecutor(4) as e:
            use = [i for i, q in enumerate(Q) if q["known"]]         # plates with marks only
            N = np.array(list(e.map(rows, [(i, tilt[i]) for i in use], chunksize=8)))
        c = np.array([int((Y.year_fraction(q["t"]) - 1920) * 365.2422 / 27.2753) for q in (Q[i] for i in use)])
        S = np.zeros((c.max() + 1, *N.shape[1:]))
        np.add.at(S, c, N)
        H, out = Y.spots(spots, len(S)), []
        for j, s in enumerate(SETTINGS, 1):
            A = np.where(S[:, 0] > 200, S[:, j] / np.maximum(S[:, 0], 1), np.nan).T
            r = max((Y.agree(f(A), H)[0], n) for f, n in ((np.asarray, "area"), (np.sqrt, "root of area")))
            out.append((round(r[0], 3), r[1], *s))
        out = sorted(out, reverse=True)
        OUT.write_text(json.dumps(out, indent=0))
        print(len(use), "days", len(S), "rotations", *out[:8], "...", *out[-2:], sep="\n")
        for w in ("level", "grow", "local", "log", "otsu"):
            print("best", next(o for o in out if o[2] == w))
        return
    day = {str(q["t"].date()): (i, q["t"], b) for i, (q, b) in enumerate(zip(Q, tilt))}
    net, P = K.answers({d: v[1] for d, v in day.items()}), np.load(SMALL, mmap_mode="r")
    ok = {d: np.sign(T[:, 1]) == T[:, 0] for d, T in net.items()}
    D, rng = sorted(net), np.random.default_rng(0)
    done, seen = {}, set()
    for o in json.loads(OUT.read_text()):
        if o[2] in seen:
            continue
        seen.add(o[2])
        best = None
        for reach in REACH:
            a = {}
            for d in D:
                i, t, b = day[d]
                g = signs(tidy(bright(P[i].astype(np.float32), o[2], o[3]), o[4], o[5]), t, b, reach)
                near = ndimage.distance_transform_edt(g == 0, return_indices=True)
                y, x = (np.round(net[d][:, j] * 200 + 204.5).astype(int) for j in (3, 4))
                s = np.where(near[0][y, x] <= 10, g[near[1][0][y, x], near[1][1][y, x]], 0)
                a[d] = s == net[d][:, 0], s != 0
            n = sum(int(v[0].sum()) for v in a.values())
            if best is None or n > best[0]:
                best = n, reach, a
        n, reach, a = best
        found = sum(int(v[1].sum()) for v in a.values())
        draws = [[np.concatenate([x[D[i]] for i in k]).mean() for x in (ok, {d: a[d][0] for d in D})] for k in rng.integers(len(D), size=(4000, len(D)))]
        draws = np.array(draws)
        print(o, "reach", reach, f"| right {n} of {sum(map(len, ok.values()))}, in a region {found}; network", sum(int(v.sum()) for v in ok.values()),
              "| classical 95 %", np.percentile(draws[:, 1], [2.5, 97.5]).round(3), "network minus classical", np.percentile(draws[:, 0] - draws[:, 1], [2.5, 97.5]).round(3), {d: int(a[d][0].sum()) for d in D})


if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("solar_history", "solar_magnetograms", "solar_evolution")]
    main(*sys.argv[1:])
