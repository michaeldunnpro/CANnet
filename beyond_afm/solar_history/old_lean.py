"""The gas threads of lean.py on the film of 1948 to 1966: is H-alpha brighter where the lines of force lean towards us, with no magnetogram at all?

    python beyond_afm/solar_history/old_lean.py look      days since 2010, for exploring: the same steps with calcium instead of magnetograms
    python beyond_afm/solar_history/old_lean.py test      the film of 1948 to 1966, once -> old_lean.json

As lean.py, with two things put in place of the magnetogram: the strength of the field is calcium's brightness, its sign the side that the network of calcium_side.py expects from calcium alone (between -1, surely following, and +1, surely
leading). The field is worked out above that; the lean of the field without signs is in the fit as before. Places of plage as in calcium_side.places.

RULE, written on 26 December 2026 after `look` and after old_film.py's test (which said that the two sides differ on this film as they do today), before the lean was worked out for any day of the film: the north-south part of the
lean at 12 thousand km above 0 with its whole 95 % interval. That part owes nothing to east and west, where the network's sides partly rest on the place within a region. The west-east part is reported beside it, without a rule.
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import calcium_side as C
import lean as A
import numpy as np
from scipy import ndimage

import physics as P  # noqa: E402

G, S, SCALE = ndimage.gaussian_filter, np.radians(A.STEP), 200.  # pixels a solar radius


def regions(day, stretch, h, c, t, N):
    """Rows as lean.region gives them, from brightness alone (410 x 410 maps, undisturbed Sun = 0)"""
    b0, c = np.radians(C.M.tilt(t)), np.nan_to_num(c)
    side = np.kron(C.sides(C.half(c), t, N), np.ones((2, 2)))
    c = c / max(np.percentile(G(C.half(c), .5)[C.R < .8], 98), 1e-3)
    lat, lon, _ = P.places(C.M.tilt(t))
    ok, lab = (P.R < .75) & np.isfinite(h) & (ndimage.distance_transform_edt(G(c, 1) > -.2) > 5), ndimage.label(G(c, 8) > .12)[0]
    size, out = np.bincount(lab.ravel(), (ok & (G(c, 1) > .25)).ravel()), []
    for g in np.flatnonzero(size > 100):
        w = np.clip(c, 0, 3) * (lab == g)
        if g == 0 or w.sum() <= 0:
            continue
        la0, lo0 = ((w * q).sum() / w.sum() for q in (lat, lon))
        if not np.radians(4) < abs(la0) < np.radians(40):
            continue
        j, i = np.mgrid[:A.SIDE, :A.SIDE] - (A.SIDE - 1) / 2
        la, lo = la0 + j * S, lo0 + i * S / np.cos(la0)
        x, y = np.cos(la) * np.sin(lo), np.sin(la) * np.cos(b0) - np.cos(la) * np.cos(lo) * np.sin(b0)
        mu = np.sin(la) * np.sin(b0) + np.cos(la) * np.cos(lo) * np.cos(b0)
        west, north = -np.sin(lo) * np.cos(b0), np.cos(la) * np.sin(b0) - np.sin(la) * np.cos(lo) * np.cos(b0)
        at = [(y - P.Y[0, 0]) * SCALE, (x - P.X[0, 0]) * SCALE]
        get = lambda a, o=1: ndimage.map_coordinates(a.astype(np.float32), at, order=o, mode="nearest")  # noqa: E731
        seen = mu > .3
        q, s = get(c) * seen, get(side)
        source, L = np.clip(q - .1, 0, 4), []
        for f in (source * s, source):
            for z in A.HEIGHTS:
                bw, bn, bz = A.above(f, z)
                b2 = bw**2 + bn**2 + bz**2 + 1e-7
                L += [2 * bw * west * bz * mu / b2, 2 * bn * north * bz * mu / b2, bz**2 / b2]
        c1, c2, c5, c12, c25 = (G(q, r) for r in (1.5, 3, 7, 14, 28))
        k = (get(lab, 0) == g) & (get(ok, 0) > 0) & (c1 > .25) & seen
        X = np.stack([np.ones_like(c1), c1, c1**2, c1**3, c2, c5, c12, c25, mu, mu**2, c1 * mu, c5 * mu, ndimage.laplace(c1), c1 * c5, s, *L], -1)[k][::5].astype(np.float32)
        if len(X) >= 60 and X[:, A.TERMS].std() > .05:
            out.append((stretch, np.degrees(la0), np.degrees(lo0), X, {"ha": 1 + get(np.nan_to_num(h))[k][::5]}, day))
    return out


def now(day):
    import full_disk_today as K
    C.torch.set_num_threads(1)
    c, f = C.calcium(day), C.number(day) % 5
    if c is None:
        return []
    h = np.where(P.R < .95, C.L.flat(K.read(day).reshape(410, 2, 410, 2).mean((1, 3))), np.nan)
    return regions(day, C.number(day), h, c, K.time(day), C.nets("ab" if f == 0 else "b" if f < 3 else "a"))


def then(day):
    import old_film as O
    C.torch.set_num_threads(1)
    I, t, how = O.pictures_of(day)
    return [] if "no" in how else regions(day, C.number(day), np.where(P.R < .93, I[0], np.nan), I[1], t, C.nets())


def rows(do, days):
    with ProcessPoolExecutor(4) as p:
        return [r for q in p.map(do, days, chunksize=4) for r in q]


def look():
    import full_disk_today as K
    A.save("calcium_look", A.tell(rows(now, [d for d in sorted(f.stem[2:] for f in K.STORE.glob("c_*.npz")) if (K.STORE / f"h_{d}.npy").exists()]), "since 2010", lambda q: q["ha"]))


def test():
    days = [d for d, _, _ in pickle.loads((C.SET / "film.pkl").read_bytes())]
    A.save("calcium_film", A.tell(rows(then, days), "1948 to 1966", lambda q: q["ha"]))


if __name__ == "__main__":
    dict(look=look, test=test)[sys.argv[1]]()
