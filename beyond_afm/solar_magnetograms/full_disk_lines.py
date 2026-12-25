"""The lines between plus and minus, where filaments form and many flares start: drawn from H-alpha alone, against SDO's. They do not depend on which side is plus, so the pairs of full_disk_pairs.py may show better here.

    python beyond_afm/solar_magnetograms/full_disk_lines.py choose        settings, on the days for choosing (needs the maps of full_disk_pairs.py: maps, mean)
    python beyond_afm/solar_magnetograms/full_disk_lines.py test NAME LIMIT CROSSING LIMIT_OF_TODAY       once

PROTOCOL, written on 25 December 2026 before any line was scored.
- Measured line: SDO's field, blurred by 7,000 km (sigma 2 pixels), changes sign, with more than 20 G on both sides within 10,000 km (3 pixels). Within .9 radii. Strong line: more than 100 G on both sides.
- Drawn line: the same rule on a map drawn from H-alpha: plus and minus of the map times the strength it sees, with a limit of its own for the strength on both sides (LIMITS), chosen on the days for choosing.
- Versions: "today" (solar_evolution's map, a week of images), "one image" (the network's map of the day), "pairs" (the whole Sun solved with the pairs of the week, full_disk_pairs.solve; gain 4 or 12, own odds in
  full or a third). A line may also be left out where the pairs across it do not say "opposite" (share of opposite among pairs that cross it, limit chosen too).
- Score: found = share of the measured line with a drawn line within 10,000 km; true = share of the drawn line with a measured line within 10,000 km; F = 2 found true / (found + true). Lengths of all days of a stretch
  are added up first, then the mean over stretches; 95 % interval of the difference to "today" from drawing stretches anew. By chance: the drawn lines of the day laid over the measured ones of another day.
- CHOSEN on 127 days in 12 stretches (limits 6 to 110 G, crossing 0 to .85): today's map, 30 G on both sides, and at least .65 "opposite" across the line by the pairs: F .755 (found .766, true .748), against
  today's own best (45 G, no pairs) .700. The solved maps are close behind (.751). So the pairs serve to strike out lines that are not there. To the test: test today 30 .65 45
- TEST, once, 258 days in 24 stretches: F .778 against .732 (+.046 [+.035, +.056]), found .772 against .730, true .787 against .738; strong lines .939 against .946 (-.006 [-.011, -.002]); by chance .029.
- The setting with the best F on the days for choosing goes to the test days, once, against "today" with its own best limit. The pairs are taken for lines if the interval lies above 0.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage

import full_disk_pairs as A

DISK = np.hypot(*np.mgrid[-3:4, -3:4]) <= 3.2
LIMITS = (30., 45., 60., 80., 110.)  # first tried 6 to 45; the best was at the end
WAYS = {"today": None, "one image": None, "pairs 4": (4., 1.), "pairs 12": (12., 1.), "pairs 12, own a third": (12., .33)}
CROSS = (0., .5, .65)


def line(f, limit):
    """Where a signed map changes sign with more than `limit` on both sides close by"""
    import physics as P
    p = f > 0
    z = np.zeros(f.shape, bool)
    z[1:] |= p[1:] != p[:-1]
    z[:, 1:] |= p[:, 1:] != p[:, :-1]
    return z & ndimage.binary_dilation(f > limit, DISK) & ndimage.binary_dilation(f < -limit, DISK) & (P.R < .9)


def across(r):
    """For every place, how sure the pairs that have it in their middle are that their ends are opposite (pairs of 21,000 km), the clearest direction"""
    out = np.zeros(r.shape[1:], np.float32)
    for k, (dy, dx) in enumerate(A.OFFSETS):
        if A.GROUP[k] == 1:
            out = np.maximum(out, A.shifted(1 / (1 + np.exp(r[k])), (-(dy // 2), -(dx // 2))))
    return out


def count(drawn, true, far):
    """Lengths: measured, found, drawn, true"""
    near = ndimage.distance_transform_edt(~drawn) if drawn.any() else np.full(drawn.shape, 99.)
    return [true.sum(), (true & (near <= 3)).sum(), drawn.sum(), (drawn & (far <= 3)).sum()]


def one(q):
    import score as S
    import truth as T
    day, other, ways, limits, cross = q
    V, v = A.scoring(), T.field(day)
    if S.areas(v, v)["area"] <= .002:
        return None
    b = ndimage.gaussian_filter(v, 2)
    true, strong, else_ = line(b, 20), line(b, 100), line(ndimage.gaussian_filter(T.field(other), 2), 20)
    far, far_else = (ndimage.distance_transform_edt(~x) for x in (true, else_))
    week, first = (np.load(V.OUT / f"{n}_{day}.npy").astype(np.float32) for n in ("model", "one"))
    r = np.load(A.OUT / "both_week" / f"{day}.npy")[2:].astype(np.float32) / 20
    x, out = across(r), {}
    for n in ways:
        o = first[0] if n == "one image" else week[0]
        if WAYS[n]:
            o = A.solve(WAYS[n][1] * o, r, first[1], WAYS[n][0])
        f = np.sign(o) * (first[1] if n == "one image" else week[1])
        for t in limits:
            z = line(f, t)
            for c in cross:
                y = z & (x >= c)
                near = ndimage.distance_transform_edt(~y) if y.any() else np.full(y.shape, 99.)
                out[n, t, c] = count(y, true, far) + count(y, else_, far_else) + [strong.sum(), (strong & (near <= 3)).sum()]
    return T.stretch(day)[0], out


def table(which, ways=tuple(WAYS), limits=LIMITS, cross=CROSS, cpus=4):
    """version, limit, crossing -> per stretch: found, true, F, F by chance, strong lines found"""
    L = A.chosen(which)
    with ProcessPoolExecutor(int(cpus)) as p:
        R = [r for r in p.map(one, [(d, L[(k + len(L) // 2) % len(L)], ways, limits, cross) for k, d in enumerate(L)]) if r]
    s = np.array([r[0] for r in R])
    out = {}
    for k in R[0][1]:
        q = np.stack([np.sum([r[1][k] for r in R if r[0] == t], 0) for t in np.unique(s)]).astype(float)
        f, t, f0, t0 = q[:, 1] / q[:, 0], q[:, 3] / np.maximum(q[:, 2], 1), q[:, 5] / q[:, 4], q[:, 7] / np.maximum(q[:, 6], 1)
        out[k] = np.stack([f, t, 2 * f * t / np.maximum(f + t, 1e-9), 2 * f0 * t0 / np.maximum(f0 + t0, 1e-9), q[:, 9] / np.maximum(q[:, 8], 1)], 1)
    print(which, len(R), "days,", len(np.unique(s)), "stretches")
    return out


def tell(H, k, base=None):
    m = H[k].mean(0)
    print(f"{k[0]:24} limit {k[1]:4.0f} G, crossing {k[2]:.1f}: found %.3f, true %.3f, F %.3f (by chance %.3f), strong lines found %.3f" % tuple(m), end="")
    if base:
        i = np.random.default_rng(0).integers(len(H[k]), size=(10000, len(H[k])))
        for c, n in ((2, "F"), (4, "strong")):
            d = H[k][:, c] - H[base][:, c]
            print(f"; {n} over {base[0]} {d.mean():+.3f} [%+.3f, %+.3f]" % tuple(np.percentile(d[i].mean(1), [2.5, 97.5])), end="")
    print()


def main(which, *a):
    if which == "choose":
        H = table(which)
        best = {n: max((k for k in H if k[0] == n and (WAYS[n] or not k[2])), key=lambda k: H[k][:, 2].mean()) for n in WAYS}
        for n in WAYS:
            tell(H, best[n], best["today"])
    else:  # test NAME LIMIT CROSSING LIMIT_OF_TODAY
        n, t, c, t0 = a[0], float(a[1]), float(a[2]), float(a[3])
        H = table(which, ("today", n), (t, t0), tuple({0., c}))
        tell(H, ("today", t0, 0.)), tell(H, (n, t, c), ("today", t0, 0.))


if __name__ == "__main__":
    main(*sys.argv[1:])
