"""Does H-alpha look the same over the leading and the following side of an active region, where the field is equally strong? A question put to the Sun, not to the network.

The network tells leading from following field by the H-alpha image alone, so the two must look different. Here the look is measured directly, against magnetograms.

    python beyond_afm/solar_history/lead_follow.py today [EVERY]      Kanzelhoehe's camera since 2010 against SDO, H-alpha and calcium K (teaching days only)
    python beyond_afm/solar_history/lead_follow.py film               Kanzelhoehe's film of 1974 to 1992 against Kitt Peak
    python beyond_afm/solar_history/lead_follow.py mitaka             Mitaka's film (Tokyo) of the same years against Kitt Peak
    python beyond_afm/solar_history/lead_follow.py why film|today    afterwards: the sign or the side of the region?

How. H-alpha brightness less its surroundings (median over 75 pixels of 3,480 km), in units of the undisturbed Sun, at half resolution; field smoothed by a pixel; within .75 radii, 4 to 40 degrees from the equator,
40 to 300 gauss. All such places of a year make one least-squares fit: brightness from the field, the field of the surroundings at three widths, and the angle of view, with no word about signs. What is left over is
then compared, region by region: mean over the leading sign less mean over the following one, `difference`. Regions: connected places with a mean strength above 25 G over 8 pixels, with 80 places of each sign.
Leading: the sign that goes ahead in that hemisphere and sunspot cycle (Hale's rule). It turns over between the hemispheres and from cycle to cycle, so a magnetogram whose zero is off, or that measures one sign too
strong, cannot make the same difference in all four cases.
Over the regions a line is fitted: difference = middle + slope x sine of the region's longitude (west positive); 95 % intervals by drawing stretches of 28 days anew.
Kinds of place: near sunspots (within 12 pixels, 42,000 km, of a spot-like field above 450 G) and plage (the rest of a region).

SEEN FIRST, on two fifths of the days since 2010 with simpler fits (exploring, no rules): in plage the leading side is fainter by .014 and .008, where the mean excess is .05. That hides more than it shows: in the
eastern half of the disk the difference is -.042, in the western +.015. Whichever side lies nearer the limb is the brighter one, and something in favour of the following side seems left at the middle.

RULES for the film, written on 26 December 2026 before it was looked at. Other telescope set-up, other magnetograph, other sunspot cycles (21 and 22).
1. Limb side brighter: confirmed if the slope in plage is above 0 with its whole 95 % interval, and above 0 in all four cases of hemisphere and leading sign.
2. Leading side fainter: confirmed if the difference at the middle in plage is below 0 with its whole interval, and below 0 in all four cases.
Places near spots are reported beside it, and the same with the field moved 2 pixels east and west, to show what a slip between image and magnetogram would do. All days with Kanzelhoehe's film and a field laid on it
count, days with swapped magnetograms turned over. Mitaka's film is a third look with a telescope, filter and people that have nothing to do with Kanzelhoehe; the same rules, on images within 12 hours of the magnetogram.
"""
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("solar_evolution", "solar_magnetograms")]
import full_disk_map as M  # noqa: E402
import full_disk_strength as W  # noqa: E402
import physics as P  # noqa: E402

G, KINDS, LEAST = ndimage.gaussian_filter, ("plage", "near spots"), 80


def flat(a):
    """Brightness less its surroundings"""
    return G(a, 1) - ndimage.zoom(ndimage.median_filter(a[::5, ::5], 15), 5, order=1)


def places(y, v, t):
    """Rows, one per place: brightness, the terms of the fit (8), leading or following (+-1), region, near spots, sine of longitude, hemisphere, leading sign there"""
    lat, lon, mu = P.places(M.tilt(t))
    lat, s = np.degrees(lat), np.sin(lon)
    vs, a = G(v, 1), np.abs(v)
    m, q = np.abs(vs), np.log(np.maximum(np.abs(vs), 1))
    n3, n6, n12 = (np.log(G(a, w) + 5) for w in (3, 6, 12))
    spots = ndimage.distance_transform_edt(G(a, 1) <= 450) <= 12
    region = ndimage.label(G(a, 8) > 25)[0]
    lead = np.sign(vs) * W.leading(t, lat)
    k = (P.R < .75) & (m > 40) & (m < 300) & (np.abs(lat) > 4) & (np.abs(lat) < 40) & (region > 0) & np.isfinite(y)
    return np.stack([y, np.ones_like(y), q, q**2, n3, n6, n12, n3 * q, n6**2, mu, mu**2, lead, region, spots, s, np.sign(lat), W.leading(t, lat)], -1)[k].astype(np.float32)


def moved(y, v, t):
    return {"H-alpha": places(y, v, t)} | {f"field moved {abs(s)} pixels {'west' if s > 0 else 'east'}": places(y, np.roll(v, s, 1), t) for s in (-2, 2)}


def of_today(day):
    import full_disk_today as K
    import truth as T
    t, v = K.time(day), np.nan_to_num(T.field(day)).astype(np.float32)
    out, f = moved(flat(K.read(day).reshape(410, 2, 410, 2).mean((1, 3))), v, t), K.STORE / f"c_{day}.npz"
    if f.exists():
        c = np.load(f)["a"][0].astype(np.float32)
        if c.max() > 0:
            out["calcium K"] = places(np.where(c > 0, flat(c / np.median(c[c > 0])), np.nan), v, t)
    return day, out


def of_film(day):
    import full_disk_two_films as F
    ha, t, v = F.truth(day)
    v = np.nan_to_num(v) * (-1 if F.swapped(day) else 1)
    return day, moved(flat(ha.reshape(410, 2, 410, 2).mean((1, 3)).astype(np.float32)), v.astype(np.float32), t)


def of_mitaka(q):
    import full_disk_two_films as F
    day, film, when = q
    f = F.T.file(dict(day=day, film=film))
    new = not f.exists()
    if new and "drop" in F.T.lay_one(q):  # Kitt Peak's field on the film, by strength alone
        return day, {}
    ha, v = np.load(f).astype(np.float32)
    if new:
        f.unlink()  # 3 GB otherwise
    v = F.A.lay(F.F.halves(ha), F.F.halves(v), "shift") * (-1 if F.swapped(day) else 1)
    return day, moved(flat(F.F.halves(ha)), np.nan_to_num(v).astype(np.float32), F.Y.seen(film))


def near_mitaka():
    """Day of a magnetogram, the image of Mitaka nearest in time within 12 hours, the magnetogram's time"""
    import full_disk_two_films as F
    out = []
    for d, w in sorted(F.times().items()):
        t = dt.datetime.fromisoformat(w)
        Q = [(abs((F.Y.seen(n) - t).total_seconds()) / 3600, n) for k in (0, 1) for n in F.mitaka().get(f"{t + dt.timedelta(days=k):%y%m%d}", [])]
        if Q and min(Q)[0] < 12:
            out.append((d, min(Q)[1], w))
    return out


def regions(R, name):
    """One row per region: stretch, near spots, hemisphere, leading sign, sine of longitude, difference, mean excess, places, day"""
    years = {}
    for d, o in R:
        if name in o:
            years.setdefault(d[:4], []).append((d, o[name]))
    out = []
    for L in years.values():
        A = np.concatenate([a for _, a in L]).astype(float)
        b = np.linalg.lstsq(A[:, 1:11].T @ A[:, 1:11], A[:, 1:11].T @ A[:, 0], rcond=None)[0]
        for d, a in L:
            left = a[:, 0] - a[:, 1:11] @ b
            for g in np.unique(a[:, 12]):
                for near in (0, 1):
                    k = (a[:, 12] == g) & (a[:, 13] == near)
                    p, f = k & (a[:, 11] > 0), k & (a[:, 11] < 0)
                    if min(p.sum(), f.sum()) >= LEAST:
                        h = np.sign(a[k, 15].mean()) or 1
                        out.append((dt.datetime.strptime(d, "%Y%m%d").toordinal() // 28, near, h, a[k & (a[:, 15] == h), 16].mean() > 0, a[k, 14].mean(), left[p].mean() - left[f].mean(), a[k, 0].mean(), k.sum(), int(d)))
    return np.array(out, float)


def line(r, rng):
    """Difference at the middle of the disk and slope, 95 % intervals over stretches"""
    w, S = np.minimum(r[:, 7], 1500), np.unique(r[:, 0])
    Q = np.array([[(w * x)[r[:, 0] == u].sum() for x in (1, r[:, 4], r[:, 4] ** 2, r[:, 5], r[:, 5] * r[:, 4])] for u in S])

    def fit(q):
        n, s, ss, d, ds = np.moveaxis(q, -1, 0)
        m = (n * ds - s * d) / (n * ss - s**2)
        return np.stack([(d - m * s) / n, m], -1)
    B = np.percentile(fit(Q[rng.integers(len(S), size=(5000, len(S)))].sum(1)), [2.5, 97.5], axis=0)
    a = fit(Q.sum(0))
    return dict(middle=a[0], middle_low=B[0, 0], middle_high=B[1, 0], slope=a[1], slope_low=B[0, 1], slope_high=B[1, 1], excess=w @ r[:, 6] / w.sum(), regions=len(r), stretches=len(S))


def tell(R):
    rng, all_, keep = np.random.default_rng(0), {}, {}
    for n in dict.fromkeys(n for _, o in R for n in o):
        r = keep[n] = regions(R, n)
        print(n)
        for c, name in enumerate(KINDS):
            for what, k in [("all", r[:, 1] == c)] + [(f"{'north' if h > 0 else 'south'}, leading {'plus' if q else 'minus'}", (r[:, 1] == c) & (r[:, 2] == h) & (r[:, 3] == q)) for h in (1, -1) for q in (1, 0)]:
                if len(np.unique(r[k, 0])) > 5 and (what == "all" or "moved" not in n):
                    m = all_[f"{n}; {name}; {what}"] = line(r[k], rng)
                    print(f"  {name:11}{what:22} middle {m['middle']:+.4f} [{m['middle_low']:+.4f}, {m['middle_high']:+.4f}]  slope {m['slope']:+.4f} [{m['slope_low']:+.4f}, {m['slope_high']:+.4f}]  of {m['excess']:.3f}, {m['regions']} regions, {m['stretches']} stretches")
    return all_, keep


def run(one, L, name):
    with ProcessPoolExecutor(4) as p:
        R = list(p.map(one, L, chunksize=4))
    R = [r for r in R if r[1]]
    print(len(R), "days")
    all_, keep = tell(R)
    Path(__file__).with_name(f"lead_follow_{name}.json").write_text(json.dumps({k: {a: round(float(b), 5) for a, b in m.items()} for k, m in all_.items()}, indent=0))
    np.savez(f"/dev/shm/lead_follow_{name}.npz", **{k.replace(" ", "_"): v for k, v in keep.items()})


def today(every=1):
    import full_disk_today as K
    import truth as T
    run(of_today, [d for d in T.measured() if T.number(d) // 28 % 5 and (K.STORE / f"h_{d}.npy").exists()][::int(every)], "today")


def film():
    import full_disk_two_films as F
    run(of_film, sorted(d for d, m in F.mains().items() if m[2] == "kso" and Path(m[1]).exists()), "film")


def mitaka():
    import full_disk_two_films as F
    (F.T.STORE / "pairs").resolve().mkdir(exist_ok=True, parents=True)
    run(of_mitaka, near_mitaka(), "mitaka")


def why(which, every=1):
    """After the film was scored: is it the sign or the side? Within a region the limb side is also farther from the middle of the disk. All places in one fit of what is left over: sign (leading less following), sign x sine
    of the region's longitude, and the place's own distance west of the region's middle (per 70,000 km), alone and x that sine. Which carries the slope?"""
    if which == "film":
        import full_disk_two_films as F
        one, L = of_film, sorted(d for d, m in F.mains().items() if m[2] == "kso" and Path(m[1]).exists())
    else:
        import full_disk_today as K
        import truth as T
        one, L = of_today, [d for d in T.measured() if T.number(d) // 28 % 5 and (K.STORE / f"h_{d}.npy").exists()]
    with ProcessPoolExecutor(4) as p:
        R = list(p.map(one, L[::int(every)], chunksize=4))
    rng = np.random.default_rng(0)
    for name in ("H-alpha", "calcium K")[:1 + (which == "today")]:
        for near in (0, 1):
            sums, years = {}, {}
            for d, o in R:
                if name in o:
                    years.setdefault(d[:4], []).append((d, o[name]))
            for Q in years.values():
                A = np.concatenate([a for _, a in Q]).astype(float)
                b = np.linalg.lstsq(A[:, 1:11].T @ A[:, 1:11], A[:, 1:11].T @ A[:, 0], rcond=None)[0]
                for d, a in Q:
                    left = a[:, 0] - a[:, 1:11] @ b
                    for g in np.unique(a[:, 12]):
                        k = (a[:, 12] == g) & (a[:, 13] == near)
                        if min((k & (a[:, 11] > 0)).sum(), (k & (a[:, 11] < 0)).sum()) < LEAST:
                            continue
                        S, x = a[k, 14].mean(), (a[k, 14] - a[k, 14].mean()) / .1
                        X = np.stack([np.ones(k.sum()), a[k, 11] / 2, a[k, 11] / 2 * S, x, x * S], 1).astype(float)
                        X, y = X - X.mean(0), left[k] - left[k].mean()  # within the region alone
                        w = min(k.sum(), 1500) / k.sum()
                        u = dt.datetime.strptime(d, "%Y%m%d").toordinal() // 28
                        q = sums.setdefault(u, [np.zeros((4, 4)), np.zeros(4)])
                        q[0] += w * X[:, 1:].T @ X[:, 1:]
                        q[1] += w * X[:, 1:].T @ y
            XX, Xy = (np.stack([q[i] for q in sums.values()]) for i in (0, 1))
            i = rng.integers(len(XX), size=(3000, len(XX)))
            B = np.percentile(np.linalg.solve(XX[i].sum(1), Xy[i].sum(1)[..., None])[..., 0], [2.5, 97.5], axis=0)
            m = np.linalg.solve(XX.sum(0), Xy.sum(0))
            print(which, name, KINDS[near], len(XX), "stretches:", "; ".join(f"{n} {m[j]:+.4f} [{B[0, j]:+.4f}, {B[1, j]:+.4f}]" for j, n in enumerate(("sign", "sign x longitude", "west", "west x longitude"))))


if __name__ == "__main__":
    dict(today=today, film=film, mitaka=mitaka, why=why)[sys.argv[1]](*sys.argv[2:])
