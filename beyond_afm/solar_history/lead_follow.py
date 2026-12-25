"""Is H-alpha as bright over the leading sign of the field as over the following one, where the field is equally strong? A question put to the Sun, not to the network.

The network tells leading from following field by the H-alpha image alone, so the two must look different. Here the look is measured directly, against magnetograms.

    python beyond_afm/solar_history/lead_follow.py today [EVERY]      Kanzelhoehe's camera since 2010 against SDO, H-alpha and calcium K (teaching days only)
    python beyond_afm/solar_history/lead_follow.py film               Kanzelhoehe's film of 1974 to 1992 against Kitt Peak
    python beyond_afm/solar_history/lead_follow.py lay                Kitt Peak's field on Mitaka's film, by strength alone
    python beyond_afm/solar_history/lead_follow.py mitaka             Mitaka's film (Tokyo) of the same years against Kitt Peak

How. H-alpha brightness less its surroundings (median over 75 pixels of 3,480 km), in units of the undisturbed Sun, at half resolution; field smoothed by a pixel; within .75 radii, 4 to 40 degrees from the equator,
40 to 300 gauss. Per day, hemisphere and kind of place a least-squares fit of the brightness on the field, the field of the surroundings at three widths, the angle of view, the longitude and the latitude, and one step
between leading and following sign: `delta`, leading less following. Leading: the sign that goes ahead in that hemisphere and sunspot cycle (Hale's rule). It turns over between the hemispheres and from cycle to
cycle, so a magnetogram whose zero is off, or that measures one sign too strong, cannot make the same delta in all four cases.
Kinds of place: near sunspots (within 12 pixels, 42,000 km, of a spot-like field above 450 G), plage without spots (mean strength above 40 G over 4 pixels), scattered field (the rest).

Seen first on every fifth of the days since 2010 (exploring, no rules): H-alpha -.018 near spots, -.014 in plage without spots, where the mean excess is .070 and .051, nothing in scattered field; calcium K shows
nothing of the kind in plage without spots (+.008 of .131).

RULES for the film, written on 26 December 2026 before it was looked at. Other telescope set-up, other magnetograph, other sunspot cycles (21 and 22). The finding counts as confirmed if delta in plage without spots
is below 0 with its whole 95 % interval (stretches of 28 days drawn anew), and is below 0 in all four cases of hemisphere and leading sign. Near spots and scattered field are reported beside it, and the same with the
field moved 2 pixels east and west, to show what a slip between image and magnetogram would do. All days with Kanzelhoehe's film and a field laid on it count, days with swapped magnetograms turned over.
Mitaka's film is a third look with a telescope, filter and people that have nothing to do with Kanzelhoehe; the same rule, on images within 12 hours of the magnetogram (written before it was looked at, too).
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

G, KINDS = ndimage.gaussian_filter, ("near spots", "plage without spots", "scattered")


def flat(a):
    """Brightness less its surroundings"""
    return G(a, 1) - ndimage.zoom(ndimage.median_filter(a[::5, ::5], 15), 5, order=1)


def kinds(v):
    a = np.abs(v)
    near = ndimage.distance_transform_edt(G(a, 1) <= 450) <= 12
    return np.where(near, 0, np.where(G(a, 4) > 40, 1, 2))


def deltas(y, v, t, low=40, high=300, least=150):
    """Rows: kind, hemisphere, leading sign there, delta, mean excess brightness, plain difference, places"""
    lat, lon, mu = P.places(M.tilt(t))
    lat, s = np.degrees(lat), np.sin(lon)
    vs, kind = G(v, 1), kinds(v)
    a, near, lead, out = np.abs(vs), [np.log(G(np.abs(v), w) + 5) for w in (3, 6, 12)], np.sign(vs) * W.leading(t, lat), []
    for c in range(3):
        for h in (1, -1):
            k = (P.R < .75) & (a > low) & (a < high) & (lat * h > 4) & (lat * h < 40) & (kind == c) & np.isfinite(y)
            if min((k & (lead > 0)).sum(), (k & (lead < 0)).sum()) < least:
                continue
            q, o = np.log(a[k]), np.ones(k.sum())
            X = np.stack([o, q, q**2, *[n[k] for n in near], near[0][k] * q, near[1][k] ** 2, mu[k], s[k], s[k] ** 2, lat[k] * h / 20, lead[k] / 2], 1).astype(float)
            b = np.linalg.lstsq(X, y[k], rcond=None)[0]
            out.append((c, h, int(W.leading(t, 20 * h)), b[-1], y[k].mean(), y[k][lead[k] > 0].mean() - y[k][lead[k] < 0].mean(), int(k.sum())))
    return out


def moved(y, v, t):
    return {"H-alpha": deltas(y, v, t)} | {f"field moved {abs(s)} pixels {'west' if s > 0 else 'east'}": deltas(y, np.roll(v, s, 1), t) for s in (-2, 2)}


def of_today(day):
    import full_disk_today as K
    import truth as T
    t, v = K.time(day), np.nan_to_num(T.field(day)).astype(np.float32)
    out, f = moved(flat(K.read(day).reshape(410, 2, 410, 2).mean((1, 3))), v, t), K.STORE / f"c_{day}.npz"
    if f.exists():
        c = np.load(f)["a"][0].astype(np.float32)
        if c.max() > 0:
            out["calcium K"] = deltas(np.where(c > 0, flat(c / np.median(c[c > 0])), np.nan), v, t)
    return day, out


def of_film(day):
    import full_disk_two_films as F
    ha, t, v = F.truth(day)
    v = np.nan_to_num(v) * (-1 if F.swapped(day) else 1)
    return day, moved(flat(ha.reshape(410, 2, 410, 2).mean((1, 3)).astype(np.float32)), v.astype(np.float32), t)


def of_mitaka(q):
    import full_disk_two_films as F
    day, film = q
    ha, v = np.load(F.T.STORE / "pairs" / f"{day}_{film}.npy").astype(np.float32)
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


def lay():
    import full_disk_two_films as F
    (F.T.STORE / "pairs").resolve().mkdir(exist_ok=True, parents=True)
    L = [q for q in near_mitaka() if not F.T.file(dict(day=q[0], film=q[1])).exists()]
    with ProcessPoolExecutor(4) as p:
        R = list(p.map(F.T.lay_one, L, chunksize=4))
    print(len(L), "to lay, laid", sum("drop" not in r for r in R))


def tell(R):
    rng, all_ = np.random.default_rng(0), {}
    for n in dict.fromkeys(n for _, o in R for n in o):
        r = np.array([(dt.datetime.strptime(d, "%Y%m%d").toordinal() // 28, *q) for d, o in R for q in o.get(n, [])], float)

        def mean(k):
            g = np.array([r[k & (r[:, 0] == u)][:, [4, 5]].mean(0) for u in np.unique(r[k, 0])])
            lo, hi = np.percentile(g[rng.integers(len(g), size=(5000, len(g))), 0].mean(1), [2.5, 97.5])
            return dict(delta=g[:, 0].mean(), low=lo, high=hi, excess=g[:, 1].mean(), stretches=len(g), below=(g[:, 0] < 0).mean())
        print(n)
        for c, name in enumerate(KINDS):
            for what, k in [("all", r[:, 1] == c)] + [(f"{'north' if h > 0 else 'south'}, leading {'plus' if q > 0 else 'minus'}", (r[:, 1] == c) & (r[:, 2] == h) & (r[:, 3] == q)) for h in (1, -1) for q in (1, -1)]:
                if len(np.unique(r[k, 0])) > 3 and (what == "all" or "moved" not in n):
                    m = all_[f"{n}; {name}; {what}"] = mean(k)
                    print(f"  {name:20} {what:22} {m['delta']:+.4f} [{m['low']:+.4f}, {m['high']:+.4f}] of {m['excess']:.3f}, {m['stretches']} stretches, below 0 in {m['below']:.2f}")
    return all_


def run(one, L, name):
    with ProcessPoolExecutor(4) as p:
        R = list(p.map(one, L, chunksize=4))
    print(len(R), "days")
    Path(__file__).with_name(f"lead_follow_{name}.json").write_text(json.dumps({k: {a: round(float(b), 5) for a, b in m.items()} for k, m in tell(R).items()}, indent=0))
    np.save(f"/dev/shm/lead_follow_{name}.npy", np.array([(int(d), i, *q) for d, o in R for i, n in enumerate(o) for q in o[n]], float))


def today(every=1):
    import full_disk_today as K
    import truth as T
    run(of_today, [d for d in T.measured() if T.number(d) // 28 % 5 and (K.STORE / f"h_{d}.npy").exists()][::int(every)], "today")


def film():
    import full_disk_two_films as F
    run(of_film, sorted(d for d, m in F.mains().items() if m[2] == "kso" and Path(m[1]).exists()), "film")


def mitaka():
    import full_disk_two_films as F
    run(of_mitaka, [q[:2] for q in near_mitaka() if F.T.file(dict(day=q[0], film=q[1])).exists()], "mitaka")


if __name__ == "__main__":
    dict(today=today, film=film, lay=lay, mitaka=mitaka)[sys.argv[1]](*sys.argv[2:])
