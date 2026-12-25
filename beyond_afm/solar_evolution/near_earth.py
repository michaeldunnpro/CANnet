"""A hint that is NOT optical: which way the magnetic field near Earth points. It is taken in after everything else and only here; the identification network and the second model never see it.

The solar wind carries the Sun's large-scale field out to Earth in 4 to 5 days. Field pointing away from the Sun near Earth means that plus wins over a wide area round the middle of the disk those days before; towards
the Sun means minus. In light plus and minus look the same, so this is one bit that no image holds. And it was written down long before there were magnetograms of the whole Sun:

- since November 1963 by satellites (NASA's OMNI record, hourly, with gaps until 1995);
- since 1947 by a compass needle at Thule in Greenland, close to the magnetic pole: its daily swing turns with the field near Earth (Svalgaard 1968, Mansurov 1969); since 1926 at Godhavn; with stations further
  south back to 1844, 80 to 88 % of the days right (Vokhmyanin and Ponyavin 2016).

    python beyond_afm/solar_evolution/near_earth.py get                  satellites, 1963 to May 2026 (100 MB read, 3 MB kept) -> data/near_earth.npz
    python beyond_afm/solar_evolution/near_earth.py ground               Thule and Godhavn, November 2024 to May 2026, and how well they tell what the satellites measured -> data/near_earth_ground.npz
    python beyond_afm/solar_evolution/near_earth.py foretell             how well a magnetogram and our own maps foretell the field near Earth
    python beyond_afm/solar_evolution/near_earth.py choose               weights, on the days for choosing (needs evaluate.py's, history.py's and full_disk_pairs.py's maps in /dev/shm) -> near_earth.json
    python beyond_afm/solar_evolution/near_earth.py limits test          what a perfect record of the wide field could give at most, and one with days wrong
    python beyond_afm/solar_evolution/near_earth.py test                 once
    python beyond_afm/solar_evolution/near_earth.py film                 once: days of 1974 to 1992 kept aside, with the weights learnt on days since 2010 (needs full_disk_two_films.py maps more check, fresh)

The rules, written on 25 December 2026 before this was scored on any test day:
- The hint: mean over +-24 h of (B_r - B_t) / |B| (1: along the spiral away from the Sun, -1: towards), taken LAG days after each longitude faced the Earth, averaged over longitude with a width of 30 degrees; the same
  at every latitude; 0 where nothing was measured. LAG = 4.75 days, from SDO's magnetograms of teaching days alone (4 to 5 days foretell equally well).
- It is added to the log odds with one weight learnt on the days for choosing, together with the weights of the second model and of the past two months (history.py). Seen there while looking for the best form: +.010 on
  a week of maps, +.004 on top of the past months; other widths, the rotations before and after, latitudes and "less what our map already says" were within .001 or worse, so the plainest form stays.
- Score as in history.py: share of the field above 30 G within .95 radii with the right plus or minus; mean over the days of a stretch, then over stretches; paired differences, 95 % intervals from drawing stretches anew.
  Questions, in this order: 1. past two months with pairs, with the hint against without. 2. a week of maps alone, with against without (what a short run of images gains).
- Film: the mean map of a day as full_disk_two_films.py scores it (networks "more", all days kept aside), with the hint times its weight over the second model's weight, as learnt in question 2. Nothing is learnt or chosen
  on film. Only days on which the satellites measured something of the hint's fortnight count for the main score.

Days for choosing, weights learnt without the stretch rated (127 days, 12 stretches): past with pairs .852 -> .855 (+.003 [.000, +.007], 7 of 12), a week alone .823 -> .830 (+.007 [+.001, +.013], 8 of 12).

SCORED ONCE. 258 days, 24 stretches: best maps .885 -> .886 (+.001 [-.001, +.002], 10 of 24), a week alone .861 -> .864 (+.003 [.000, +.006], 16 of 24). Film, 242 days, 42 stretches: .818 -> .821 (+.003 [-.001, +.007],
25 of 42). Real but hardly any use; `limits` says why: the hint is one yes or no for a strip some 70 degrees wide, and even a perfect record of it gives no more.

OMNI: NASA/GSFC Space Physics Data Facility, OMNIWeb, from the public copy at s3://gov-nasa-hdrl-data1 (HelioCloud). Greenland's magnetometers: DTU Space, through THEMIS and CDAWeb.
"""
import datetime as dt
import json
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np

import evaluate as Q
import history as H
import maps as E
import physics as P
import score as S
import truth as T

DATA = Path(__file__).resolve().parents[1] / "data"
SATELLITES, GROUND, KEEP = DATA / "near_earth.npz", DATA / "near_earth_ground.npz", Path(__file__).with_name("near_earth.json")
BUCKET = "https://gov-nasa-hdrl-data1.s3.amazonaws.com/"
OMNI, GREENLAND = "spdf/cdaweb/data/omni/omni_cdaweb/coho1hr_magplasma/", "spdf/cdaweb/data/themis/thg/greenland_gmag/l2/"
LAG, WIDTH, TURN = 4.75, 30., 13.2  # days; degrees; degrees of longitude a day
PH = np.arange(-60, 61, 10.)


def url(u):
    for k in range(4):
        try:
            return urllib.request.urlopen(u, timeout=40).read()
        except OSError as e:
            err = e
            time.sleep(2 * k + 1)
    raise err


def listed(prefix):
    out, more = [], ""
    while True:
        x = url(f"{BUCKET}?list-type=2&max-keys=1000&prefix={prefix}{more}").decode()
        out += re.findall(r"<Key>([^<]*\.cdf)</Key>", x)
        m = re.search(r"<NextContinuationToken>([^<]*)<", x)
        if not m:
            return out
        more = "&continuation-token=" + urllib.parse.quote(m[1], safe="")


def opened(key, work):
    import cdflib
    with tempfile.NamedTemporaryFile(suffix=".cdf") as f:
        f.write(url(BUCKET + key))
        f.flush()
        return work(cdflib.CDF(f.name))


def get():
    import cdflib

    def one(c):
        a = [np.asarray(c.varget(v), float) for v in ("BR", "BT", "BN", "V")]
        return np.stack([np.asarray(cdflib.cdfepoch.unixtime(c.varget("Epoch")), float) / 3600] + [np.where(x < -1e30, np.nan, x) for x in a], 1)
    with ThreadPoolExecutor(4) as p:
        R = np.concatenate(list(p.map(lambda k: opened(k, one), listed(OMNI))))
    R = R[np.argsort(R[:, 0])]
    np.savez_compressed(SATELLITES, hour=np.round(R[:, 0]).astype(np.int32), **{n: R[:, i].astype(np.float32) for i, n in enumerate(("br", "bt", "bn", "v"), 1)})


@cache
def spiral(hours=24):
    """First hour, then for every hour the mean over +-`hours` of the share of the field that points away from the Sun along the spiral; 0 where less than a quarter of them were measured"""
    z = np.load(SATELLITES)
    h0, n = z["hour"][0], z["hour"][-1] - z["hour"][0] + 1
    s = np.full(n, np.nan)
    s[z["hour"] - h0] = (z["br"] - z["bt"]) / np.hypot(z["br"], z["bt"])
    return h0, s, mean(s, hours)


def mean(s, hours):
    ok, i = np.isfinite(s), np.arange(len(s))
    a, c = (np.concatenate([[0], np.cumsum(q)]) for q in (np.where(ok, s, 0), ok))
    lo, hi = np.maximum(i - hours, 0), np.minimum(i + hours + 1, len(s))
    m = c[hi] - c[lo]
    return np.where(m > hours * .5, (a[hi] - a[lo]) / np.maximum(m, 1), 0)


def strip(t):
    """What came by the Earth from the longitudes PH as they stood at the moment t"""
    h0, _, s = spiral()
    k = np.round((t - dt.datetime(1970, 1, 1)).total_seconds() / 3600 - h0 + 24 * (LAG - PH / TURN)).astype(int)
    return np.where((k >= 0) & (k < len(s)), s[np.clip(k, 0, len(s) - 1)], 0)


def hint(t):
    """The same as a map of the disk"""
    lon = np.degrees(P.places(P.tilt(t))[1])
    g = np.exp(-(lon[..., None] - PH) ** 2 / 2 / WIDTH**2)
    return ((g @ strip(t)) / g.sum(-1)).astype(np.float32)


VERSIONS = {"week": (0,), "week, near Earth": (0, 5), "past": (0, 1, 2, 3, 4), "past, near Earth": (0, 1, 2, 3, 4, 5)}
AGAINST = {"past, near Earth + pairs": "past + pairs", "past, near Earth": "past", "week, near Earth": "week", "week, near Earth + pairs": "week + pairs"}


def terms(day):
    o, h = np.load(Q.OUT / f"model_{day}.npy")[0].astype(np.float32), np.load(H.OUT / f"{day}.npy").astype(np.float32)
    return np.concatenate([H.terms(o, h, H.VERSIONS["past"]), hint(T.time(day))[None]])


def sample(day, n=4000):
    v = T.field(day)
    if S.areas(v, v)["area"] <= .002:
        return None
    k = np.flatnonzero((np.abs(v) > 30) & (P.R < .95))
    w = np.minimum(np.abs(v.ravel()[k]), 500)
    k = np.random.default_rng(int(day)).choice(k, min(n, len(k)), replace=False, p=w / w.sum())
    return T.stretch(day)[0], terms(day).reshape(6, -1)[:, k].T, v.ravel()[k] > 0, k


def weights(R, use, leave=None):
    R = [r for r in R if r[0] != leave]
    s = np.array([r[0] for r in R])
    w = np.concatenate([np.full(len(r[2]), 1 / (len(r[2]) * (s == r[0]).sum())) for r in R])
    return H.fit(np.concatenate([r[1][:, use] for r in R]), np.concatenate([r[2] for r in R]), w / w.mean())


def result(q):
    import full_disk_pairs as A
    day, W = q
    v = T.field(day)
    if S.areas(v, v)["area"] <= .002:
        return None
    x = terms(day)
    M = {n: np.tensordot(np.asarray(b, np.float32), x[list(VERSIONS[n])], 1) for n, b in W.items()}
    r, seen = np.load(A.OUT / "both_week" / f"{day}.npy")[2:].astype(np.float32) / 20, np.load(Q.OUT / f"one_{day}.npy")[1].astype(np.float32)
    M |= {f"{n} + pairs": A.solve(np.clip(m, -E.SURE, E.SURE), r, seen, 4., 0.) for n, m in list(M.items())}
    unsure = np.abs(x[0]) < np.log(4)
    return T.stretch(day)[0], {n: (S.right(m, v), S.right(m, v, unsure)) for n, m in M.items()}


def tell(R, against=AGAINST):
    s = np.array([r[0] for r in R])
    u = np.unique(s)
    G = {n: np.stack([np.mean([r[1][n] for r in R if r[0] == t], 0) for t in u]) for n in R[0][1]}
    i = np.random.default_rng(0).integers(len(u), size=(10000, len(u)))
    print(len(R), "days,", len(u), "stretches")
    for n, h in G.items():
        x = f"{n:26} right {h[:, 0].mean():.3f}, unsure places {h[:, 1].mean():.3f}"
        if n in against:
            d = h[:, 0] - G[against[n]][:, 0]
            lo, hi = np.percentile(d[i].mean(1), [2.5, 97.5])
            x += f"; over {against[n]} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], better in {(d > 0).sum()} of {len(u)}"
        print(x)


def choose():
    L = H.days("choose")
    with ProcessPoolExecutor(4) as p:
        R = [r for r in p.map(sample, L) if r]
        W = {s: {n: weights(R, k, s) for n, k in VERSIONS.items()} for s in {r[0] for r in R}}
        full = {n: weights(R, k).round(4).tolist() for n, k in VERSIONS.items()}
        print(full)
        KEEP.write_text(json.dumps(full))
        tell([r for r in p.map(result, [(d, W[T.stretch(d)[0]]) for d in L if T.stretch(d)[0] in W]) if r])


def test():
    W = json.loads(KEEP.read_text())
    with ProcessPoolExecutor(4) as p:
        tell([r for r in p.map(result, [(d, W) for d in H.days("test")]) if r])


def film_day(day):
    """As full_disk_two_films.py rates a day: swapped magnetograms turned over, the field laid by the strength seen, never by the sign"""
    import full_disk_two_films as F
    _, t, v, _, (o, s) = F.mean(day, "more")
    v = F.A.lay_by_strength(s, -v if F.swapped(day) else v)
    w = json.loads(KEEP.read_text())["week, near Earth"]
    m, unsure = o + w[1] / w[0] * hint(t), np.abs(o) < np.log(4)
    return F.number(day) // 28, {"film": (F.right(o, v), F.right(o, v, unsure)), "film, near Earth": (F.right(m, v), F.right(m, v, unsure))}, float((strip(t) != 0).mean()), day


def film():
    import full_disk_two_films as F
    for f in (F.STORE / "onto", F.PAIRS, (F.T.STORE / "pairs").resolve()):
        f.mkdir(exist_ok=True)
    L = sorted(d for d in F.mains() if F.use(d) == "check")
    gone, when = [d for d in L if not Path(F.mains()[d][1]).exists()], F.times()
    with ProcessPoolExecutor(4) as p:  # fields laid on the film once more, where a restart lost them
        list(p.map(F.lay_one, [(d, F.mains()[d][0]) for d in gone if F.mains()[d][2] == "kso"], chunksize=2))
        list(p.map(F.T.lay_one, [(d, F.mains()[d][0], when[d]) for d in gone if F.mains()[d][2] == "hm"], chunksize=2))
        list(p.map(F.join_one, L, chunksize=2))
        R = list(p.map(film_day, L, chunksize=2))
    for n, q in (("satellites there", [r for r in R if r[2] > 0]), ("no gap at all", [r for r in R if r[2] == 1]), ("all days", R)):
        print(n, end=": ")
        tell(q, {"film, near Earth": "film"})


WINDOWS = [(30, 1e3), (30, 40), (15, 15), (8, 8)]  # degrees of longitude by latitude
WRONG = (0, .09, .2)


def ideal(v, t, wide, tall):
    """The imbalance of plus and minus over a wide window as the magnetogram itself has it"""
    c, a, la, lo = cells(v, P.tilt(t)), cells(np.abs(v), P.tilt(t)), np.arange(-55, 56, 10.), np.arange(-65, 66, 10.)
    lat, lon = np.degrees(P.places(P.tilt(t))[:2])
    gx, gy = np.exp(-(lon[..., None] - lo) ** 2 / 2 / wide**2), np.exp(-(lat[..., None] - la) ** 2 / 2 / tall**2) * np.cos(np.radians(la))
    f = lambda q: np.einsum("yxi,ij,yxj->yx", gy, q, gx)  # noqa: E731
    return np.nan_to_num(f(c) / f(a)).astype(np.float32)


def compass(t, wrong, rng):
    """Only away or towards, no strength, and a share of the days wrong"""
    lon = np.degrees(P.places(P.tilt(t))[1])
    g, s = np.exp(-(lon[..., None] - PH) ** 2 / 2 / WIDTH**2), np.sign(strip(t)) * rng.choice([1, -1], len(PH), p=[1 - wrong, wrong])
    return ((g @ s) / g.sum(-1)).astype(np.float32)


def _limits(day):
    import full_disk_pairs as A
    from scipy import ndimage
    from scipy.sparse.csgraph import connected_components
    q = sample(day)
    if q is None:
        return None
    v, t, rng = T.field(day), T.time(day), np.random.default_rng(int(day))
    more = np.stack([ideal(v, t, *w) for w in WINDOWS] + [compass(t, e, rng) for e in WRONG]).reshape(len(WINDOWS) + len(WRONG), -1)
    x = np.concatenate([q[1], more[:, q[3]].T], 1)
    r, seen = np.load(A.OUT / "both_week" / f"{day}.npy")[2:].astype(np.float32) / 20, np.load(Q.OUT / f"one_{day}.npy")[1].astype(np.float32)
    m = np.tensordot(np.asarray(json.loads(KEEP.read_text())["past"], np.float32), terms(day)[:5], 1)
    m = A.solve(np.clip(m, -E.SURE, E.SURE), r, seen, 4., 0.)
    lab, w, flux, _ = A.patches(v)
    i = np.arange(1, len(flux) + 1)
    true, own = np.sign(ndimage.sum(v, lab, i)), ndimage.sum(w * m, lab, i) / flux
    unsure, z = np.abs(own) < np.log(4), np.sign(own)
    _, c = connected_components((np.abs(np.nan_to_num(A.relation(r, lab, w))) > .7) & unsure[:, None] & unsure[None])
    before = (flux * (z == true)).sum() / flux.sum()
    for g in range(c.max() + 1):
        k = np.flatnonzero(c == g)
        if len(k) > 1 and 2 * (flux[k] * (z[k] == true[k])).sum() < flux[k].sum():
            z[k] *= -1
    return q[0], x, q[2], (S.right(m, v), before, (flux * (z == true)).sum() / flux.sum())


def limits(which="choose"):
    """What a perfect record of the wide field would give (the magnetogram's own imbalance as the hint), what a record with days wrong gives, and what is left if every group of patches that the pairs tie together were
    the right way round. choose: weights learnt on the days for choosing without the stretch rated; test: on all of them, rated on the test days (nothing is chosen there). Places drawn by strength, without pairs"""
    with ProcessPoolExecutor(4) as p:
        C, R = ([r for r in p.map(_limits, H.days(w)) if r] for w in ("choose", which))
    s = np.array([r[0] for r in R])
    draws = np.random.default_rng(0).integers(len(set(s)), size=(10000, len(set(s))))
    m = np.mean([np.mean([r[3] for r in R if r[0] == u], 0) for u in np.unique(s)], 0)
    print("past two months with pairs: field right %.3f; patches by their field %.3f, were each unsure group the right way round %.3f" % tuple(m), flush=True)

    def right(use):
        W = {u: weights(C, use, u) for u in set(s)} if which == "choose" else dict.fromkeys(set(s), weights(C, use))
        return np.array([np.mean([(((r[1][:, use] @ W[u]) > 0) == r[2]).mean() for r in R if r[0] == u]) for u in np.unique(s)])
    for n in ("week", "past"):
        base = right(VERSIONS[n])
        print(f"{n} {base.mean():.4f}")
        for i, x in enumerate(["satellites"] + [f"perfect over {a:.0f} by {b:.0f} degrees" for a, b in WINDOWS] + [f"compass, {e:.0%} of days wrong" for e in WRONG]):
            d = right((*VERSIONS[n], 5 + i)) - base
            lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
            print(f"    {x:32} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], better in {(d > 0).sum()} of {len(d)}", flush=True)


def cells(v, b0):
    """Net upright field of a map in cells of 10 degrees, latitude by longitude, -60 to 60 by -70 to 70"""
    lat, lon, mu = P.places(b0)
    i, j = np.floor(np.degrees(lat) / 10 + 6).astype(int), np.floor(np.degrees(lon) / 10 + 7).astype(int)
    k = (P.R < .95) & (i >= 0) & (i < 12) & (j >= 0) & (j < 14)
    c, u = i[k] * 14 + j[k], np.maximum(mu[k], .2)
    return (np.bincount(c, v[k] / u**2, 168) / np.maximum(np.bincount(c, 1 / u, 168), 1e-9)).reshape(12, 14)


def told(v, t, lags=(LAG,), tall=40., wide=30.):
    """Does the net field of a wide patch of the map have the sign that came by the Earth `lag` days later? For five longitudes; nan where nothing clear was measured"""
    c, la, lo = cells(v, P.tilt(t)), np.arange(-55, 56, 10.)[:, None], np.arange(-65, 66, 10.)
    h0, _, s = spiral()
    h, out = (t - dt.datetime(1970, 1, 1)).total_seconds() / 3600 - h0, []
    for lag in lags:
        r = []
        for p in (-30, -15, 0, 15, 30):
            y = (c * np.exp(-la**2 / 2 / tall**2 - (lo - p) ** 2 / 2 / wide**2) * np.cos(np.radians(la))).sum()
            k = round(h + 24 * (lag - p / TURN))
            q = s[k] if 0 <= k < len(s) else 0
            r.append(float((y > 0) == (q > 0)) if abs(q) > .3 else np.nan)
        out.append(r)
    return np.array(out)


def _told_sun(q):
    day, lags, ours = q
    t = T.time(day)
    M = [T.field(day)]
    if ours:
        M += [np.tanh(o / 2) * s for o, s in (np.load(Q.OUT / f"{n}_{day}.npy").astype(np.float32) for n in ("one", "model"))]
        x = np.tensordot(np.array(json.loads(H.KEEP.read_text())["past"], np.float32), terms(day)[:5], 1)
        M += [np.tanh(x / 2) * np.load(Q.OUT / f"model_{day}.npy")[1].astype(np.float32)]
    return T.stretch(day)[0], np.stack([told(m, t, lags) for m in M])


def _told_film(day):
    import full_disk_two_films as F
    v, t = np.nan_to_num(F.field(day)) * (-1 if F.swapped(day) else 1), dt.datetime.fromisoformat(F.times()[day])
    v0 = np.median(v[P.R < .9])  # these files' zero is off by a few gauss, much for a sum over a wide patch
    return F.number(day) // 28, np.stack([told(a, t, (LAG,)) for a in (v, v - v0, v * (np.abs(v) > 30))])


def foretell():
    """Share of the clear days near Earth whose sign a map of the Sun foretells"""
    import full_disk_two_films as F

    def say(name, R, what):
        s, a = np.array([r[0] for r in R]), np.stack([r[1] for r in R])
        ok = np.isfinite(a).any((1, 2, 3))
        m = np.nanmean([np.nanmean(a[ok & (s == t)], (0, 3)) for t in np.unique(s[ok])], 0)
        print(name, ok.sum(), "days:", {n: x for n, x in zip(what, m.round(3).tolist())}, flush=True)
    lags = (3., 4., LAG, 5.5, 7.)
    with ProcessPoolExecutor(4) as p:
        say(f"SDO, teaching days, lags {lags}", list(p.map(_told_sun, [(d, lags, False) for d in T.measured() if T.stretch(d)[0] % 5], chunksize=8)), ["magnetogram"])
        say("days for choosing", list(p.map(_told_sun, [(d, (LAG,), True) for d in H.days("choose")])), ["magnetogram", "our map, one image", "a week", "past two months"])
        L = sorted(d for d in F.times() if F.number(d) // 28 % 5 and (F.T.STORE / "field" / f"{d}.npy").exists() and F.times()[d])
        say("Kitt Peak 1974 to 1992, teaching days", list(p.map(_told_film, L, chunksize=8)), ["as in the file", "its zero put right", "only above 30 G"])


def ground():
    """A linear rule on three-hour means of the needle's three directions, less the level of the four weeks round the day, with the season: taught on all stretches of 28 days but one, asked on that one"""
    def one(q):
        def work(c):
            n = f"thg_mag_{q[0]}"
            a, t = np.asarray(c.varget(n), float), np.asarray(c.varget(n + "_time"), float) / 3600
            a[np.abs(a) > 1e6] = np.nan
            d = int(np.median(t) // 24)
            return d, np.array([np.nanmean(a[(t - 24 * d) // 3 == k], 0) if np.isfinite(a[(t - 24 * d) // 3 == k]).any() else [np.nan] * 3 for k in range(8)])
        return opened(q[1], work)
    G = {}
    for s in ("thl", "gdh"):
        with ThreadPoolExecutor(4) as p:
            R = list(p.map(one, [(s, k) for y in (2024, 2025, 2026) for k in listed(f"{GREENLAND}{s}/{y}/")]))
        G[s] = {d: a for d, a in R}
    h0, sat, _ = spiral()
    keep = {f"{s}_{n}": np.array(x) for s in G for n, x in (("day", list(G[s])), ("needle", list(G[s].values())))}
    for name, use in (("Thule", ("thl",)), ("Godhavn", ("gdh",)), ("both", ("thl", "gdh"))):
        D = np.array(sorted(set.intersection(*[set(G[s]) for s in use])))
        X = []
        for s in use:
            A = np.stack([G[s][d] for d in D])
            X.append(np.nan_to_num(A - np.stack([np.nanmedian(A[np.abs(D - d) <= 13].reshape(-1, 3), 0) for d in D])[:, None]).reshape(len(D), -1))
        X = np.concatenate(X, 1)
        y = np.array([np.nanmean(sat[d * 24 - h0:d * 24 - h0 + 24]) if np.isfinite(sat[d * 24 - h0:d * 24 - h0 + 24]).sum() > 8 else np.nan for d in D])
        ok, a = np.isfinite(y), 2 * np.pi * D / 365.25
        X = np.concatenate([X, X * np.cos(a)[:, None], X * np.sin(a)[:, None]], 1)
        X, y, b, x = np.c_[X / X.std(0), np.ones(len(D))][ok], y[ok], D[ok] // 28, np.zeros(ok.sum())
        for t in np.unique(b):
            i = b != t
            x[~i] = X[~i] @ np.linalg.solve((X[i] * np.abs(y[i])[:, None]).T @ X[i] + 60 * np.eye(X.shape[1]), X[i].T @ y[i])
        good = (x > 0) == (y > 0)
        keep |= {f"{name}_told": np.stack([D[ok], x, y])}
        print(f"{name}: {len(y)} days, polarity as the satellites have it on {good.mean():.3f}; on the half where the needle is clearest {good[np.abs(x) > np.median(np.abs(x))].mean():.3f}", flush=True)
    np.savez_compressed(GROUND, **keep)


if __name__ == "__main__":
    dict(get=get, ground=ground, foretell=foretell, choose=choose, limits=limits, test=test, film=film)[sys.argv[1]](*sys.argv[2:])
