"""The full-disk network on the views of the thread method (none of them, nor 14 days around, used to teach it).

    python beyond_afm/solar_magnetograms/full_disk_views.py get      the full-disk image nearest to each view (same day, else the day before or after)
    python beyond_afm/solar_magnetograms/full_disk_views.py signs    the network's leaning per patch, and chains with threads and leaning together
    python beyond_afm/solar_magnetograms/full_disk_views.py score
    python beyond_afm/solar_magnetograms/full_disk_views.py compare NAME [NAME ...]     networks taught on different days (data/NAME), each alone, after "signs"

Compared, share of the measured flux with the right sign, plus and minus included ("absolute") or after the better overall sign ("sides"):
  old       threads and neighbours, plus and minus by which side lies west (polarity_fresh.py)
  net       each patch by the network alone
  old+net   the old grouping into two sides, plus and minus by the network
  joint     one Monte Carlo with threads, neighbours and the network, LAMBDA chosen without the region scored
Written before any score was looked at.
"""
import datetime as dt
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy import ndimage

import dot_mdi as X
import full_disk as D
import hinode_wide as HW
import polarity_fix as F
import polarity_fresh as PF
import polarity_mc as M
import polarity_refine as R

LAMBDA, SEEDS = (0.1, 0.3, 1.0), range(700, 704)
LOOKS = 9  # tiles averaged (full_disk_net.py); the first test, "signs" and "score", had 1
FILE = X.DATA / "full_disk_views.json"
OUT = X.OUT / "full_disk_views.npz"


def films():
    known = {n for n, _ in R.known()}
    T = {t["name"]: t for t in X.films(True) + PF.films() + HW.films()}
    return [T[n] for n in sorted(known)] + [t for t in R.fresh_films() if PF.kept(t)]


def when(t):
    return dt.datetime.strptime(t["day"], "%Y%m%d") + dt.timedelta(seconds=int(t["mdi"]["sec"]))


def nearest(t):
    a = when(t)
    d = dt.datetime(a.year, a.month, a.day)
    for lo, hi in ((0, 1), (-1, 0), (1, 2)):
        H = D.images(d + dt.timedelta(lo), d + dt.timedelta(hi))
        if lo == 0 and H:
            break
        if lo == 1 and H:
            break
        if lo == -1 and H and (a - H[-1][0]) < dt.timedelta(hours=30):
            break
    return t["name"], (min((abs((h[0] - a).total_seconds()), h[0].isoformat(), h[1]) for h in H) if H else None)


def turn(lat, days):
    """Degrees of longitude the Sun turns, as seen from Earth"""
    s = np.sin(np.radians(lat)) ** 2
    return (14.38 - 1.95 * s - 2.17 * s * s - 0.9856) * days


def disk_places(t, shape, sub, days):
    """Grid rows and columns of the full-disk image for the pixels of a view; the view's place is that of its match with MDI's |field|"""
    q = np.load(X.OUT / f"{t['name']}.npz")
    fit, m = json.loads(str(q["fit"])), t["mdi"]
    b0, rs = np.radians(float(m["CRLT_OBS"])), float(m["RSUN_OBS"])
    la, lo = np.radians(t["lat"]), np.radians(t["lon"])
    x0, y0 = rs * np.cos(la) * np.sin(lo) + fit["dx"], rs * (np.sin(la) * np.cos(b0) - np.cos(la) * np.cos(lo) * np.sin(b0)) + fit["dy"]
    return places(x0, y0, fit["angle"], rs, b0, shape, days, sub)


def places(x0, y0, angle, rs, b0, shape, days, sub=1):
    """x0, y0: solar west and north of the view's middle, rs: the Sun's radius (arcsec); b0: tilt of its axis (radians); days from the view to the full-disk image"""
    v, u = ((np.mgrid[:shape[0], :shape[1]] - (np.array(shape)[:, None, None] - 1) / 2) * M.G)[:, ::sub, ::sub]
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    x, y = (x0 + c * u - s * v) / rs, (y0 + s * u + c * v) / rs
    z = np.sqrt(np.maximum(1 - x * x - y * y, 0))
    lat, lon = np.arcsin(np.clip(y * np.cos(b0) + z * np.sin(b0), -1, 1)), np.arctan2(x, z * np.cos(b0) - y * np.sin(b0))
    lon = lon + np.radians(turn(np.degrees(lat), days))
    x, y = np.cos(lat) * np.sin(lon), np.sin(lat) * np.cos(b0) - np.cos(lat) * np.cos(lon) * np.sin(b0)
    return y / D.STEP + D.HALF - .5, x / D.STEP + D.HALF - .5, float(np.degrees(np.median(lat)))


def get():
    T = films()
    with ThreadPoolExecutor(4) as p:
        N = dict(p.map(nearest, T))
    D.STORE.mkdir(exist_ok=True)

    def one(t):
        f, n = D.STORE / f"view_{t['name']}.npz", N[t["name"]]
        if n is None or f.exists():
            return
        ha, _ = D.halpha(D.fetch(n[2]))
        np.savez(f, ha=ha.astype(np.float16), days=(dt.datetime.fromisoformat(n[1]) - when(t)).total_seconds() / 86400, url=n[2])
    with ThreadPoolExecutor(3) as p:
        list(p.map(one, T))
    print({k: None if v is None else (round(v[0] / 3600, 1), v[2].split("/")[-1]) for k, v in N.items()})


def leaning(t, nets):
    """Network's log odds for plus on the view's pixels"""
    q = np.load(D.STORE / f"view_{t['name']}.npz")
    shape = np.load(X.OUT / f"{t['name']}.npz")["p"].shape
    return log_odds(q["ha"].astype(np.float32), *disk_places(t, shape, 1, float(q["days"])), when(t), float(t["mdi"]["CRLT_OBS"]), nets)


def log_odds(ha, r, c, lat, time, b0, nets):
    """ha: full-disk image on its grid; r, c: places on it; b0 in degrees"""
    import full_disk_net as N
    i, j = int(round(r.mean())), int(round(c.mean()))
    south = lat < 0
    o = N.look(nets, ha, i, j, south, b0, N.LOOKS[:LOOKS])
    o = (o[::-1] if south else o) * float(N.cycle(time, lat))
    h = N.SIZE // 2
    return ndimage.map_coordinates(o, [(r - i + h - .5) / 2, (c - j + h - .5) / 2], order=1, mode="nearest").astype(np.float32)


class Joint(M.Problem):
    F = 0.0

    def logp(self, h, s, u, kappa, pair):
        return super().logp(h, s, u, kappa, pair) + float(np.sum(self.F * s))


def signs_one(j):
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings("ignore")
    t, o, old = j
    with threadpool_limits(1):
        k = F.rule(F.load(t["name"]), .5, .2)
        k.__class__ = Joint
        p = np.load(X.OUT / f"{t['name']}.npz")["p"].astype(np.float32)
        q = np.array(ndimage.sum(np.nan_to_num(p) * o, k.L, np.arange(1, k.n + 1))) / np.array(ndimage.sum(np.nan_to_num(p), k.L, np.arange(1, k.n + 1)))
        if old is None:
            old = max((k.run(np.random.default_rng(s), sweeps=X.SWEEPS)[0] for s in range(400, 406)), key=lambda b: b[0])[1]
        else:
            old = HW.signs_of(old)
        w = k.net / k.net.sum()
        ab = lambda s: float((w * (s == k.true)).sum())  # noqa: E731
        o_abs, case = PF.absolute(t, k, old)
        S = {"old": o_abs, "net": np.where(q > 0, 1., -1.), "old+net": old * (1 if (k.flux * q * old).sum() > 0 else -1)}
        for lam in LAMBDA:
            k.F = lam * k.N * k.flux / k.flux.sum() * q
            S[f"joint{lam}"] = max((k.run(np.random.default_rng(s), sweeps=200)[0] for s in SEEDS), key=lambda b: b[0])[1]
    print(t["name"], flush=True)
    st = lambda s: "".join("+" if v > 0 else "-" for v in s)  # noqa: E731
    small = lambda s: float(min(k.flux[s > 0].sum(), k.flux[s < 0].sum()) / k.flux.sum())  # noqa: E731
    return [dict(name=t["name"], region=t["region"], case=case, way=n, absolute=ab(s), sides=max(ab(s), 1 - ab(s)), small=small(s), one=max(ab(np.ones(k.n)), 1 - ab(np.ones(k.n))), signs=st(s)) for n, s in S.items()]


def signs():
    import full_disk_net as N
    nets, T = N.nets(), [t for t in films() if (D.STORE / f"view_{t['name']}.npz").exists()]
    O = {t["name"]: leaning(t, nets) for t in T}
    np.savez_compressed(OUT, **{k: v[::4, ::4].astype(np.float16) for k, v in O.items()})
    old = {}
    for f in ("fix_final", "fresh_final", "wide_final"):
        q = pd.read_csv(X.OUT / f"{f}.csv", dtype=dict(signs=str))
        q = q[q.variant == "mended"]
        q = q.loc[q.groupby("name").logp.idxmax()]
        old.update({n: s for n, s in zip(q.name, q.signs) if n not in old})
    T.sort(key=lambda t: -O[t["name"]].size)
    with get_context("spawn").Pool(4) as p:
        J = p.map(signs_one, [(t, O[t["name"]], old.get(t["name"])) for t in T], chunksize=1)
    pd.DataFrame(sum(J, [])).to_csv(X.OUT / "full_disk_views.csv", index=False)


def score():
    Q = pd.read_csv(X.OUT / "full_disk_views.csv")
    I = Q.drop_duplicates("name").set_index("name")
    for what in ("absolute", "sides"):
        A = Q.pivot(index="name", columns="way", values=what)
        W = A.groupby(I.region).mean()
        J = [f"joint{x}" for x in LAMBDA]
        C = {r: W.drop(index=r)[J].mean().idxmax() for r in W.index}
        A["joint"] = [A.at[n, C[I.region[n]]] for n in A.index]
        print("\n==", what, {k: list(C.values()).count(k) for k in set(C.values())})
        new = I.index.str.startswith("R")
        for lab, k in (("all views", I.one > 0), ("mixed", I.one <= .8), ("nearly one polarity", I.one > .8), ("old way finds both", I.case == "both"), ("old way finds one", I.case == "one"),
                       ("old way finds one, view mixed", (I.case == "one") & (I.one <= .8)), ("the 6 places of the last test", pd.Series(new, I.index))):
            k = k.reindex(A.index)
            m = A[k].groupby(I.region[k]).mean()
            print(f"{lab}: {int(k.sum())} views, {len(m)} places;", {c: round(m[c].mean(), 3) for c in ("old", "net", "old+net", *J, "joint")})
            for c in ("net", "old+net", "joint"):
                F.report((A[c] - A.old)[k], I.region[k], f"   {c} minus old")
        A.join(I[["region", "case", "one"]]).to_csv(X.OUT / f"full_disk_{what}.csv")


def compare_one(j):
    import torch
    import full_disk_net as N
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    t, names = j
    k = R.load(t["name"])
    p, ix = np.nan_to_num(np.load(X.OUT / f"{t['name']}.npz")["p"].astype(np.float32)), np.arange(1, k.n + 1)
    w = k.net / k.net.sum()
    out = dict(name=t["name"])
    for n in names:
        q = np.array(ndimage.sum(p * leaning(t, N.nets(X.DATA / n)), k.L, ix))
        out[n] = float((w * (np.where(q > 0, 1., -1.) == k.true)).sum())
    return out


def compare(*names):
    T = [t for t in films() if (D.STORE / f"view_{t['name']}.npz").exists()]
    with get_context("spawn").Pool(4) as p:
        A = pd.DataFrame(p.map(compare_one, [(t, names) for t in T], chunksize=4)).set_index("name")
    Q = pd.read_csv(X.OUT / "full_disk_views.csv")
    A = A.join(Q[Q.way == "old"].set_index("name")[["region", "case", "one", "absolute"]].rename(columns=dict(absolute="old")))
    A = A.join(Q[Q.way == "net"].set_index("name").absolute.rename("first test")).dropna()
    for lab, k in (("all views", A.one > 0), ("mixed", A.one <= .8), ("nearly one polarity", A.one > .8), ("old way finds both", A.case == "both"), ("old way finds one, view mixed", (A.case == "one") & (A.one <= .8))):
        m = A[k].groupby("region")[["old", "first test", *names]].mean()
        print(f"{lab}: {int(k.sum())} views, {len(m)} places;", m.mean().round(3).to_dict(), "side right in", (m > .5).sum().to_dict())
        for n, b in [(n, "first test") for n in names] + [(names[-1], "old")]:
            F.report((A[n] - A[b])[k], A.region[k], f"   {n} minus {b}")
    A.to_csv(X.OUT / "full_disk_compare.csv")


if __name__ == "__main__":
    dict(get=get, signs=signs, score=score, compare=compare)[sys.argv[1]](*sys.argv[2:])
