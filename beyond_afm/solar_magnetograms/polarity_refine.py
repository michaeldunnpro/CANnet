"""Refined physics for the polarity: filaments as borders, balance of plus and minus, sheared threads left out (23 Dec 2026).

    python beyond_afm/solar_magnetograms/polarity_refine.py pool [part parts] | energies | choose | fresh_maps | fresh

Why: in the views where the old rule finds one polarity only, two lie side by side, with a dark filament between them, and the threads along
that border run beside it instead of across, which no field of one twist can give; the true signs then score worse than one polarity.
What is added to the score of a sign pattern (all three are pair terms, so the sampler stays the same):
  filaments  a filament lies along the line where the polarity turns over. Penalty  cf * L * mean of (net / unsigned field)^2  over points on
             the filaments, the field weighted by distance (Gauss, 8 arcsec); L = filament length in units of 5 arcsec
  balance    the plus and minus of a whole region are alike. Penalty  cb * N * A * (net / unsigned flux of the view)^2, N the thread
             evidence, A the view's area in units of 220 x 110 arcsec: a small view may well show one side only
  shear      threads within d arcsec of a filament are left out (d = 0 or 8)
  c          how dark a ridge must be to count as a filament, .6 (few) or .4 (more; added after the pool showed .6 finds none in most views,
             before any scoring)
Seen before this was written: that MDI's net / unsigned field on such filaments is .46 against .81 elsewhere (37 mixed films).
Test       all 74 films of 38 regions so far had been seen, so: pool of sign patterns from 6 settings, 2 chains each, and the 6 chains
           of the old rule run earlier; every setting of the grid picks
           its best-scoring pattern per film; for each region the setting with the best mean share on all OTHER regions (films averaged in regions).
           Compared with the old rule picking from the same pool, regions alike, 95 % interval by resampling regions
Fresh      Hinode views 110 arcsec wide at places not used so far (hinode_wide_list.py ... narrow), run ONCE with the one setting that is
           best on all 38 regions, 6 chains, next to the old rule
"""
import json
import sys
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy import ndimage

import dot_mdi as X
import polarity_fix as F
import polarity_mc as M

G = M.G
GRID = sorted({(r, cb, cf, d, c if cf or d else .6) for r in (.05, .1, .2, .35) for cb in (0, .05, .1, .2, .4) for cf in (0, .5, 1, 2, 4) for d in (0, 8) for c in (.4, .6)})
OLD = (.2, 0, 0, 0, .6)
RUN = [(.2, 0, 0, 0), (.1, .1, 1, 8), (.1, .4, 4, 8), (.2, .2, 2, 0), (.05, .2, 4, 8), (.35, .4, 2, 8)]
POINTS = 2500


def filaments(ha, g, s=1.6, cut=0.6, long=20):
    """Long dark ridges in H-alpha, spots left out (0.32 arcsec grid). ha twice as fine as g."""
    ok = np.isfinite(ha)
    a = np.log(np.clip(np.where(ok, ha, np.nanmedian(ha)), .05, 5))
    H, W = g.shape
    a = a[:2 * H, :2 * W].reshape(H, 2, W, 2).mean((1, 3))
    b = lambda q, r: ndimage.gaussian_filter(q, r / G)  # noqa: E731
    a = a - b(a, 12)
    a = a / np.sqrt(b(a * a, 20) + 1e-6)
    yy, xx, xy = (ndimage.gaussian_filter(a, s / G, order=o) * (s / G) ** 2 for o in ((2, 0), (0, 2), (1, 1)))
    lam = .5 * (xx + yy) + np.sqrt(.25 * (xx - yy) ** 2 + xy ** 2)
    g = np.where(np.isfinite(g), g, 1) / np.nanmedian(g)
    m = (lam > cut) & ~ndimage.binary_dilation(ndimage.gaussian_filter(g, 2) < .8, iterations=12) & ndimage.binary_erosion(ok[:2 * H:2, :2 * W:2], iterations=10)
    L, _ = ndimage.label(m, np.ones((3, 3)))
    out = np.zeros_like(m)
    for i, sl in enumerate(ndimage.find_objects(L), 1):
        if np.hypot(*(q.stop - q.start for q in sl)) * G > long:
            out[sl] |= L[sl] == i
    return out


class Refined(M.Problem):
    def __init__(self, p, g, ha, d=0, cut=.6):
        """d: arcsec around filaments whose threads are left out"""
        H, W = p.shape
        g = np.where(np.isfinite(g), g, np.nanmedian(g)) / np.nanmedian(g)
        self.fil = filaments(ha, g, cut=cut)
        inside = None if d == 0 or not self.fil.any() else ndimage.distance_transform_edt(~self.fil) * G > d
        super().__init__(p, ha, X.J, inside=inside, spot=ndimage.gaussian_filter(g, 2) < 0.8)
        n = self.w.size
        if n > POINTS:  # neighbouring points say the same: a fixed random part of them, for speed
            i = np.random.default_rng(0).choice(n, POINTS, replace=False)
            self.w, self.C, self.S, self.B, self.far = self.w[i] / self.w[i].sum(), self.C[i], self.S[i], self.B[..., i], self.far[..., i]
        self.K0, w = self.K.copy(), self.flux / self.flux.mean()
        f = np.sqrt(np.outer(w, w))
        self.KJ = self.K0 * f / f[~np.eye(self.n, dtype=bool)].mean()
        u = self.flux / self.flux.sum()
        self.KB = -2 * self.N * (np.isfinite(p).sum() * G * G / 24200) * np.outer(u, u)
        self.KF = np.zeros_like(self.KB)
        y, x = np.nonzero(self.fil)
        if len(y):
            cell = (y // 8) * 10000 + x // 8  # one point per 2.6 arcsec
            j = np.unique(cell, return_index=True)[1]
            py, px = np.nonzero(self.L)
            q = (py % 4 == 0) & (px % 4 == 0)
            py, px = py[q], px[q]
            a, lab = np.nan_to_num(p)[py, px], self.L[py, px] - 1
            k = np.exp(-((y[j][:, None] - py) ** 2 + (x[j][:, None] - px) ** 2) * G * G / (2 * 8 ** 2)) * a
            Z = np.stack([np.bincount(lab, r, self.n) for r in k])
            t = Z.sum(1)
            ok = t > 0.02 * np.median(a) * (2 * np.pi * 64 / (16 * G * G))  # hardly any field near: says nothing
            if ok.any():
                Z = Z[ok] / t[ok][:, None]
                self.KF = -2 * (2.6 / 5) * Z.T @ Z

    def set(self, r, cb, cf):
        self.K = r * self.KJ + cb * self.KB + cf * self.KF
        return self


def load(name, d=0, cut=.6):
    q = np.load(X.OUT / f"{name}.npz")
    p, ha, v, g = (q[k].astype(np.float32) for k in ("p", "ha", "v", "g"))
    k = Refined(p, g, ha, d, cut)
    x = np.array(ndimage.sum(np.where(np.isfinite(p), v, 0), k.L, np.arange(1, k.n + 1)))
    k.true, k.net = np.where(x < 0, -1.0, 1.0), np.abs(x)
    return k


def known():
    T = []
    for f in ("fix_final", "fresh_final", "wide_final"):
        q = pd.read_csv(X.OUT / f"{f}.csv", usecols=["name", "region"]).drop_duplicates()
        T += [(n, r) for n, r in zip(q.name, q.region) if not n.endswith("_cut")]
    return T


def threads(k, s):
    """Thread part of the score with its best twist and far field: a short descent for the three best twists."""
    from scipy.optimize import minimize
    o = []
    for a in range(len(M.ALPHAS)):
        h = np.tensordot(s.astype(np.float32), k.B[a], 1)
        o.append((-k.N * k.agree(h), a, h))
    best = -min(o)[0]
    for _, a, h in sorted(o, key=lambda q: q[0])[:2]:
        best = max(best, -minimize(lambda u: -(k.N * k.agree(h + np.tensordot(u * k.size, k.far, 1)) - .5 * (u ** 2).sum()), np.zeros(4), method="Powell", options=dict(maxiter=3)).fun)
    return best


def pool(nr):
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings("ignore")
    name, region = nr
    o = X.OUT / f"{name}_pool.csv"
    if o.exists():
        return
    with threadpool_limits(1):
        k = {d: load(name, d) for d in (0, 8)}
        S = [np.ones(k[0].n)]
        for j, (r, cb, cf, d) in enumerate(RUN):
            k[d].set(r, cb, cf)
            for seed in range(2):
                S.append(k[d].run(np.random.default_rng(500 + 10 * j + seed), sweeps=150)[0][1])
        k0 = k[0]
        rows = []
        for i, s in enumerate(S):
            x = M.share(k0.net, k0.true, s)
            rows.append(dict(name=name, region=region, pattern=i, right=x[0], balanced=x[1], one=M.share(k0.net, k0.true, S[0])[0], th0=threads(k0, s), th8=threads(k[8], s),
                             eJ=.5 * s @ k0.KJ @ s, eB=.5 * s @ k0.KB @ s, eF=.5 * s @ k0.KF @ s, fil=float(k0.fil.mean()), signs="".join("+" if q > 0 else "-" for q in s)))
    pd.DataFrame(rows).to_csv(o, index=False)
    print(name, k0.n, "filament %.4f" % k0.fil.mean(), "one %.2f" % rows[0]["one"], "in pool, best %.2f" % max(r["right"] for r in rows), flush=True)


def energies(nr):
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings("ignore")
    name, region = nr
    S = list(pd.read_csv(X.OUT / f"{name}_pool.csv", dtype=dict(signs=str)).signs)
    for f in ("fix_final", "fresh_final", "wide_final"):
        q = pd.read_csv(X.OUT / f"{f}.csv", dtype=dict(signs=str))
        S += list(q.signs[(q.name == name) & (q.variant == "mended")])
    S = [np.array([1.0 if c == "+" else -1.0 for c in s]) for s in dict.fromkeys(S)]
    with threadpool_limits(1):
        k = {v: load(name, *v) for v in ((0, .6), (8, .6), (8, .4))}
        a, b = k[0, .6], k[8, .4]
        o = [dict(name=name, region=region, pattern=i, right=M.share(a.net, a.true, s)[0], one=M.share(a.net, a.true, S[0])[0], th0=threads(a, s), th6=threads(k[8, .6], s), th4=threads(b, s),
                  eJ=.5 * s @ a.KJ @ s, eB=.5 * s @ a.KB @ s, eF6=.5 * s @ a.KF @ s, eF4=.5 * s @ b.KF @ s, fil6=float(a.fil.mean()), fil4=float(b.fil.mean()), n=a.n, N=a.N,
                  small=min(a.flux[s > 0].sum(), a.flux[s < 0].sum()) / a.flux.sum(), signs="".join("+" if q > 0 else "-" for q in s)) for i, s in enumerate(S)]
    return o


def main(a):
    if a[0] == "energies":
        with get_context("spawn").Pool(4) as p:
            pd.DataFrame(sum(p.map(energies, known(), chunksize=1), [])).to_csv(X.OUT / "refine_pool.csv", index=False)
    if a[0] == "pool":
        with get_context("spawn").Pool(4) as p:
            p.map(pool, known(), chunksize=1)
    if a[0] == "fresh_maps":
        with get_context("spawn").Pool(3) as p:
            p.map(fresh_map, fresh_films(), chunksize=1)
    if a[0] == "fresh":
        fresh()
    if a[0] == "choose":
        choose()


def fresh_films():
    """Places that no test has used: per place the two days closest to the disk centre, per day the moment closest to a magnetogram."""
    import hinode_wide as HW
    import polarity_fresh as PF
    near = lambda t, u: PF.near((t["day"], t["lat"], t["lon"]), (u["day"], u["lat"], u["lon"]))  # noqa: E731
    used = [t for t in json.loads((X.DATA / "dot_mdi.json").read_text()) if "lat" in t] + PF.films() + HW.films()
    L = [t for t in json.loads((X.DATA / "hinode_narrow.json").read_text()) if min(t["g_wide"], t["ca_wide"], t["ha_wide"]) >= 100 and t["mu"] >= .7 and abs(t["ha_off"]) <= 360]
    L = [t for t in L if not any(near(t, u) for u in used) and not any(PF.near((t["day"], t["lat"], t["lon"]), u) for u in PF.USED)]
    P = []
    for t in L:
        k = next((p for p in P if any(near(t, u) for u in p)), None)
        if k is None:
            P.append(k := [])
        k.append(t)
    out = []
    for i, p in enumerate(P):
        days = {}
        for t in sorted(p, key=lambda t: t["gap"]):
            days.setdefault(t["day"], dict(t, region=f"fresh{i}", name=f"R{t['day']}_{i}", tilt=0.0))
        out += sorted(days.values(), key=lambda t: -t["mu"])[:2]
    return out


def fresh_map(t):
    import hinode_wide as HW
    import signed as SG
    HW.one(t)
    f = X.OUT / f"{t['name']}_raw.npz"
    if f.exists():
        q = dict(np.load(f))
        ha, clear = SG.halpha_shift(q.pop("ca").astype(np.float32), q["ha"].astype(np.float32))
        q["ha"] = ha.astype(np.float16)
        np.savez_compressed(X.OUT / f"{t['name']}.npz", **q)
        print(t["name"], "H-alpha clear" if clear else "H-alpha at its usual offset", flush=True)


BEST = (.35, .1, .5, 8, .6)  # best on all 41 regions; fixed before the fresh places were run


def starts(k0, k8, seeds=2, sweeps=150):
    """Sign patterns to choose from: chains under six settings, and one polarity."""
    S = [np.ones(k0.n)]
    for j, (r, cb, cf, d) in enumerate(RUN):
        k = k8 if d else k0
        k.set(r, cb, cf)
        S += [k.run(np.random.default_rng(500 + 10 * j + i), sweeps=sweeps)[0][1] for i in range(seeds)]
    return S


def score(k0, k8, s, g=BEST):
    r, cb, cf, d, _ = g
    return threads(k8 if d else k0, s) + .5 * s @ (r * k0.KJ + cb * k0.KB + cf * k0.KF) @ s


def fresh_one(t):
    from threadpoolctl import threadpool_limits
    import polarity_fresh as PF
    warnings.filterwarnings("ignore")
    n = t["name"]
    with threadpool_limits(1):
        old = pd.DataFrame(F.final((n, t["region"], .5, .2)))
        old = old[old.variant == "mended"]
        O = [np.array([1. if c == "+" else -1. for c in s]) for s in old.signs]
        o = O[int(np.argmax(old.logp.values))]
        a, b = load(n), load(n, 8)
        S = starts(a, b) + O
        s = max(S, key=lambda q: score(a, b, q))
        r = lambda q: M.share(a.net, a.true, q)[0]  # noqa: E731
        side = lambda q: float((a.net * (PF.absolute(t, a, q)[0] == a.true)).sum() / a.net.sum())  # noqa: E731
        small = lambda q: float(min(a.flux[q > 0].sum(), a.flux[q < 0].sum()) / a.flux.sum())  # noqa: E731
        return dict(name=n, region=t["region"], n=a.n, one=r(np.ones(a.n)), old=r(o), new=r(s), old_small=small(o), new_small=small(s), old_side=side(o), new_side=side(s), signs="".join("+" if q > 0 else "-" for q in s))


def fresh():
    import polarity_fresh as PF
    T = [t for t in fresh_films() if PF.kept(t)]
    print(len(T), "films kept", flush=True)
    with get_context("spawn").Pool(4) as p:
        D = pd.DataFrame(p.map(fresh_one, T, chunksize=1)).set_index("name")
    D.to_csv(X.OUT / "refine_fresh.csv")
    print(D.drop(columns="signs").round(2).to_string())
    print(D.groupby("region")[["one", "old", "new", "old_side", "new_side"]].mean().round(3).to_string())
    print(D.groupby("region")[["one", "old", "new", "old_side", "new_side"]].mean().mean().round(3).to_dict())
    F.report(D.new - D.old, D.region, "new minus old")
    F.report(D.new - D.one, D.region, "new minus one polarity")
    F.report(D.new_side - D.old_side, D.region, "plus and minus, new minus old")


def table():
    return pd.read_csv(X.OUT / "refine_pool.csv", dtype=dict(signs=str))


def picked(T, g):
    r, cb, cf, d, c = g
    c = "4" if c == .4 else "6"
    e = (T["th" + c] if d else T.th0) + r * T.eJ + cb * T.eB + cf * T["eF" + c]
    return T.assign(e=e).sort_values("e").groupby("name").tail(1).set_index("name")


def choose():
    T = table()
    P = {g: picked(T, g) for g in GRID}
    R = pd.DataFrame({g: q.groupby("region").right.mean() for g, q in P.items()})
    print(R.mean().sort_values().tail(12).round(3).to_string(), "\nold rule %.3f" % R[OLD].mean())
    for i, lab in enumerate(("neighbours", "balance", "filaments", "shear", "dark")):
        print(lab, {v: round(float(R.mean()[[g for g in GRID if g[i] == v]].mean()), 3) for v in sorted({g[i] for g in GRID})})
    C = {r: R.drop(index=r).mean().idxmax() for r in R.index}
    print("chosen", pd.Series([str(v) for v in C.values()]).value_counts().to_dict())
    N = pd.concat([P[g][P[g].region == r] for r, g in C.items()])
    O = P[OLD].loc[N.index]
    print(pd.DataFrame(dict(region=N.region, one=N.one, old=O.right, new=N.right)).assign(d=N.right - O.right).query("abs(d) > .03").round(2).to_string())
    for lab, k in (("all", N.one > 0), ("mixed", N.one <= .8), ("nearly one polarity", N.one > .8), ("wide views", N.index.str.startswith("W")), ("old rule finds one polarity in a mixed view", (N.one <= .8) & (O.right <= O.one + .02))):
        print(lab, "one %.3f old %.3f new %.3f" % tuple(q[k].groupby(N.region[k]).mean().mean() for q in (N.one, O.right, N.right)))
        F.report((N.right - O.right)[k], N.region[k], "   new minus old")


if __name__ == "__main__":
    main(sys.argv[1:])
