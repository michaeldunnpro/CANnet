"""Mend the neighbour rule of polarity_mc.py, with each region scored by settings chosen on the other regions.

    python beyond_afm/solar_magnetograms/polarity_fix.py pool | choose | final

Written down on 23 Dec 2026 before any run with a changed rule:
  rule      the pull between two patches becomes  r * J(distance) * (w_i w_j)^g / mean((w_i w_j)^g), w the predicted flux of a patch
            in units of the film's mean. g = 0, r = 1 is the old rule (every patch alike); g = 0.5 and 1 let strong patches count more
  settings  g in 0, 0.5, 1 and r in 0, .05, .1, .2, .35, .5, 1: 19 different rules; the threads term stays as it was
  films     all films of dot_mdi.py (extra days of the same regions too)
  pool      6 of the rules are run, 3 chains each; every sign pattern found is scored under all 19 rules, and a rule's answer
            for a film is the pattern it scores highest (the measured signs are not in the pool)
  choose    for each region: the rule with the best mean gain over "all one polarity" on all OTHER regions (films averaged within a
            region, regions alike); the region's films get that rule's answer
  final     the rule chosen for each region run afresh: 6 chains, best score, also with the H-alpha image turned round
  question  mean gain over one polarity on the mixed films (one polarity right for at most 80 %), averaged within regions, 95 %
            interval by resampling regions. It clearly beats one polarity if that interval lies above 0. If not: stop and report
"""
import json
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

import dot_mdi as X
import polarity_mc as M

RULES = [(0.0, 0.0)] + [(g, r) for g in (0.0, 0.5, 1.0) for r in (0.05, 0.1, 0.2, 0.35, 0.5, 1.0)]
RUN = [(0.0, 0.0), (0.0, 0.2), (0.5, 0.1), (0.5, 0.35), (1.0, 0.2), (1.0, 1.0)]


def load(name):
    k = X.problem(name)
    k.K0, w = k.K.copy(), k.flux / k.flux.mean()
    k.w2 = np.outer(w, w)
    return k


def rule(k, g, r):
    f = k.w2 ** g
    k.K = r * k.K0 * f / f[~np.eye(k.n, dtype=bool)].mean()
    return k


def names():
    """Films lined up with MDI's unsigned field at r .7 at least (one is not: .47, against .85 and up for all others)."""
    r = lambda n: json.loads(str(np.load(X.OUT / f"{n}.npz")["fit"]))["r"]  # noqa: E731
    return [(t["name"], t["region"]) for t in X.films(True) if (X.OUT / f"{t['name']}.npz").exists() and r(t["name"]) > 0.7]


def pool(nr):
    from threadpoolctl import threadpool_limits
    name, region = nr
    with threadpool_limits(1):
        k, S = load(name), []
        for j, (g, r) in enumerate(RUN):
            rule(k, g, r)
            for seed in range(300, 303):
                b, _ = k.run(np.random.default_rng(seed + 10 * j), sweeps=200)
                S.append((b[1], k.N * b[4] - 0.5 * (b[2] ** 2).sum()))  # signs, thread part with its best twist and far field
        S.append((np.ones(k.n), best_threads(k, np.ones(k.n))))
        rows, one = [], M.share(k.net, k.true, np.ones(k.n))[0]
        for g, r in RULES:
            rule(k, g, r)
            e = [t + 0.5 * s @ k.K @ s for s, t in S]
            i = int(np.argmax(e))
            rows.append(dict(name=name, region=region, g=g, r=r, right=M.share(k.net, k.true, S[i][0])[0], balanced=M.share(k.net, k.true, S[i][0])[1], one=one, pattern=i))
    return rows


def best_threads(k, s):
    from scipy.optimize import minimize
    o = []
    for a in range(len(M.ALPHAS)):
        h = np.tensordot(s.astype(np.float32), k.B[a], 1)
        o.append(-minimize(lambda u: -k.logp(h + np.tensordot(u * k.size, k.far, 1), s, u, 1, 0), np.zeros(4), method="Powell", options=dict(maxiter=6)).fun)
    return max(o)


def final(j):
    import copy
    from threadpoolctl import threadpool_limits
    name, region, g, r = j
    rows = []
    with threadpool_limits(1):
        k = rule(load(name), g, r)
        for variant in ("mended", "image turned round"):
            q = copy.copy(k)
            if variant != "mended":
                q.w, q.C, q.S = q.w[::-1], q.C[::-1], q.S[::-1]
            for seed in range(400, 406):
                b, _ = q.run(np.random.default_rng(seed), sweeps=X.SWEEPS)
                x = M.share(k.net, k.true, b[1])
                rows.append(dict(name=name, region=region, g=g, r=r, variant=variant, seed=seed, logp=b[0], right=x[0], balanced=x[1], one=M.share(k.net, k.true, np.ones(k.n))[0], signs="".join("+" if s > 0 else "-" for s in b[1])))
    return rows


def chosen(T):
    """Region -> rule with the best mean gain on the other regions."""
    T = T.assign(gain=T.right - T.one)
    R = T.groupby(["region", "g", "r"]).gain.mean().unstack(["g", "r"])
    return {q: R.drop(index=q).mean().idxmax() for q in R.index}, R


def report(d, region, lab):
    m = d.groupby(region).mean()
    q = np.random.default_rng(0).choice(m.values, (10000, len(m))).mean(1)
    print(f"{lab}: {len(d)} films, {len(m)} regions, {m.mean():+.3f} [{np.percentile(q, 2.5):+.3f}, {np.percentile(q, 97.5):+.3f}], regions better {(m > .01).sum()}, worse {(m < -.01).sum()}")


def main(cmd):
    if cmd == "pool":
        with get_context("spawn").Pool(4) as p:
            pd.DataFrame(sum(p.map(pool, names(), chunksize=1), [])).to_csv(X.OUT / "fix_pool.csv", index=False)
    T = pd.read_csv(X.OUT / "fix_pool.csv")
    C, R = chosen(T)
    mixed = T.one <= 0.8
    if cmd in ("pool", "choose"):
        print("mean gain per rule, all regions\n", R.mean().unstack().round(3).to_string())
        print("mixed films only\n", T[mixed].assign(gain=T.right - T.one).groupby(["region", "g", "r"]).gain.mean().groupby(["g", "r"]).mean().unstack().round(3).to_string())
        print("chosen:", pd.Series({k: str(v) for k, v in C.items()}).value_counts().to_dict())
        P = T[[C[q] == (g, r) for q, g, r in zip(T.region, T.g, T.r)]]
        for lab, k in (("mixed", P.one <= 0.8), ("nearly one polarity", P.one > 0.8)):
            report((P.right - P.one)[k], P.region[k], "from the pool, " + lab)
    if cmd == "final":
        with get_context("spawn").Pool(4) as p:
            F = pd.DataFrame(sum(p.map(final, [(n, q, *C[q]) for n, q in names()], chunksize=1), []))
        F.to_csv(X.OUT / "fix_final.csv", index=False)
        B = F.loc[F.groupby(["name", "variant"]).logp.idxmax()].set_index(["name", "variant"])
        a, t = B.xs("mended", level=1), B.xs("image turned round", level=1)
        print(pd.DataFrame(dict(right=a.right, balanced=a.balanced, turned=t.right, one=a.one, g=a.g, r=a.r)).round(2).sort_values("one").to_string())
        for lab, k in (("mixed", a.one <= 0.8), ("nearly one polarity", a.one > 0.8)):
            print(lab, "right %.3f, one polarity %.3f, turned round %.3f" % tuple(q[k].groupby(a.region[k]).mean().mean() for q in (a.right, a.one, t.right)))
            report((a.right - a.one)[k], a.region[k], lab + ", against one polarity")
            report((a.right - t.right)[k], a.region[k], lab + ", against the image turned round")


if __name__ == "__main__":
    main(sys.argv[1])
