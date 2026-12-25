"""Do regions grow and decay as the maps say? Pairs of days 1 to 3 days apart with a magnetogram each: the flux of every active region on both, measured and estimated.

    python beyond_afm/solar_evolution/growth.py choose|test       after evaluate.py choose|test, which leaves the maps in /dev/shm

A region is a connected patch where the measured field, on either day, blurred over about 40 arcsec, is above 40 G; within .85 radii on both days. Its flux is the sum of the upright field in it.
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

import evaluate as Q
import physics as P
import truth as T

LEAST = 400  # pixels (4.8" each) of a region, about the area of one with sunspots


def pair(q):
    a, b, names = q
    days = (T.time(b) - T.time(a)).total_seconds() / 86400
    up = P.upright(np.sqrt(np.maximum(1 - P.R**2, 0)))
    A = [np.abs(T.field(a))] + [np.load(f"{Q.OUT}/{n}_{a}.npy")[1].astype(np.float32) for n in names]
    B = [np.abs(T.field(b))] + [np.load(f"{Q.OUT}/{n}_{b}.npy")[1].astype(np.float32) for n in names]
    A = np.stack(A) / up
    B, mu = P.carry(np.stack(B) / up, P.tilt(T.time(a)), days, P.tilt(T.time(b)))
    ok = (P.R < .85) & (mu > np.sqrt(1 - .85**2))
    g = lambda x: ndimage.gaussian_filter(x, 4)  # noqa: E731
    lab, n = ndimage.label((np.maximum(g(A[0]), g(B[0])) > 40))
    out = []
    for i in range(1, n + 1):
        k = lab == i
        if k.sum() >= LEAST and ok[k].all():
            out.append([a, b, T.stretch(a)[0], days, int(k.sum())] + [float(x[k].sum()) for x in A] + [float(x[k].sum()) for x in B])
    return out


def main(which, cpus=4):
    names = Q.KEPT
    L = [d for d in T.measured() if Q.kind(d) == which and all((Q.OUT / f"{n}_{d}.npy").exists() for n in names)]
    J = [(a, b, names) for a in L for b in L if 1 <= T.number(b) - T.number(a) <= 3 and T.stretch(a)[0] == T.stretch(b)[0]]
    with ProcessPoolExecutor(int(cpus)) as p:
        R = [r for q in p.map(pair, J) for r in q]
    s, m = np.array([r[2] for r in R]), len(names) + 1
    with open(Path(__file__).with_name("growth.csv"), "w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["day", "later", "stretch", "days", "pixels", *(f"{n} {w}" for w in ("flux", "flux later") for n in ("measured", *names))])
        c.writerows([*r[:3], round(r[3], 3), r[4], *(round(x) for x in r[5:])] for r in R)
    F, H = np.array([r[5:5 + m] for r in R]), np.array([r[5 + m:] for r in R])
    c = np.log2(H / F)
    print(len(J), "pairs of days,", len(R), "regions,", len(np.unique(s)), "stretches; measured change of flux by a factor: middle half of all", (2 ** np.percentile(c[:, 0], [25, 75])).round(2))
    rng, u = np.random.default_rng(0), np.unique(s)
    big = np.abs(c[:, 0]) > np.log2(1.25)
    for i, n in enumerate(names, 1):
        f = lambda k: np.corrcoef(c[k, 0], c[k, i])[0, 1]  # noqa: E731
        z = [f(np.concatenate([np.flatnonzero(s == x) for x in rng.choice(u, len(u))])) for _ in range(1000)]
        print(f"  {n:9} change r {f(slice(None)):.2f} [{np.percentile(z, 2.5):.2f}, {np.percentile(z, 97.5):.2f}]; grows or decays right where the change is above 1.25-fold ({big.sum()}): {np.mean((c[big, 0] > 0) == (c[big, i] > 0)):.2f};"
              f" flux itself r {np.corrcoef(np.log(F[:, 0]), np.log(F[:, i]))[0, 1]:.3f}, typical error {2 ** np.median(np.abs(np.log2(F[:, i] / F[:, 0]) - np.median(np.log2(F[:, i] / F[:, 0])))):.2f}-fold")


if __name__ == "__main__":
    main(*sys.argv[1:])
