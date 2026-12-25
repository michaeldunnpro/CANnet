"""Does the network know which neighbouring patches are alike and which opposite, even where it does not know which of them is plus? On the days for choosing, after `evaluate.py choose around`.

    python beyond_afm/solar_evolution/pairs.py

A patch is a connected piece of field above 30 G of one sign, 4 pixels or more; unsure: less than 80 % sure on average. A pair's relation is right when both its signs are right or both wrong. Pairs
count by the flux of the weaker patch.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import evaluate as Q
import physics as P
import score as S
import truth as T


def one(day):
    f, v, r = Q.OUT / f"model_{day}.npy", T.field(day), {}
    if not f.exists() or S.areas(v, v)["area"] <= .002:
        return None
    o, w = np.load(f)[0].astype(np.float32), np.abs(v) * (np.abs(v) > 30) * (P.R < .95)
    (a, n), (b, m) = (ndimage.label((w > 0) & (s * v > 0)) for s in (1, -1))
    lab, i = np.where(a > 0, a, np.where(b > 0, b + n, 0)), np.arange(1, n + m + 1)
    flux, sign, size = ndimage.sum(w, lab, i), np.r_[np.ones(n), -np.ones(m)], np.bincount(lab.ravel())[1:]
    odds, at = ndimage.sum(w * o, lab, i) / flux, np.array(ndimage.center_of_mass(w, lab, i)) * P.KM / 1000
    k = size >= 4
    flux, sign, odds, at = flux[k], sign[k], odds[k], at[k]
    unsure, ok = np.abs(odds) < np.log(4), (odds > 0) == (sign > 0)
    U = np.flatnonzero(unsure)
    g, h = U[cKDTree(at[U]).query_pairs(200, output_type="ndarray")].T
    far, weight, alike, right = np.linalg.norm(at[g] - at[h], axis=1), np.minimum(flux[g], flux[h]), sign[g] == sign[h], ok[g] == ok[h]
    mixed = ok.copy()
    mixed[U] = np.random.default_rng(int(day)).permutation(ok[U])
    for lo, hi in ((0, 20), (20, 50), (50, 100), (100, 200)):
        q = (far >= lo) & (far < hi)
        mean = lambda x, y: float((weight * x * y).sum() / max((weight * y).sum(), 1e-9))  # noqa: E731
        r |= {f"{lo} to {hi} thousand km: {n}": x for n, x in (("pairs that are alike", mean(alike, q)), ("relation right", mean(right, q)), ("by chance", mean(mixed[g] == mixed[h], q)),
                                                               ("right for alike", mean(right, q & alike)), ("right for opposite", mean(right, q & ~alike)))}
    near = cKDTree(at[~unsure]).query(at[U])[0]
    r |= {f"unsure field with a sure patch within {x} thousand km": float((flux[U] * (near < x)).sum() / flux[U].sum()) for x in (20, 50, 100)}
    return T.stretch(day)[0], r


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as p:
        R = [x for x in p.map(one, [d for d in T.measured() if Q.kind(d) == "choose"]) if x]
    s = np.array([x[0] for x in R])
    print(len(R), "days")
    for k in R[0][1]:
        print(f"{k:60} {np.mean([np.mean([x[1][k] for x in R if x[0] == u]) for u in np.unique(s)]):.3f}")
