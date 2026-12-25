"""Where is the field whose plus or minus is still wrong? On the days for choosing, after `evaluate.py choose around`, which leaves the maps in /dev/shm.

    python beyond_afm/solar_evolution/budget.py
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage

import evaluate as Q
import physics as P
import score as S
import truth as T

MM = P.KM / 1000


def one(day):
    f = Q.OUT / f"model_{day}.npy"
    v = T.field(day)
    if not f.exists() or S.areas(v, v)["area"] <= .002:
        return None
    o, r = np.load(f)[0].astype(np.float32), {}
    w = np.abs(v) * (np.abs(v) > 30) * (P.R < .95)
    w = w / w.sum()
    ok, unsure = (o > 0) == (v > 0), np.abs(o) < np.log(4)
    region = ndimage.maximum_filter(S.blur(v) > 40, 9)
    lab, n = ndimage.label((np.abs(v) > 30) & (P.R < .95))
    wide = (2 * MM * np.sqrt(np.bincount(lab.ravel()) / np.pi))[lab]  # diameter of a disk of the patch's area, 1,000 km

    def part(name, k):
        r[f"{name}: share"], r[f"{name}: right"], r[f"{name}: wrong, points"] = (w * k).sum(), (w * k * ok).sum() / max((w * k).sum(), 1e-9), 100 * (w * k * ~ok).sum()
    part("all", ok | True), part("less than 80 % sure", unsure), part("inside active regions", region), part("outside active regions", ~region)
    for lo, hi in ((0, 10), (10, 20), (20, 50), (50, 999)):
        part(f"patches of {lo} to {hi} thousand km", (wide >= lo) & (wide < hi))
    for lo, hi in ((30, 100), (100, 300), (300, 9999)):
        part(f"field of {lo} to {hi} G", (np.abs(v) >= lo) & (np.abs(v) < hi))
    # are whole groups of patches turned over together? Unsure field in blocks, each block turned over where that is better; the same with the answers shuffled among patches of one sign
    a, b = (ndimage.label((np.abs(v) > 30) & (s * v > 0))[0] for s in (1, -1))
    patch = np.where(a > 0, a, np.where(b > 0, b + a.max(), 0)).ravel()
    u = (w * unsure).ravel()
    mean, rng = np.bincount(patch, u * ok.ravel()) / np.maximum(np.bincount(patch, u), 1e-9), np.random.default_rng(int(day))
    k = np.arange(410) // 30
    k = (k[:, None] * 100 + k).ravel()
    n = np.bincount(k, u)
    turned = lambda x: np.maximum(g := np.bincount(k, u * x), n - g).sum() / n.sum()  # noqa: E731
    r["unsure field, blocks of 100,000 km turned over where better: right"] = turned(ok.ravel())
    r["  the same by chance"] = np.mean([turned(rng.permutation(mean[1:])[np.maximum(patch, 1) - 1] * (patch > 0)) for _ in range(5)])
    return T.stretch(day)[0], r


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as p:
        R = [x for x in p.map(one, [d for d in T.measured() if Q.kind(d) == "choose"]) if x]
    s = np.array([x[0] for x in R])
    print(len(R), "days")
    for k in R[0][1]:
        print(f"{k:75} {np.mean([np.mean([x[1][k] for x in R if x[0] == u]) for u in np.unique(s)]):.3f}")
