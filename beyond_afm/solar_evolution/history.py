"""Which way round? A guess from the past: most weak field between active regions is what older regions left behind, and their signs were easier to tell. The network's own maps of the months round a day, optical only.

Every map 12 to 68 days older (and up to 41 days younger, where the days after are known too) is carried to the moment as physics.py says and averaged by rotation: `before` (the last time this side faced us),
`earlier` (two rotations ago), `after` (the next time). Averages are blurred by 28,000 km, about as far as convection spreads field in a rotation.

    python beyond_afm/solar_evolution/estimates.py past                 maps for the days in between
    python beyond_afm/solar_evolution/history.py gather choose|test     averages for the days for scoring, in /dev/shm (needs evaluate.py's maps there)
    python beyond_afm/solar_evolution/history.py choose                 weights and what they give on the days for choosing, each stretch by weights from the others -> history.json
    python beyond_afm/solar_evolution/history.py test VERSION           once
    python beyond_afm/solar_evolution/history.py sun YYYYMMDD           USE: the field of any day since August 2010 from H-alpha alone; fetches what is missing (up to 7 + 19 images, 2 minutes)
        -> data/solar_evolution/fields/DAY_history.npz: field, strength, odds, sure (before the pairs, whose odds promise too much)

The rules, written on 25 December 2026 before this was scored on any day:
- The sign's log odds become a sum: the second model's own, and for each of the three averages h two terms, tanh(h / 4 G) and tanh(h / 15 G). Weights by logistic regression on the field above 30 G of the days for
  choosing; no constant, so that plus and minus are treated alike. Strengths are left as they are.
- Versions: "past" (before and earlier only: what is known on the day... plus the second model's 3 days after) and "past and next" (all three).
- The solver of solar_magnetograms/full_disk_pairs.py may then spread the better odds over groups of patches ("+ pairs", its settings as chosen before: gain 4, lean 0).
- Score: share of the measured field above 30 G within .95 radii with the right plus or minus; mean over the days of a stretch, then over stretches; paired differences to the second model alone, 95 % intervals from
  drawing stretches anew. On the days for choosing every stretch is scored with weights learnt on the others. The best version there goes to the test days (used before for other questions, never for this), once.
  It is taken if the interval lies above 0.
- CHOSEN on 127 days in 12 stretches (written before the test): second model .823, past .845, past and next .845; with the pairs .830, .852 (+.0284 [+.0202, +.0373], better in 12 of 12), .852 (+.0287). The two are
  alike to .0003, so the simpler one goes to the test, "past" with pairs, which needs no images of the months after. Other blurs (4 to 12 pixels), finer groups of days, more terms: within .002, not taken.
- TEST, once, 258 days in 24 stretches: second model .861, past .876 (+.0148 [+.0092, +.0216]), pairs alone .865, past with pairs .885 (+.0233 [+.0169, +.0310], better in 23 of 24). Taken.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from scipy import ndimage

import evaluate as Q
import maps as E
import physics as P
import score as S
import truth as T

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "solar_magnetograms"))
OUT, KEEP = Path("/dev/shm/history"), HERE / "history.json"
GROUPS = dict(before=(-41, -12), earlier=(-68, -41), after=(12, 41))
UP = P.upright(np.sqrt(np.maximum(1 - P.R**2, 0)))


@cache
def every():
    """Day -> folder of its map"""
    return {p.stem: f for f in (E.PAST, E.MAPS) for p in f.glob("*.npz")}


def averages(t, groups=GROUPS, blur=8, fade=20.):
    """Signed upright field (gauss) seen in each group of days, carried to the moment t; 0 where nothing was seen"""
    out, b0 = [], P.tilt(t)
    for lo, hi in groups.values():
        mid, A, B = 27 if lo > 0 else -27 if hi > -41 else -54, 0, 0
        for n, f in every().items():
            x = (T.time(n) - t).total_seconds() / 86400
            if lo <= x < hi:
                o, s = E.read(n, f)
                a, m = P.carry(np.tanh(o / 2) * np.minimum(s, 500) / UP, b0, x, P.tilt(T.time(n)))
                w = m**2 * np.exp(-abs(x - mid) / fade)
                A, B = A + w * a, B + w
        if np.ndim(A) == 0:
            out.append(np.zeros((410, 410), np.float32))
            continue
        A, B = (ndimage.gaussian_filter(q, blur) for q in (A, B))
        out.append(np.where(B > .02, A / np.maximum(B, 1e-6), 0).astype(np.float32))
    return np.stack(out)


def one(day):
    np.save(OUT / f"{day}.npy", averages(T.time(day)).astype(np.float16))


def days(which):
    return [d for d in T.measured() if Q.kind(d) == which and (Q.OUT / f"model_{d}.npy").exists()]


def gather(which):
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as p:
        list(p.map(one, days(which)))


def terms(o, h, which):
    """Second model's log odds and what the averages say"""
    k = [list(GROUPS).index(g) for g in which]
    return np.stack([o] + [np.tanh(h[i] / c) for i in k for c in (4, 15)])


VERSIONS = {"past": ("before", "earlier"), "past and next": ("before", "earlier", "after")}


def sample(q):
    """Places with field of one day, for the regression"""
    day, n = q
    v = T.field(day)
    if S.areas(v, v)["area"] <= .002:
        return None
    o, h = np.load(Q.OUT / f"model_{day}.npy")[0].astype(np.float32), np.load(OUT / f"{day}.npy").astype(np.float32)
    k = np.flatnonzero((np.abs(v) > 30) & (P.R < .95))
    w = np.minimum(np.abs(v.ravel()[k]), 500)
    k = np.random.default_rng(int(day)).choice(k, min(n, len(k)), replace=False, p=w / w.sum())
    return T.stretch(day)[0], terms(o, h, GROUPS).reshape(7, -1)[:, k].T, v.ravel()[k] > 0


def fit(X, y, w):
    """Logistic regression without a constant, a little held back"""
    b = np.zeros(X.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ b))
        b += np.linalg.solve((X * (w * p * (1 - p))[:, None]).T @ X + 1e-3 * w.sum() * np.eye(len(b)), X.T @ (w * (y - p)) - 1e-3 * w.sum() * b)
    return b


def weights(R, which, leave=None):
    R = [r for r in R if r[0] != leave]
    s = np.array([r[0] for r in R])
    w = np.concatenate([np.full(len(r[2]), 1 / (len(r[2]) * (s == r[0]).sum())) for r in R])  # every stretch counts the same
    k = [0] + [1 + 2 * list(GROUPS).index(g) + c for g in which for c in (0, 1)]
    return fit(np.concatenate([r[1][:, k] for r in R]), np.concatenate([r[2] for r in R]), w / w.mean())


def result(q):
    day, W, pairs = q
    v = T.field(day)
    if S.areas(v, v)["area"] <= .002:
        return None
    o, s = np.load(Q.OUT / f"model_{day}.npy").astype(np.float32)
    h, unsure, M = np.load(OUT / f"{day}.npy").astype(np.float32), np.abs(o) < np.log(4), {"second model": o}
    for n, b in W.items():
        M[n] = np.tensordot(np.asarray(b, np.float32), terms(o, h, VERSIONS[n]), 1)
    if pairs:
        import full_disk_pairs as A
        r, seen = np.load(A.OUT / "both_week" / f"{day}.npy")[2:].astype(np.float32) / 20, np.load(Q.OUT / f"one_{day}.npy")[1].astype(np.float32)
        M |= {f"{n} + pairs": A.solve(np.clip(m, -E.SURE, E.SURE), r, seen, 4., 0.) for n, m in list(M.items())}
    reg = ndimage.maximum_filter(S.blur(v) > 40, 9)
    return T.stretch(day)[0], {n: (S.right(m, v), S.right(m, v, reg), S.right(m, v, ~reg), S.right(m, v, unsure)) for n, m in M.items()}


def tell(R):
    s = np.array([r[0] for r in R])
    u = np.unique(s)
    H = {n: np.stack([np.mean([r[1][n] for r in R if r[0] == t], 0) for t in u]) for n in R[0][1]}
    i = np.random.default_rng(0).integers(len(u), size=(10000, len(u)))
    print(len(R), "days,", len(u), "stretches")
    for n, h in H.items():
        d = h[:, 0] - H["second model"][:, 0]
        lo, hi = np.percentile(d[i].mean(1), [2.5, 97.5])
        print(f"{n:24} right %.3f, in regions %.3f, outside %.3f, unsure places %.3f; gain {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], better in {(d > 0).sum()} of {len(u)}" % tuple(h.mean(0)))


def choose(pairs="pairs"):
    L = days("choose")
    with ProcessPoolExecutor(4) as p:
        R = [r for r in p.map(sample, [(d, 4000) for d in L]) if r]
        W = {s: {n: weights(R, g, s) for n, g in VERSIONS.items()} for s in {r[0] for r in R}}
        full = {n: weights(R, g).round(4).tolist() for n, g in VERSIONS.items()}
        print(full)
        KEEP.write_text(json.dumps(full))
        tell([r for r in p.map(result, [(d, W[T.stretch(d)[0]], pairs == "pairs") for d in L if T.stretch(d)[0] in W]) if r])


def test(version):
    W = {version: json.loads(KEEP.read_text())[version]}
    with ProcessPoolExecutor(4) as p:
        tell([r for r in p.map(result, [(d, W, True) for d in days("test")]) if r])


def sun(day):
    import datetime as dt
    import subprocess

    import follow as F
    import full_disk_pairs as A
    run = lambda f, *a: subprocess.run([sys.executable, "-W", "ignore", str(f), *a], check=True)  # noqa: E731
    d0 = dt.datetime.strptime(day, "%Y%m%d")
    run(HERE / "estimates.py", "draw", *[f"{d0 + dt.timedelta(k):%Y%m%d}" for k in range(-3, 4)])
    run(HERE / "estimates.py", "months", day)
    run(HERE.parent / "solar_magnetograms" / "full_disk_pairs.py", "week", day)
    t = F.moment(day)
    (o, s, n), h = F.field(t), averages(t, dict(list(GROUPS.items())[:2]))
    m = np.tensordot(np.array(json.loads(KEEP.read_text())["past"], np.float32), terms(o, h, VERSIONS["past"]), 1)
    x = A.solve(np.clip(m, -E.SURE, E.SURE), np.load(A.OUT / "both_week" / f"{day}.npy")[2:].astype(np.float32) / 20, E.read(day)[1], 4., 0.)
    f = E.HERE / "fields" / f"{day}_history.npz"
    f.parent.mkdir(exist_ok=True)
    np.savez_compressed(f, field=(np.sign(x) * s).astype(np.float32), odds=x.astype(np.float32), sure=(1 / (1 + np.exp(-np.minimum(np.abs(m), E.SURE)))).astype(np.float32), strength=s.astype(np.float32))
    print(day, "from", n, "maps of the week and those of the 68 days before ->", f)


if __name__ == "__main__":
    dict(gather=gather, choose=choose, test=test, sun=sun)[sys.argv[1]](*sys.argv[2:])
