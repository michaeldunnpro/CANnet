"""Test polarity_mc on regions whose measured polarity is known. Fill PR[(day, input)] = Problem with .true and .net, then runs() (forks).

Controls: threads only, neighbours only, no twist, and the H-alpha image turned round (right kind of threads, wrong places).
"""
import copy
import multiprocessing as mp

import numpy as np
import pandas as pd
import polarity_mc as M
from scipy.optimize import minimize

PR, SWEEPS = {}, 200
V = {"full": {}, "threads only": dict(pair=0), "neighbours only": dict(kappa=0, twist=False, far=False), "no twist": dict(twist=False),
     "image turned round": dict(turn=True), "half weight of threads": dict(kappa=0.5), "double weight of threads": dict(kappa=2.0),
     "threads only, image turned round": dict(pair=0, turn=True)}


def chain(j):
    d, key, v, seed = j
    p, k = PR[d, key], dict(V[v])
    if k.pop("turn", 0):
        p = copy.copy(p)
        p.w, p.C, p.S = p.w[::-1], p.C[::-1], p.S[::-1]
    b, _ = p.run(np.random.default_rng(seed), sweeps=SWEEPS, **k)
    x = M.share(p.net, p.true, b[1])
    return dict(day=d, input=key, variant=v, seed=seed, logp=b[0], twist=b[3], agree=b[4], right=x[0], balanced=x[1], signs="".join("+" if q > 0 else "-" for q in b[1]))


def fixed(j):
    """Score of given signs, with the twist and the far field that suit them best."""
    d, key, name = j
    p = PR[d, key]
    s, o = p.true if name == "true signs" else np.ones(p.n), []
    for a, al in enumerate(M.ALPHAS):
        h = np.tensordot(s.astype(np.float32), p.B[a], 1)
        r = minimize(lambda u: -p.logp(h + np.tensordot(u * p.size, p.far, 1), s, u, 1, 1), np.zeros(4), method="Powell", options=dict(maxiter=6))
        o.append((-r.fun, al))
    return dict(day=d, input=key, state=name, logp=max(o)[0], twist=max(o)[1])


def more(jobs, n=4):
    """Chains for a list of (day, input, variant, seed)."""
    with mp.get_context("fork").Pool(n) as po:
        return pd.DataFrame(po.map(chain, jobs, chunksize=1))


def runs(seeds=4, n=4):
    days = sorted({d for d, _ in PR})
    keys = sorted({k for _, k in PR})
    with mp.get_context("fork").Pool(n) as po:
        f = pd.DataFrame(po.map(fixed, [(d, k, s) for d in days for k in keys for s in ("true signs", "one polarity")], chunksize=1))
        J = [(d, k, v, s) for d in days for k in keys for v in list(V)[:5] for s in range(seeds) if k == "measured" or v in ("full", "neighbours only")]
        return f, pd.DataFrame(po.map(chain, J, chunksize=1))
