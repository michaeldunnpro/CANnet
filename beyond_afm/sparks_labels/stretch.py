"""One spark threshold per movie, set on a labelled opening stretch (README, second part).

    python stretch.py times                      # median frame of every labelled event -> events/<movie>_gt.npy
    python stretch.py teach [--frac 0.1] [--swap] [--final] # models that also saw the movie's own stretch -> cv43/lb_teach<percent>
    python stretch.py run [--final]              # -> stretch_counts.csv, stretch_table.txt
"""
import argparse
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd

import labels as lb
from labels import OUT, cv43, ev

NAME = "lb_et"
MAIN, FRACS, LAST = 0.25, (0.10, 0.25, 0.50), 0.50
GAP = 0.35  # also scored from here on, so that nothing beside the labelled stretch counts
LAMBDAS = (0, 3, 10, 30, 100, np.inf)
TEACH_WEIGHT = 5
GRID = cv43.PGRID
KEYS = list(cv43.KEYS)
VERSIONS = ("common", "own", "other", "ceiling")


def tname(frac, swap=False):
    return f"lb_teach{round(100 * frac)}" + ("other" if swap else "")


def times_one(s):
    from scipy import ndimage
    from common import load
    _, cls, g = load(s)
    g = np.where((cls >= 1) & (cls <= 3), g, 0)
    out = np.full(int(g.max()) + 1, np.nan)
    for i, sl in enumerate(ndimage.find_objects(g)):
        if sl is not None:
            n = (g[sl] == i + 1).sum((1, 2))
            out[i + 1] = sl[0].start + np.searchsorted(np.cumsum(n), n.sum() / 2)
    np.save(ev.EV / f"{s}_gt.npy", np.r_[len(g), out[1:]])  # first entry: the number of frames
    return s


def when(e):
    """Time (share of the movie) of each candidate and labelled event; a candidate that matches a labelled
    event takes that event's time, so a pair is never split."""
    z = np.load(ev.EV / f"{e['sid']}_gt.npy")
    tg = np.r_[np.nan, z[1:]] / z[0]
    tc = e["peaks"][:, 0] / z[0]
    io = e["pn"] / np.minimum(e["size"][e["pb"]], e["gsize"][e["pg"]])
    for j in np.argsort(io):  # the largest overlap is written last
        if io[j] >= 0.5 and np.isfinite(tg[e["pg"][j]]):
            tc[e["pb"][j] - 1] = tg[e["pg"][j]]
    return tc, tg


def part(e, P, cuts, lo, hi, classes=(1,)):
    """Counts of one movie between two times."""
    tc, tg = e["when"]
    e2 = dict(e)
    e2["gcls"] = np.where((tg >= lo) & (tg < hi), e["gcls"], 0)
    pred = np.where((tc >= lo) & (tc < hi), ev.assign(P, cuts), 0)
    r = ev.score_movie(e2, pred, classes)
    return np.array([[r[c][k] for k in KEYS] for c in classes], float)


def curve(e, P, cuts, lo, hi):
    return np.array([part(e, P, [g, *cuts[1:]], lo, hi)[0] for g in GRID])


def pick(own, pool, lam, common):
    """Cut index with the best F1 on the movie's own counts plus the pool's, scaled to lam labelled events."""
    if np.isinf(lam):
        return common
    S = own + pool * lam / pool[0, KEYS.index("tot_ys")]
    f = lb.f1(S)
    if f.max() <= 0:
        return common
    best = np.nonzero(f >= f.max() - 1e-9)[0]
    return int(best[np.argmin(np.abs(best - common))])  # among equals, the one nearest the common cut


def fold_run(job):
    k, frac, start = job
    cv43.BY = "prob"
    info = pd.read_csv(OUT / "labels_info.csv", dtype={"fold": str})
    c = info[(info.method == NAME) & (info.fold == str(k))].iloc[0]
    cuts, thr = [c.c1, c.c2, c.c3], (c.m2, c.m3)
    i0 = int(np.argmin(np.abs(GRID - c.c1)))
    RT, RH = cv43.load_fold(NAME, k)
    P = {**RT, **RH}
    st = {s: curve(E[s], P[s], cuts, -1, frac) for s in P}
    T, H = list(RT), list(RH)
    pool = sum(curve(E[s], P[s], cuts, -1, 9) for s in T)
    if k == "final":
        I = pd.read_csv(OUT / "stretch_info.csv")
        lam = float(np.median(I[(I.frac == frac) & (I.start == start)].lam.replace(np.inf, 1e9)))
        lam = np.inf if lam >= 1e8 else lam
        perf = {}
    else:
        rest = {s: curve(E[s], P[s], cuts, start, 9) for s in T}
        whole = {s: curve(E[s], P[s], cuts, -1, 9) for s in T}
        perf = {l: float(lb.f1(sum(rest[s][pick(st[s], pool - whole[s], l, i0)] for s in T))) for l in LAMBDAS}
        lam = max(LAMBDAS, key=lambda l: (perf[l], l))
    EH = cv43.with_merges({s: E[s] for s in H}, cv43.load_merge(k)["H"], thr)
    rows = []
    PT = {v: np.load(cv43.CV / d / f"fold{k}.npz") for v, d in (("teach", tname(frac)), ("teach other", tname(frac, True)))
          if (cv43.CV / d / f"fold{k}.npz").exists()}
    for i, s in enumerate(H):
        rc = curve(E[s], P[s], cuts, start, 9)
        ix = dict(common=i0, own=pick(st[s], pool, lam, i0), other=pick(st[H[(i + 1) % len(H)]], pool, lam, i0),
                  ceiling=int(np.argmax(lb.f1(rc))))
        todo = [(v, P[s], g) for v, g in ix.items()]
        todo += [(v, z[f"H_{s}"], ix["common"]) for v, z in PT.items()]
        if "teach" in PT:
            todo += [("teach+own", PT["teach"][f"H_{s}"], ix["own"])]
        for v, Q, g in todo:
            r = part(EH[s], Q, [cuts[0] if g == i0 else GRID[g], *cuts[1:]], start, 9, (1, 2, 3))
            rows += [dict(sid=s, frac=frac, start=start, version=v, cls=ev.CLASSES[q + 1], cut=GRID[g],
                          stretch_sparks=st[s][0, KEYS.index("tot_ys")], **dict(zip(KEYS, r[q]))) for q in range(3)]
    return pd.DataFrame(rows), dict(fold=k, frac=frac, start=start, lam=lam, **{f"f_{l}": v for l, v in perf.items()})


def teach_one(job):
    """The model of idea 2+4 with the held-out movie's own stretch (or, as a control, that of the next held-out
    movie) added to its training movies."""
    k, s, frac, swap = job
    t0 = time.time()
    m = lb.METHODS[NAME]
    T, H = cv43.split(k)
    o = H[(H.index(s) + 1) % len(H)] if swap else s
    X = {q: np.nan_to_num(ev.features(E[q], m["feats"]), posinf=0, neginf=0) for q in {*T, s, o}}
    XY = lb.plain({q: E[q] for q in {*T, o}})
    keep = E[o]["when"][0] < frac
    A = np.concatenate([X[q] for q in T] + [X[o][keep]] * TEACH_WEIGHT)
    y = np.concatenate([XY[q][0] for q in T] + [XY[o][0][keep]] * TEACH_WEIGHT)
    mod = lb.model("et", 0).fit(A[y >= 0], y[y >= 0])
    return k, s, mod.predict_proba(X[s]).astype(np.float32), time.time() - t0


def table(D, info, out):
    ids = sorted(D.sid.unique())
    W = np.random.default_rng(0).multinomial(len(ids), np.ones(len(ids)) / len(ids), 10000).astype(float)
    for (frac, start), d in D.groupby(["frac", "start"]):
        n = d[(d.version == "own") & (d.cls == "sparks")]
        print(f"\nlabelled: first {frac:.0%}; scored: from {start:.0%} on. Sparks labelled per movie: median {n.stretch_sparks.median():.0f}, "
              f"{(n.stretch_sparks == 0).sum()} movies with none; sparks scored: {n.tot_ys.sum():.0f}; L per fold "
              f"{info[(info.frac == frac) & (info.start == start)].lam.tolist()}", file=out)
        A = {(v, c): g.set_index("sid").loc[ids, KEYS].to_numpy(float) for (v, c), g in d.groupby(["version", "cls"])}
        for v in d.version.unique():
            txt = f"  {v:10s}"
            for c in ("sparks", "puffs", "waves"):
                M, R = A[v, c], A["common", c]
                q = np.percentile(lb.f1(W @ M) - lb.f1(W @ R), [2.5, 97.5])
                txt += f" {c} {lb.f1(M.sum(0)):.3f} {lb.f1(M.sum(0)) - lb.f1(R.sum(0)):+.3f} [{q[0]:+.3f}, {q[1]:+.3f}] |"
            M = A[v, "sparks"].sum(0)
            print(txt + f" sparks P {M[5] / (M[0] - M[2]):.3f} R {M[5] / M[3]:.3f}", file=out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["times", "teach", "run"])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--frac", type=float, default=MAIN, help="teach: length of the labelled stretch")
    p.add_argument("--swap", action="store_true", help="teach: control, with the stretch of another held-out movie")
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    global E
    E = cv43.load_all()
    lb.E = E
    ctx = mp.get_context("fork")
    if a.cmd == "times":
        with ctx.Pool(a.jobs) as pool:
            print(len(pool.map(times_one, list(E))), "movies")
        return
    for e in E.values():
        e["when"] = when(e)
    folds = ["final"] if a.final else list(range(cv43.K))
    if a.cmd == "teach":
        out = {k: {} for k in folds}
        with ctx.Pool(a.jobs) as pool:
            for k, s, P, dt in pool.imap_unordered(teach_one, [(k, s, a.frac, a.swap) for k in folds for s in cv43.split(k)[1]]):
                out[k][f"H_{s}"] = P
                print(f"fold {k} movie {s} ({dt:.0f} s)", flush=True)
        for k in folds:
            lb.save(tname(a.frac, a.swap), k, out[k])
        return
    jobs = [(k, MAIN, st) for st in (MAIN, GAP) for k in folds] + ([] if a.final else [(k, f, LAST) for f in FRACS for k in folds])
    with ctx.Pool(a.jobs) as pool:
        R = pool.map(fold_run, jobs, chunksize=1)
    D, info = pd.concat([r[0] for r in R]), pd.DataFrame([r[1] for r in R])
    tag = "_test" if a.final else ""
    D.to_csv(OUT / f"stretch_counts{tag}.csv", index=False)
    info.to_csv(OUT / f"stretch_info{tag}.csv", index=False)
    with open(OUT / f"stretch_table{tag}.txt", "w") as f:
        table(D, info, f)
    print(open(OUT / f"stretch_table{tag}.txt").read())
    print(info.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
