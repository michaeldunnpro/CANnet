"""Idea 5 of the crossover: decide all marks together by Monte Carlo. The polarity step of the magnetograms gives every patch a
sign with a pull between neighbours, r * J(distance) * (w_i w_j)^g / mean, w the patches' strengths, and samples the signs.
Here the unknown is each mark's class instead of its sign, and J is a small table learned from the training labels:

    psi[kind][a][b] = log( pairs of classes a, b seen at this kind of contact / pairs expected if neighbours did not matter )

The marks' own scores, calibrated on the training data, are the other half of the model. gibbs.c samples it (first pass from the
scores alone, 30 sweeps dropped, 120 kept, 2 chains); the answer is each mark's probability with its neighbours' classes averaged out.
r (0, .05, .1, .2, .35, .5, 1) and g (0, .5, 1) are chosen by average precision on the training data, r = 0 included.

    python beyond_afm/crossover/joint.py sparks       # classes spark / wave / puff of touching basins; 43-movie cross-validation
    python beyond_afm/crossover/joint.py marks        # colloids and dusty plasma: two marks on one particle, spacing
    python beyond_afm/crossover/joint.py afm          # the same defect at the next bias
    python beyond_afm/crossover/joint.py afm_checks   # is the sampling needed, or does a plain average over the neighbouring biases do?
    python beyond_afm/crossover/joint.py afm_place    # do the added sightings sit where the defect is, or on noise nearby?
"""
import argparse
import ctypes
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "out" / "beyond_afm" / "crossover"
TMP = Path("/dev/shm/crossover")
RS, GS = (0.05, 0.1, 0.2, 0.35, 0.5, 1.0), (0.0, 0.5, 1.0)


def sampler():
    so = TMP / "gibbs.so"
    if not so.exists() or so.stat().st_mtime < (HERE / "gibbs.c").stat().st_mtime:
        TMP.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(HERE / "gibbs.c"), "-lm"], check=True)
    f = ctypes.CDLL(str(so)).gibbs
    d, i = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.float64, np.int32))
    f.argtypes = [ctypes.c_int, ctypes.c_int, d, i, i, i, d, d, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, d]
    f.restype = None
    return f


class Graph:
    """Marks (all groups of a data set at once) and their pairs: a, b 0-based, kind of contact, strengths w."""

    def __init__(self, n, a, b, kind, w):
        self.n = n
        src, dst, kk = np.r_[a, b], np.r_[b, a], np.r_[kind, kind]
        o = np.argsort(src, kind="stable")
        self.src, self.nb, self.kind = src[o], dst[o].astype(np.int32), kk[o].astype(np.int32)
        self.ptr = np.r_[0, np.cumsum(np.bincount(src, minlength=n))].astype(np.int32)
        self.ww = np.maximum(w[self.src] * w[self.nb], 1e-9)

    def table(self, y, C, K):
        """psi from labels y (-1: unknown), smoothed by two pairs per cell."""
        k = (y[self.src] >= 0) & (y[self.nb] >= 0)
        N = np.zeros((K, C, C))
        np.add.at(N, (self.kind[k], y[self.src[k]], y[self.nb[k]]), 0.5)  # each pair is stored twice
        E = N.sum(2, keepdims=True) * N.sum(1, keepdims=True) / np.maximum(N.sum((1, 2), keepdims=True), 1)
        return np.log((N + 2) / (E + 2))

    def sample(self, U, psi, r, g, seed=1, burn=30, keep=120, chains=2):
        if r == 0:
            return np.exp(U - U.max(1, keepdims=True)) / np.exp(U - U.max(1, keepdims=True)).sum(1, keepdims=True)
        w = self.ww ** g
        w = r * w / w.mean()
        out = np.zeros(U.shape)
        sampler()(self.n, U.shape[1], np.ascontiguousarray(U, np.float64), self.ptr, self.nb, self.kind, w.astype(np.float64),
                  np.ascontiguousarray(psi, np.float64), burn, keep, chains, seed, out)
        return out


def calibrated(Ptr, ytr, P):
    """Log-probabilities of a logistic regression from the scores' log-odds to the classes."""
    from sklearn.linear_model import LogisticRegression
    f = lambda q: np.log(np.clip(q, 1e-5, 1 - 1e-5)) - np.log(1 - np.clip(q, 1e-5, 1 - 1e-5))  # noqa: E731
    k = ytr >= 0
    m = LogisticRegression(max_iter=2000).fit(f(Ptr[k]), ytr[k])
    return m.predict_log_proba(f(P))


def mean_ap(P, y, classes):
    from sklearn.metrics import average_precision_score
    k = y >= 0
    return float(np.mean([average_precision_score(y[k] == c, P[k, c]) for c in classes]))


def choose(G, U, y, psi, classes, log=""):
    """(r, g) with the best mean average precision; r = 0 is one of them."""
    T = {(0.0, 0.0): mean_ap(G.sample(U, psi, 0, 0), y, classes)}
    for g in GS:
        for r in RS:
            T[r, g] = mean_ap(G.sample(U, psi, r, g), y, classes)
    best = max(T, key=T.get)
    print(f"{log} without neighbours {T[0.0, 0.0]:.4f}, best r {best[0]} g {best[1]}: {T[best]:.4f}", flush=True)
    return best, T


# ---------------------------------------------------------------- sparks

def spark_kinds(e):
    """Contact of two basins: touching with a high, middle or low saddle between them (min peak = 1), or near without touching."""
    x = e["pair_x"]
    return np.where(x[:, 0] == 0, 3, np.where(x[:, 3] >= 0.7, 0, np.where(x[:, 3] >= 0.4, 1, 2)))


def spark_fold(job):
    sys.path.insert(0, str(HERE.parent / "sparks_real"))
    import cv43 as cv
    name, tag, k = job
    cv.BY = "prob"
    E = cv.load_all()
    T, H = cv.load_fold(name, k)

    def graph(S):
        off = np.cumsum([0] + [len(E[s]["foot"]) for s in S])
        pr = [E[s]["pairs"] - 1 + o for s, o in zip(S, off)]
        return Graph(off[-1], *np.concatenate(pr).T, np.concatenate([spark_kinds(E[s]) for s in S]),
                     np.exp(np.concatenate([E[s]["foot"][:, 0] for s in S]).astype(float))), off
    st, sh = list(T), list(H)
    y = np.concatenate([E[s]["label"] for s in st]).astype(int)
    PT, PH = np.concatenate([T[s] for s in st]), np.concatenate([H[s] for s in sh])
    (gt, ot), (gh, oh) = graph(st), graph(sh)
    psi = gt.table(y, 4, 4)
    UT, UH = calibrated(PT, y, PT), calibrated(PT, y, PH)
    (r, g), tab = choose(gt, UT, y, psi, (1, 2, 3), f"{tag} fold {k}")
    for nm, rr, gg in ((f"{tag}_cal", 0, 0), (f"{tag}_mc", r, g)):
        QT, QH = gt.sample(UT, psi, rr, gg), gh.sample(UH, psi, rr, gg)
        (cv.CV / nm).mkdir(parents=True, exist_ok=True)
        np.savez(cv.CV / nm / f"fold{k}.npz", **{f"T_{s}": QT[a:b].astype(np.float32) for s, a, b in zip(st, ot, ot[1:])},
                 **{f"H_{s}": QH[a:b].astype(np.float32) for s, a, b in zip(sh, oh, oh[1:])})
    return tag, k, r, g, {f"{a}_{b}": v for (a, b), v in tab.items()}, psi.round(2).tolist()


def cmd_sparks(a):
    """Then: cv43.py score --by prob --cutrule bag --methods x_ovr x_ovr_cal x_ovr_mc ... --merge --only-merge, and cv43.py boot."""
    from multiprocessing import get_context
    S = {"x_ovr": "avg:ovr_bs,ovr_bs@1,ovr_bs@2", "x_ctx": "avg:gb_fccpsm,gb_fccpsm@1,gb_fccpsm@2"}
    jobs = [(n, t, k) for t, n in S.items() for k in range(5)]
    with get_context("spawn").Pool(a.jobs) as p:
        R = p.map(spark_fold, jobs, chunksize=1)
    json.dump([dict(tag=t, fold=k, r=r, g=g, table=tab, psi=psi) for t, k, r, g, tab, psi in R], open(OUT / "joint_sparks.json", "w"))
    print(json.dumps(R[0][5]))


# ---------------------------------------------------------------- synthetic marks

def mark_graph(fr, yx, w, reach):
    from scipy.spatial import cKDTree
    P = np.c_[fr * 1e4, yx]
    pr = cKDTree(P).query_pairs(reach, output_type="ndarray")
    d = np.hypot(*(yx[pr[:, 0]] - yx[pr[:, 1]]).T)
    return Graph(len(fr), pr[:, 0], pr[:, 1], d.astype(int), w)


def cmd_marks(a):
    """Marks and scores as setnms.py cached them. The pair table comes from tiles 0-1499 of `train` (the CNN never saw them), r and
    g from tiles 1500-1999, the test is clf_val."""
    sys.path.insert(0, str(HERE.parent / "archstudy"))
    from archstudy import merge_points
    from common import best_at, cached_set, out_dir, score_points
    rows = []
    for dom in ("colloids", "dusty_plasma"):
        for net in ("reg8ctx", "heatheat8_heatreg8ctx"):
            Z = {s: dict(np.load(out_dir(dom) / f"setnms_{net}_{s}.npz")) for s in ("train", "clf_val")}
            y = {s: np.where(z["label"] == 1, 1, 0) for s, z in Z.items()}
            reach = 6 if dom == "colloids" else 14
            G, U = {}, {}
            Pt = np.c_[1 - Z["train"]["p"], Z["train"]["p"]]
            first = Z["train"]["frame"] < 1500
            for s, z in Z.items():
                G[s] = mark_graph(z["frame"].astype(float), z["yx"], np.maximum(z["strength"], 1e-3).astype(float), reach)
                U[s] = calibrated(Pt[first], y["train"][first], np.c_[1 - z["p"], z["p"]])
            psi = G["train"].table(np.where(first, y["train"], -1), 2, reach + 1)
            (r, g), _ = choose(G["train"], U["train"], np.where(first, -1, y["train"]), psi, (1,), f"{dom} {net}")
            _, meta = cached_set(dom, "clf_val")
            z = Z["clf_val"]
            d = pd.DataFrame(dict(frame=z["frame"], y=z["yx"][:, 0], x=z["yx"][:, 1], score=z["p"]))
            mc = d.assign(score=G["clf_val"].sample(U["clf_val"], psi, r, g)[:, 1])
            for how, q in (("net", d), ("net, merged 3 px", merge_points(d, 3)), ("Monte Carlo", mc), ("Monte Carlo, merged 3 px", merge_points(mc, 3))):
                b = best_at(score_points(dom, q, meta, "score"))
                rows.append(dict(domain=dom, marks=net, how=how, r=r, g=g, **{f"r{k}": b[f"recall@{k}"] for k in (1.0, 0.5, 0.25, 0.1)}))
                print(f"  {how:26s}" + " ".join(f"{b[f'recall@{k}']:.3f}" for k in (1.0, 0.5, 0.25, 0.1)), flush=True)
            q = dict(psi=psi.round(2).tolist(), r=r, g=g)
            json.dump(q, open(OUT / f"joint_{dom}_{net}.json", "w"))
    pd.DataFrame(rows).to_csv(OUT / "joint_marks.csv", index=False)


# ---------------------------------------------------------------- AFM

def afm_graph(t):
    """Marks of one data set; pairs in the same frame, at the same bias, one step (0.1 V) or two steps away; four distances each."""
    from scipy.spatial import cKDTree
    b = np.round(t.bias.values * 10).astype(int)
    yx, f = t[["y", "x"]].values, t.frame.values
    pr = cKDTree(np.c_[yx, b * 5.9]).query_pairs(17, output_type="ndarray")  # two steps = 11.8, then up to 12 px
    db = np.abs(b[pr[:, 0]] - b[pr[:, 1]])
    d = np.hypot(*(yx[pr[:, 0]] - yx[pr[:, 1]]).T)
    k = (db <= 2) & (d < 12)
    pr, db, d = pr[k], db[k], d[k]
    step = np.where(f[pr[:, 0]] == f[pr[:, 1]], 0, db + 1)
    return Graph(len(t), pr[:, 0], pr[:, 1], step * 4 + np.digitize(d, (2, 4, 7)), t.alog_here.values.astype(float))


def cmd_afm(a):
    sys.path.insert(0, str(HERE))
    import afm
    T = afm.load_table(a.strict)
    lo = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    rows, keep = [], {}
    for train, test in ((1, 2), (2, 1)):
        tr, te = (T[T.data == d].reset_index(drop=True) for d in (train, test))
        # the trees' scores on their own training frames: held out by blocks of eight biases
        blk = (np.round(tr.bias.values * 10).astype(int) + 20) // 8
        for name in ("LoG + CNN + U-Net map", "trees: hand features", "+ neighbouring biases"):
            if name.startswith("LoG"):
                pt, pe = lo(tr.cnn8ctxprob.values), lo(te.cnn8ctxprob.values)
            else:
                cols = afm.SETS[name]
                pt = np.zeros(len(tr))
                for j in np.unique(blk):
                    pt[blk == j] = afm.fit_predict(tr[blk != j], tr[blk == j], cols, 2)
                pe = afm.fit_predict(tr, te, cols)
            y = np.where(tr.label == 1, 1, np.where(tr.label == 0, 0, -1))
            gt, ge = afm_graph(tr), afm_graph(te)
            Pt, Pe = np.c_[1 - pt, pt], np.c_[1 - pe, pe]
            Ut, Ue = calibrated(Pt, y, Pt), calibrated(Pt, y, Pe)
            psi = gt.table(y, 2, 16)
            (r, g), _ = choose(gt, Ut, y, psi, (1,), f"D{train} -> D{test} {name}")
            s = ge.sample(Ue, psi, r, g, keep=400, chains=4)
            s = np.log(s[:, 1] + 1e-12) - np.log(s[:, 0] + 1e-12)
            for how, q in (("alone", pe), ("Monte Carlo", s)):
                f = afm.found(te, q)
                lo_, hi_ = afm.boot(te, s, pe) if how == "Monte Carlo" else (0, 0)
                rows.append(dict(test=f"D{test}", scores=name, how=how, r=r, g=g, **{f"at{k}": v for k, v in zip(afm.FPS, f)}, mean=f[-1], lo=lo_, hi=hi_))
                print(f"  {how:12s}" + " ".join(f"{v:4.0f}" for v in f[:-1]) + f"  mean {f[-1]:.1f}  [{lo_:+.1f}, {hi_:+.1f}]", flush=True)
            keep[test, name] = (pe, s)
    pd.DataFrame(rows).to_csv(OUT / f"joint_afm{a.strict * '_strict'}.csv", index=False)
    pickle.dump(keep, open(OUT / f"joint_afm{a.strict * '_strict'}.pkl", "wb"))


def cmd_afm_checks(a):
    """Controls for the AFM gain, same marks and scores (hand-feature trees, LoG + CNN + U-Net map):
    plain average   the mark's log-odds averaged with the best mark within 4 or 7 px in the frames 0.1 V (0.2 V) away
    one term left out of the Monte Carlo; a stronger pull than the first grid allowed; neighbours from shuffled biases (should not help)."""
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(HERE))
    import afm
    global RS
    T = afm.load_table(a.strict)
    lo = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    logit = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))  # noqa: E731
    rows = []

    def average(t, z, reach, steps, wt):
        from scipy.spatial import cKDTree
        b = np.round(t.bias.values * 10).astype(int)
        s, n = z.copy(), np.ones(len(t))
        tree = {k: (np.flatnonzero(b == k), cKDTree(t[["y", "x"]].values[b == k])) for k in np.unique(b)}
        floor = np.quantile(z, 0.5)
        for i in range(len(t)):
            for d in range(-steps, steps + 1):
                if d == 0 or b[i] + d not in tree:
                    continue
                idx, tr = tree[b[i] + d]
                j = tr.query_ball_point(t[["y", "x"]].values[i], reach)
                s[i] += wt * (z[idx[j]].max() if j else floor)
                n[i] += wt
        return s / n
    for train, test in ((1, 2), (2, 1)):
        tr, te = (T[T.data == d].reset_index(drop=True) for d in (train, test))
        blk = (np.round(tr.bias.values * 10).astype(int) + 20) // 8
        y = np.where(tr.label == 1, 1, np.where(tr.label == 0, 0, -1))
        for name in ("LoG + CNN + U-Net map", "trees: hand features"):
            if name.startswith("LoG"):
                pt, pe = lo(tr.cnn8ctxprob.values), lo(te.cnn8ctxprob.values)
            else:
                pt = np.zeros(len(tr))
                for j in np.unique(blk):
                    pt[blk == j] = afm.fit_predict(tr[blk != j], tr[blk == j], afm.SETS[name], 2)
                pe = afm.fit_predict(tr, te, afm.SETS[name])
            Ut, Ue = calibrated(np.c_[1 - pt, pt], y, np.c_[1 - pt, pt]), calibrated(np.c_[1 - pt, pt], y, np.c_[1 - pe, pe])
            S = {"alone": pe}
            best = max(((mean_ap(np.c_[pt, average(tr, logit(pt), *c)], y, (1,)), c) for c in
                        [(r, s, w) for r in (4, 7) for s in (1, 2) for w in (0.5, 1.0)]), key=lambda v: v[0])
            S["plain average"] = average(te, logit(pe), *best[1])
            print(name, "plain average: reach, steps, weight", best[1], round(best[0], 4))
            gt, ge = afm_graph(tr), afm_graph(te)
            psi = gt.table(y, 2, 16)
            def mc(G, H, psi, rs, tag):
                global RS
                RS = rs
                (r, g), _ = choose(G, Ut, y, psi, (1,), f"  {tag}")
                q = H.sample(Ue, psi, r, g, keep=400, chains=4)
                return np.log(q[:, 1] + 1e-12) - np.log(q[:, 0] + 1e-12)
            first = (0.05, 0.1, 0.2, 0.35, 0.5, 1.0)
            S["Monte Carlo"] = mc(gt, ge, psi, first, "Monte Carlo")
            S["Monte Carlo, pull up to 4"] = mc(gt, ge, psi, first + (1.5, 2.0, 3.0, 4.0), "stronger pull")
            for tag, k in (("only the frames at the same bias", range(4, 8)), ("only other biases", range(8, 16)), ("only marks in the same frame", range(4))):
                p = psi * np.isin(np.arange(16), list(k))[:, None, None]
                S[f"Monte Carlo, {tag}"] = mc(gt, ge, p, first, tag)
            def shuffled(t, seed=5):
                u = np.unique(t.bias.round(3))
                m = dict(zip(u, np.random.default_rng(seed).permutation(u)))
                yx = np.random.default_rng(seed).integers(0, 128, (int(t.frame.max()) + 1, 2))  # and every frame moved at random
                q = t.assign(bias=t.bias.round(3).map(m))
                q["y"], q["x"] = (t.y + yx[t.frame, 0]) % 128, (t.x + yx[t.frame, 1]) % 128
                return q
            a_, b_ = afm_graph(shuffled(tr)), afm_graph(shuffled(te))
            S["Monte Carlo, frames moved at random"] = mc(a_, b_, a_.table(y, 2, 16), first, "moved")
            for how, q in S.items():
                f = afm.found(te, q)
                r = dict(test=f"D{test}", scores=name, how=how, **{f"at{k}": v for k, v in zip(afm.FPS, f)}, mean=f[-1])
                for b in ("alone", "plain average"):
                    r[f"lo vs {b}"], r[f"hi vs {b}"] = afm.boot(te, q, S[b])
                rows.append(r)
                print(f"D{test} {name[:12]} {how:50s}" + " ".join(f"{v:4.0f}" for v in f[:-1]) + f" mean {f[-1]:.1f}  vs alone [{r['lo vs alone']:+.1f}, {r['hi vs alone']:+.1f}]"
                      f"  vs average [{r['lo vs plain average']:+.1f}, {r['hi vs plain average']:+.1f}]", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"joint_afm_checks{a.strict * '_strict'}.csv", index=False)


def cmd_afm_place(a):
    """Are the added sightings real? With 40 marks per frame a noise mark often lies within the 20 px (10 net px) that count as a hit.
    A defect's true place in a frame = running median, over the 10 nearest other frames in which U-Net map and CNN find it on their own
    (LoG + CNN + U-Net map over the cut of 4 false marks), of the marks' positions. Residual of a noise mark: up to 10 net px, median 7."""
    sys.path.insert(0, str(HERE))
    import afm
    T = pd.read_pickle(OUT / "afm_table.pkl")
    keep = pickle.load(open(OUT / "joint_afm.pkl", "rb"))
    rows = []

    def over(t, s, fp=4):
        f = np.sort(s[t.defect.values < 0])[::-1]
        return s > f[fp]
    for test in (2, 1):
        t = T[T.data == test].reset_index(drop=True)
        base = keep[test, "LoG + CNN + U-Net map"][0]
        sure = t.assign(s=base)[over(t, base) & (t.defect >= 0)].sort_values("s").groupby(["frame", "defect"]).last().reset_index()
        def place(fr, d):
            q = sure[(sure.defect == d) & (sure.frame != fr)]
            q = q.iloc[np.argsort(np.abs(q.frame.values - fr), kind="stable")[:10]]
            return q.y.median(), q.x.median()
        marks = t[t.defect >= 0]
        every = np.array([np.hypot(*(np.array(place(r.frame, r.defect)) - (r.y, r.x))) for r in marks.itertuples()])
        for name in ("LoG + CNN + U-Net map", "trees: hand features", "+ neighbouring biases"):
            alone, mc = keep[test, name]
            hits = {}
            for how, s in (("alone", alone), ("Monte Carlo", mc)):
                g = t.assign(s=s)[over(t, s) & (t.defect >= 0)].sort_values("s").groupby(["frame", "defect"]).last().reset_index()
                hits[how] = {(r.frame, r.defect): (np.hypot(*(np.array(place(r.frame, r.defect)) - (r.y, r.x))), r.bias, r.alog_here) for r in g.itertuples()}
            new = [v for k, v in hits["Monte Carlo"].items() if k not in hits["alone"]]
            lost = [v for k, v in hits["alone"].items() if k not in hits["Monte Carlo"]]
            old = [v for k, v in hits["alone"].items()]
            med = lambda L: np.median([v[0] for v in L]) if L else np.nan  # noqa: E731
            near3 = {h: sum(v[0] <= 3 for v in H.values()) for h, H in hits.items()}
            rows.append(dict(test=f"D{test}", scores=name, alone=len(old), added=len(new), lost=len(lost), residual_alone=med(old), residual_added=med(new),
                             added_within_3=sum(v[0] <= 3 for v in new), within3_alone=near3["alone"], within3_mc=near3["Monte Carlo"],
                             strength_alone=np.median([v[2] for v in old]), strength_added=np.median([v[2] for v in new]) if new else np.nan))
            print(rows[-1], flush=True)
            print("   added (bias V, residual net px, own LoG strength):", [(round(v[1], 1), round(v[0], 1), round(v[2], 1)) for v in sorted(new, key=lambda v: v[1])])
        print(f"D{test}: residual of every mark within the hit radius: quartiles {np.percentile(every, [25, 50, 75]).round(1)}")
    pd.DataFrame(rows).to_csv(OUT / "joint_afm_place.csv", index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["sparks", "marks", "afm", "afm_checks", "afm_place"])
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--strict", action="store_true", help="afm, afm_checks: see afm.load_table")
    a = p.parse_args(argv)
    {"sparks": cmd_sparks, "marks": cmd_marks, "afm": cmd_afm, "afm_checks": cmd_afm_checks, "afm_place": cmd_afm_place}[a.cmd](a)


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
