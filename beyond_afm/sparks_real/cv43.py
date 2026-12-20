"""Cross-validation over all 43 movies for the event deciders (events.py), so that methods are ranked on
1380 sparks, 37 waves and 299 puffs instead of the 9 test movies (7 waves).

Outer: 5 folds of movies, dealt in snake order of their wave, puff and spark counts. In each, the decider is fitted on the other 4 folds and
scores the held-out movies; its cuts (a share of candidates per class, as -log10 rank) and, with a
learned merge rule, the merge thresholds are chosen on out-of-fold scores of the training movies
(inner 3 folds), never on the held-out ones. The held-out predictions of all 5 folds are pooled and
scored with Dotti et al.'s rule and one-to-one. Cores as masks; waves merge near pieces (or by the
learned rule), puffs touching ones (or by the learned rule).

The fold CNN and the mark-level deciders (gbm1, sf1) that feed some features were trained on the 30
training movies, but every movie's scores come from a net that did not see it (out-of-fold for the
30, score set 0 for the other 13).

    python cv43.py fit --method gb_fcc [--jobs 4]       # cv43/<method>/fold<k>.npz: inner OOF + held-out
    python cv43.py merge                                 # cv43/merge/fold<k>.npz: pair merge probabilities
    python cv43.py score --methods lr_foot gb_foot gb_fcc [--merge] [--hybrid NAME]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import events as ev  # noqa: E402
from common import ALL, OUT, TEST  # noqa: E402

CV = OUT / "cv43"
K = 5
ALL = sorted(ALL)
GRID = np.round(np.arange(0.2, 4.001, 0.05), 3)
MGRID = np.round(np.r_[0.02, 0.05, np.arange(0.1, 0.95, 0.1), 0.95, 0.98, 1.01], 3)  # 1.01 = never merge

METHODS = {
    "lr_foot": dict(model="lr", feats="foot"),
    "gb_foot": dict(model="gb", feats="foot"),
    "gb_fp": dict(model="gb", feats="foot+prop"),
    "gb_fcc": dict(model="gb", feats="foot+cnn+ctx"),
    "gb_fccp": dict(model="gb", feats="foot+cnn+ctx+prop"),
    "gb_fccpg": dict(model="gb", feats="foot+cnn+ctx+prop+gbm1"),
    "mk_cnn": dict(model="mark", src="cnn"),    # mark-level deciders inside the event frame:
    "mk_gbm1": dict(model="mark", src="gbm1"),  # per class, the most probable mark in the basin
    "mk_sf1": dict(model="mark", src="sf1"),
}


def _folds():
    """Movies dealt to folds in snake order of their (waves, puffs, sparks) counts, so each fold holds
    a fair share of the rare waves."""
    cnt = {}
    for s in ALL:
        g = np.load(ev.EV / f"{s}.npz")["gcls"][1:]
        cnt[s] = (int((g == 2).sum()), int((g == 3).sum()), int((g == 1).sum()))
    order = sorted(ALL, key=lambda s: cnt[s], reverse=True)
    snake = [i % K if (i // K) % 2 == 0 else K - 1 - i % K for i in range(len(order))]
    return dict(zip(order, snake))


FOLD = _folds()


def outer(sid):
    return FOLD[sid]


def split(k):
    """(training movies, held-out movies) of outer fold k; k = 'final': the 34 non-test movies and the 9 test movies."""
    if k == "final":
        return [s for s in ALL if s not in TEST], [s for s in ALL if s in TEST]
    return [s for s in ALL if outer(s) != k], [s for s in ALL if outer(s) == k]


def load_all():
    ev.VIEW.update(mask="core", merge="wnear")
    return {s: ev.load_ev(s) for s in ALL}


def mark_scores(e, src):
    A = e["cnn"][0][:, :3] if src == "cnn" else ev.set_aggregates(e, src)[:, :3]
    P = np.zeros((len(A), 4), np.float32)
    P[:, 1:] = A
    P[:, 0] = 1 - A.max(1)
    return P


def fit_predict(m, E, train, targets, seed=0):
    if m["model"] == "mark":
        return {s: mark_scores(E[s], m["src"]) for s in targets}
    X = np.concatenate([ev.features(E[s], m["feats"]) for s in train])
    y = np.concatenate([ev.train_labels(E[s], "plain") for s in train])
    X, y = X[y >= 0], y[y >= 0]
    mod = ev.make_model(m["model"], seed).fit(X, y)
    return {s: mod.predict_proba(ev.features(E[s], m["feats"])).astype(np.float32) for s in targets}


def inner_split(T):
    return {s: i % 3 for i, s in enumerate(sorted(T))}


def fit_fold(args):
    name, k, seed = args
    E = load_all()
    m = METHODS[name.split("@")[0]]
    T, H = split(k)
    out = {}
    t0 = time.time()
    out.update({f"H_{s}": v for s, v in fit_predict(m, E, T, H, seed).items()})
    sp = inner_split(T)
    for j in range(3):
        tr = [s for s in T if sp[s] != j]
        out.update({f"T_{s}": v for s, v in fit_predict(m, E, tr, [s for s in T if sp[s] == j], seed).items()})
    (CV / name).mkdir(parents=True, exist_ok=True)
    np.savez(CV / name / f"fold{k}.npz", **out)
    return name, k, time.time() - t0


def cmd_fit(a):
    import multiprocessing as mp
    jobs = [(nm + (f"@{a.seed}" if a.seed else ""), k, a.seed) for nm in a.method for k in FOLDS(a)]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for nm, k, dt in pool.imap_unordered(fit_fold, jobs):
            print(f"{nm} fold {k} ({dt:.0f} s)", flush=True)


# ---------------------------------------------------------------- learned merge rule (pairs of basins)

def pair_data(e):
    y, gc = ev.pair_labels(e, e["pairs"])
    return e["pair_x"], y, gc


def merge_model(seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                          class_weight="balanced", random_state=seed)


def fit_merge(E, train, targets, c):
    """Merge rule for class c (2 waves, 3 puffs): trained on pairs whose cores both sit on labelled events,
    at least one of class c; 1 = the same event. -> merge probability of every pair of the targets."""
    X, y = [], []
    for s in train:
        x, yy, gc = pair_data(E[s])
        k = (yy >= 0) & (gc == c)
        X.append(x[k])
        y.append(yy[k])
    X, y = np.concatenate(X), np.concatenate(y)
    if len(np.unique(y)) < 2:
        return {s: np.zeros(len(E[s]["pairs"]), np.float32) for s in targets}
    mod = merge_model().fit(X, y)
    return {s: mod.predict_proba(E[s]["pair_x"])[:, 1].astype(np.float32) for s in targets}


def merge_fold(k):
    E = load_all()
    T, H = split(k)
    sp = inner_split(T)
    out = {}
    for c in (2, 3):
        out.update({f"H{c}_{s}": v for s, v in fit_merge(E, T, H, c).items()})
        for j in range(3):
            tr = [s for s in T if sp[s] != j]
            out.update({f"T{c}_{s}": v for s, v in fit_merge(E, tr, [s for s in T if sp[s] == j], c).items()})
    (CV / "merge").mkdir(parents=True, exist_ok=True)
    np.savez(CV / "merge" / f"fold{k}.npz", **out)
    return k


def cmd_merge(a):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for k in pool.imap_unordered(merge_fold, FOLDS(a)):
            print(f"merge fold {k} done", flush=True)


def with_merges(E, q, thr):
    """Copies of the movies whose wave and puff adjacency are the pairs with merge probability >= thr."""
    out = {}
    for s, e in E.items():
        e2 = dict(e)
        e2["adj_w"] = e["pairs"][q[2][s] >= thr[0]]
        e2["adj_p"] = e["pairs"][q[3][s] >= thr[1]]
        out[s] = e2
    return out


# ---------------------------------------------------------------- scoring

def ranks(P):
    ids = list(P)
    R = ev.to_rank(np.concatenate([P[s] for s in ids]))
    out, i = {}, 0
    for s in ids:
        out[s] = R[i:i + len(P[s])]
        i += len(P[s])
    return out


BY = "rank"  # cuts on ranks within each pool, or on probabilities (--by prob)
PGRID = np.round(np.r_[np.arange(0.05, 0.95, 0.025), 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.998], 4)


def load_fold(name, k):
    """Out-of-fold (T) and held-out (H) scores of a method; 'avg:a,b,c' averages the probabilities of
    several fits (e.g. seeds)."""
    parts = name[4:].split(",") if name.startswith("avg:") else [name]
    T, H = {}, {}
    for nm in parts:
        z = np.load(CV / nm / f"fold{k}.npz")
        for f in z.files:
            d = T if f.startswith("T_") else H
            d[f[2:]] = d.get(f[2:], 0) + z[f] / len(parts)
    if BY == "prob":
        return T, H
    return ranks(T), ranks(H)


def counts(E, preds):
    """Per movie and class: the counts that pooled F1 needs (for a paired bootstrap over movies)."""
    rows = []
    for s in preds:
        r = ev.score_movie(E[s], preds[s])
        for c in (1, 2, 3):
            rows.append(dict(sid=s, cls=ev.CLASSES[c], **{k: r[c][k] for k in ("tot_preds", "tp_preds", "ignored",
                                                                               "tot_ys", "tp_ys", "tp_one")}))
    return pd.DataFrame(rows)


def f1s(df):
    g = df.groupby("cls")[["tot_preds", "tp_preds", "ignored", "tot_ys", "tp_ys", "tp_one"]].sum()
    n = (g.tot_preds - g.ignored).clip(lower=1)
    p, r = g.tp_preds / n, g.tp_ys / g.tot_ys.clip(lower=1)
    po, ro = g.tp_one / n, g.tp_one / g.tot_ys.clip(lower=1)
    return pd.DataFrame(dict(f1=2 * p * r / (p + r).clip(lower=1e-9), f1_one=2 * po * ro / (po + ro).clip(lower=1e-9)))


def hysteresis(E, R, preds, q, c, rho, theta):
    """Grow class-c events: a basin whose class-c rank is at least rho (below the cut) joins a class-c
    event when a chain of learned merges (probability >= theta) links it to one. -> new predictions
    and, per movie, the merge edges that hold the events together."""
    out, edges = {}, {}
    for s, e in E.items():
        p = preds[s].copy()
        pr = e["pairs"]
        weak = (R[s][:, c] >= rho) | (p == c)
        ok = (q[s] >= theta) & weak[pr[:, 0] - 1] & weak[pr[:, 1] - 1]
        A = pr[ok]
        if len(A) and (p == c).any():
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            n = len(p)
            g = coo_matrix((np.ones(len(A)), (A[:, 0] - 1, A[:, 1] - 1)), shape=(n, n))
            _, lab = connected_components(g, directed=False)
            seed = np.zeros(lab.max() + 1, bool)
            seed[lab[p == c]] = True
            grow = seed[lab] & weak
            if c == 2 or not ((p == 2) & grow).any():
                p[grow] = c
            else:  # puffs never take basins from a wave
                p[grow & (p != 2)] = c
        out[s] = p
        edges[s] = A
    return out, edges


HGRID = np.round(np.arange(0.0, 2.01, 0.1), 2)


def choose_and_apply(E, RT, RH, q=None, obj="f1_one", hyst=False):
    """Cuts (and merge thresholds, and with hyst the hysteresis levels) chosen on the training movies'
    out-of-fold ranks RT; applied to RH."""
    ev.OBJ = obj
    T, H = list(RT), list(RH)
    ET, EH = {s: E[s] for s in T}, {s: E[s] for s in H}
    thr = (None, None)
    if q is not None:
        thr = (0.5, 0.5)
        ET = with_merges(ET, q["T"], thr)
    cuts = ev.search_cuts(ET, RT, GRID, passes=2)
    hy = {}
    if q is not None:
        best = []
        for ci, c in enumerate((2, 3)):
            sc = []
            for t in MGRID:
                th = list(thr)
                th[ci] = t
                r = ev.f1_table(with_merges({s: E[s] for s in T}, q["T"], th), {s: ev.assign(RT[s], cuts) for s in T}, (c,))
                sc.append(r[ev.CLASSES[c]][obj])
            best.append(float(MGRID[int(np.argmax(sc))]))
        thr = tuple(best)
        ET = with_merges({s: E[s] for s in T}, q["T"], thr)
        cuts = _refine(ET, RT, cuts)
        EH = with_merges(EH, q["H"], thr)
    pred = {s: ev.assign(RH[s], cuts) for s in H}
    if hyst and q is not None:
        predT = {s: ev.assign(RT[s], cuts) for s in T}
        for ci, c in enumerate((2, 3)):
            best = (ev.f1_table(ET, predT, (c,))[ev.CLASSES[c]][obj], None, None)
            for rho in HGRID[HGRID < cuts[c - 1]]:
                for theta in MGRID[:-1]:
                    pt, ed = hysteresis(ET, RT, predT, q["T"][c], c, rho, theta)
                    Et = {s: dict(ET[s], **{("adj_w" if c == 2 else "adj_p"): ed[s]}) for s in T}
                    f = ev.f1_table(Et, pt, (c,))[ev.CLASSES[c]][obj]
                    if f > best[0] + 1e-9:
                        best = (f, float(rho), float(theta))
            hy[c] = best[1:]
            if best[1] is not None:
                predT, ed = hysteresis(ET, RT, predT, q["T"][c], c, best[1], best[2])
                ET = {s: dict(ET[s], **{("adj_w" if c == 2 else "adj_p"): ed[s]}) for s in T}
                pred, ed = hysteresis(EH, RH, pred, q["H"][c], c, best[1], best[2])
                EH = {s: dict(EH[s], **{("adj_w" if c == 2 else "adj_p"): ed[s]}) for s in H}
    if STAGE2 and q is not None:
        predT = {s: ev.assign(RT[s], cuts) for s in T}
        s2 = {}
        for c in STAGE2:
            predT, pred, s2[c] = stage2(ET, RT, predT, EH, RH, pred, c, obj)
        return pred, EH, cuts, (thr, s2)
    return pred, EH, cuts, (thr, hy) if hyst else thr


STAGE2 = ()


# ---------------------------------------------------------------- stage 2: decide merged events

GFEATS = ["log_n", "log_size", "t_span", "y_span", "x_span", "max_sp", "max_wv", "max_pf", "mean_sp", "mean_wv",
          "mean_pf", "max_log_peak", "mean_log_peak", "max_dur", "max_ex", "max_fdhm", "max_fwhm_x", "max_site_all",
          "max_speed", "max_r2", "max_xext", "max_prop_dur"]


def group_table(e, pred, R, c):
    """Merged class-c events under pred: features, label (1 = matches a labelled class-c event with
    IoMin >= 0.5, 0 = not, -1 = mostly on undefined regions), event index per member, member ids."""
    mem = np.nonzero(pred == c)[0] + 1
    ng, lab = ev.class_groups(e, pred, c, mem)
    if ng == 0:
        return np.zeros((0, len(GFEATS)), np.float32), np.zeros(0, int), lab, mem
    b = mem - 1
    F, fi = e["foot"], {k: i for i, k in enumerate(ev.FOOT)}
    pp = e["prop"]
    n = np.bincount(lab, minlength=ng)

    def agg(v, how):
        if how == "mean":
            return np.bincount(lab, v, minlength=ng) / n
        o = np.full(ng, -np.inf if how == "max" else np.inf)
        (np.maximum if how == "max" else np.minimum).at(o, lab, v)
        return o
    pk = e["peaks"][b].astype(float)
    span = [agg(pk[:, d] + 0.5 * F[b, fi[w]], "max") - agg(pk[:, d] - 0.5 * F[b, fi[w]], "min")
            for d, w in ((0, "dur"), (1, "ey"), (2, "ex"))]
    size = np.bincount(lab, e["size"][mem], minlength=ng)
    X = np.c_[np.log(n), np.log1p(size), *span,
              agg(R[b, 1], "max"), agg(R[b, 2], "max"), agg(R[b, 3], "max"),
              agg(R[b, 1], "mean"), agg(R[b, 2], "mean"), agg(R[b, 3], "mean"),
              agg(F[b, fi["log_peak"]], "max"), agg(F[b, fi["log_peak"]], "mean"), agg(F[b, fi["dur"]], "max"),
              agg(F[b, fi["ex"]], "max"), agg(F[b, fi["fdhm"]], "max"), agg(F[b, fi["fwhm_x"]], "max"),
              agg(F[b, fi["site_all"]], "max"), agg(pp[b, 1], "max"), agg(pp[b, 2], "max"), agg(pp[b, 5], "max"),
              agg(pp[b, 4], "max")].astype(np.float32)
    # labels: Dotti et al.'s IoMin of each merged event against each labelled event
    gid = np.full(len(pred) + 1, -1)
    gid[mem] = lab
    k = gid[e["pb"]] >= 0
    key = gid[e["pb"][k]].astype(np.int64) * (len(e["gsize"]) + 1) + e["pg"][k]
    u, inv = np.unique(key, return_inverse=True)
    inter = np.bincount(inv, e["pn"][k])
    ug, ugt = u // (len(e["gsize"]) + 1), u % (len(e["gsize"]) + 1)
    io = inter / np.minimum(size[ug], e["gsize"][ugt])
    y = np.zeros(ng, int)
    y[ug[(io >= 0.5) & (e["gcls"][ugt] == c)]] = 1
    ign = np.bincount(lab, e["ign"][mem], minlength=ng)
    y[(y == 0) & (ign >= 0.5 * size)] = -1
    return X, y, lab, mem


def stage2(ET, RT, predT, EH, RH, predH, c, obj, seed=0):
    """Keep or drop each merged class-c event by a boosted model on event features, trained on the
    training movies (inner 3 folds give their out-of-fold event scores), the cut chosen there for obj."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    T, H = list(ET), list(EH)
    gt = {s: group_table(ET[s], predT[s], RT[s], c) for s in T}
    gh = {s: group_table(EH[s], predH[s], RH[s], c) for s in H}

    def fit(ids):
        X = np.concatenate([gt[s][0] for s in ids])
        y = np.concatenate([gt[s][1] for s in ids])
        k = y >= 0
        if len(np.unique(y[k])) < 2:
            return None
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=7, l2_regularization=1.0,
                                              class_weight="balanced", random_state=seed).fit(X[k], y[k])
    sp = inner_split(T)
    qT = {}
    for j in range(3):
        m = fit([s for s in T if sp[s] != j])
        for s in T:
            if sp[s] == j:
                qT[s] = m.predict_proba(gt[s][0])[:, 1] if (m is not None and len(gt[s][0])) else np.ones(len(gt[s][0]))
    m = fit(T)
    qH = {s: (m.predict_proba(gh[s][0])[:, 1] if (m is not None and len(gh[s][0])) else np.ones(len(gh[s][0]))) for s in H}

    def apply(pred, g, qq, cut):
        out = {}
        for s in pred:
            p = pred[s].copy()
            X, y, lab, mem = g[s]
            if len(X):
                drop = qq[s][lab] < cut
                p[mem[drop] - 1] = 0
            out[s] = p
        return out
    best = (ev.f1_table(ET, predT, (c,))[ev.CLASSES[c]][obj], 0.0)
    for cut in np.round(np.arange(0.05, 0.96, 0.05), 2):
        f = ev.f1_table(ET, apply(predT, gt, qT, cut), (c,))[ev.CLASSES[c]][obj]
        if f > best[0] + 1e-9:
            best = (f, float(cut))
    return apply(predT, gt, qT, best[1]), apply(predH, gh, qH, best[1]), best[1]


def _refine(E, R, cuts):
    """One more coordinate pass starting from the given cuts."""
    cuts = list(cuts)
    for ci in range(3):
        best = (-1, cuts[ci])
        for g in GRID:
            cc = list(cuts)
            cc[ci] = g
            f = ev.f1_table(E, {s: ev.assign(R[s], cc) for s in E}, (ci + 1,))[ev.CLASSES[ci + 1]][ev.OBJ]
            if f > best[0] + 1e-9:
                best = (f, g)
        cuts[ci] = best[1]
    return cuts


def load_merge(k):
    z = np.load(CV / "merge" / f"fold{k}.npz")
    q = {"T": {2: {}, 3: {}}, "H": {2: {}, 3: {}}}
    for f in z.files:
        part, c, s = f[0], int(f[1]), f[3:]
        q[part][c][s] = z[f]
    return q


def hybrid_fold(E, names, k, obj):
    """Best part per class: for each class, the method whose inner out-of-fold score (cuts chosen on the
    same scores) is highest; the hybrid takes that method's rank column for the class."""
    RT, RH, pick = {}, {}, []
    loaded = {nm: load_fold(nm, k) for nm in names}
    ev.OBJ = obj
    per = {}
    for nm, (rt, rh) in loaded.items():
        T = list(rt)
        cuts = ev.search_cuts({s: E[s] for s in T}, rt, GRID, passes=2)
        r = ev.f1_table({s: E[s] for s in T}, {s: ev.assign(rt[s], cuts) for s in T})
        per[nm] = [r[ev.CLASSES[c]][obj] for c in (1, 2, 3)]
    for ci in range(3):
        pick.append(max(names, key=lambda nm: per[nm][ci]))
    T = list(loaded[names[0]][0])
    H = list(loaded[names[0]][1])
    for s in T:
        RT[s] = np.c_[np.zeros(len(E[s]["foot"])), *[loaded[pick[ci]][0][s][:, ci + 1] for ci in range(3)]]
    for s in H:
        RH[s] = np.c_[np.zeros(len(E[s]["foot"])), *[loaded[pick[ci]][1][s][:, ci + 1] for ci in range(3)]]
    return RT, RH, pick, per


def FOLDS(a):
    return ["final"] if getattr(a, "final", False) else list(range(K))


def cmd_score(a):
    global BY, GRID, HGRID, STAGE2
    BY = a.by
    STAGE2 = tuple(a.stage2)
    if BY == "prob":
        GRID, HGRID = PGRID, np.round(np.arange(0.05, 0.9, 0.05), 2)
    E = load_all()
    rows, allc = [], []
    jobs = [(nm, None) for nm in a.methods] + ([("hybrid", a.hybrid)] if a.hybrid else [])
    for nm, parts in jobs:
        for mg in ([True] if a.only_merge else [False, True] if a.merge else [False]):
            tag = nm + ("+merge" if mg else "") + ("+hyst" if mg and a.hyst else "") + ("" if BY == "rank" else f"[{BY}]") + (f"+s2{''.join(map(str, STAGE2))}" if mg and STAGE2 else "")
            if a.hybrid and nm == "hybrid":
                tag = "hybrid(" + ",".join(parts) + ")" + ("+merge" if mg else "")
            preds, EH_all, info = {}, {}, []
            for k in FOLDS(a):
                if nm == "hybrid":
                    RT, RH, pick, per = hybrid_fold(E, parts, k, a.obj)
                else:
                    RT, RH = load_fold(nm, k)
                    pick = None
                q = load_merge(k) if mg else None
                pred, EH, cuts, thr = choose_and_apply(E, RT, RH, q, a.obj, hyst=a.hyst and mg)
                preds.update(pred)
                EH_all.update(EH)
                info.append(dict(fold=k, cuts=cuts, thr=thr, pick=pick))
            if a.final:
                tag = "final_" + tag
                out = OUT / "masks" / ("r5_" + "".join(ch if ch.isalnum() or ch in "_-+" else "_" for ch in tag))
                ev.write_masks_pred(EH_all, preds, out)
            c = counts(EH_all, preds)
            c["method"] = tag
            allc.append(c)
            res = f1s(c)
            rt = f1s(c[c.sid.isin(TEST)])
            rows.append(dict(method=tag, obj=a.obj,
                             **{f"cv_{k}_{cl}": res.loc[cl, k] for k in ("f1", "f1_one") for cl in ("sparks", "waves", "puffs")},
                             **{f"test9_{k}_{cl}": rt.loc[cl, k] for k in ("f1", "f1_one") for cl in ("sparks", "waves", "puffs")}))
            r = rows[-1]
            print(f"{tag:40s} CV paper {r['cv_f1_sparks']:.3f}/{r['cv_f1_waves']:.3f}/{r['cv_f1_puffs']:.3f} "
                  f"one-to-one {r['cv_f1_one_sparks']:.3f}/{r['cv_f1_one_waves']:.3f}/{r['cv_f1_one_puffs']:.3f} | "
                  f"test9 one {r['test9_f1_one_sparks']:.3f}/{r['test9_f1_one_waves']:.3f}/{r['test9_f1_one_puffs']:.3f}  "
                  f"{[(np.round(i['cuts'], 2).tolist(), i['thr'], i['pick']) for i in info]}", flush=True)
            json.dump(info, open(CV / f"info_{tag}_{a.obj}.json", "w"))
    df = pd.DataFrame(rows)
    f = CV / "cv_scores.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    if len(old):
        old = old[~((old.method.isin(df.method)) & (old.obj == a.obj))]
    pd.concat([old, df]).to_csv(f, index=False)
    cc = pd.concat(allc)
    fc = CV / "cv_counts.csv"
    old = pd.read_csv(fc, dtype={"sid": str}) if fc.exists() else pd.DataFrame()
    if len(old):
        old = old[~old.method.isin(cc.method)]
    pd.concat([old, cc]).to_csv(fc, index=False)


def cmd_boot(a):
    """Paired bootstrap over the 43 movies: CV F1 difference between methods, per class and rule
    (pairs: A,B as 'A|B')."""
    c = pd.read_csv(CV / "cv_counts.csv", dtype={"sid": str})
    c["sid"] = c.sid.str.zfill(2)
    sids = sorted(c.sid.unique())
    cls = ["sparks", "waves", "puffs"]
    cols = ["tot_preds", "tp_preds", "ignored", "tot_ys", "tp_ys", "tp_one"]

    def arr(m):
        d = c[c.method == m].set_index(["sid", "cls"])[cols]
        return np.stack([[d.loc[(s, k)].values for k in cls] for s in sids]).astype(float)  # (movies, 3, 6)

    def f1(x):  # x (..., 3, 6) summed over movies
        n = np.maximum(x[..., 0] - x[..., 2], 1)
        p, r = x[..., 1] / n, x[..., 4] / np.maximum(x[..., 3], 1)
        po, ro = x[..., 5] / n, x[..., 5] / np.maximum(x[..., 3], 1)
        return 2 * p * r / np.maximum(p + r, 1e-9), 2 * po * ro / np.maximum(po + ro, 1e-9)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(sids), (a.n, len(sids)))
    lines = []
    for pair in a.methods:
        A, B = (arr(m) for m in pair.split("|"))
        for rule, j in (("paper", 0), ("one-to-one", 1)):
            fa, fb = f1(A.sum(0))[j], f1(B.sum(0))[j]
            ba, bb = f1(A[idx].sum(1))[j], f1(B[idx].sum(1))[j]
            d = ba - bb
            lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
            da = ba.mean(1) - bb.mean(1)
            alo, ahi = np.percentile(da, [2.5, 97.5])
            txt = "  ".join(f"{k} {fa[i] - fb[i]:+.3f} ({lo[i]:+.2f} to {hi[i]:+.2f})" for i, k in enumerate(cls))
            lines.append(f"{pair:75s} {rule:10s} {txt}  average {fa.mean() - fb.mean():+.3f} ({alo:+.2f} to {ahi:+.2f})")
            print(lines[-1], flush=True)
    with open(CV / "bootstrap_cv43.txt", "a") as f:
        f.write("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["fit", "merge", "score", "boot"])
    p.add_argument("--method", nargs="*", default=[])
    p.add_argument("--methods", nargs="*", default=[])
    p.add_argument("--hybrid", nargs="*")
    p.add_argument("--merge", action="store_true")
    p.add_argument("--hyst", action="store_true", help="with --merge: grow waves and puffs by hysteresis over learned merges")
    p.add_argument("--only-merge", action="store_true", help="score only the merged variants")
    p.add_argument("--obj", default="f1_one", choices=["f1", "f1_one"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--by", default="rank", choices=["rank", "prob"])
    p.add_argument("--stage2", nargs="*", type=int, default=[], help="with --merge: decide merged events of these classes (2, 3)")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--final", action="store_true", help="fit on the 34 non-test movies, score the 9 test movies, write masks")
    p.add_argument("--n", type=int, default=2000)
    a = p.parse_args()
    {"fit": cmd_fit, "merge": cmd_merge, "score": cmd_score, "boot": cmd_boot}[a.cmd](a)


if __name__ == "__main__":
    main()
