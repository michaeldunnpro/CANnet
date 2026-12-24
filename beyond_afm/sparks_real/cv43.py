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
    "gb_fccpk": dict(model="gb", feats="foot+cnn+ctx+prop+coarse"),
    "gb_fpk": dict(model="gb", feats="foot+prop+coarse"),
    "gb_fccps": dict(model="gb", feats="foot+cnn+ctx+prop+site"),
    "gb_fccpks": dict(model="gb", feats="foot+cnn+ctx+prop+coarse+site"),
    "gb_fps": dict(model="gb", feats="foot+prop+site"),
    "gb_fccps_cl": dict(model="gb", feats="foot+cnn+ctx+prop+site", clean="gb_fccp"),
    "gb_fccpsm": dict(model="gb", feats="foot+cnn+ctx+prop+site+mov"),
    "gb_fccpsr": dict(model="gb", feats="foot+cnn+ctx+prop+site", stack="rk"),
    "gb_fpsr": dict(model="gb", feats="foot+prop+site", stack="rk"),
    "gb_fccpsmr": dict(model="gb", feats="foot+cnn+ctx+prop+site+mov", stack="rk"),
    # round 7: synthetic waves (synthwaves.py) and one-versus-rest deciders with a feature set per class
    "gb_fccp_syn": dict(model="gb", feats="foot+cnn+ctx+prop", synth=True),
    "gb_fccpsm_syn": dict(model="gb", feats="foot+cnn+ctx+prop+site+mov", synth=True),
    "ovr_a": dict(model="ovr", feats={1: "foot+cnn+ctx+prop+coarse+site", 2: "foot+cnn+ctx+prop",
                                      3: "foot+cnn+ctx+prop+site+mov"}),
    "ovr_as": dict(model="ovr", feats={1: "foot+cnn+ctx+prop+coarse+site", 2: "foot+cnn+ctx+prop",
                                       3: "foot+cnn+ctx+prop+site+mov"}, synth=(2,)),
    "ovr_bs": dict(model="ovr", feats={1: "foot+cnn+ctx+prop+coarse+site", 2: "foot+prop",
                                       3: "foot+cnn+ctx+prop+site+mov"}, synth=(2,)),
    # beyond_afm/physics: release movie (rel), simulated-event fits (sim), release net and its physics-free twin
    "ph_rel": dict(model="gb", feats="foot+cnn+ctx+prop+rel"),
    "ph_sim": dict(model="gb", feats="foot+cnn+ctx+prop+sim"),
    "ph_relsim": dict(model="gb", feats="foot+cnn+ctx+prop+rel+sim"),
    "ph_net": dict(model="gb", feats="foot+cnn+ctx+prop+phys"),
    "ph_plain": dict(model="gb", feats="foot+cnn+ctx+prop+plain"),
    "ph_all": dict(model="gb", feats="foot+cnn+ctx+prop+rel+sim+phys"),
    "ph_foot": dict(model="gb", feats="foot+prop"),
    "ph_footrs": dict(model="gb", feats="foot+prop+rel+sim"),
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


def synth_ids():
    """Movies with synthetic waves (synthwaves.py), named <source>w; they train where their source does."""
    return sorted(p.stem for p in ev.EV.glob("*w.npz") if (ev.EV / f"{p.stem}_site.npy").exists())


def with_synth(train):
    return list(train) + [w for w in synth_ids() if w[:-1] in train]


def load_all(rk=False, synth=False):
    ev.VIEW.update(mask="core", merge="wnear")
    ev.RK_LOAD = rk
    if synth:
        E = {s: ev.load_ev(s) for s in ALL + synth_ids()}
        return E
    return {s: ev.load_ev(s) for s in ALL}


def mark_scores(e, src):
    A = e["cnn"][0][:, :3] if src == "cnn" else ev.set_aggregates(e, src)[:, :3]
    P = np.zeros((len(A), 4), np.float32)
    P[:, 1:] = A
    P[:, 0] = 1 - A.max(1)
    return P


def suspects(P, L):
    """Confident learning (Northcutt et al. 2021): a candidate whose given label is i but whose
    out-of-fold probability of another class j reaches that class's mean self-confidence (and is the
    highest such) is a likely label error. -> bool mask."""
    k = L >= 0
    t = np.array([P[k & (L == j), j].mean() if (k & (L == j)).any() else 1.0 for j in range(P.shape[1])])
    above = P >= t[None]
    j = np.argmax(np.where(above, P, -1), 1)
    return k & above.any(1) & (j != L)


def rk_stack(E, train, targets):
    """Stacked MiniRocket scores: a ridge classifier on the trace-shape features (Dempster et al. 2021),
    out of fold (3 inner folds) for the training movies and fit on all of them for the targets, so the
    boosted model never sees a score made with its own labels."""
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def fit(tr, te):
        X = np.concatenate([E[s]["rk"] for s in tr]).astype(np.float32)
        y = np.concatenate([ev.train_labels(E[s], "plain") for s in tr])
        mod = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(0, 4, 9), class_weight="balanced"))
        mod.fit(X[y >= 0], y[y >= 0])
        return {s: mod.decision_function(E[s]["rk"].astype(np.float32)).astype(np.float32) for s in te}
    out = fit(train, targets)
    sp = inner_split(train)
    for j in range(3):
        out.update(fit([s for s in train if sp[s] != j], [s for s in train if sp[s] == j]))
    return out


def labels_of(E, s, drop=None):
    """Training labels of movie s: likely label errors (drop) and, in a synthetic movie, every basin away
    from its synthetic waves (a repeat of the source movie) are left out (-1)."""
    y = ev.train_labels(E[s], "plain")
    if drop is not None and s in drop:
        y = np.where(drop[s], -1, y)
    if "syn_keep" in E[s]:
        y = np.where(E[s]["syn_keep"], y, -1)
    return y


def fit_ovr(m, E, train, targets, seed=0):
    """One versus rest: a boosted binary model per class, each on its own feature set; the synthetic
    movies join only the classes in m['synth'] (waves). P[:, 0] = 1 - the largest class probability."""
    P = {s: np.zeros((len(E[s]["label"]), 4), np.float32) for s in targets}
    for cl, fk in m["feats"].items():
        tr = with_synth(train) if cl in m.get("synth", ()) else list(train)
        X = np.concatenate([ev.features(E[s], fk) for s in tr])
        y = np.concatenate([labels_of(E, s) for s in tr])
        k = y >= 0
        mod = ev.make_model("gb", seed).fit(X[k], (y[k] == cl).astype(int))
        for s in targets:
            P[s][:, cl] = mod.predict_proba(ev.features(E[s], fk))[:, 1]
    for s in targets:
        P[s][:, 0] = 1 - P[s][:, 1:].max(1)
    return P


def fit_predict(m, E, train, targets, seed=0, drop=None):
    if m["model"] == "mark":
        return {s: mark_scores(E[s], m["src"]) for s in targets}
    if m["model"] == "ovr":
        return fit_ovr(m, E, train, targets, seed)
    if m.get("synth"):
        train = with_synth(train)
    if m.get("stack") == "rk":
        ST = rk_stack(E, train, targets)
        X = np.concatenate([np.hstack([ev.features(E[s], m["feats"]), ST[s]]) for s in train])
        y = np.concatenate([ev.train_labels(E[s], "plain") for s in train])
        X, y = X[y >= 0], y[y >= 0]
        mod = ev.make_model(m["model"], seed).fit(X, y)
        return {s: mod.predict_proba(np.hstack([ev.features(E[s], m["feats"]), ST[s]])).astype(np.float32) for s in targets}
    X = np.concatenate([ev.features(E[s], m["feats"]) for s in train])
    y = np.concatenate([labels_of(E, s, drop) for s in train])
    X, y = X[y >= 0], y[y >= 0]
    mod = ev.make_model(m["model"], seed).fit(X, y)
    return {s: mod.predict_proba(ev.features(E[s], m["feats"])).astype(np.float32) for s in targets}


def inner_split(T):
    return {s: i % 3 for i, s in enumerate(sorted(T))}


def fit_fold(args):
    name, k, seed = args
    m = METHODS[name.split("@")[0]]
    E = load_all(rk=m.get("stack") == "rk", synth=bool(m.get("synth")))
    T, H = split(k)
    out = {}
    t0 = time.time()
    drop = None
    if m.get("clean"):  # leave out likely label errors, judged by the base method's inner out-of-fold scores
        z = np.load(CV / m["clean"] / f"fold{k}.npz")
        P = np.concatenate([z[f"T_{s}"] for s in T])
        L = np.concatenate([E[s]["label"] for s in T])
        sus = suspects(P, L)
        drop, i = {}, 0
        for s in T:
            drop[s] = sus[i:i + len(E[s]["label"])]
            i += len(E[s]["label"])
    out.update({f"H_{s}": v for s, v in fit_predict(m, E, T, H, seed, drop).items()})
    sp = inner_split(T)
    for j in range(3):
        tr = [s for s in T if sp[s] != j]
        out.update({f"T_{s}": v for s, v in fit_predict(m, E, tr, [s for s in T if sp[s] == j], seed, drop).items()})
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

PAIR_COARSE = False  # add coarse-component features to the merge rule


def pair_x(e):
    X = e["pair_x"]
    if not PAIR_COARSE:
        return X
    a, b = e["pairs"][:, 0] - 1, e["pairs"][:, 1] - 1
    extra = []
    for k in range(len(ev.COARSE_LEVELS)):
        comp = e[f"coarse{k}"]
        same = (comp[a] == comp[b]) & (comp[a] > 0)
        C = np.vstack([np.zeros((1, len(ev.CFEATS)), np.float32), e[f"coarse{k}_x"]])
        sh = C[np.where(same, comp[a], 0)]
        extra += [same[:, None].astype(np.float32), sh[:, [0, 2, 3, 10, 12]]]  # t span, x span, log vol, R^2, basins
    return np.concatenate([X] + extra, 1)


def pair_data(e):
    y, gc = ev.pair_labels(e, e["pairs"])
    return pair_x(e), y, gc


def merge_model(seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                          class_weight="balanced", random_state=seed)


def fit_merge(E, train, targets, c):
    """Merge rule for class c (2 waves, 3 puffs): trained on pairs whose cores both sit on labelled events,
    at least one of class c; 1 = the same event. -> merge probability of every pair of the targets."""
    X, y = [], []
    for s in (with_synth(train) if MERGE_SYNTH and c == 2 else train):
        x, yy, gc = pair_data(E[s])
        k = (yy >= 0) & (gc == c)
        if "syn_keep" in E[s]:  # synthetic movie: only pairs near its synthetic waves
            kk = E[s]["syn_keep"]
            k &= kk[E[s]["pairs"][:, 0] - 1] & kk[E[s]["pairs"][:, 1] - 1]
        X.append(x[k])
        y.append(yy[k])
    X, y = np.concatenate(X), np.concatenate(y)
    if len(np.unique(y)) < 2:
        return {s: np.zeros(len(E[s]["pairs"]), np.float32) for s in targets}
    mod = merge_model().fit(X, y)
    return {s: mod.predict_proba(pair_x(E[s]))[:, 1].astype(np.float32) for s in targets}


MERGE_SYNTH = False


def merge_fold(k):
    E = load_all(synth=MERGE_SYNTH)
    T, H = split(k)
    sp = inner_split(T)
    out = {}
    for c in (2, 3):
        out.update({f"H{c}_{s}": v for s, v in fit_merge(E, T, H, c).items()})
        for j in range(3):
            tr = [s for s in T if sp[s] != j]
            out.update({f"T{c}_{s}": v for s, v in fit_merge(E, tr, [s for s in T if sp[s] == j], c).items()})
    (CV / MERGE_DIR).mkdir(parents=True, exist_ok=True)
    np.savez(CV / MERGE_DIR / f"fold{k}.npz", **out)
    return k


def cmd_merge(a):
    global PAIR_COARSE, MERGE_DIR, MERGE_SYNTH
    PAIR_COARSE, MERGE_DIR, MERGE_SYNTH = a.pair_coarse, a.merge_dir, a.merge_synth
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


def em_priors(P, base, iters=30, shrink=0.0):
    """Per-movie label-shift correction (Saerens, Latinne and Decaestecker 2002): EM re-estimates the
    movie's class shares from its own candidates' probabilities and re-weights them,
    p'(c|x) ~ p(c|x) pi_c / base_c. shrink pulls the movie's shares toward base (in candidates)."""
    pi = base.copy()
    for _ in range(iters):
        Q = P * (pi / base)[None]
        Q /= Q.sum(1, keepdims=True)
        pi = (Q.sum(0) + shrink * base) / (len(P) + shrink)
    return Q.astype(np.float32)


def load_fold(name, k):
    """Out-of-fold (T) and held-out (H) scores of a method; 'avg:a,b,c' averages the probabilities of
    several fits (e.g. seeds); 'em<n>:...' re-weights each movie's probabilities to its EM-estimated class
    shares (shrunk toward the training shares by n candidates)."""
    if name.startswith("em"):
        head, rest = name.split(":", 1)
        T, H = load_fold(rest, k)
        shrink = float(head[2:] or 0)
        base = np.concatenate(list(T.values())).mean(0)
        return ({s: em_priors(v, base, shrink=shrink) for s, v in T.items()},
                {s: em_priors(v, base, shrink=shrink) for s, v in H.items()})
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


CUTRULE = "plain"  # plain: best cut on the training movies; smooth: best on a smoothed F1-vs-cut curve;
# bag: median of the best cuts over bootstrap resamples of the training movies
KEYS = ("tot_preds", "tp_preds", "ignored", "tot_ys", "tp_ys", "tp_one")


def _f1(S, obj):
    n = np.maximum(S[..., 0] - S[..., 2], 1)
    if obj == "f1_one":
        p, r = S[..., 5] / n, S[..., 5] / np.maximum(S[..., 3], 1)
    else:
        p, r = S[..., 1] / n, S[..., 4] / np.maximum(S[..., 3], 1)
    return 2 * p * r / np.maximum(p + r, 1e-9)


def cut_search(E, P, grid, passes=2, cuts=None, B=40, win=2):
    """Coordinate ascent over the three class cuts, with the rule in CUTRULE."""
    movies = list(E)
    cuts = list(cuts) if cuts is not None else [grid[len(grid) // 2]] * 3
    rng = np.random.default_rng(0)
    W = rng.multinomial(len(movies), np.ones(len(movies)) / len(movies), size=B).astype(float)
    for _ in range(passes):
        for ci in range(3):
            c = ci + 1
            C = np.zeros((len(grid), len(movies), len(KEYS)))
            for gi, g in enumerate(grid):
                cc = list(cuts)
                cc[ci] = g
                for mi, s in enumerate(movies):
                    r = ev.score_movie(E[s], ev.assign(P[s], cc), (c,))[c]
                    C[gi, mi] = [r[k] for k in KEYS]
            if CUTRULE == "bag":
                F = _f1(np.einsum("bm,gmk->bgk", W, C), ev.OBJ)  # (B, G)
                cuts[ci] = grid[int(np.median(np.argmax(F, 1)))]
            else:
                F = _f1(C.sum(1), ev.OBJ)
                if CUTRULE == "smooth":
                    F = np.convolve(np.pad(F, win, mode="edge"), np.ones(2 * win + 1) / (2 * win + 1), mode="valid")
                cuts[ci] = grid[int(np.argmax(F))]
    return cuts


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
    global LAST_GAMMA
    LAST_GAMMA = None
    if POOL is not None:  # cuts and merge thresholds pooled over the CV folds (median), not chosen again
        cuts, thr, gam = POOL
        if q is not None:
            EH = with_merges(EH, q["H"], thr)
        if PUFFSHIFT:
            d = puff_offsets(E, T, H)
            RH = {s: shift(RH[s], d[s], gam) for s in H}
            LAST_GAMMA = gam
        return {s: ev.assign(RH[s], cuts) for s in H}, EH, cuts, thr
    thr = (None, None)
    if q is not None:
        thr = (0.5, 0.5)
        ET = with_merges(ET, q["T"], thr)
    cuts = cut_search(ET, RT, GRID, passes=2)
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
        cuts = cut_search(ET, RT, GRID, passes=1, cuts=cuts)
        EH = with_merges(EH, q["H"], thr)
    if PUFFSHIFT:
        d = puff_offsets(E, T, H)
        gam, pc = choose_gamma(ET, RT, d, cuts, obj)
        cuts = [cuts[0], cuts[1], pc]
        RH = {s: shift(RH[s], d[s], gam) for s in H}
        LAST_GAMMA = gam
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
POOL = None
PUFFSHIFT = False
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
LAST_GAMMA = None


def puff_offsets(E, T, H):
    """A learned per-movie puff cut: the log-odds of each movie's puff share among its labelled local
    events (puffs against sparks), predicted by ridge regression from the movie summary
    (events.movie_summary); leave-one-movie-out for the training movies, fit on all of them for the
    held-out ones; minus the training movies' mean. A movie predicted puff-rich gets its puff
    probabilities scaled up by exp(gamma * offset)."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def share(s):
        g = E[s]["gcls"][1:][E[s]["gsize"][1:] > 0]
        return np.log((np.sum(g == 3) + 1) / (np.sum(g == 1) + 1))
    XT = np.stack([ev.movie_summary(E[s]) for s in T])
    yT = np.array([share(s) for s in T])

    def mk():
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    pred = {}
    for i, s in enumerate(T):
        k = np.arange(len(T)) != i
        pred[s] = float(mk().fit(XT[k], yT[k]).predict(XT[[i]])[0])
    full = mk().fit(XT, yT)
    for s in H:
        pred[s] = float(full.predict(ev.movie_summary(E[s])[None])[0])
    mu = np.mean([pred[s] for s in T])
    return {s: pred[s] - mu for s in pred}


def shift(P, d, g):
    Q = P.copy()
    Q[:, 3] = P[:, 3] * np.exp(g * d)
    return Q


def choose_gamma(ET, RT, d, cuts, obj):
    """gamma and a refined puff cut, chosen on the training movies' out-of-fold scores."""
    best = (-1.0, 0.0, cuts[2])
    for g in GAMMAS:
        S = {s: shift(RT[s], d[s], g) for s in RT}
        for pc in GRID:
            cc = [cuts[0], cuts[1], pc]
            f = ev.f1_table(ET, {s: ev.assign(S[s], cc) for s in RT}, (3,))["puffs"][obj]
            if f > best[0] + 1e-9:
                best = (f, g, float(pc))
    return best[1], best[2]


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


MERGE_DIR = "merge"


def load_merge(k):
    z = np.load(CV / MERGE_DIR / f"fold{k}.npz")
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
    global BY, GRID, HGRID, STAGE2, CUTRULE, MERGE_DIR, PUFFSHIFT
    MERGE_DIR = a.merge_dir
    PUFFSHIFT = a.puff_shift
    BY = a.by
    CUTRULE = a.cutrule
    STAGE2 = tuple(a.stage2)
    if BY == "prob":
        GRID, HGRID = PGRID, np.round(np.arange(0.05, 0.9, 0.05), 2)
    E = load_all()
    rows, allc = [], []
    jobs = [(nm, None) for nm in a.methods] + ([("hybrid", a.hybrid)] if a.hybrid else [])
    for nm, parts in jobs:
        for mg in ([True] if a.only_merge else [False, True] if a.merge else [False]):
            tag = nm + ("+merge" if mg else "") + ("+hyst" if mg and a.hyst else "") + ("" if BY == "rank" else f"[{BY}]") + (f"+s2{''.join(map(str, STAGE2))}" if mg and STAGE2 else "") + ("" if CUTRULE == "plain" else f"<{CUTRULE}>") + ("" if MERGE_DIR == "merge" or not mg else f"<{MERGE_DIR}>") + ("{pshift}" if PUFFSHIFT else "")
            if a.hybrid and nm == "hybrid":
                tag = "hybrid(" + ",".join(parts) + ")" + ("+merge" if mg else "")
            preds, EH_all, info = {}, {}, []
            global POOL
            POOL = None
            if CUTRULE == "pool":  # the final model takes the median of the CV folds' cuts and thresholds
                src = tag.replace("<pool>", "" if a.pool_from == "plain" else f"<{a.pool_from}>")
                fi = json.load(open(CV / f"info_{src}_{a.obj}.json"))
                pc = [float(np.median([f["cuts"][i] for f in fi])) for i in range(3)]
                pt = tuple(float(np.median([f["thr"][i] for f in fi])) for i in range(2)) if mg else (None, None)
                pg = float(np.median([f.get("gamma") or 0.0 for f in fi]))
                POOL = (pc, pt, pg)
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
                info.append(dict(fold=k, cuts=[float(x) for x in cuts], thr=thr, pick=pick, gamma=LAST_GAMMA))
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
    p.add_argument("--cutrule", default="plain", choices=["plain", "smooth", "bag", "pool"],
                   help="pool (with --final): the median of the CV folds' cuts under --pool-from")
    p.add_argument("--pool-from", default="bag", choices=["plain", "smooth", "bag"])
    p.add_argument("--pair-coarse", action="store_true", help="merge: add coarse-component pair features")
    p.add_argument("--merge-synth", action="store_true", help="merge: wave merges also learn from the synthetic waves")
    p.add_argument("--puff-shift", action="store_true", help="score: learned per-movie puff cut from the movie summary")
    p.add_argument("--merge-dir", default="merge")
    p.add_argument("--stage2", nargs="*", type=int, default=[], help="with --merge: decide merged events of these classes (2, 3)")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--final", action="store_true", help="fit on the 34 non-test movies, score the 9 test movies, write masks")
    p.add_argument("--n", type=int, default=2000)
    a = p.parse_args()
    {"fit": cmd_fit, "merge": cmd_merge, "score": cmd_score, "boot": cmd_boot}[a.cmd](a)


if __name__ == "__main__":
    main()
