"""Sparks with missing labels (README): first looks with more context or with likely missing labels left out,
a second look over the first one's scores, averages, and the two separate scores.

Every method leaves cv43/<name>/fold<k>.npz, the format of cv43.py: T_<movie> scores of the training movies from
3 inner folds, H_<movie> scores of the held-out movies.

    python labels.py arrow  [--jobs 4]                        # nested forwards/backwards scores -> lb_arrow
    python labels.py fit    --method lb_ctx lb_drop ... [--seed 1]
    python labels.py second --method lb_2 --base "avg:..." [--seed 1]
    python labels.py score  --methods "avg:a,b" ...           # -> labels_counts.csv, labels_info.csv
    python labels.py strict --methods NAME                    # what one cut for all movies costs
    python labels.py table  [--ref NAME]                      # both scores with intervals, automatic choice
All take --final (34 movies teach, the 9 test movies are held out).
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "sparks_real"), str(HERE.parent / "physics")]
import cv43  # noqa: E402
import events as ev  # noqa: E402
from common import OUT  # noqa: E402

BASE = "foot+cnn+ctx+prop"
FULL = BASE + "+coarse+site+mov+rel+sim+phys"
YARD = "avg:gb_fccp,gb_fccp@1,gb_fccp@2"
METHODS = {
    # idea 2: more context
    "lb_site": dict(feats=BASE + "+coarse+site"),
    "lb_mov": dict(feats=BASE + "+coarse+site+mov"),
    "lb_ctx": dict(feats=FULL),
    # idea 1: likely missing labels left out of the "nothing" class (drop) or counted less (soft)
    "lb_drop": dict(feats=BASE, miss="drop"),
    "lb_soft": dict(feats=BASE, miss="soft"),
    "lb_ctxdrop": dict(feats=FULL, miss="drop"),
    # idea 4: another kind of model
    "lb_et": dict(feats=FULL, model="et"),
    "lb_etdrop": dict(feats=FULL, model="et", miss="drop"),
    # added after the first results: where in the recording a candidate lies
    "lb_etpos": dict(feats=FULL, model="et", pos=True),
}
MISS_CUT = 0.3  # a "nothing" candidate at or above this out-of-fold spark probability may be a missing label
SEPS = (15, 10)  # frames, pixels: no labelled event within this distance


def position(e):
    """Place in the recording: time, row and column as shares of the movie, and frames and pixels to its edges."""
    p = e["peaks"].astype(np.float32)
    n = np.array(np.load(OUT / "z" / f"{e['sid']}.npy", mmap_mode="r").shape, np.float32)
    return np.concatenate([p / n, np.minimum(p, n - 1 - p), np.broadcast_to(n, p.shape)], 1)


def alone(e):
    """'Nothing' candidates with no labelled event near them."""
    p, l = e["peaks"].astype(int), e["label"]
    q = p[l != 0]
    out = l == 0
    for i in np.nonzero(out)[0]:
        d = np.abs(q - p[i])
        out[i] = not np.any((d[:, 0] <= SEPS[0]) & (d[:, 1] <= SEPS[1]) & (d[:, 2] <= SEPS[1]))
    return out


def model(kind, seed):
    if kind == "et":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(500, min_samples_leaf=3, max_features=0.2, class_weight="balanced_subsample", random_state=seed, n_jobs=1)
    return ev.make_model("gb", seed)


def fit_score(XY, train, targets, X, kind="gb", seed=0):
    """XY: movie -> (labels, weights); X: movie -> features."""
    A = np.concatenate([X[s] for s in train])
    y = np.concatenate([XY[s][0] for s in train])
    w = np.concatenate([XY[s][1] for s in train])
    k = (y >= 0) & (w > 0)
    m = model(kind, seed)
    if kind == "gb" and np.any(w[k] != 1):  # class_weight="balanced" is computed before the weights
        m.fit(A[k], y[k], sample_weight=w[k])
    else:
        m.fit(A[k], y[k])
    return {s: m.predict_proba(X[s]).astype(np.float32) for s in targets}


def nested(k, XY, X, kind="gb", seed=0):
    """Held-out scores from all training movies; training scores from 3 inner folds."""
    T, H = cv43.split(k)
    sp = cv43.inner_split(T)
    out = {f"H_{s}": v for s, v in fit_score(XY, T, H, X, kind, seed).items()}
    for j in range(3):
        te = [s for s in T if sp[s] == j]
        out.update({f"T_{s}": v for s, v in fit_score(XY, [s for s in T if sp[s] != j], te, X, kind, seed).items()})
    return out


def save(name, k, out):
    (cv43.CV / name).mkdir(parents=True, exist_ok=True)
    np.savez(cv43.CV / name / f"fold{k}.npz", **out)


def plain(E):
    return {s: (ev.train_labels(E[s], "plain"), np.ones(len(E[s]["label"]))) for s in E}


def arrow_fold(k):
    """Spark score forwards minus backwards for the training movies, by models that saw neither the movie
    nor any held-out movie of fold k."""
    T, _ = cv43.split(k)
    sp = cv43.inner_split(T)
    X = {s: ev.features(E[s], "foot+prop+sim") for s in T}
    XY = {s: v for s, v in plain(E).items()}
    out = {}
    for j in range(3):
        tr = [s for s in T if sp[s] != j]
        m = model("gb", 0)
        y = np.concatenate([XY[s][0] for s in tr])
        m.fit(np.concatenate([X[s] for s in tr])[y >= 0], y[y >= 0])
        for s in T:
            if sp[s] == j:
                z = np.load(ev.EV / f"{s}_flip.npz")
                B = np.concatenate([z["foot"], z["prop"], z["sim"]], 1)
                out[f"T_{s}"] = np.c_[m.predict_proba(X[s])[:, 1], m.predict_proba(B)[:, 1]].astype(np.float32)
    save("lb_arrow", k, out)
    return "lb_arrow", k


def weights(k, how):
    """Labels and weights of the training movies with likely missing labels handled (idea 1)."""
    XY = plain(E)
    if how is None:
        return XY
    cv43.BY = "prob"
    P, _ = cv43.load_fold(YARD, k)
    z = np.load(cv43.CV / "lb_arrow" / f"fold{k}.npz")
    n = 0
    for s in P:
        y, w = XY[s]
        fb = z[f"T_{s}"]
        sus = alone(E[s]) & (P[s][:, 1] >= MISS_CUT) & (fb[:, 0] > fb[:, 1])
        n += sus.sum()
        XY[s] = (y, np.where(sus, 0.0 if how == "drop" else 1 - P[s][:, 1], w))
    print(f"fold {k}: {n} likely missing labels among the training movies", flush=True)
    return XY


def fit_one(job):
    name, k, seed = job
    t0 = time.time()
    m = METHODS[name]
    X = {s: np.nan_to_num(ev.features(E[s], m["feats"]), posinf=0, neginf=0) for s in E}
    if m.get("pos"):
        X = {s: np.concatenate([X[s], position(E[s])], 1) for s in E}
    save(name + (f"@{seed}" if seed else ""), k, nested(k, weights(k, m.get("miss")), X, m.get("model", "gb"), seed))
    return f"{name}@{seed} fold {k} ({time.time() - t0:.0f} s)"


def second_feats(e, P):
    """What a second look sees: the first scores of the candidate, its place in its movie, its neighbours in
    space and time, and how the whole movie scored."""
    p = e["peaks"].astype(float)
    n = len(p)
    L = np.log(np.clip(P, 1e-4, 1)) - np.log(np.clip(1 - P, 1e-4, 1))
    c = P[:, 1:]
    ev_ = 1 - P[:, 0]
    T, area = p[:, 0].max() + 1, (np.ptp(p[:, 1]) + 1) * (np.ptp(p[:, 2]) + 1)
    summ = [np.log1p(n), np.log1p(1e6 * n / (T * area))]
    for i in range(3):
        summ += [np.log1p((c[:, i] >= h).sum()) for h in (0.3, 0.7)] + [np.log1p(1e6 * c[:, i].sum() / (T * area))]
    top = np.sort(ev_)[::-1]
    summ += [np.mean(top[:10]), np.mean(top[:30]), top[min(n - 1, 50)]]
    good = ev_ >= 0.5
    share = c[good].mean(0) if good.any() else c[np.argsort(-ev_)[:5]].mean(0)
    pk = e["foot"][:, 0]
    ref = np.sort(pk[good]) if good.sum() >= 3 else np.sort(pk)
    rank = np.stack([(np.argsort(np.argsort(c[:, i])) + 1) / n for i in range(3)], 1)
    Y = []
    d = np.abs(p[:, None] - p[None])
    np.einsum("iij->ij", d)[:] = 1e9
    r = np.maximum(d[..., 1], d[..., 2])
    for dt, dr in ((3, 6), (8, 12), (20, 20), (1e8, 4), (1e8, 10), (2, 60)):
        m = (d[..., 0] <= dt) & (r <= dr)
        Y.append(np.where(m[..., None], c[None], 0).max(1))
        Y.append((m * ev_[None]).sum(1)[:, None])
    return np.concatenate([L, rank, np.broadcast_to(np.r_[summ, share], (n, len(summ) + 3)), pk[:, None] - np.median(ref),
                           (np.searchsorted(ref, pk) / len(ref))[:, None], *Y], 1).astype(np.float32)


def second_one(job):
    name, base, k, seed, miss = job
    t0 = time.time()
    cv43.BY = "prob"
    PT, PH = cv43.load_fold(base, k)
    P = {**PT, **PH}
    X = {s: np.nan_to_num(np.concatenate([second_feats(E[s], P[s]), ev.features(E[s], "foot+site+mov")], 1), posinf=0, neginf=0) for s in P}
    from sklearn.ensemble import HistGradientBoostingClassifier
    global model
    keep = model
    model = lambda kind, sd: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=7, l2_regularization=10.0,  # noqa: E731
                                                            max_features=0.3, class_weight="balanced", random_state=sd)
    save(name + (f"@{seed}" if seed else ""), k, nested(k, weights(k, miss), X, "gb", seed))
    model = keep
    return f"{name}@{seed} fold {k} ({time.time() - t0:.0f} s)"


def aside():
    """movie -> bool mask of the candidates on the round-14 list of likely unlabelled sparks."""
    d = pd.read_csv(OUT / "unlabelled_sparks_for_review.csv", dtype={"movie": str})
    out = {s: np.zeros(len(E[s]["label"]), bool) for s in E}
    n = 0
    for s, g in d.groupby("movie"):
        q = E[s]["peaks"].astype(int)
        for t, y, x in g[["frame", "row_px", "column_px"]].to_numpy(int):
            m = (q == (t, y, x)).all(1)
            n += m.sum()
            out[s] |= m
    assert n == len(d), (n, len(d))
    return out


def counts(EH, pred, excused):
    rows = []
    for nm in ("original", "aside"):
        for s in pred:
            e = EH[s]
            if nm == "aside":
                e = dict(e)
                e["ign"] = np.where(np.r_[False, excused[s]], e["size"], e["ign"])
            r = ev.score_movie(e, pred[s])
            for c in (1, 2, 3):
                rows.append(dict(score=nm, sid=s, cls=ev.CLASSES[c], **{q: r[c][q] for q in cv43.KEYS}))
    return pd.DataFrame(rows)


def score_one(job):
    name, k = job
    cv43.BY, cv43.CUTRULE, cv43.GRID, cv43.MERGE_DIR = "prob", "bag", cv43.PGRID, "merge"
    if k == "final":  # cuts and merge thresholds: medians over the 5 cross-validation folds, as in rounds 6 to 14
        I = pd.read_csv(OUT / "labels_info.csv")
        g = I[(I.method == name) & (I.fold != "final")]
        assert len(g) == 5
        cv43.POOL = ([float(g[c].median()) for c in ("c1", "c2", "c3")], (float(g.m2.median()), float(g.m3.median())), None)
    RT, RH = cv43.load_fold(name, k)
    pred, EH, cuts, thr = cv43.choose_and_apply(E, RT, RH, cv43.load_merge(k), "f1_one")
    tr = ev.f1_table({s: E[s] for s in RT}, {s: ev.assign(RT[s], cuts) for s in RT}, (1,))["sparks"]["f1_one"]
    d = counts(EH, pred, aside())
    d["method"], d["fold"] = name, k
    return d, dict(method=name, fold=k, c1=cuts[0], c2=cuts[1], c3=cuts[2], m2=thr[0], m3=thr[1], train_spark_f1=tr)


def replace(path, new, keys):
    if path.exists():
        old = pd.read_csv(path, dtype={"sid": str, "fold": str})
        new = new.astype({"fold": str})
        old = old[~old.set_index(keys).index.isin(new.set_index(keys).index)]
        new = pd.concat([old, new])
    new.to_csv(path, index=False)


def f1(S, rule="one"):
    n = np.maximum(S[..., 0] - S[..., 2], 1)
    p, r = (S[..., 5] / n, S[..., 5] / np.maximum(S[..., 3], 1)) if rule == "one" else (S[..., 1] / n, S[..., 4] / np.maximum(S[..., 3], 1))
    return 2 * p * r / np.maximum(p + r, 1e-9)


def auto(I, names):
    """Automatic choice: per fold, the method with the best spark score on the training movies."""
    g = I[I.method.isin(names) & (I.fold != "final")]
    return g.loc[g.groupby("fold").train_spark_f1.idxmax()].set_index("fold").method


def cmd_table(a):
    C = pd.read_csv(OUT / "labels_counts.csv", dtype={"sid": str, "fold": str})
    I = pd.read_csv(OUT / "labels_info.csv", dtype={"fold": str})
    C = C[(C.fold == "final") == a.final]
    names = a.methods or list(C.method.unique())
    if not a.final:
        ch = auto(I, names)
        print("automatic choice per fold:", dict(ch))
        C = pd.concat([C, pd.concat([C[(C.fold == f) & (C.method == m)] for f, m in ch.items()]).assign(method="AUTOMATIC")])
        names = names + ["AUTOMATIC"]
    ids = sorted(C.sid.unique())
    W = np.random.default_rng(0).multinomial(len(ids), np.ones(len(ids)) / len(ids), 10000).astype(float)
    A = lambda m, sc, c: C[(C.method == m) & (C.score == sc) & (C.cls == c)].set_index("sid").loc[ids, list(cv43.KEYS)].to_numpy(float)  # noqa: E731
    rows = []
    for m in names:
        row = dict(method=m)
        for sc in ("original", "aside"):
            for c in ("sparks", "waves", "puffs"):
                M, R = A(m, sc, c), A(a.ref, sc, c)
                row[f"{sc[:4]} {c}"] = round(float(f1(M.sum(0))), 3)
                if c == "sparks" or sc == "original":
                    d = f1(np.einsum("bm,mk->bk", W, M)) - f1(np.einsum("bm,mk->bk", W, R))
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    row[f"{sc[:4]} {c} diff"] = f"{f1(M.sum(0)) - f1(R.sum(0)):+.3f} [{lo:+.3f}, {hi:+.3f}]"
        M = A(m, "original", "sparks").sum(0)
        row.update(precision=round(M[5] / (M[0] - M[2]), 3), recall=round(M[5] / M[3], 3), dotti=round(float(f1(M, "dotti")), 3))
        rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / ("labels_table_test.csv" if a.final else "labels_table.csv"), index=False)
    for r in rows:
        print(f"{r['method']}\n   original sparks {r['orig sparks']} {r['orig sparks diff']} | P {r['precision']} R {r['recall']} | Dotti {r['dotti']}"
              f" | waves {r['orig waves']} {r['orig waves diff']} | puffs {r['orig puffs']} {r['orig puffs diff']} || set aside: sparks {r['asid sparks']} {r['asid sparks diff']}")


def strict_one(job):
    """How much the movies' different strictness costs: spark F1 with one cut for all movies of a fold, against the
    best cut of each movie, chosen on its own labels (a ceiling, not a method)."""
    name, k = job
    cv43.BY = "prob"
    _, RH = cv43.load_fold(name, k)
    I = pd.read_csv(OUT / "labels_info.csv", dtype={"fold": str})
    c = I[(I.method == name) & (I.fold == str(k))].iloc[0]
    rows = []
    for s, R in RH.items():
        for g in np.r_[c.c1, cv43.PGRID]:
            r = ev.score_movie(E[s], ev.assign(R, [g, c.c2, c.c3]), (1,))[1]
            rows.append(dict(sid=s, cut=g, common=g == c.c1, **{q: r[q] for q in cv43.KEYS}))
    return pd.DataFrame(rows), None


def cmd_strict(D):
    D = pd.concat(D)
    K = list(cv43.KEYS)
    D["f"] = f1(D[K].to_numpy(float))
    one, own = D[D.common].drop_duplicates("sid"), D.sort_values("f").groupby("sid").tail(1)
    print(f"one cut: {f1(one[K].sum().to_numpy(float)):.3f}; each movie's own best cut: {f1(own[K].sum().to_numpy(float)):.3f}; "
          f"own cuts from {own.cut.quantile(.1):.2f} to {own.cut.quantile(.9):.2f} (10th to 90th percentile)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["arrow", "fit", "second", "score", "strict", "table"])
    p.add_argument("--method", nargs="*", default=[])
    p.add_argument("--methods", nargs="*", default=[])
    p.add_argument("--base")
    p.add_argument("--miss", choices=["drop", "soft"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--final", action="store_true")
    p.add_argument("--ref", default=YARD)
    a = p.parse_args()
    if a.cmd == "table":
        return cmd_table(a)
    global E
    E = cv43.load_all()
    folds = ["final"] if a.final else list(range(cv43.K))
    fn, jobs = {"arrow": (arrow_fold, folds),
                "fit": (fit_one, [(m, k, a.seed) for m in a.method for k in folds]),
                "second": (second_one, [(m, a.base, k, a.seed, a.miss) for m in a.method for k in folds]),
                "strict": (strict_one, [(m, k) for m in a.methods for k in folds]),
                "score": (score_one, [(m, k) for m in a.methods for k in folds])}[a.cmd]
    D, info = [], []
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for r in pool.imap_unordered(fn, jobs):
            if a.cmd in ("score", "strict"):
                D.append(r[0])
                info.append(r[1])
            if a.cmd != "strict":
                print(r[1] if a.cmd == "score" else r, flush=True)
    if a.cmd == "strict":
        cmd_strict(D)
    if a.cmd == "score":
        replace(OUT / "labels_counts.csv", pd.concat(D), ["method", "fold"])
        replace(OUT / "labels_info.csv", pd.DataFrame(info), ["method", "fold"])


if __name__ == "__main__":
    main()
