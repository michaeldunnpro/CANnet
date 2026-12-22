"""Quiet-Sun and active-region experts, and ways to choose or weight them (round 8, 2026-12-21).

Retired as a method in round 10: no chooser beat one model, and round10.py default (one set of boosted
trees with the header as features) is the recipe now. The shared helpers here (feats, gb_fit, metrics,
load_cached, REGION) are still used by round9.py and round10.py.

Every labelled hour is tagged quiet or active (a sunspot or plage in the field). Each held-out DAY is
scored by models trained on the other days only (leave one day out; hours of one day go together):

  U        one undifferentiated model on all training days (the round-7 recipe)
  Q, A     an expert trained on the quiet days only, and one on the active days only
  oracle   the expert of the held-out day's true kind (an upper bound for any chooser)
  pick     a frame-level gate (logistic regression on per-frame summaries of the candidates) says how
           likely the frame is active; the hour's mean picks one expert (hard choice)
  soft     the experts' probabilities weighted by the gate, frame by frame
  local    a candidate-level gate (the frame summary plus the candidate's own neighbourhood) weights the
           experts candidate by candidate: a mixture of experts with a fixed, separately trained gate
  stack    a logistic regression on both experts' logits, the gate and their products, trained on
           out-of-fold expert scores of the training days (nested leave-one-day-out)
  U+kind   one model on all training days with the gate's P(active) as one more feature
  U+act    the same with the frame's predicted magnetic share ("activity") as the extra feature
  near     one model whose training days are weighted by how close their activity is to the held-out
           day's predicted activity

Models are gradient-boosted trees on the hand + context features (decide_more.py), with or without the
CNN's out-of-fold score. To keep hours comparable, every hour is cut to its 1,000 strongest LoG
candidates per frame and the neighbour features are recomputed on that set.

    python beyond_afm/solar_bright_points/experts.py run --kind hand+ctx [--jobs 3]
    python beyond_afm/solar_bright_points/experts.py curve [--jobs 3]  # 1-3 training days: same kind, other, any
    (CNN experts and a learned mixture of experts: expert_nets.py)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decide_more as DM  # noqa: E402
import magnetic_rescore as MR  # noqa: E402
from more_hours import registry  # noqa: E402

OUT = DM.REPO / "out" / "beyond_afm" / "solar_real" / "experts"
TOP = 1000
# set -> (day, kind of Sun, region / note)
HOURS = {"train": ("2007-09-10", "quiet", "quiet, Na D"), "train11": ("2007-09-10", "quiet", "quiet, Na D"),
         "quiet2": ("2007-01-04", "quiet", "quiet"), "quiet3": ("2007-01-01", "quiet", "quiet"),
         "plage": ("2007-02-27", "active", "NOAA 10944 plage"), "test": ("2007-03-01", "active", "NOAA 10944"),
         "test2": ("2007-03-02", "active", "NOAA 10944"), "nov16": ("2006-11-16", "active", "NOAA 10923")}
HOURS.update({r: (c["day"].replace("/", "-"), c["sun"], c.get("note", c["sun"])) for r, c in registry().items()})
CTX = ["n8", "n16", "n32", "rank16", "mean16_rel"]
GATE = ["fmed_" + c for c in DM.MOV] + ["f_n16", "f_n32", "f_top_log", "f_bright"]


def load(nm):
    """Candidates of one hour, cut to the TOP strongest per frame, neighbour features recomputed, plus
    frame summaries (gate inputs) and the out-of-fold CNN score."""
    global HAND
    F = pd.read_pickle(DM.OUT / f"{nm}.pkl")
    HAND = HAND or list(F.columns)
    z = np.load(MR.OUT / f"{nm}.npz")
    pts, fr = z["pts"], z["frame"]
    keep = np.zeros(len(F), bool)
    for t in np.unique(fr):
        i = np.nonzero(fr == t)[0]
        keep[i[np.argsort(-pts[i, 2])[:TOP]]] = True
    cnn = np.load(DM.OUT / f"cnn_oof_{nm}.npy") if (DM.OUT / f"cnn_oof_{nm}.npy").exists() else np.full(len(F), np.nan)
    F = F[keep].reset_index(drop=True)
    zz = {"pts": pts[keep], "frame": fr[keep]}
    F[CTX] = DM.context(zz, F).values
    F["cnn_oof"] = cnn[keep]
    F = pd.concat([F, DM.frame_context(F)], axis=1)
    for t in np.unique(F.frame):
        i = np.nonzero(F.frame.values == t)[0]
        top = i[np.argsort(-F.log_score.values[i])[:200]]
        F.loc[i, "f_n16"] = F.n16.values[top].mean()
        F.loc[i, "f_n32"] = F.n32.values[top].mean()
        F.loc[i, "f_top_log"] = np.median(F.log_score.values[top])
        F.loc[i, "f_bright"] = np.percentile(F.I3.values[i], 95)
    F["set"] = nm
    F["day"], F["sun"] = HOURS[nm][0], HOURS[nm][1]
    F["y"] = F.label.values
    F["act"] = activity(F)
    return F


HAND = None


def feats(kind, F):
    """The 32 hand features and the 5 neighbour features (+ the CNN score): decide_more's hand+ctx(+cnn)."""
    hand = [c for c in HAND if c not in CTX + ["frame", "label", "track"]]
    return hand + CTX + (["cnn_oof"] if "cnn" in kind else [])


def day_weights(days, extra=None):
    """Each training day weighs the same in total (10 Sep has two long hours, 2 Jan six frames); times an
    optional per-day factor."""
    u, inv, cnt = np.unique(days, return_inverse=True, return_counts=True)
    w = (len(days) / len(u)) / cnt[inv]
    if extra is not None:
        w = w * np.array([extra.get(d, 1.0) for d in u])[inv]
    return w


def gb_fit(X, y, seeds=2, w=None):
    k = y >= 0
    return [DM.gb(s).fit(X[k], y[k], sample_weight=None if w is None else w[k]) for s in range(seeds)]


def gb_pred(ms, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in ms], 0)


def gate_fit(F, cols):
    """P(active) from per-frame or per-candidate summaries: standardised logistic regression."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(F[cols].values, (F.sun == "active").values)


def frame_table(F):
    return F.groupby(["set", "frame"], as_index=False)[GATE + ["sun"]].first()


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def stack_x(q, a, g):
    lq, la = logit(q), logit(a)
    return np.c_[lq, la, g, lq * g, la * g]


def experts_for(Tr, cols, undiff=True, seeds=2):
    out = {"U": gb_fit(Tr[cols].values, Tr.y.values, seeds, day_weights(Tr.day.values))} if undiff else {}
    for s, nm in (("quiet", "Q"), ("active", "A")):
        T = Tr[Tr.sun == s]
        out[nm] = gb_fit(T[cols].values, T.y.values, seeds, day_weights(T.day.values))
    return out


def activity(F):
    """Per frame: the share of its 200 strongest LoG candidates that the magnetogram calls magnetic."""
    out = np.zeros(len(F))
    for (st, t), i in F.groupby(["set", "frame"]).indices.items():
        top = i[np.argsort(-F.log_score.values[i])[:200]]
        out[i] = np.mean(F.y.values[top] == 1)
    return out


def act_model(F):
    """Ridge from the frame summaries to the frame's activity (the round-7 lesson: what matters is the
    mix of magnetic and non-magnetic bright points)."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ft = F.groupby(["set", "frame"], as_index=False)[GATE + ["act"]].first()
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(ft[GATE].values, ft.act.values)


def frame_pred(model, F):
    ft = frame_table(F)
    key = pd.MultiIndex.from_frame(ft[["set", "frame"]])
    pr = model.predict_proba(ft[GATE].values)[:, 1] if hasattr(model, "predict_proba") else model.predict(ft[GATE].values)
    return pd.Series(pr, index=key).loc[list(zip(F.set, F.frame))].values


def oof_activity(Tr):
    """Out-of-fold (leave one training day out) predicted activity for the training candidates."""
    out = np.zeros(len(Tr))
    for d in Tr.day.unique():
        i = (Tr.day == d).values
        out[i] = frame_pred(act_model(Tr[~i]), Tr[i])
    return out


def score_day(D, Tr, cols, nested=True, sigma=0.1):
    """All strategies for held-out day D given training candidates Tr."""
    from sklearn.linear_model import LogisticRegression
    E = experts_for(Tr, cols)
    X = D[cols].values
    S = {k: gb_pred(m, X) for k, m in E.items()}
    S["oracle"] = S["A"] if (D.sun == "active").all() else S["Q"]
    # gate on the human tag (quiet / active), frame by frame
    g = frame_pred(gate_fit(frame_table(Tr), GATE), D)
    hour_p = float(np.mean(g))
    S["pick"] = S["A"] if hour_p > 0.5 else S["Q"]
    S["soft"] = g * S["A"] + (1 - g) * S["Q"]
    lc = GATE + CTX
    g_loc = gate_fit(Tr, lc).predict_proba(D[lc].values)[:, 1]
    S["local"] = g_loc * S["A"] + (1 - g_loc) * S["Q"]
    S["U+kind"] = gb_pred(gb_fit(np.c_[Tr[cols].values, (Tr.sun == "active").values.astype(float)], Tr.y.values,
                                 w=day_weights(Tr.day.values)), np.c_[X, g])
    # activity: predicted share of magnetic candidates among the frame's 200 strongest
    am = act_model(Tr)
    a_hat = frame_pred(am, D)
    a_tr = oof_activity(Tr)
    S["U+act"] = gb_pred(gb_fit(np.c_[Tr[cols].values, a_tr], Tr.y.values, w=day_weights(Tr.day.values)), np.c_[X, a_hat])
    day_act = Tr.groupby("day").act.mean()
    near = {d: float(np.exp(-0.5 * ((v - a_hat.mean()) / sigma) ** 2)) for d, v in day_act.items()}
    S["near"] = gb_pred(gb_fit(Tr[cols].values, Tr.y.values, w=day_weights(Tr.day.values, near)), X)
    if nested:  # stack on out-of-fold expert scores over the training days
        oq, oa, og = np.zeros(len(Tr)), np.zeros(len(Tr)), np.zeros(len(Tr))
        for d in Tr.day.unique():
            i, o = (Tr.day == d).values, (Tr.day != d).values
            T2 = Tr[o]
            if T2.sun.nunique() < 2:
                continue
            e2 = experts_for(T2, cols, undiff=False, seeds=1)
            oq[i], oa[i] = gb_pred(e2["Q"], Tr[cols].values[i]), gb_pred(e2["A"], Tr[cols].values[i])
            og[i] = frame_pred(gate_fit(frame_table(T2), GATE), Tr[i])
        k = Tr.y.values >= 0
        meta = LogisticRegression(C=1.0, max_iter=2000).fit(stack_x(oq, oa, og)[k], Tr.y.values[k],
                                                           sample_weight=day_weights(Tr.day.values)[k])
        S["stack"] = meta.predict_proba(stack_x(S["Q"], S["A"], g))[:, 1]
    S["_hour_p"] = hour_p
    S["_act_hat"] = float(a_hat.mean())
    S["_act_true"] = float(D.act.mean())
    S["_near"] = near
    return S


def metrics(D, s):
    p = DM.label_precision(D.frame.values, s, D.y.values)
    return dict(p30=p[0], p75=p[1], p150=p[2], auc=DM.auc(s, D.y.values))


def run_one(args):
    kind, day, sets = args
    A = pd.concat([load(nm) for nm in sets], ignore_index=True)
    if "cnn" in kind:
        A = A[np.isfinite(A.cnn_oof)]
    cols = feats(kind, A)
    rows, keep = [], {}
    D, Tr = A[A.day == day], A[A.day != day]
    S = score_day(D, Tr, cols)
    for st, s in S.items():
        if st.startswith("_"):
            continue
        for nm in D.set.unique():
            j = (D.set == nm).values
            rows.append(dict(kind=kind, day=day, set=nm, sun=HOURS[nm][1], strategy=st, hour_p=S["_hour_p"],
                             act_hat=S["_act_hat"], act_true=S["_act_true"], **metrics(D[j], s[j])))
        keep[st] = s
    keep["_index"] = D[["set", "frame"]].values
    keep["_near"] = S["_near"]
    pd.to_pickle(keep, OUT / f"scores_{kind}_{day}.pkl")
    print(f"{kind} {day}: gate P(active) {S['_hour_p']:.2f}, activity {S['_act_hat']:.2f} (true {S['_act_true']:.2f}); " + ", ".join(
        f"{r['strategy']} {r['p30']:.3f}" for r in rows if r["set"] == D.set.iloc[0]), flush=True)
    return rows


def cmd_run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    sets = [nm for nm in HOURS if (DM.OUT / f"{nm}.pkl").exists() and (MR.OUT / f"{nm}.npz").exists()]
    days = sorted({HOURS[nm][0] for nm in sets})
    if a.days:
        days = [d for d in days if d in a.days]
    jobs = [(a.kind, d, sets) for d in days]
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as p:
            rows = sum(p.map(run_one, jobs), [])
    else:
        rows = sum(map(run_one, jobs), [])
    R = pd.DataFrame(rows)
    f = OUT / f"lodo_{a.kind}.csv"
    if f.exists() and a.days:
        old = pd.read_csv(f)
        R = pd.concat([old[~old.day.isin(R.day.unique())], R], ignore_index=True)
    R.to_csv(f, index=False)
    summarise(R)


def summarise(R):
    # one row per day (hours of a day averaged), then the mean over quiet and over active days
    d = R.groupby(["kind", "strategy", "day", "sun"], as_index=False)[["p30", "p75", "p150", "auc"]].mean()
    for sun in ("quiet", "active", None):
        x = d if sun is None else d[d.sun == sun]
        t = x.groupby("strategy")[["p30", "p75", "p150", "auc"]].mean()
        n = x.day.nunique()
        print(f"\n{'all' if sun is None else sun} days (n = {n}): mean label precision and AUC\n" + t.round(3).to_string())
    w = d.pivot_table(index=["day", "sun"], columns="strategy", values="p30")
    print("\ntop-30 label precision per held-out day\n" + w.round(3).to_string())


REGION = {"2007-02-27": "10944", "2007-03-01": "10944", "2007-03-02": "10944",
          "2006-11-10": "10923", "2006-11-16": "10923",
          # 27 Jan (east limb) would rotate to within about 6 degrees of the 1 Feb field: kept together
          "2007-01-27": "jan27_feb01", "2007-02-01": "jan27_feb01",
          # SP limb hours 6 and 7 Dec 2007 (round 12): the same east-limb area a day apart
          "2007-12-06": "dec06_07_2007", "2007-12-07": "dec06_07_2007",
          "2006-11-30": "nov30_06", "2006-12-06": "nov30_06",  # the same region at the west limb
          # the 27 Dec field rotates to within ~30" of the 1 Jan quiet field: kept together to be safe
          "2006-12-27": "dec27_jan01", "2007-01-01": "dec27_jan01",
          "2007-03-04": "10944", "2007-01-06": "jan06_09", "2007-01-09": "jan06_09"}  # days that share a sunspot region


def load_cached(nm):
    global HAND
    f = OUT / "nets" / "cache" / f"{nm}.pkl"  # written by expert_nets.py (same table as load)
    if not f.exists():
        return load(nm)
    HAND = HAND or list(pd.read_pickle(DM.OUT / f"{nm}.pkl").columns)
    return pd.read_pickle(f)


def curve_one(args):
    """Held-out day `day`: boosted trees trained on k days drawn from the same kind of Sun, the other kind,
    or either; days that share the held-out day's sunspot region are never used."""
    import itertools
    kind, day, sets, ks, reps = args
    A = pd.concat([load_cached(nm) for nm in sets], ignore_index=True)
    cols = feats(kind, A)
    D = A[A.day == day]
    sun = D.sun.iloc[0]
    reg = REGION.get(day, day)
    T = A[(A.day != day) & (A.day.map(lambda d: REGION.get(d, d)) != reg)]
    kinds = T.groupby("day").sun.first()
    rng = np.random.default_rng(0)
    rows = []

    def fit_eval(days, pool, k):
        Tr = T[T.day.isin(days)]
        s = gb_pred(gb_fit(Tr[cols].values, Tr.y.values, 1, day_weights(Tr.day.values)), D[cols].values)
        for nm in D.set.unique():
            j = (D.set == nm).values
            rows.append(dict(kind=kind, day=day, sun=sun, set=nm, pool=pool, k=k, days="+".join(sorted(days)),
                             **metrics(D[j], s[j])))

    fit_eval(list(kinds.index), "all", len(kinds))
    for pool, P in (("same", kinds[kinds == sun].index), ("other", kinds[kinds != sun].index), ("any", kinds.index)):
        for k in ks:
            if k > len(P):
                continue
            combos = list(itertools.combinations(sorted(P), k))
            pick = combos if len(combos) <= reps else [combos[i] for i in rng.choice(len(combos), reps, replace=False)]
            for c in pick:
                fit_eval(list(c), pool, k)
    print(f"curve {day} done ({len(rows)} rows)", flush=True)
    return rows


def cmd_curve(a):
    sets = [nm for nm in HOURS if (DM.OUT / f"{nm}.pkl").exists() and (MR.OUT / f"{nm}.npz").exists()]
    days = sorted({HOURS[nm][0] for nm in sets})
    jobs = [(a.kind, d, sets, (1, 2, 3), 5) for d in days]
    from multiprocessing import Pool
    with Pool(a.jobs) as p:
        rows = sum(p.map(curve_one, jobs), [])
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"curve_{a.kind}.csv", index=False)
    summarise_curve(R)


def summarise_curve(R):
    d = R.groupby(["day", "sun", "pool", "k", "days"], as_index=False)[["p30", "p75", "p150", "auc"]].mean()
    d = d.groupby(["day", "sun", "pool", "k"], as_index=False)[["p30", "p75", "p150", "auc"]].mean()
    for sun in ("quiet", "active", None):
        x = d if sun is None else d[d.sun == sun]
        t = x.groupby(["pool", "k"])[["p30", "p75", "p150", "auc"]].mean()
        print(f"\n{'all' if sun is None else sun} held-out days (n = {x.day.nunique()}), by training pool and number of days\n" + t.round(3).to_string())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "summary", "curve", "curve-summary"])
    p.add_argument("--kind", default="hand+ctx")
    p.add_argument("--days", nargs="*")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args(argv)
    if a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "curve":
        cmd_curve(a)
    elif a.cmd == "curve-summary":
        summarise_curve(pd.read_csv(OUT / f"curve_{a.kind}.csv"))
    else:
        summarise(pd.read_csv(OUT / f"lodo_{a.kind}.csv"))


if __name__ == "__main__":
    sys.exit(main())
