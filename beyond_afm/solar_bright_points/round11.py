"""Round 11 (2026-12-22): does the CNN score earn its place in the default model, on hours no model saw?

The round-10 defaults are trees on the hand + neighbour features + header (mu, V pixel), with or without
the CNN score as one more feature. In training the trees see each hour's OUT-OF-FOLD CNN score; a new hour
gets the score of ONE net trained on every training hour (trunk_heads.py run --full, two seeds averaged,
weights in experts/r9/nets/full_cnnfull_seed*.pt). That swap is the deployment question: is the all-hours
net's score on a new hour as useful to the trees as the out-of-fold score was?

  limbloo  does training on the new hours help? Each unseen hour is held out in turn and scored by trees
           trained on the 22 hours PLUS the other unseen hours (not those of its own group), against the
           22-hour default; with and without the CNN score (the unseen training hours carry the all-hours
           net's score, which never saw them, so it is out-of-sample for them as the fold scores are).
  final    the deployable default: trees on all 29 labelled hours (the 22 with their out-of-fold CNN score,
           the 7 unseen hours with the all-hours net's score), saved as r10/default_<tag>.pkl so that
           round10.py score works with it; a new hour gets the all-hours net's score.
  unseen   score the unseen hours (default: r10_mar04, r10_jan09 and the SP limb hours from sp_hours.py)
           with LoG, the all-hours CNN alone, and each saved default (round10.py default --tag ...), and
           compare the two defaults hour by hour, with a bootstrap over hours.

    python beyond_afm/solar_bright_points/round11.py unseen --tags hdr22 cnn22
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experts as EX  # noqa: E402
import round9 as R9  # noqa: E402

R10 = EX.OUT / "r10"
OUT = EX.OUT / "r11"
UNSEEN = ["r10_mar04", "r10_jan09", "sp_jan27", "sp_dec07", "sp_may15", "sp_dec26", "sp_dec17", "sp_dec06"]


def score_hour(nm, tags, full="cnnfull"):
    F = EX.load_cached(nm)
    m = json.loads(R9.META.read_text())[nm]
    F["mu"], F["vpix"] = m["mu"], m["vpix"]
    fs = sorted((EX.OUT / "r9").glob(f"{full}_s*_{nm}.npy"))
    assert fs, f"no {full} score for {nm}: run trunk_heads.py run --full --score-only"
    cnn = np.mean([np.load(f) for f in fs], 0)
    S = {"LoG": F.log_score.values, "CNN (all-hours net)": cnn}
    for t in tags:
        M = pd.read_pickle(R10 / f"default_{t}.pkl")
        assert nm not in M["hours"], f"{nm} is a training hour of default_{t}"
        if M["cnn"]:
            F[M["cnn"]] = cnn
        S[t] = EX.gb_pred(M["models"], F[M["cols"]].values)
    return F, S, m


def cmd_unseen(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for nm in a.hours:
        F, S, m = score_hour(nm, a.tags)
        for k, s in S.items():
            r = EX.metrics(F, s)
            rows.append(dict(hour=nm, mu=m["mu"], vpix=m["vpix"], day=m["day"], model=k,
                             magnetic=float(np.mean(F.y.values == 1)), **r))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / f"unseen_{'_'.join(a.tags)}.csv", index=False)
    W = T.pivot(index="hour", columns="model", values="p30").loc[a.hours]
    print(W.round(3).to_string())
    print("mean p30:", W.mean().round(3).to_dict())
    rng = np.random.default_rng(0)
    base = a.tags[0]
    for k in W.columns:
        if k == base:
            continue
        d = (W[k] - W[base]).values
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        print(f"{k} - {base}: mean {d.mean():+.3f} (95% CI over hours {np.percentile(bs, 2.5):+.3f}..{np.percentile(bs, 97.5):+.3f}), "
              f"better on {int((d > 0).sum())} of {len(d)} hours, worse on {int((d < 0).sum())}")


def _loo_one(args):
    h, cnn, hours, full, pool = args
    import round10 as R10m
    A = all_hours(cnn, hours, full)  # unseen hours carry the all-hours net's score
    g = A.group[A.set == h].iloc[0]
    add = [x for x in hours if pool == "all" or (pool == "nfi" and not x.startswith("sp_"))]
    D, Tr = A[A.set == h], A[(A.group != g) & (~A.set.isin(hours) | A.set.isin(add))]
    out = {}
    for arm, extra in (("hdr", []), ("cnn", [cnn])):
        cols = R10m.default_cols(A, extra[0] if extra else None)
        m = EX.gb_fit(Tr[cols].values, Tr.y.values, 2, EX.day_weights(Tr.day.values))
        out[arm] = EX.gb_pred(m, D[cols].values)
    return h, out, sorted(Tr.set.unique())


def all_hours(cnn, hours, full):
    import round10 as R10m
    A = R10m.load_all((cnn,), "base", ())
    A = A[A.set.isin(set(hours) | set(A.set[np.isfinite(A[cnn])]))].reset_index(drop=True)
    for nm in hours:
        i = np.nonzero((A.set == nm).values)[0]
        A.loc[A.index[i], cnn] = np.mean([np.load(f) for f in sorted((EX.OUT / "r9").glob(f"{full}_s*_{nm}.npy"))], 0)
    return A


def cmd_final(a):
    import round10 as R10m
    A = all_hours(a.cnn, a.hours, a.full)
    for tag, c in ((a.tag + "_hdr", None), (a.tag, a.cnn)):
        cols = R10m.default_cols(A, c)
        models = EX.gb_fit(A[cols].values, A.y.values, 2, EX.day_weights(A.day.values))
        pd.to_pickle(dict(models=models, cols=cols, labels="base", cnn=c, hours=sorted(A.set.unique()),
                          full_scored=sorted(a.hours)), R10 / f"default_{tag}.pkl")
        print(f"default_{tag}: {len(cols)} features on {A.set.nunique()} hours, {A.day.nunique()} days", flush=True)


def cmd_limbloo(a):
    from multiprocessing import get_context
    OUT.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(a.jobs) as p:
        res = p.map(_loo_one, [(h, a.cnn, tuple(a.hours), a.full, a.pool) for h in a.hours])
    rows = []
    for h, out, tr in res:
        F, S, m = score_hour(h, a.tags)
        for arm, s in out.items():
            rows.append(dict(hour=h, mu=m["mu"], model=f"{arm}+{a.pool}", n_train_hours=len(tr), **EX.metrics(F, s)))
        for k in a.tags:
            rows.append(dict(hour=h, mu=m["mu"], model=k, n_train_hours=22, **EX.metrics(F, S[k])))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / f"limbloo_{a.pool}.csv", index=False)
    W = T.pivot(index="hour", columns="model", values="p30").loc[a.hours]
    print(W.round(3).to_string())
    print("mean p30:", W.mean().round(3).to_dict())
    rng = np.random.default_rng(0)
    for k, base in ((f"hdr+{a.pool}", a.tags[0]), (f"cnn+{a.pool}", a.tags[1]), (f"cnn+{a.pool}", f"hdr+{a.pool}")):
        d = (W[k] - W[base]).values
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        print(f"{k} - {base}: mean {d.mean():+.3f} (95% CI over hours {np.percentile(bs, 2.5):+.3f}..{np.percentile(bs, 97.5):+.3f}), "
              f"better on {int((d > 0).sum())} of {len(d)}, worse on {int((d < 0).sum())}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("unseen")
    q.add_argument("--hours", nargs="*", default=UNSEEN)
    q.add_argument("--tags", nargs="*", default=["hdr22", "cnn22"])
    q = sp.add_parser("limbloo")
    q.add_argument("--hours", nargs="*", default=UNSEEN)
    q.add_argument("--tags", nargs="*", default=["hdr22", "cnn22"])
    q.add_argument("--cnn", default="cnnr_s01")
    q.add_argument("--full", default="cnnfull")
    q.add_argument("--jobs", type=int, default=2)
    q.add_argument("--pool", default="all", choices=["all", "nfi"], help="which other unseen hours join training")
    q = sp.add_parser("final")
    q.add_argument("--hours", nargs="*", default=UNSEEN)
    q.add_argument("--cnn", default="cnnr_s01")
    q.add_argument("--full", default="cnnfull")
    q.add_argument("--tag", default="cnn29")
    a = p.parse_args(argv)
    return {"unseen": cmd_unseen, "limbloo": cmd_limbloo, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
