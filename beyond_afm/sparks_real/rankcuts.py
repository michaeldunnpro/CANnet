"""Cuts by rank: choose each class's cut as a share of marks on the 34 non-test movies, then apply
the same share to the test movies.

Why: the 30 training movies are scored out-of-fold by ONE model (fold CNN, or the fold's set
transformer / boosting), validation and test movies by the average of three. Averaging pulls
probabilities toward the middle, so a probability cut tuned on single-model scores is too strict on
test. A share of marks ("the top 0.3 % of marks by puff score") does not depend on how the scores
are spread, only on their order.

    python rankcuts.py ranks --name sf1_cnn gbm1 sf1   # set_scores/<name>_rk/: -log10(share at or above), per pool
    python pipeline.py eval3 --nets --allmarks --rank --scores sf1_cnn_rk gbm1_rk sf1_rk --ids <30 train + 4 val> --tag rk34
    python rankcuts.py cuts --tag rk34 --src sparks=sf1_cnn waves=sf1_cnn puffs=sf1_cnn --out rankcuts_cnn.json
    python pipeline.py masks3 --nets --cuts-json out/.../rankcuts_cnn.json --cc --name rk_cnn

Pools: the 30 training movies (out-of-fold scores), the 4 validation movies and the 9 test movies
are ranked separately, each within itself (pooled over its movies), since each pool has one kind of
score. The share is the fraction of the pool's marks whose class score is at or above the mark's.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import OUT, TEST, TRAIN, VAL  # noqa: E402

SS = OUT / "set_scores"
POOLS = {"train": TRAIN, "val": VAL, "test": TEST}
CLS = {"sparks": 1, "waves": 2, "puffs": 3}


def share_above(x):
    """-> for each value, the fraction of values >= it (ties share the top rank)."""
    s = np.sort(x)
    return (len(x) - np.searchsorted(s, x, side="left")) / len(x)


def cmd_ranks(a):
    for name in a.name:
        (SS / f"{name}_rk").mkdir(exist_ok=True)
        for pool, ids in POOLS.items():
            P = {s: np.load(SS / name / f"{s}.npy") for s in ids}
            allp = np.concatenate(list(P.values()))
            R = np.zeros_like(allp)
            for c in (1, 2, 3):
                R[:, c] = -np.log10(share_above(allp[:, c]))
            R[:, 0] = 0.0
            i = 0
            for s in ids:
                n = len(P[s])
                np.save(SS / f"{name}_rk" / f"{s}.npy", R[i:i + n].astype(np.float32))
                i += n
            print(f"{name} {pool}: {len(allp)} marks", flush=True)


def prob_cut(name, cname, u, ids):
    """Probability cut on the pool `ids` that keeps the same share 10^-u of its marks."""
    p = np.concatenate([np.load(SS / name / f"{s}.npy")[:, CLS[cname]] for s in ids])
    k = max(1, int(round(10 ** -u * len(p))))
    return float(np.sort(p)[::-1][k - 1]), k, len(p)


def cmd_cuts(a):
    d = pd.read_csv(OUT / f"eval3_{a.tag}.csv")
    out = {}
    for kv in a.src:
        cname, name = kv.split("=")
        q = d[(d.method == f"{name}_rk") & (d.cls == cname)]
        best = q.loc[q.f1.idxmax()]
        u = float(best.cut)
        cut, k, n = prob_cut(name, cname, u, TEST)
        # for reference: the probability cuts this share means on the other pools
        ct, _, _ = prob_cut(name, cname, u, TRAIN)
        cv, _, _ = prob_cut(name, cname, u, VAL)
        out[cname] = dict(src=name, cut=cut, share=10 ** -u, u=u, f1_34=float(best.f1), test_marks_kept=k, test_marks=n,
                          cut_train_pool=ct, cut_val_pool=cv)
        print(f"{cname:6s} {name:8s} share {10 ** -u:.5f} (F1 on {a.tag} {best.f1:.3f}): probability cut train "
              f"{ct:.3f}, val {cv:.3f}, test {cut:.3f} ({k} of {n} test marks)", flush=True)
    json.dump(out, open(OUT / a.out, "w"), indent=1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["ranks", "cuts"])
    p.add_argument("--name", nargs="+", default=["sf1_cnn"])
    p.add_argument("--tag", default="rk34")
    p.add_argument("--src", nargs="+", default=["sparks=sf1_cnn", "waves=sf1_cnn", "puffs=sf1_cnn"])
    p.add_argument("--out", default="rankcuts.json")
    a = p.parse_args(argv)
    {"ranks": cmd_ranks, "cuts": cmd_cuts}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
