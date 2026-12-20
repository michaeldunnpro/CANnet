"""Do the synthetic waves teach a decider to find real ones? (round 7)

For each of cv43's five outer folds over the 43 real movies, a boosted wave-versus-rest model is trained on
the other folds' movies three ways and scored on the held-out fold's real basins (AUC, real wave vs rest):

  real   real basins only (the real waves are the positives)
  synth  real basins with the real waves dropped, plus the synthetic movies' kept basins
         (only the synthetic waves are positives): sim-to-real transfer
  both   real basins plus the synthetic movies' kept basins

Synthetic movies made from a held-out movie are never used for training. Out-of-fold scores are pooled
over the folds; a movie bootstrap gives the 95% interval of each AUC.

    python sim2real.py [--feats foot+prop foot+cnn+ctx+prop]
"""
import argparse
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

import cv43
import events as ev


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feats", nargs="*", default=["foot+prop", "foot+cnn+ctx+prop"])
    p.add_argument("--boot", type=int, default=1000)
    a = p.parse_args(argv)
    E = cv43.load_all(synth=True)
    real = list(cv43.ALL)
    res = {}
    for fk in a.feats:
        F = {s: ev.features(E[s], fk) for s in E}
        oof = {w: {} for w in ("real", "synth", "both")}
        for k in range(5):
            test = [s for s in real if cv43.outer(s) == k]
            train = [s for s in real if cv43.outer(s) != k]
            syn = [s for s in cv43.with_synth(train) if s not in train]
            for way in oof:
                X, Y = [], []
                for s in train:
                    y = cv43.labels_of(E, s)
                    if way == "synth":
                        y = np.where(y == 2, -1, y)
                    X.append(F[s]), Y.append(y)
                if way != "real":
                    for s in syn:
                        X.append(F[s]), Y.append(cv43.labels_of(E, s))
                X, Y = np.concatenate(X), np.concatenate(Y)
                keep = Y >= 0
                mod = ev.make_model("gb", 0).fit(X[keep], (Y[keep] == 2).astype(int))
                for s in test:
                    oof[way][s] = mod.predict_proba(F[s])[:, 1]
            print(f"{fk} fold {k} done", flush=True)
        lab = {s: cv43.labels_of(E, s) for s in real}
        rng = np.random.default_rng(0)
        res[fk] = {}
        for way, P in oof.items():
            def auc(ids):
                y = np.concatenate([lab[s] for s in ids])
                q = np.concatenate([P[s] for s in ids])
                k = y >= 0
                return roc_auc_score(y[k] == 2, q[k])
            point = auc(real)
            bs = [auc(list(rng.choice(real, len(real)))) for _ in range(a.boot)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res[fk][way] = dict(auc=point, lo=lo, hi=hi)
            print(f"{fk:20s} {way:6s} wave AUC {point:.3f} ({lo:.3f} to {hi:.3f})", flush=True)
    out = cv43.CV / "sim2real.json"
    json.dump(res, open(out, "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
