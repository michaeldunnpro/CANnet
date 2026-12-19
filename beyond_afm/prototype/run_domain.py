"""Whole prototype for one domain: synthetic data -> core U-Net -> accept/reject classifier ->
scoring against classical LoG detectors -> figure.

    python beyond_afm/prototype/run_domain.py dusty_plasma|calcium_sparks|solar_bright_points [--epochs 20]

Uses unet/train.py and reject/cascade.py unchanged. Everything goes to out/beyond_afm/<domain>/.
"""
import argparse
import subprocess
import sys

import numpy as np

from proto import REPO, domain, out_dir, write_shards

SETS = dict(train=(2000, 0), val=(200, 1), clf_train=(3000, 2), clf_val=(300, 3))


def sh(*a):
    print("+", " ".join(map(str, a)), flush=True)
    subprocess.run([sys.executable, *map(str, a)], check=True, cwd=REPO)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("domain")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps", default="data,train,clf,eval")
    p.add_argument("--eval-set", default="clf_val", help="shard folder to score on (solar_real: test)")
    a = p.parse_args(argv)
    dom = domain(a.domain)
    O = out_dir(a.domain)
    S = O / "synthetic"
    steps = a.steps.split(",")
    if "data" in steps:
        for k, (n, seed) in SETS.items():
            write_shards(a.domain, n, 100 + seed, S / k)
    W = O / "unet" / "weights.pt"
    if "train" in steps:
        sh(REPO / "unet" / "train.py", "--train", S / "train", "--val", S / "val", "--out", O / "unet",
           "--device", "cpu", "--epochs", a.epochs)
    Cd = O / "clf"
    if "clf" in steps:
        Cd.mkdir(parents=True, exist_ok=True)
        cas = REPO / "reject" / "cascade.py"
        procs = [subprocess.Popen([sys.executable, str(cas), "build", "--core", str(W), "--shards", str(S / sh_), "--seed-thr",
                                   str(t), "--out", str(Cd / f"cand_{nm}.npz")], cwd=REPO)
                 for sh_, t, nm in (("clf_train", 0.3, "03"), ("clf_train", 0.2, "02"), ("clf_val", 0.3, "val"))]
        if any(q.wait() for q in procs):
            raise SystemExit("candidate build failed")
        sh(cas, "train", "--train", Cd / "cand_03.npz", Cd / "cand_02.npz", "--val", Cd / "cand_val.npz",
           "--out", Cd / "clf_cnn8.pt")
    if "eval" in steps:
        from evaluate import best_rows, evaluate
        df = evaluate(dom, W, Cd / "clf_cnn8.pt", S / a.eval_set, O / "synth_eval.csv")
        b = best_rows(df)
        b.to_csv(O / "synth_eval_best.csv", index=False)
        import pandas as pd
        pd.set_option("display.width", 200)
        print(b.round(3).to_string(index=False))
        from figure import figure
        figure(a.domain, eval_set=a.eval_set)
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
