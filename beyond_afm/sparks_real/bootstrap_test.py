"""Paired bootstrap over the 9 test movies: how much of a per-class F1 difference against Dotti et al.'s
U-Net is noise. Reads the per-movie lines that dotti_metric.py prints ("05  sparks 5/71 found,
5/27 correct  waves ..."): found = labelled events matched / labelled, correct = predictions matched /
predictions not ignored. Resamples movies with replacement, sums the counts, recomputes F1.

    python beyond_afm/sparks_real/bootstrap_test.py dotti=LOG name=LOG [name=LOG ...]
"""
import re
import sys

import numpy as np

CLS = ("sparks", "waves", "puffs")


def per_movie(path):
    out = {}
    for line in open(path):
        m = re.match(r"^(\d\d)  sparks", line)
        if m:
            out[m.group(1)] = {c: tuple(map(int, (a, b, x, y))) for c, a, b, x, y in
                               re.findall(r"(\w+) (\d+)/(\d+) found, (\d+)/(\d+) correct", line)}
    return out


def f1(cnt):
    r = cnt[..., 0] / np.maximum(cnt[..., 1], 1)
    p = cnt[..., 2] / np.maximum(cnt[..., 3], 1)
    return 2 * p * r / np.maximum(p + r, 1e-9)


def main(argv):
    logs = dict(a.split("=", 1) for a in argv)
    data = {k: per_movie(v) for k, v in logs.items()}
    movies = sorted(data["dotti"])
    arr = {k: np.array([[d[m][c] for c in CLS] for m in movies], float) for k, d in data.items()}  # (9, 3, 4)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(movies), (10000, len(movies)))
    base = f1(arr["dotti"][idx].sum(1))  # (B, 3)
    print(f"{'method':14s} " + "  ".join(f"{c:>26s}" for c in CLS) + "   average")
    for k, a in arr.items():
        full = f1(a.sum(0))
        bs = f1(a[idx].sum(1))
        line = []
        for j in range(3):
            d = bs[:, j] - base[:, j]
            lo, hi = np.percentile(d, [2.5, 97.5])
            line.append(f"{full[j]:.3f} ({lo:+.2f} to {hi:+.2f})")
        da = bs.mean(1) - base.mean(1)
        lo, hi = np.percentile(da, [2.5, 97.5])
        print(f"{k:14s} " + "  ".join(f"{s:>26s}" for s in line) + f"   {full.mean():.3f} ({lo:+.2f} to {hi:+.2f})")
    print("(F1 on all 9 movies; in brackets the 95% bootstrap interval of the difference to Dotti, movies resampled)")


if __name__ == "__main__":
    main(sys.argv[1:])
