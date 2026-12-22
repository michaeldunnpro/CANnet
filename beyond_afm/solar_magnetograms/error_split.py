"""Where the remaining strength error sits: in one factor per hour, in the curve, or in single places.

    python beyond_afm/solar_magnetograms/error_split.py --arm unet_scale_s0

At 1 arcsec, outside spots, where |V| is really above 1 % or predicted above 1 %: rms of log(predicted / measured),
as predicted, with each hour's one best factor taken out (an oracle, not available on a new region), and the
same for a second magnetogram minutes later (the floor). Also the prediction's mean ratio by measured strength.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import evaluate as E  # noqa: E402

BINS = [1, 2, 4, 8, 16]


def smooth(a, ok):
    return C.smooth_ok(a, ok, 1.0 / 0.107 / 2.355)


def logs(p, v, use):
    q = use & (np.maximum(p, v) > 1)
    return np.log(np.maximum(p[q], 0.2) / np.maximum(v[q], 0.2)), v[q]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--arm", default="unet_scale_s0")
    a = a.parse_args()
    R = []
    for o, f in enumerate(C.folds()):
        for h in f:
            M = E.maps(a.arm, h, o)
            if M is None:
                continue
            d = C.load(h)
            net, rep = [], []
            for i in range(0, len(d["v"]), 3):
                ok = d["ok"][i] & ~d["spot"]
                use = ndimage.binary_erosion(ok, iterations=5)
                v = smooth(np.abs(d["v"][i]), ok)
                net.append(logs(smooth(M[0][i], ok), v, use))
                j = i + 1 if i + 1 < len(d["v"]) else i - 1
                if j >= 0:
                    rep.append(logs(smooth(np.abs(d["v"][j]), d["ok"][j] & ok), v, use & ndimage.binary_erosion(d["ok"][j], iterations=5)))
            l, v = map(np.concatenate, zip(*net))
            if len(l) < 500:
                continue
            k = np.concatenate([q[0] for q in rep]) if rep else np.array([np.nan])
            r = dict(hour=h, group=d["meta"]["group"], n=len(l), factor=np.exp(np.median(l)), rms=np.sqrt((l ** 2).mean()), rms_oracle=l.std(), rms_repeat=np.sqrt((k ** 2).mean()),
                     within=(abs(l) < np.log(1.5)).mean(), within_oracle=(abs(l - np.median(l)) < np.log(1.5)).mean(), within_repeat=(abs(k) < np.log(1.5)).mean())
            for lo, hi in zip(BINS, BINS[1:]):
                q = (v >= lo) & (v < hi)
                r[f"{lo}-{hi}%"] = np.exp(np.median(l[q])) if q.sum() > 200 else np.nan
            R.append(r)
    T = pd.DataFrame(R).set_index("hour")
    T.to_csv(C.OUT / f"error_split_{a.arm}.csv")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(T.round(2).to_string())
    print(T.drop(columns=["group", "n"]).median().round(3).to_string())


if __name__ == "__main__":
    main()
