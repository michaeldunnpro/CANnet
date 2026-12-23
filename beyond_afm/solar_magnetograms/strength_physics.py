"""Per held-out window: what a physical limit on field strength could use to correct the predicted strength (exploratory).

    python beyond_afm/solar_magnetograms/strength_physics.py out.csv

A flux tube in balance with the gas around it is limited to about 1.5 kG, so the strongest unspotted places of any region should
be alike. If they are, the top of a predicted map says by how much that map is off. This writes the numbers for that test.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solar_bright_points")]
import common as C  # noqa: E402
import evaluate as E  # noqa: E402

ARM = "calcium_ar&calcium_ar4k_mean"


def one(j):
    h, o, kind = j
    d, p = C.load(h), E.maps(ARM, h, o)[0][0]
    ok, v = d["ok"][0], np.abs(d["v"][0])
    m = ok & ~ndimage.binary_dilation(d["spot"], iterations=8)
    s = 1 / 0.107 / 2.355
    ps, vs = C.smooth_ok(p, ok, s), C.smooth_ok(v, ok, s)
    k = m & (ps >= np.percentile(ps[m], 95))
    r = dict(hour=h, group=d["meta"]["group"], kind=kind, mu=d["meta"]["mu"], ratio=ps[k].sum() / vs[k].sum(), strong=(vs[m] > 1).mean(), pred_strong=(ps[m] > 1).mean(), pred_mean=ps[m].mean(), meas_mean=vs[m].mean())
    for q in (99, 99.5, 99.9):
        r[f"pred_{q}"], r[f"meas_{q}"] = np.percentile(ps[m], q), np.percentile(vs[m], q)
    return r


if __name__ == "__main__":
    import pandas as pd
    J = [(h, o, "sp") for h, o in C.sp_tests()] + [(h, o, "old") for o, f in enumerate(C.folds()) for h in f]
    with Pool(3) as p:
        pd.DataFrame(p.map(one, J)).to_csv(sys.argv[1], index=False)
