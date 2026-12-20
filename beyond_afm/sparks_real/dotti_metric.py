"""Score spark instance masks with Dotti et al.'s own instance metric (IoMin >= 0.5; their
evaluation/metrics_tools.py, imported from a clone of github.com/dottipr/sparks_project).

    python beyond_afm/sparks_real/dotti_metric.py <dir of {movie}.npz with a 'sparks' instance volume>

Only the spark class is predicted, so puffs and waves count as "not detected" for their classes; the
spark precision and recall are directly comparable with their Table 2/3 (recall = labelled sparks
matched by a predicted spark, precision = predicted sparks matching a labelled spark, predictions on
undefined regions not counted).
"""
import os
import sys

import numpy as np

DRIVERS = os.environ.get("DOTTI_DRIVERS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "dotti"))
sys.path.insert(0, DRIVERS)
from dotti_common import (TEST_IDS, config, get_matches_summary, get_score_matrix, load_movie,  # noqa: E402
                          masks_to_instances_dict)

d = sys.argv[1]
ids = sys.argv[2:] or TEST_IDS
tot = dict(tp_ys=0, tot_ys=0, tp_preds=0, tot_preds=0, ignored=0)
for sid in ids:
    x, y, inst = load_movie(sid)
    yi = masks_to_instances_dict(instances_mask=inst, labels_mask=y, shift_ids=True)
    yi.pop("ignore", None)
    M = np.load(os.path.join(d, f"{sid}.npz"))["sparks"]
    pi = {"sparks": M, "puffs": np.zeros_like(M), "waves": np.zeros_like(M)}
    if M.max() == 0:
        tot["tot_ys"] += len(np.unique(yi["sparks"])) - 1
        continue
    sc = get_score_matrix(ys_instances=yi, preds_instances=pi)
    my, mp = get_matches_summary(ys_instances=yi, preds_instances=pi, scores=sc, ignore_mask=y == config.ignore_index)
    e = "sparks"
    tot["tp_ys"] += len(my[e][e])
    tot["tot_ys"] += len(my[e]["tot"])
    tot["tp_preds"] += len(mp[e][e])
    tot["tot_preds"] += len(mp[e]["tot"])
    tot["ignored"] += len(mp[e]["ignored"])
    print(sid, f"sparks {len(my[e][e])}/{len(my[e]['tot'])} found, {len(mp[e][e])}/{len(mp[e]['tot']) - len(mp[e]['ignored'])} correct",
          flush=True)
r = tot["tp_ys"] / max(1, tot["tot_ys"])
p = tot["tp_preds"] / max(1, tot["tot_preds"] - tot["ignored"])
print(f"sparks recall {tot['tp_ys']}/{tot['tot_ys']} = {r:.3f}, precision {tot['tp_preds']}/{tot['tot_preds'] - tot['ignored']} = "
      f"{p:.3f}, F1 {2 * p * r / max(p + r, 1e-9):.3f}")
