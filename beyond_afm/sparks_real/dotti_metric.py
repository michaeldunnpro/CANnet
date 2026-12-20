"""Score instance masks with Dotti et al.'s own instance metric (IoMin >= 0.5; their
evaluation/metrics_tools.py, imported from a clone of github.com/dottipr/sparks_project).

    python beyond_afm/sparks_real/dotti_metric.py <dir of {movie}.npz> [movie ids] [--out results.json]

Each npz holds a 'sparks' instance volume and, for a three-class method, 'puffs' and 'waves' volumes
too (missing classes count as "nothing predicted"). Their scorer sums the class volumes, so
overlapping classes are resolved (sparks, then waves, then puffs keep a voxel) and ids made unique
across classes first (exclusive_ids). Precision, recall and F1 per class, and their
average over the three classes, come from their get_metrics_from_summary, so they are directly
comparable with their Table 2/3 (recall = labelled events matched by a prediction of the same class,
precision = predictions matching a labelled event of their class, predictions on undefined regions
not counted).
"""
import json
import os
import sys

import numpy as np

DRIVERS = os.environ.get("DOTTI_DRIVERS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "dotti"))
sys.path.insert(0, DRIVERS)
from dotti_common import (TEST_IDS, config, get_matches_summary, get_metrics_from_summary,  # noqa: E402
                          get_score_matrix, load_movie, masks_to_instances_dict)



def exclusive_ids(pi, order=("sparks", "waves", "puffs")):
    """Their get_score_matrix sums the class volumes into one instance volume, so (as in their own
    post-processing) classes must not overlap and ids must be unique across classes: a voxel claimed
    by an earlier class in `order` is left out of later ones, and each class's ids are renumbered
    after the previous class's."""
    taken = np.zeros(next(iter(pi.values())).shape, bool)
    out, off = {}, 0
    for e in order:
        m = np.where(taken, 0, pi[e])
        ids = np.unique(m[m > 0])
        lut = np.zeros(int(pi[e].max()) + 1, np.int32)
        lut[ids] = np.arange(1, len(ids) + 1) + off
        out[e] = lut[m]
        off += len(ids)
        taken |= m > 0
    return out


args = sys.argv[1:]
out = None
if "--out" in args:
    i = args.index("--out")
    out = args[i + 1]
    args = args[:i] + args[i + 2:]
d = args[0]
ids = args[1:] or TEST_IDS
keys = ["tot_preds", "tp_preds", "ignored_preds", "unlabeled_preds", "tot_ys", "tp_ys", "undetected_ys"]
acc = {k: {e: 0 for e in config.event_types} for k in keys}
conf = {e: {f: 0 for f in list(config.event_types) + ["undetected"]} for e in config.event_types}  # labelled x matched by
pconf = {e: {f: 0 for f in list(config.event_types) + ["unlabeled", "ignored"]} for e in config.event_types}  # predicted x matched
for sid in ids:
    x, y, inst = load_movie(sid)
    yi = masks_to_instances_dict(instances_mask=inst, labels_mask=y, shift_ids=True)
    yi.pop("ignore", None)
    z = np.load(os.path.join(d, f"{sid}.npz"))
    M = z["sparks"]
    pi = exclusive_ids({e: (z[e] if e in z.files else np.zeros_like(M)) for e in ("sparks", "puffs", "waves")})
    sc = get_score_matrix(ys_instances=yi, preds_instances=pi)
    my, mp = get_matches_summary(ys_instances=yi, preds_instances=pi, scores=sc, ignore_mask=y == config.ignore_index)
    line = [sid]
    for e in config.event_types:
        vals = dict(tot_preds=len(mp[e]["tot"]), tp_preds=len(mp[e][e]), ignored_preds=len(mp[e]["ignored"]),
                    unlabeled_preds=len(mp[e]["unlabeled"]), tot_ys=len(my[e]["tot"]), tp_ys=len(my[e][e]),
                    undetected_ys=len(my[e]["undetected"]))
        for k, v in vals.items():
            acc[k][e] += v
        for f in conf[e]:
            conf[e][f] += len(my[e].get(f, ()))
        for f in pconf[e]:
            pconf[e][f] += len(mp[e].get(f, ()))
        line.append(f"{e} {vals['tp_ys']}/{vals['tot_ys']} found, {vals['tp_preds']}/{vals['tot_preds'] - vals['ignored_preds']} correct")
    print("  ".join(line), flush=True)
met = get_metrics_from_summary(**acc)
for e in ("sparks", "waves", "puffs", "average"):
    print(f"{e:8s} precision {met[e + '/precision']:.3f}  recall {met[e + '/recall']:.3f}  F1 {met[e + '/f1-score']:.3f}")
print("labelled events (rows) matched by predictions of class (columns):")
print("  " + " ".join(f"{f:>10s}" for f in conf["sparks"]))
for e, r in conf.items():
    print(f"  {e:8s}" + " ".join(f"{v:10d}" for v in r.values()))
print("predicted events (rows) matching labelled events of class (columns):")
print("  " + " ".join(f"{f:>10s}" for f in pconf["sparks"]))
for e, r in pconf.items():
    print(f"  {e:8s}" + " ".join(f"{v:10d}" for v in r.values()))
print("counts", json.dumps(acc))
if out:
    json.dump(dict(metrics=met, counts=acc, confusion=conf, pred_confusion=pconf), open(out, "w"), indent=1)
