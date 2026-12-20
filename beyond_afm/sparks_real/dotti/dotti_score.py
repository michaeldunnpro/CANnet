"""Score class-probability volumes (4, T, H, W: background, sparks, waves, puffs) with Dotti et al.'s
own post-processing and instance metric (IoMin >= 0.5).
    python dotti_score.py <dir with {id}_raw.npz> [--mode full|train] [--out results.json]"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotti_common import (TEST_IDS, config, get_matches_summary, get_metrics_from_summary, get_score_matrix,  # noqa: E402
                          load_movie, masks_to_instances_dict, process_raw_predictions)

p = argparse.ArgumentParser()
p.add_argument("pred_dir")
p.add_argument("--mode", default="full")
p.add_argument("--ids", nargs="*", default=TEST_IDS)
p.add_argument("--out")
a = p.parse_args()
keys = ["tot_preds", "tp_preds", "ignored_preds", "unlabeled_preds", "tot_ys", "tp_ys", "undetected_ys"]
acc = {k: {e: 0 for e in config.event_types} for k in keys}
per_movie = {}
for sid in a.ids:
    t = time.time()
    x, y, inst = load_movie(sid)
    p = np.load(os.path.join(a.pred_dir, f"{sid}_raw.npz"))["p"].astype(np.float32)
    yi = masks_to_instances_dict(instances_mask=inst, labels_mask=y, shift_ids=True)
    yi.pop("ignore", None)
    raw = {"sparks": p[1], "puffs": p[3], "waves": p[2]}
    pi, seg, coords = process_raw_predictions(raw_preds_dict=raw, input_movie=x, training_mode=(a.mode == "train"))
    sc = get_score_matrix(ys_instances=yi, preds_instances=pi)
    my, mp = get_matches_summary(ys_instances=yi, preds_instances=pi, scores=sc, ignore_mask=y == config.ignore_index)
    m = {}
    for e in config.event_types:
        vals = dict(tot_preds=len(mp[e]["tot"]), tp_preds=len(mp[e][e]), ignored_preds=len(mp[e]["ignored"]),
                    unlabeled_preds=len(mp[e]["unlabeled"]), tot_ys=len(my[e]["tot"]), tp_ys=len(my[e][e]),
                    undetected_ys=len(my[e]["undetected"]))
        for k, v in vals.items():
            acc[k][e] += v
        m[e] = vals
    per_movie[sid] = m
    np.savez_compressed(os.path.join(a.pred_dir, f"{sid}_inst_{a.mode}.npz"), sparks=pi["sparks"].astype(np.int32),
                        puffs=pi["puffs"].astype(np.int32), waves=pi["waves"].astype(np.int32),
                        peaks=np.array(coords.get("sparks", []), dtype=np.int32).reshape(-1, 3))
    s = m["sparks"]
    print(f"{sid}: sparks {s['tp_ys']}/{s['tot_ys']} found, {s['tp_preds']}/{s['tot_preds'] - s['ignored_preds']} correct  ({time.time() - t:.0f} s)", flush=True)
met = get_metrics_from_summary(**acc)
print(json.dumps({k: round(v, 4) for k, v in met.items() if k.startswith(("sparks", "puffs", "waves", "average"))}, indent=1))
print("counts", json.dumps(acc))
if a.out:
    json.dump(dict(metrics=met, counts=acc, per_movie=per_movie), open(a.out, "w"), indent=1)
