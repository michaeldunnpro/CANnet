"""Look at the confident spark detections nobody labelled (after arrow.py both).

    python unlabelled.py          # -> physics_unlabelled.npz: average movies and time courses of three groups
    python unlabelled.py rescore  # how many of the round-5 system's "false" sparks are real; review list for experts

Groups (selected by the better of the forwards and backwards scores, so direction plays no part):
lab = labelled sparks with score >= 0.7; un = same score, no expert label of any kind within 15 frames and 10 px;
weak = score < 0.02, peak >= 1.5, no label nearby (every 12th).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "sparks_real")]
import release as R  # noqa: E402
from common import OUT, load  # noqa: E402

HW, T0, T1 = 12, 20, 40


def main():
    B = pd.read_csv(OUT / "physics_both.csv", dtype={"sid": str})
    B["sid"] = B.sid.str.zfill(2)
    B["best"] = B[["fwd", "back"]].max(axis=1)
    B["touch"] = False
    avg, tr, who = {}, {}, {}
    for s, g in B.groupby("sid"):
        pk = np.load(R.EV / f"{s}.npz")["peaks"][g.i.values]
        cls = load(s)[1]
        T, H, W = cls.shape
        Z = np.load(OUT / "z" / f"{s}.npy", mmap_mode="r")
        for ix, (t, y, x) in zip(g.index, pk):
            r = B.loc[ix]
            if r.lab == 0:
                B.loc[ix, "touch"] = touch = bool((cls[max(0, t - 15):t + 16, max(0, y - 10):y + 11, max(0, x - 10):x + 11] > 0).any())
            alone = r.lab == 0 and not r.near and not touch
            k = "lab" if r.lab == 1 and r.best >= .7 else "un" if alone and r.best >= .7 else "weak" if alone and r.best < .02 and r.h > 1.5 and ix % 12 == 0 else None
            if k and T0 <= t < T - T1 and HW <= y < H - HW and HW <= x < W - HW:
                w = np.asarray(Z[t - T0:t + T1 + 1, y - HW:y + HW + 1, x - HW:x + HW + 1], np.float32) - R.OFF
                avg[k] = avg.get(k, 0) + w
                tr.setdefault(k, []).append(w[:, HW - 1:HW + 2, HW - 1:HW + 2].mean((1, 2)))
                who.setdefault(k, []).append((int(s), t, y, x))
    B.to_csv(OUT / "physics_both.csv", index=False)
    for lo, hi in ((.02, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 2)):
        q = B[(B.best >= lo) & (B.best < hi) & (B.lab == 0) & ~B.near & ~B.touch]
        print(f"score {lo}-{hi}, no label of any kind nearby: {len(q)} in {q.sid.nunique()} movies (largest share of one movie "
              f"{q.sid.value_counts().iloc[0] / len(q):.2f}), won forwards {((q.fwd > q.back) + .5 * (q.fwd == q.back)).mean():.3f}")
    for k, a in avg.items():
        a = a / len(tr[k])
        print(k, len(tr[k]), "time course at the site, frames -6 to +18:", np.round(a[14:40:2, HW - 1:HW + 2, HW - 1:HW + 2].mean((1, 2)), 2).tolist(),
              "width at half height, peak and +8 frames (um):", [round(float((a[T0 + q, HW] > .5 * a[T0 + q, HW].max()).sum() * .2), 2) for q in (0, 8)])
    np.savez(OUT / "physics_unlabelled.npz", **{f"avg_{k}": v / len(tr[k]) for k, v in avg.items()}, **{f"tr_{k}": np.array(v) for k, v in tr.items()},
             **{f"who_{k}": np.array(v) for k, v in who.items()})


def rescore():
    """The yardstick system's spark detections over the 43 held-out movies, sorted by what the experts drew
    there. For the ones with no label of any kind nearby, the real share comes from the forwards-backwards
    test in their score class (capped to 0..1)."""
    import cv43
    from common import ALL
    cv43.BY, cv43.CUTRULE, cv43.GRID = "prob", "bag", cv43.PGRID
    E = cv43.load_all()
    B = pd.read_csv(OUT / "physics_both.csv", dtype={"sid": str})
    B["sid"] = B.sid.str.zfill(2)
    B["best"] = B[["fwd", "back"]].max(axis=1)
    B["win"] = (B.fwd > B.back) + 0.5 * (B.fwd == B.back)
    edges = [0, .02, .1, .3, .5, .7, .9, 2]
    B["bin"] = np.digitize(B.best, edges) - 1
    B["alone"] = (B.lab == 0) & ~B.near & ~B.touch
    name = "avg:gb_fccp,gb_fccp@1,gb_fccp@2"
    det = {}
    for k in range(5):
        RT, RH = cv43.load_fold(name, k)
        pred, _, cuts, _ = cv43.choose_and_apply(E, RT, RH, cv43.load_merge(k), "f1_one")
        for s, v in pred.items():
            det[s] = v == 1
    B["det"] = np.concatenate([det[s] for s in sorted(ALL)]) if (B.sid.drop_duplicates().tolist() == sorted(ALL)) else None
    ids = sorted(ALL)
    W = np.r_[np.ones((1, len(ids))), np.random.default_rng(0).multinomial(len(ids), np.ones(len(ids)) / len(ids), 4000)]

    def tab(q):  # (movies, bins) sums of wins and counts
        g = q.groupby(["sid", "bin"]).win.agg(["sum", "count"])
        ix = pd.MultiIndex.from_product([ids, range(7)])
        g = g.reindex(ix).fillna(0)
        return g["sum"].to_numpy().reshape(-1, 7), g["count"].to_numpy().reshape(-1, 7)
    uw, un = tab(B[B.alone])
    sw, sn = tab(B[B.lab == 1])
    _, dn = tab(B[B.alone & B.det])
    with np.errstate(all="ignore"):
        qu, qs = (W @ uw) / (W @ un), (W @ sw) / (W @ sn)
        share = np.nan_to_num(np.clip((qu - .5) / (qs - .5), 0, 1))
        share[:, 0] = 0
    real = ((W @ dn) * share).sum(1)
    d = B[B.det]
    c = lambda m: np.array([m[d.sid == s].sum() for s in ids])
    n, tp = W @ c(np.ones(len(d), bool)), W @ c((d.lab == 1).to_numpy())
    alone = W @ c(d.alone.to_numpy())
    f = lambda v: f"{v[0]:.3f} [{np.percentile(v[1:], 2.5):.3f}, {np.percentile(v[1:], 97.5):.3f}]"
    print(f"spark detections {len(d)}: on a labelled spark {(d.lab == 1).sum()}, on a puff or wave {(d.lab > 1).sum()}, undefined {(d.lab == -1).sum()}, "
          f"beside an event {((d.lab == 0) & ~d.alone).sum()}, no label nearby {d.alone.sum()}")
    print("per score class, no label nearby:", dn.sum(0).astype(int).tolist(), "real share", np.round(share[0], 2).tolist())
    print("real share of the detections with no label nearby", f(real / alone))
    print("precision by the labels", f(tp / n), "with the estimated real ones counted", f((tp + real) / n))
    print("their score alone: won forwards", f"{d[d.alone].win.mean():.3f}", "labelled:", f"{d[d.lab == 1].win.mean():.3f}")
    r = B[B.alone & (B.best >= .7)].sort_values("fwd", ascending=False)
    pk = {s: np.load(R.EV / f"{s}.npz")["peaks"] for s in r.sid.unique()}
    P = np.array([pk[s][i] for s, i in zip(r.sid, r.i)])
    out = pd.DataFrame(dict(movie=r.sid.to_numpy(), frame=P[:, 0], time_ms=np.round(P[:, 0] * 6.8, 1), row_px=P[:, 1], column_px=P[:, 2],
                            brightness_in_noise_units=r.h.round(2).to_numpy(), spark_score=r.fwd.round(3).to_numpy(), score_played_backwards=r.back.round(3).to_numpy()))
    out.to_csv(OUT / "unlabelled_sparks_for_review.csv", index=False)
    print(len(out), "in the review list")


if __name__ == "__main__":
    rescore() if sys.argv[1:] == ["rescore"] else main()
