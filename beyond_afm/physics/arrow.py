"""Arrow of time (README idea 3): are the unlabelled detections real sparks?

A real release rises fast and fades slowly; noise looks the same forwards and backwards. Each candidate
was fitted by simulated events forwards and in reverse (release.py bank); gain_fwd - gain_rev over their
sum is its arrow, about 0 for noise. The null is measured, not assumed: the same candidates search on
the movie turned upside down (-Z), where no calcium release can be. In classes of equal brightness, the
share of real releases among unlabelled candidates is
(mean arrow unlabelled - mean arrow null) / (mean arrow of labelled sparks - mean arrow null).

    python arrow.py null [--jobs 3]     # -> events/<sid>_null.npz
    python arrow.py share               # -> physics_arrow.csv
    python arrow.py decoy               # -> physics_decoy.csv: how many detections would noise alone give
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "sparks_real")]
import release as R  # noqa: E402
from common import ALL, OUT, dog, load, peaks3d, smooth  # noqa: E402

BINS = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 9.0)


def null_one(sid):
    import events as ev
    f = R.EV / f"{sid}_null.npz"
    if f.exists():
        return sid, "cached"
    t0 = time.time()
    Z = -R.Zc(sid)
    S = smooth(Z + R.OFF)
    D = dog(Z)
    L, seeds = ev.basins(S, peaks3d(D, 0.25))
    foot, pk = ev.footprint(S, Z + R.OFF, D, L, seeds)
    np.savez(f, foot=foot, prop=ev.propagation(S, pk), sim=R.sim_scores(Z, pk, json.load(open(R.PHYS))) if len(pk) else np.zeros((0, len(R.SFEATS))),
             peak=S[tuple(pk.T)], pts=pk, skew=float(((Z - Z.mean()) ** 3).mean() / Z.std() ** 3))
    return sid, f"{len(pk)} upside-down candidates ({time.time() - t0:.0f} s)"


def cmd_decoy(a):
    """Target-decoy count (Elias & Gygi 2007): a decider on footprint, propagation and simulated-event features,
    trained on the labelled movies of the other folds, is run on each held-out movie and on the same movie
    upside down. Whatever it calls a spark there is noise, so at every cut decoys / detections estimates the
    share of detections that are noise, whoever labelled them."""
    import cv43
    import events as ev
    import pandas as pd
    E = cv43.load_all()
    N = {s: np.load(R.EV / f"{s}_null.npz") for s in ALL}
    rows = []
    for k in range(5):
        tr, te = cv43.split(k)
        for seed in range(3):
            X = np.concatenate([ev.features(E[s], "foot+prop+sim") for s in tr])
            y = np.concatenate([ev.train_labels(E[s], "plain") for s in tr])
            m = ev.make_model("gb", seed).fit(X[y >= 0], y[y >= 0])
            for s in te:
                e, n = E[s], N[s]
                for decoy, F, lab, arrow, h in ((0, ev.features(e, "foot+prop+sim"), e["label"], e["sim"][:, R.SFEATS.index("s_arrow_rel")], np.exp(e["foot"][:, 0])),
                                                (1, np.concatenate([n["foot"], n["prop"], n["sim"]], 1), np.zeros(len(n["foot"])), n["sim"][:, R.SFEATS.index("s_arrow_rel")], n["peak"])):
                    if len(F):
                        P = m.predict_proba(F)
                        rows.append(pd.DataFrame(dict(sid=s, i=np.arange(len(F)), decoy=decoy, seed=seed, p=P[:, 1], top=P.argmax(1), lab=lab, arrow=arrow, h=h)))
    D = pd.concat(rows).groupby(["sid", "decoy", "i"], as_index=False).mean()
    D.to_csv(OUT / "physics_decoy.csv", index=False)
    print("cut  detections  labelled sparks  unlabelled  decoys  decoys/detections  arrow: labelled unlabelled decoy")
    for c in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98):
        d = D[(D.p >= c) & (D.top == 1)]
        t, z = d[d.decoy == 0], d[d.decoy == 1]
        print(f"{c}  {len(t)}  {(t.lab == 1).sum()}  {(t.lab == 0).sum()}  {len(z)}  {len(z) / max(len(t), 1):.3f}  "
              f"{t[t.lab == 1].arrow.mean():.3f} {t[t.lab == 0].arrow.mean():.3f} {z.arrow.mean():.3f}")


def cmd_share(a):
    import pandas as pd
    ia = R.SFEATS.index("s_arrow_rel")
    T = []
    for s in ALL:
        e = np.load(R.EV / f"{s}.npz")
        sm = np.load(R.EV / f"{s}_sim.npy")
        nl = np.load(R.EV / f"{s}_null.npz")
        T.append(pd.DataFrame(dict(sid=s, h=np.exp(e["foot"][:, 0]), arrow=sm[:, ia], lab=e["c_label"], touch=False)))
        # an unlabelled candidate within 30 frames and 20 px of any labelled event may be its edge: set apart
        p, l = e["peaks"], e["c_label"]
        Pn = p[l != 0]
        near = np.array([np.any((np.abs(Pn[:, 0] - q[0]) <= 30) & (np.abs(Pn[:, 1] - q[1]) <= 20) & (np.abs(Pn[:, 2] - q[2]) <= 20))
                         for q in p]) if len(Pn) else np.zeros(len(p), bool)
        T[-1]["touch"] = near & (l == 0)
        T.append(pd.DataFrame(dict(sid=s, h=nl["peak"], arrow=nl["sim"][:, ia], lab=9, touch=False)))
    D = pd.concat(T)
    D["bin"] = np.digitize(D.h, BINS) - 1
    rng = np.random.default_rng(0)
    out = []
    for b in range(len(BINS) - 1):
        d = D[D.bin == b]
        grp = {"unlabelled": d[(d.lab == 0) & ~d.touch], "spark": d[d.lab == 1], "null": d[d.lab == 9], "puff": d[d.lab == 3]}
        ids = np.array(ALL)
        A = {k: g.groupby("sid").arrow.agg(["sum", "count"]).reindex(ids).fillna(0).to_numpy() for k, g in grp.items()}
        W = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), 2000)

        def share(w):
            m = {k: (w @ v[:, 0]) / np.maximum(w @ v[:, 1], 1e-9) for k, v in A.items()}
            return (m["unlabelled"] - m["null"]) / (m["spark"] - m["null"])
        with np.errstate(all="ignore"):
            bs = share(W.astype(float))
            c = share(np.ones(len(ids)))
        nu, nn = len(grp["unlabelled"]), len(grp["null"])
        out.append(dict(brightness=f"{BINS[b]}-{BINS[b + 1]}", **{f"n_{k}": len(g) for k, g in grp.items()},
                        **{f"arrow_{k}": g.arrow.mean() for k, g in grp.items()}, share_real=c, lo=np.nanpercentile(bs, 2.5),
                        hi=np.nanpercentile(bs, 97.5), excess_share=1 - nn / max(nu, 1)))
    df = pd.DataFrame(out)
    df.to_csv(OUT / "physics_arrow.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["null", "share", "decoy"])
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--ids", nargs="*")
    a = p.parse_args()
    R.pool_run(null_one, a) if a.cmd == "null" else (cmd_share if a.cmd == "share" else cmd_decoy)(a)
