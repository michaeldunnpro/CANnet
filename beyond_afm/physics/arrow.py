"""Arrow of time (README idea 3): are the unlabelled detections real sparks?

A real release rises fast and fades slowly; noise looks the same forwards and backwards. Each candidate
was fitted by simulated events forwards and in reverse (release.py bank); gain_fwd - gain_rev over their
sum is its arrow, about 0 for noise. The null is measured, not assumed: the same candidates search on
the movie turned upside down (-Z), where no calcium release can be. In classes of equal brightness, the
share of real releases among unlabelled candidates is
(mean arrow unlabelled - mean arrow null) / (mean arrow of labelled sparks - mean arrow null).

    python arrow.py null [--jobs 3]     # -> events/<sid>_null.npz
    python arrow.py share               # -> physics_arrow.csv
    python arrow.py flip [--jobs 3]     # the movie played backwards -> events/<sid>_flip.npz
    python arrow.py both                # -> physics_both.csv: forwards against backwards, the null that held up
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


def flip_one(sid):
    """The same movie played backwards, measured like the original. The candidates are the same places
    (the smoothing and the watershed know no direction of time), matched here by their peaks."""
    import events as ev
    from scipy.spatial import cKDTree
    f = R.EV / f"{sid}_flip.npz"
    if f.exists():
        return sid, "cached"
    t0 = time.time()
    Z = R.Zc(sid)[::-1].copy()
    S = smooth(Z + R.OFF)
    pts = np.load(OUT / "allmarks" / f"{sid}.npz")["pts"].copy()
    pts[:, 0] = len(Z) - 1 - pts[:, 0]
    L, seeds = ev.basins(S, pts)
    foot, pk = ev.footprint(S, Z + R.OFF, dog(Z), L, seeds)
    back = pk * [-1, 1, 1] + [len(Z) - 1, 0, 0]
    d, j = cKDTree(back).query(np.load(R.EV / f"{sid}.npz")["peaks"])
    np.savez(f, foot=foot[j], prop=ev.propagation(S, pk)[j], sim=R.sim_scores(Z, pk, json.load(open(R.PHYS)))[j], dist=d)
    return sid, f"{(d == 0).mean():.3f} of {len(d)} candidates at the identical voxel ({time.time() - t0:.0f} s)"


def cmd_both(a):
    """Forwards against backwards. A decider trained on the labelled movies of the other folds scores each
    candidate in the movie as recorded and played backwards. Noise that knows no direction of time wins either way
    equally often. Candidates are chosen by the better of their two scores, which favours neither. So
    share real = (share won forwards - 1/2) / (the same for labelled sparks - 1/2)."""
    import cv43
    import events as ev
    import pandas as pd
    E = cv43.load_all()
    K = "foot+prop+sim"
    FL = {}
    for s in ALL:
        n = np.load(R.EV / f"{s}_flip.npz")
        FL[s] = (np.concatenate([n["foot"], n["prop"], n["sim"]], 1), n["dist"])
    pf, pb = {s: 0 for s in ALL}, {s: 0 for s in ALL}
    for k in range(5):
        tr, te = cv43.split(k)
        X = np.concatenate([ev.features(E[s], K) for s in tr])
        y = np.concatenate([ev.train_labels(E[s], "plain") for s in tr])
        for seed in range(3):
            m = ev.make_model("gb", seed).fit(X[y >= 0], y[y >= 0])
            for s in te:
                pf[s] = pf[s] + m.predict_proba(ev.features(E[s], K))[:, 1] / 3
                pb[s] = pb[s] + m.predict_proba(FL[s][0])[:, 1] / 3
    T = []
    for s in ALL:
        p, l = E[s]["peaks"], E[s]["label"]
        Pn = p[l != 0]
        near = np.array([np.any((np.abs(Pn[:, 0] - q[0]) <= 30) & (np.abs(Pn[:, 1] - q[1]) <= 20) & (np.abs(Pn[:, 2] - q[2]) <= 20)) for q in p]) if len(Pn) else np.zeros(len(p), bool)
        T.append(pd.DataFrame(dict(sid=s, i=np.arange(len(p)), lab=l, near=near & (l == 0), fwd=pf[s], back=pb[s], ok=FL[s][1] <= 2, h=np.exp(E[s]["foot"][:, 0]),
                                   gain=E[s]["sim"][:, 0], gain_back=E[s]["sim"][:, 3])))
    D = pd.concat(T)
    D.to_csv(OUT / "physics_both.csv", index=False)
    D = D[D.ok]
    ids = np.array(ALL)
    W = np.random.default_rng(0).multinomial(len(ids), np.ones(len(ids)) / len(ids), 4000)
    for nm, f, b, cuts in (("decider probability", "fwd", "back", (0.02, 0.1, 0.3, 0.5, 0.7, 0.9)), ("simulated-spark gain (log)", "gain", "gain_back", (1.5, 2, 2.5, 3, 3.5, 4))):
        print(nm)
        edges = list(cuts) + [99]
        for lo, hi in list(zip(edges[:-1], edges[1:])):
            best = np.maximum(D[f], D[b])
            d = D[(best >= lo) & (best < hi)]
            win = lambda q: q.assign(w=(q[f] > q[b]) + 0.5 * (q[f] == q[b])).groupby("sid").w.agg(["sum", "count"]).reindex(ids).fillna(0).to_numpy()
            u, n, sp = win(d[(d.lab == 0) & ~d.near]), win(d[(d.lab == 0) & d.near]), win(d[d.lab == 1])
            sh = lambda w, A: (w @ A[:, 0]) / np.maximum(w @ A[:, 1], 1e-9)
            one = np.ones(len(ids))
            with np.errstate(all="ignore"):
                r = lambda w: (sh(w, u) - 0.5) / (sh(w, sp) - 0.5)
                q = np.nanpercentile(r(W.astype(float)), [2.5, 97.5])
            print(f"  {lo}-{hi}: sparks {int(sp[:, 1].sum())} won {sh(one, sp):.3f}; unlabelled alone {int(u[:, 1].sum())} won {sh(one, u):.3f}; "
                  f"beside an event {int(n[:, 1].sum())} won {sh(one, n):.3f}; share real {r(one):.2f} [{q[0]:.2f}, {q[1]:.2f}]")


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
    p.add_argument("cmd", choices=["null", "flip", "share", "decoy", "both"])
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--ids", nargs="*")
    a = p.parse_args()
    if a.cmd in ("null", "flip"):
        R.pool_run(null_one if a.cmd == "null" else flip_one, a)
    else:
        {"share": cmd_share, "decoy": cmd_decoy, "both": cmd_both}[a.cmd](a)
