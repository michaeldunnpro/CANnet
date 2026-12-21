"""Lessons from the calcium sparks brought back to solar bright points (round 5, 2026-12-20).

The same LoG candidates and magnetogram labels as magnetic_rescore.py (brightest LoG maxima per frame,
label = |V| on the G-band grid within 2 px). What changes is how a candidate is decided:

  hand      gradient boosting on footprint features measured from the crop, no CNN: radial profile,
            lane depth, Crockett et al.'s compass and four-direction gradient tests, size and shape
            at half maximum, the frames a minute before and after. On sparks, boosting on footprint
            features was the best spark decider.
  +ctx      the candidates around it in the same frame (how many within 8, 16, 32 px, how its LoG
            ranks among them): bright points sit in clusters along the network.
  qnorm     every feature turned into its rank within the frame (the sparks lesson that scores shift
            between pools of movies; here contrast and seeing shift between days).
  track     candidates linked frame to frame (within 3 px), and each one decided with the mean
            first-stage score of its track: decide events, not marks.
  rankavg   the CNN's and the boosted model's per-frame ranks averaged (no training).

Train: 2007-09-10 12 UT + 2007-02-27 13 UT (as the best CNN); choose: 13 UT left half; test: the
four held-out hours. Scored by real_benchmark.py (precision at k per frame on |V| >= T, recall of
reference bright points), and once more after removing a detection within 4 px of a better one, so
that two detections on one flux element count once.

    python beyond_afm/solar_bright_points/decide_more.py feats
    python beyond_afm/solar_bright_points/decide_more.py run
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "prototype"), str(HERE.parent), str(HERE), str(REPO / "reject"), str(REPO / "unet")]
import magnetic_rescore as MR  # noqa: E402
import real_benchmark as RB  # noqa: E402

OUT = REPO / "out" / "beyond_afm" / "solar_real" / "decide_more"
SETS = ["train", "plage", "val", "test", "test2", "nov16", "clf_right"]
TEST_SETS = ["test", "test2", "nov16", "clf_right"]
EXTRA = ["train11", "quiet2", "quiet3"]  # rounds 6-7: more quiet-Sun hours (2007-09-10 11 UT, 2007-01-04 05 UT, 2007-01-01 05 UT)
from more_hours import registry as _more  # noqa: E402  (round 8)
EXTRA += list(_more())
H = 16
yy, xx = np.mgrid[-H:H, -H:H]
RR = np.hypot(yy, xx)


def ring(c, r0, r1):
    m = (RR >= r0) & (RR < r1)
    return c[:, m].mean(1)


def hand_features(z):
    """Footprint features of each candidate from its three 32 x 32 crops (t - 1 min, t, t + 1 min)."""
    C = z["crops"].astype(np.float32)
    c, p, n = C[:, 1], C[:, 0], C[:, 2]
    N = len(c)
    I3 = c[:, H - 1:H + 2, H - 1:H + 2].mean((1, 2))
    med = np.median(c.reshape(N, -1), 1)
    sd = c.reshape(N, -1).std(1) + 1e-3
    prof = np.stack([ring(c, a, b) for a, b in ((1, 2), (2, 3), (3, 4), (4, 6), (6, 9), (9, 14))], 1)
    disk6 = RR <= 6
    lmin = c[:, disk6].min(1)
    # Crockett et al. 2010: a lane within 7 px in each of N, S, E, W; steep edges in all four orientations
    rays = []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rays.append(np.stack([c[:, H + dy * r, H + dx * r] for r in range(1, 8)], 1).min(1))
    rays = np.stack(rays, 1) - I3[:, None]
    grads = []
    for dy, dx in ((0, 1), (1, 1), (1, 0), (1, -1)):
        line = np.stack([c[:, H + dy * r, H + dx * r] for r in range(-5, 6)], 1)
        grads.append(np.abs(np.diff(line, axis=1)).max(1))
    grads = np.stack(grads, 1)
    half = (I3 + lmin) / 2
    above = (c > half[:, None, None]) & (RR <= 8)[None]
    area = above.sum((1, 2)).astype(np.float32)
    w = above.astype(np.float32)
    s = w.sum((1, 2)) + 1e-6
    my, mx = (w * yy).sum((1, 2)) / s, (w * xx).sum((1, 2)) / s
    vyy = (w * (yy - my[:, None, None]) ** 2).sum((1, 2)) / s
    vxx = (w * (xx - mx[:, None, None]) ** 2).sum((1, 2)) / s
    vxy = (w * (yy - my[:, None, None]) * (xx - mx[:, None, None])).sum((1, 2)) / s
    tr, det = vyy + vxx, vyy * vxx - vxy ** 2
    l1 = tr / 2 + np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l2 = tr / 2 - np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    p3 = p[:, H - 1:H + 2, H - 1:H + 2].mean((1, 2))
    n3 = n[:, H - 1:H + 2, H - 1:H + 2].mean((1, 2))
    p5 = p[:, H - 2:H + 3, H - 2:H + 3].max((1, 2))
    n5 = n[:, H - 2:H + 3, H - 2:H + 3].max((1, 2))
    F = {
        "log_score": z["pts"][:, 2], "I3": I3, "I3_med": (I3 - med) / sd, "I0_I3": c[:, H, H] - I3, "med": med, "sd": sd,
        **{f"prof{i}": I3 - prof[:, i] for i in range(prof.shape[1])},
        "lane_depth": I3 - lmin, "lane_med": med - lmin,
        "compass_worst": rays.max(1), "compass_mean": rays.mean(1),
        "grad_min": grads.min(1), "grad_mean": grads.mean(1), "grad_ratio": grads.min(1) / (grads.max(1) + 1e-6),
        "area_half": area, "elong": np.sqrt(np.maximum(l2, 0) / np.maximum(l1, 1e-6)), "off_c": np.hypot(my, mx),
        "prev_d": p3 - I3, "next_d": n3 - I3, "prev_max": p5 - med, "next_max": n5 - med,
        "persist": np.minimum(p3, n3) - med,
    }
    return pd.DataFrame(F)


def context(z, F):
    """Same-frame neighbours: how many candidates within 8 / 16 / 32 px, and how this one's LoG ranks
    among those within 16 px."""
    out = np.zeros((len(F), 5), np.float32)
    for t in np.unique(z["frame"]):
        i = np.nonzero(z["frame"] == t)[0]
        P = z["pts"][i, :2]
        tree = cKDTree(P)
        s = z["pts"][i, 2]
        for j, r in enumerate((8, 16, 32)):
            out[i, j] = np.array([len(v) - 1 for v in tree.query_ball_point(P, r)])
        nb = tree.query_ball_point(P, 16)
        out[i, 3] = [np.mean(s[v] < s[q]) for q, v in enumerate(nb)]
        out[i, 4] = [np.mean(s[v]) / s[q] for q, v in enumerate(nb)]
    return pd.DataFrame(out, columns=["n8", "n16", "n32", "rank16", "mean16_rel"], index=F.index)


def qnorm(z, F):
    """Each feature as its rank (0-1) within the frame."""
    Q = F.astype(np.float64).copy()
    for t in np.unique(z["frame"]):
        i = np.nonzero(z["frame"] == t)[0]
        Q.iloc[i] = F.iloc[i].rank(pct=True).values
    return Q


def tracks(z, r=3.0):
    """Track id per candidate: mutual nearest neighbours within r px in consecutive frames, chained."""
    fr = z["frame"]
    parent = np.arange(len(fr))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    ts = np.unique(fr)
    for t0, t1 in zip(ts[:-1], ts[1:]):
        i, j = np.nonzero(fr == t0)[0], np.nonzero(fr == t1)[0]
        if not len(i) or not len(j):
            continue
        d1, a1 = cKDTree(z["pts"][j, :2]).query(z["pts"][i, :2])
        d2, a2 = cKDTree(z["pts"][i, :2]).query(z["pts"][j, :2])
        for q in range(len(i)):
            if d1[q] <= r and a2[a1[q]] == q:
                parent[find(i[q])] = find(j[a1[q]])
    return np.array([find(a) for a in range(len(fr))])


def track_feats(tid, s):
    """Per candidate: its track's length, and the mean, max and min of score s over the track."""
    u, inv, cnt = np.unique(tid, return_inverse=True, return_counts=True)
    mean = np.bincount(inv, s) / cnt
    mx = np.full(len(u), -np.inf)
    np.maximum.at(mx, inv, s)
    mn = np.full(len(u), np.inf)
    np.minimum.at(mn, inv, s)
    return pd.DataFrame(dict(tr_len=cnt[inv], tr_mean=mean[inv], tr_max=mx[inv], tr_min=mn[inv]))


def cmd_feats(a):
    OUT.mkdir(parents=True, exist_ok=True)
    for nm in a.only or SETS:
        z = np.load(MR.OUT / f"{nm}.npz")
        F = hand_features(z)
        F = pd.concat([F, context(z, F)], axis=1)
        F["frame"], F["label"], F["track"] = z["frame"], z["label"], tracks(z)
        F.to_pickle(OUT / f"{nm}.pkl")
        tl = F.groupby("track").size()
        print(f"{nm}: {len(F)} candidates, {F.shape[1] - 3} features, tracks mean length {tl.mean():.2f} "
              f"(>= 3 frames: {np.mean(tl >= 3):.2f})", flush=True)


HAND = None


def cols(kind, F):
    ctx = ["n8", "n16", "n32", "rank16", "mean16_rel"]
    base = [c for c in F.columns if c not in ctx + ["frame", "label", "track", "set"]]
    return base + (ctx if "ctx" in kind else [])


def gb(seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                          early_stopping=False, random_state=seed)


def auc(s, y):
    from sklearn.metrics import roc_auc_score
    k = y >= 0
    return roc_auc_score(y[k] == 1, s[k])


def cnn_scores(nm, tag="plain_plage"):
    import torch
    from cascade import load_clf, score
    f = OUT / f"cnn_{tag}_{nm}.npy"
    if f.exists():
        return np.load(f)
    torch.set_num_threads(2)
    net = load_clf(MR.OUT / f"clf_{tag}.pt")[0]
    p = score(net, np.load(MR.OUT / f"{nm}.npz")["crops"].astype(np.float32))
    np.save(f, p)
    return p


def cmd_cnnoof(a):
    """The CNN's score as a feature, out of fold: each training hour's frames are split into a first and a
    second half; a CNN (magnetic_rescore.py's recipe) is trained on one half of both training hours and
    scores the other half. Other sets get the mean of the two CNNs. -> cnn_oof_<set>.npy."""
    import torch
    from torch import nn
    from cascade import SpotClassifier, roc_auc, score
    torch.set_num_threads(a.threads)
    if a.score_only:  # the two saved nets score the hours that have no out-of-fold CNN score yet
        nets = []
        for f in (0, 1):
            sd = torch.load(OUT / f"cnn_oof_net{f}.pt", map_location="cpu")
            n = SpotClassifier(sd[next(k for k in sd if k.endswith("weight"))].shape[1], 16)
            n.load_state_dict(sd)
            nets.append(n.eval())
        for nm in a.only or EXTRA:
            if (MR.OUT / f"{nm}.npz").exists() and not (OUT / f"cnn_oof_{nm}.npy").exists():
                c = np.load(MR.OUT / f"{nm}.npz")["crops"].astype(np.float32)
                np.save(OUT / f"cnn_oof_{nm}.npy", np.mean([score(n, c) for n in nets], 0))
                print(f"scored {nm}", flush=True)
        return
    tr = {nm: np.load(MR.OUT / f"{nm}.npz") for nm in ("train", "plage")}
    half = {nm: z["frame"] > np.median(np.unique(z["frame"])) for nm, z in tr.items()}
    nets = []
    oof = {nm: np.zeros(len(z["label"]), np.float32) for nm, z in tr.items()}
    for f in (0, 1):
        torch.manual_seed(f)
        g = torch.Generator().manual_seed(f)
        sel = {nm: (half[nm] != bool(f)) & (z["label"] >= 0) for nm, z in tr.items()}
        x = torch.from_numpy(np.concatenate([tr[nm]["crops"][sel[nm]] for nm in tr]).astype(np.float32))
        y = torch.from_numpy(np.concatenate([tr[nm]["label"][sel[nm]] for nm in tr]).astype(np.float32))
        net = SpotClassifier(x.shape[1], 16)
        pos = float(y.mean())
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        batch, epochs = 256, a.epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (len(x) // batch))
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(x), generator=g)
            for i in range(0, len(x) - batch + 1, batch):
                idx = perm[i:i + batch]
                loss = lossf(net(MR._augment(x[idx], g, False)), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        for nm, z in tr.items():
            k = half[nm] == bool(f)
            oof[nm][k] = score(net, z["crops"][k].astype(np.float32))
            lab = z["label"][k]
            print(f"fold {f}: {nm} held-out half AUC {roc_auc(oof[nm][k][lab >= 0], lab[lab >= 0] == 1):.3f}", flush=True)
        nets.append(net)
        torch.save(net.state_dict(), OUT / f"cnn_oof_net{f}.pt")
    for nm in tr:
        np.save(OUT / f"cnn_oof_{nm}.npy", oof[nm])
    for nm in SETS + EXTRA:
        if nm in tr or not (MR.OUT / f"{nm}.npz").exists():
            continue
        c = np.load(MR.OUT / f"{nm}.npz")["crops"].astype(np.float32)
        np.save(OUT / f"cnn_oof_{nm}.npy", np.mean([score(n, c) for n in nets], 0))
        print(f"scored {nm}", flush=True)


def frame_rank(frame, s):
    r = np.zeros(len(s))
    for t in np.unique(frame):
        i = np.nonzero(frame == t)[0]
        r[i] = pd.Series(s[i]).rank(pct=True).values
    return r


def label_precision(frame, s, y, ks=(30, 75, 150)):
    """Share of the top-k candidates per frame whose magnetogram label is 1 (unlabelled ones, -1, count
    as not magnetic): a cruder twin of the benchmark's precision at k, for hours without a benchmark."""
    out = []
    for k in ks:
        v = []
        for t in np.unique(frame):
            i = np.nonzero(frame == t)[0]
            top = i[np.argsort(-s[i])[:k]]
            v.append(np.mean(y[top] == 1))
        out.append(np.mean(v))
    return out


MOV = ["prof1", "prof2", "prof4", "med", "sd", "I3", "grad_mean", "lane_depth", "log_score"]


def frame_context(F):
    """The sparks' movie-level context brought back (round 6): per frame, the median of the key footprint
    features over the 200 strongest LoG candidates, and each candidate's difference from it. Seeing and
    contrast change from frame to frame and day to day; cells differ from movie to movie."""
    out = np.zeros((len(F), 2 * len(MOV)), np.float32)
    V = F[MOV].values.astype(np.float64)
    fr = F.frame.values
    for t in np.unique(fr):
        i = np.nonzero(fr == t)[0]
        top = i[np.argsort(-F.log_score.values[i])[:200]]
        med = np.median(V[top], 0)
        out[i, :len(MOV)] = med
        out[i, len(MOV):] = V[i] - med
    return pd.DataFrame(out, columns=[f"fmed_{c}" for c in MOV] + [f"frel_{c}" for c in MOV], index=F.index)


def design(kind, nm, D):
    X = qnorm(np.load(MR.OUT / f"{nm}.npz"), D[nm][cols(kind, D[nm])]) if "qnorm" in kind else D[nm][cols(kind, D[nm])]
    if "mov" in kind.split("+"):
        X = pd.concat([X, frame_context(D[nm])], axis=1)
    if "cnn" in kind.split("+"):  # the CNN's score, out of fold on the training hours (cmd_cnnoof)
        X = X.assign(cnn_oof=np.load(OUT / f"cnn_oof_{nm}.npy"))
    return X


def cmd_run(a):
    global SETS
    SETS = list(dict.fromkeys(SETS + [nm for nm in EXTRA if (OUT / f"{nm}.pkl").exists()]))
    D = {nm: pd.read_pickle(OUT / f"{nm}.pkl") for nm in SETS}
    tr = a.train
    S = {}  # method -> set -> score
    for kind in a.kinds:
        Q = {nm: design(kind, nm, D) for nm in SETS}
        X = pd.concat([Q[nm] for nm in tr]).values
        y = np.concatenate([D[nm].label.values for nm in tr])
        k = y >= 0
        S[kind] = {}
        ms = [gb(s).fit(X[k], y[k]) for s in range(a.seeds)]
        for nm in SETS:
            S[kind][nm] = np.mean([m.predict_proba(Q[nm].values)[:, 1] for m in ms], 0)
        if "track" in a.stage2:  # second stage: the track's mean first-stage score, out of fold on training
            grp = np.concatenate([D[nm].frame.values + 1000 * i for i, nm in enumerate(tr)])
            fold = grp % 5
            oof = np.zeros(len(y))
            for f in range(5):
                m = gb(0).fit(X[k & (fold != f)], y[k & (fold != f)])
                oof[fold == f] = m.predict_proba(X[fold == f])[:, 1]
            first = {nm: oof[sum(len(D[t]) for t in tr[:i]):sum(len(D[t]) for t in tr[:i + 1])] for i, nm in enumerate(tr)}
            first.update({nm: S[kind][nm] for nm in SETS if nm not in tr})
            T = {nm: pd.concat([Q[nm].reset_index(drop=True), track_feats(D[nm].track.values, first[nm])], axis=1) for nm in SETS}
            X2 = pd.concat([T[nm] for nm in tr]).values
            m2 = [gb(s).fit(X2[k], y[k]) for s in range(a.seeds)]
            S[kind + "+track"] = {nm: np.mean([m.predict_proba(T[nm].values)[:, 1] for m in m2], 0) for nm in SETS}
    for tag in a.cnn:
        S[f"cnn_{tag}"] = {nm: cnn_scores(nm, tag) for nm in SETS}
        S[f"cnn_{tag}+trackmean"] = {nm: track_feats(D[nm].track.values, S[f"cnn_{tag}"][nm]).tr_mean.values * 0.5
                                     + S[f"cnn_{tag}"][nm] * 0.5 for nm in SETS}
        for kind in a.kinds:
            S[f"rankavg(cnn_{tag},{kind})"] = {nm: frame_rank(D[nm].frame.values, S[f"cnn_{tag}"][nm])
                                                 + frame_rank(D[nm].frame.values, S[kind][nm]) for nm in SETS}
    rows = []
    for meth, sc in S.items():
        for nm in SETS:
            rows.append(dict(method=meth, set=nm, auc=auc(sc[nm], D[nm].label.values)))
    A = pd.DataFrame(rows).pivot(index="method", columns="set", values="auc")[SETS]
    print(f"trained on {'+'.join(tr)}; candidate AUC (magnetic vs not)\n" + A.round(3).to_string(), flush=True)
    tag = a.tag or "+".join(tr)
    A.to_csv(OUT / f"auc_{tag}.csv")
    rows = []
    for meth, sc in list(S.items()) + [("LoG", {nm: np.load(MR.OUT / f"{nm}.npz")["pts"][:, 2] for nm in SETS})]:
        for nm in a.label_sets:
            if nm in SETS:
                p = label_precision(D[nm].frame.values, sc[nm], D[nm].label.values)
                rows.append(dict(method=meth, set=nm, **{f"p@{k}": v for k, v in zip((30, 75, 150), p)}))
    if rows:
        L = pd.DataFrame(rows).pivot(index="method", columns="set", values=["p@30", "p@75", "p@150"])
        print("label precision at 30/75/150 per frame\n" + L.round(3).to_string(), flush=True)
        L.to_csv(OUT / f"labelprec_{tag}.csv")
    if a.bench:
        bench(S, a)


def nms(d, r=4.0, top=max(RB.K)):
    """Keep a detection only if no better one lies within r px (d sorted by score, descending); stops
    once `top` are kept (the benchmark looks no further)."""
    kept = []
    for i in range(len(d)):
        if all(np.hypot(*(d[i, :2] - d[j, :2])) > r for j in kept):
            kept.append(i)
            if len(kept) >= top:
                break
    return d[kept]


def bench(S, a):
    rows = []
    for nm in a.bench_sets:
        role, xr, _ = MR.SETS[nm]
        G, k, frames, masks, vmax = RB.load(role, xr)
        refs = {T: RB.reference(G, frames, masks, vmax, T) for T in RB.TS}
        z = np.load(MR.OUT / f"{nm}.npz")
        log = z["pts"][:, 2]
        for meth, sc in list(S.items()) + [("LoG sigma 1.5 (candidates' own order)", {nm: log})]:
            s = sc[nm]
            dets = {t: np.c_[z["pts"][z["frame"] == t][:, :2], s[z["frame"] == t]] for t in frames}
            for dd, nmsflag in ((dets, False), ({t: nms(d[np.argsort(-d[:, 2])]) for t, d in dets.items()}, True)):
                r = RB.score(dd, frames, masks, vmax, refs).assign(method=meth, set=nm, nms=nmsflag)
                rows.append(r)
        print(f"benchmarked {nm}", flush=True)
    df = pd.concat(rows)
    df.to_csv(OUT / f"bench_{a.tag or '+'.join(a.train)}.csv", index=False)
    for nmsflag in (False, True):
        d = df[(df["T"] == 10) & (df.k.isin([30, 75, 150])) & (df.nms == nmsflag)]
        print(("after 4-px NMS" if nmsflag else "as ranked") + ": precision at 30/75/150 per frame, T = 10")
        print(d.pivot_table(index="method", columns=["set", "k"], values="precision").round(3).to_string(), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["feats", "run", "cnnoof"])
    p.add_argument("--kinds", nargs="*", default=["hand", "hand+ctx", "qnorm+ctx"])
    p.add_argument("--stage2", nargs="*", default=["track"])
    p.add_argument("--cnn", nargs="*", default=["plain_plage", "plain_plage_s1"])
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--bench-sets", nargs="*", default=TEST_SETS)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--only", nargs="*", help="feats, cnnoof --score-only: these sets only")
    p.add_argument("--score-only", action="store_true", help="cnnoof: score new hours with the saved nets")
    p.add_argument("--train", nargs="*", default=["train", "plage"], help="run: the training hours")
    p.add_argument("--label-sets", nargs="*", default=["test", "test2", "nov16", "clf_right", "quiet2"],
                   help="run: sets scored by label precision at k (any hour with labels)")
    p.add_argument("--tag", default="", help="run: name of the output files")
    a = p.parse_args(argv)
    {"feats": cmd_feats, "run": cmd_run, "cnnoof": cmd_cnnoof}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
