"""Estimate how many sparks a movie holds, then hand the number to the detector (README).

    python counts.py inputs                      # raw movies -> small arrays for the net + raw measurements
    python counts.py net   [--seeds 0 1 2]       # c_net: 5 outer x (1 + 3 inner) trainings per seed
    python counts.py score                       # counts, hand-over as a cut -> tables
    python counts.py curve                       # how good a count has to be
    python counts.py feat                        # hand-over as inputs of the forest
All but inputs take --final (34 movies teach, the 9 test movies are held out).
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "sparks_labels"), str(HERE.parent / "sparks_real")]
import adapt  # noqa: E402
import labels as lb  # noqa: E402
from labels import cv43, ev  # noqa: E402

DIR = lb.OUT / "count"
DET = "lb_et"
RAW = ["log_F0", "log_background", "log_sigma", "log_snr", "log_contrast_top", "log_contrast_90", "cell_share", "log_cell_frames", "bleaching",
       "log_gain", "sharpness"]


# ---------------------------------------------------------------- inputs

def inputs_one(s):
    """Net input at half the frame rate and a quarter of the pixels, 4 channels: mean and peak of the smoothed rise in units of noise,
    peak of the rise as a share of the resting brightness (what an eye sees), resting brightness. And the raw measurements."""
    from common import load, zscore
    from scipy import ndimage
    F, cls, evs = load(s)
    Z = ndimage.gaussian_filter(zscore(F), (1, 1, 1))
    T, H, W = F.shape
    lo = np.percentile(F[::4], 0.5)
    F0 = np.percentile(F[::4], 30, axis=0)
    base = ndimage.gaussian_filter(F0 - lo, 2)
    thr = (np.percentile(base, 5) + np.percentile(base, 95)) / 2
    cell = base > thr
    G = ndimage.gaussian_filter(F, (1, 1, 1))
    rise = (G - ndimage.gaussian_filter(F0, 1)) / np.maximum(base, 0.25 * np.median(base[cell]))
    sig = 1.4826 * np.median(np.abs(np.diff(F[:800], axis=0)), 0) / np.sqrt(2)
    t2 = T // 2 * 2
    blocks = lambda A: A[:t2].reshape(t2 // 2, 2, H // 4, 4, W // 4, 4)  # noqa: E731
    bz, br = blocks(Z), blocks(rise)
    b0 = np.broadcast_to((base / np.median(base[cell])).reshape(H // 4, 4, W // 4, 4).mean((1, 3)), (t2 // 2, H // 4, W // 4))
    X = np.stack([np.clip(bz.mean((1, 3, 5)), -3, 12) / 3, np.clip(bz.max((1, 3, 5)), -3, 15) / 4, np.clip(br.max((1, 3, 5)), -1, 4) * 2, b0])
    q = []  # labelled sparks: median frame, row, column
    for i in np.unique(evs[(cls == 1) & (evs > 0)]):
        q.append(np.median(np.argwhere(evs == i), 0))
    m0, sg = np.median(F0[cell] - lo), np.median(sig[cell])
    top = np.percentile(rise[:, cell], [90, 99.9])
    lap = np.abs(F0 - ndimage.gaussian_filter(F0, 3))[cell].mean() / m0
    bl = np.log(max(F[-T // 5:][:, cell].mean() - lo, 1) / max(F[:T // 5][:, cell].mean() - lo, 1))
    raw = [np.log(m0), np.log(max(lo, 1)), np.log(sg), np.log(m0 / sg), np.log(top[1]), np.log(max(top[0], .01)), cell.mean(), np.log(cell.sum() * T),
           bl, np.log(sg ** 2 / m0), lap]
    np.savez(DIR / "in" / f"{s}.npz", X=X.astype(np.float16), q=np.array(q, np.float32).reshape(-1, 3), raw=np.array(raw, np.float32))
    return s, X.shape, len(q)


# ---------------------------------------------------------------- net

def other_events(s):
    """On the net's output grid: is there a labelled wave or puff, and the share left undefined by the labellers."""
    import tifffile
    from common import DATA
    c = tifffile.imread(DATA / f"{s}_class_label.tif")
    n = len(c) // 8
    f = lambda m: m[:n * 8].reshape(n, 8, 8, 8, 32, 16).mean((1, 3, 5)).astype(np.float32)  # noqa: E731
    return np.stack([f((c == 2) | (c == 3)) >= 0.25, f(c == 4) >= 0.25]).astype(np.float32)


def net_part(job):
    k, tag, train, targets, seed, steps, kind = job
    import torch
    import torch.nn.functional as F
    from torch import nn
    t0 = time.time()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    D = {}
    for s in {*train, *targets}:
        z = np.load(DIR / "in" / f"{s}.npz")
        p = np.zeros((z["X"].shape[1] // 4 + 1, 8, 32), np.float32)  # the detector's spark probabilities on the output grid
        if kind == "c_fix":
            pr, pk = SCORES[k, "T" if tag == "T" or s in train else "H", s], E[s]["peaks"]
            np.add.at(p, tuple(np.minimum(pk // [8, 8, 16], np.array(p.shape) - 1).T), pr[:, 1])
        D[s] = (z["X"], z["q"] / [2, 4, 4] if s in train else None, p, other_events(s) if kind == "c_net2" and s in train else None)

    class Net(nn.Module):
        def __init__(self, w=12):
            super().__init__()
            c = lambda a, b, st=1: nn.Sequential(nn.Conv3d(a, b, 3, st, 1, bias=False), nn.GroupNorm(4, b), nn.SiLU())  # noqa: E731
            self.a, self.b, self.c = c(4, w, (2, 1, 1)), nn.Sequential(c(w, 2 * w, (1, 1, 2)), c(2 * w, 2 * w)), nn.Sequential(c(2 * w, 2 * w, 2), c(2 * w, 2 * w))
            self.dens, self.corr = nn.Conv3d(2 * w, 1, 1), nn.Conv3d(2 * w, 1, 1)
            nn.init.zeros_(self.corr.weight)
            nn.init.zeros_(self.corr.bias)
            self.glob = nn.Sequential(nn.Linear(4 * w + 5, 24), nn.SiLU(), nn.Dropout(0.3), nn.Linear(24, 1))
            nn.init.constant_(self.dens.bias, -9.0 if kind == "c_fix" else -5.0)
            self.other = nn.Conv3d(2 * w, 1, 1)
            nn.init.zeros_(self.glob[3].weight)
            nn.init.zeros_(self.glob[3].bias)

        def feats(self, x, p):
            with torch.autocast("cpu", torch.bfloat16):
                h = self.c(self.b(self.a(x)))
            h = h.float()
            d, self.o = F.softplus(self.dens(h))[:, 0], self.other(h)[:, 0]
            if kind == "c_fix":  # starts as the detector's own sum; the net learns where and how much to correct it
                d = d + p * torch.exp(self.corr(h)[:, 0].clamp(-4, 2))
            rs = torch.cat([x.flatten(2).std(2), torch.log(p.mean((1, 2, 3))[:, None] + 1e-5) + 8], 1)
            return d, h.flatten(2).mean(2), h.flatten(2).std(2), rs

        def forward(self, x, p):
            d, m, s, r = self.feats(x, p)
            return d * torch.exp(self.glob(torch.cat([m, s, r], 1)))[:, :, None, None]

    def clip(n):
        s = train[rng.integers(len(train))]
        X, q, pm, ot = D[s]
        a = 4 * rng.integers(0, max(1, (X.shape[1] - n) // 4 + 1))
        ot = np.zeros((2, *pm.shape), np.float32) if ot is None else ot
        pm = np.concatenate([pm[None, a // 4:a // 4 + n // 4][:, :ot.shape[1] - a // 4], ot[:, a // 4:a // 4 + n // 4]])
        pm = np.pad(pm, ((0, 0), (0, n // 4 - pm.shape[1]), (0, 0), (0, 0)))
        x = X[:, a:a + n].astype(np.float32)
        p = q[(q[:, 0] >= a) & (q[:, 0] < a + x.shape[1])] - [a, 0, 0]
        if x.shape[1] < n:
            x = np.pad(x, ((0, 0), (0, n - x.shape[1]), (0, 0), (0, 0)))
        if rng.random() < .5:
            x, p, pm = x[..., ::-1], p * [1, 1, -1] + [0, 0, 127.75], pm[..., ::-1]
        if rng.random() < .5:
            x, p, pm = x[:, :, ::-1], p * [1, -1, 1] + [0, 15.75, 0], pm[:, :, ::-1]
        x = x * rng.uniform(.9, 1.1, (4, 1, 1, 1)).astype(np.float32)
        t = np.zeros((n // 4, 8, 32), np.float32)
        i = np.clip((p / [4, 2, 4]).astype(int), 0, np.array(t.shape) - 1)
        np.add.at(t, tuple(i.T), 1)
        return x.copy(), t, pm.copy()

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps, pct_start=0.15)
    pool = lambda a: F.avg_pool3d(a[:, None], (3, 3, 3), 1, 1) * 27  # noqa: E731  a labelled spark may lie one cell off
    for i in range(steps):
        n = int(rng.choice([64, 96, 192]))
        b = 384 // n
        x, t, pm = map(lambda v: torch.from_numpy(np.stack(v)), zip(*[clip(n) for _ in range(b)]))
        d = net(x, pm[:, 0])
        lam, y, use = pool(d) + 1e-4, pool(t), 1 - pm[:, 2:3]
        local = ((lam - y * torch.log(lam)) * use).sum() / 27 / (t.sum() + 5)
        if kind == "c_net2":
            local = local + 0.5 * F.binary_cross_entropy_with_logits(net.o, pm[:, 1], pos_weight=torch.tensor(3.0))
        tot = ((torch.log(d.sum((1, 2, 3)) + 1) - torch.log(t.sum((1, 2, 3)) + 1)) ** 2).mean()
        loss = local + 0.3 * tot * min(1, i / (0.2 * steps))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
    net.eval()
    out = {}
    with torch.no_grad():
        for s in targets:
            x, pm = torch.from_numpy(D[s][0].astype(np.float32))[None], torch.from_numpy(D[s][2])[None]
            L = x.shape[2]
            parts = np.array_split(np.arange(L // 4 * 4).reshape(-1, 4), max(1, round(L / 160)))
            R = [net.feats(x[:, :, p[0, 0]:p[-1, -1] + 1], pm[:, p[0, 0] // 4:(p[-1, -1] + 1) // 4]) for p in parts]
            w = torch.tensor([len(p) for p in parts], dtype=torch.float32)
            m = sum(r[1] * v for r, v in zip(R, w)) / w.sum()
            sd = torch.sqrt(sum((r[2] ** 2 + r[1] ** 2) * v for r, v in zip(R, w)) / w.sum() - m ** 2)
            rs = sum(r[3] * v for r, v in zip(R, w)) / w.sum()
            g = float(net.glob(torch.cat([m, sd, rs], 1)))
            out[f"{tag}_{s}"] = np.array([float(sum(r[0].sum() for r in R)) * np.exp(g), g], np.float32)
    return k, seed, kind, out, time.time() - t0


# ---------------------------------------------------------------- counts per fold

def nlab(s):
    return int((E[s]["gcls"] == 1).sum())


GRID = np.arange(0.02, 0.99, 0.01)


def grid_one(job):
    """Scores of a movie at the common cut (row 0) and at every cut of GRID."""
    k, tag, s, P, cuts = job
    return k, tag, s, np.array([[ev.score_movie(E[s], ev.assign(P, [g, *cuts[1:]]), (1,))[1][q] for q in cv43.KEYS] for g in [cuts[0], *GRID]], float)


def grids(folds, pool, det=DET):
    cv43.BY = "prob"
    I = pd.read_csv(lb.OUT / "labels_info.csv", dtype={"fold": str})
    P, jobs = {}, []
    for k in folds:
        c = I[(I.method == det) & (I.fold == str(k))].iloc[0]
        for tag, R in zip("TH", cv43.load_fold(det, k)):
            for s in R:
                P[k, tag, s] = R[s]
                jobs.append((k, tag, s, R[s], (c.c1, c.c2, c.c3)))
    return P, {(k, t, s): m for k, t, s, m in pool.imap_unordered(grid_one, jobs, chunksize=4)}


def ridge(A, y, Q, lam):
    mu, sd = A.mean(0), A.std(0) + 1e-6
    A, Q = (A - mu) / sd, (Q - mu) / sd
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (y - y.mean()))
    return Q @ w + y.mean()


def ridge_cv(A, y, Q, lams=(1, 3, 10, 30, 100, 300, 1000)):
    e = [np.mean([(ridge(np.delete(A, i, 0), np.delete(y, i), A[i:i + 1], l)[0] - y[i]) ** 2 for i in range(len(y))]) for l in lams]
    l = lams[int(np.argmin(e))]
    loo = np.array([ridge(np.delete(A, i, 0), np.delete(y, i), A[i:i + 1], l)[0] for i in range(len(y))])
    return loo, ridge(A, y, Q, l), l


def counts_of(k, P, M, seeds):
    """All count estimates of one outer fold: name -> {movie: log(count + 1)}, for training (out of sample) and held-out movies."""
    T, H = cv43.split(k)
    y = np.log1p([nlab(s) for s in T])
    raw = {s: np.load(DIR / "in" / f"{s}.npz")["raw"] for s in T + H}
    tag = {**{s: "T" for s in T}, **{s: "H" for s in H}}
    own = {s: np.log1p(M[k, tag[s], s][0, 0] - M[k, tag[s], s][0, 2]) for s in T + H}
    sm = {s: np.log1p(P[k, tag[s], s][:, 1].sum()) for s in T + H}
    C = {"c_own": own}

    def fit(name, f):
        a, b, l = ridge_cv(np.stack([f(s) for s in T]), y, np.stack([f(s) for s in H]))
        C[name] = {**dict(zip(T, a)), **dict(zip(H, b))}
        return l
    lam = {"c_sum": fit("c_sum", lambda s: np.r_[sm[s]]), "c_raw": fit("c_raw", lambda s: np.r_[[sm[s]] * 3, own[s], raw[s]])}
    for kind in ("c_net", "c_fix", "c_net2"):
        zs = [np.load(f) for f in (DIR / "net" / f"{kind}{sd}_fold{k}.npz" for sd in seeds) if f.exists()]
        if zs:
            C[kind] = {s: float(np.mean([np.log1p(z[f"{tag[s]}_{s}"][0]) for z in zs])) for s in T + H}
    nets = [C[q] for q in ("c_net", "c_fix") if q in C]  # the second round stays out of the blend of the first
    if nets:
        lam["c_mix"] = fit("c_mix", lambda s: np.r_[[q[s] for q in nets], own[s], C["c_sum"][s], C["c_raw"][s]])
    C["true"] = {s: np.log1p(nlab(s)) for s in T + H}
    return C, lam


def pick(M1, target):
    """Row of the grid whose number of finds is closest to the target count."""
    made = M1[1:, 0] - M1[1:, 2]
    return 1 + int(np.argmin(np.abs(made - target)))


WS = (0, 0.25, 0.5, 0.75, 1.0)


def cut_rows(k, C, M, tag, ids, w):
    """Scores of the movies with the cut set to find count^w x own^(1-w) sparks."""
    R = []
    for s in ids:
        m = M[k, tag, s]
        own = np.log1p(m[0, 0] - m[0, 2])
        R.append(m[0] if w == 0 else m[pick(m, np.expm1(w * C[s] + (1 - w) * own))])
    return np.stack(R)


def cmd_score(a, pool, folds):
    P, M = grids(folds, pool)
    per, rows, chosen = {}, [], {}
    for k in folds:
        T, H = cv43.split(k)
        C, lam = counts_of(k, P, M, a.seeds)
        print("fold", k, "ridge penalties", lam, flush=True)
        for nm in C:
            f = [float(lb.f1(cut_rows(k, C[nm], M, "T", T, w).sum(0))) for w in WS]
            w = WS[int(np.argmax(f))]
            chosen.setdefault(nm, []).append(w)
            for lbl, ww in ((nm + " cut", w), (nm + " cut, w=0.5", 0.5), (nm + " cut, w=1", 1.0)):
                for s, r in zip(H, cut_rows(k, C[nm], M, "H", H, ww)):
                    per[lbl, s] = r
            for s in H:
                rows.append(dict(fold=k, sid=s, count=nm, est=np.expm1(C[nm][s]), n=nlab(s)))
    D = pd.DataFrame(rows)
    sfx = "_test" if a.final else ""
    D.to_csv(DIR / f"counts{sfx}.csv", index=False)
    print(f"{'count':8s} spread  bias  within 1.5  within 2  (of {D.sid.nunique()})   weights chosen per fold")
    for nm, g in D.groupby("count", sort=False):
        z = np.log((g.est.clip(0) + 1) / (g.n + 1))
        print(f"{nm:8s} {z.std():.2f}   {z.mean():+.2f}  {(abs(z) <= np.log(1.5)).sum():6d} {(abs(z) <= np.log(2)).sum():9d}       {chosen[nm]}")
    table(per, sfx)
    pd.DataFrame([dict(method=m, sid=s, **dict(zip(cv43.KEYS, r))) for (m, s), r in per.items()]).to_csv(DIR / f"scores{sfx}.csv", index=False)


def table(per, sfx="", ref="c_own cut"):
    ids = sorted({s for _, s in per})
    W = np.random.default_rng(0).multinomial(len(ids), np.ones(len(ids)) / len(ids), 10000).astype(float)
    A = lambda m: np.stack([per[m, s] for s in ids])  # noqa: E731
    R = A(ref)
    for m in dict.fromkeys(m for m, _ in per):
        Q = A(m)
        d = lb.f1(W @ Q) - lb.f1(W @ R)
        S = Q.sum(0)
        print(f"{m:28s} sparks {lb.f1(S):.3f}  {lb.f1(S) - lb.f1(R.sum(0)):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
              f"   P {S[5] / (S[0] - S[2]):.2f} R {S[5] / S[3]:.2f}")


# ---------------------------------------------------------------- the count as an input of the forest

def feat_part(job):
    k, name, tag, train, targets, C, seed = job
    X = {s: np.nan_to_num(ev.features(E[s], lb.FULL), posinf=0, neginf=0) for s in {*train, *targets}}
    if name != "none":
        for s in X:  # rank by a plain brightness measure of the candidate and by its CNN spark score, over the count
            c = C[s]
            r = [np.log((np.argsort(np.argsort(-v)) + 1) / (np.expm1(c) + 1)) for v in (E[s]["foot"][:, 0], E[s]["cnn"][0][:, 0], E[s]["foot"][:, 2])]
            n = len(X[s])
            X[s] = np.c_[X[s], np.stack(r, 1), np.full(n, c), np.full(n, c - np.log(n))]
    A = np.concatenate([X[s] for s in train])
    y = np.concatenate([ev.train_labels(E[s], "plain") for s in train])
    m = lb.model("et", seed).fit(A[y >= 0], y[y >= 0])
    return k, name, seed, {f"{tag}_{s}": m.predict_proba(X[s]).astype(np.float32) for s in targets}


def cmd_curve(a, pool, folds):
    """How good a count has to be: simulated counts with a log-normal error of growing spread, handed over fully (w=1) or
    with the weight that suits that spread best on the training movies."""
    _, M = grids(folds, pool)
    rng = np.random.default_rng(1)
    ids = [(k, s) for k in folds for s in cv43.split(k)[1]]
    W = np.random.default_rng(0).multinomial(len(ids), np.ones(len(ids)) / len(ids), 10000).astype(float)
    R = np.stack([M[k, "H", s][0] for k, s in ids])
    print(f"common cut {lb.f1(R.sum(0)):.3f}\nspread   as told: F1, difference             blended with own count: F1, difference")
    rows = []
    for sg in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        S = {"told": [], "blend": []}
        for _ in range(1 if sg == 0 else 40):
            for k in folds:
                T, H = cv43.split(k)
                C = {s: np.log1p(nlab(s)) + sg * rng.standard_normal() for s in T + H}
                w = WS[int(np.argmax([lb.f1(cut_rows(k, C, M, "T", T, w).sum(0)) for w in WS]))]
                S["told"].append(cut_rows(k, C, M, "H", H, 1.0))
                S["blend"].append(cut_rows(k, C, M, "H", H, w))
        out = [sg]
        for nm in ("told", "blend"):
            Q = np.stack([np.concatenate(S[nm][i:i + len(folds)]) for i in range(0, len(S[nm]), len(folds))])
            d = np.mean([lb.f1(W @ q) for q in Q], 0) - lb.f1(W @ R)
            out += [np.mean([lb.f1(q.sum(0)) for q in Q]), np.mean([lb.f1(q.sum(0)) for q in Q]) - lb.f1(R.sum(0)), *np.percentile(d, [2.5, 97.5])]
        rows.append(out)
        print("{:.1f}      {:.3f}  {:+.3f} [{:+.3f}, {:+.3f}]      {:.3f}  {:+.3f} [{:+.3f}, {:+.3f}]".format(*out), flush=True)
    pd.DataFrame(rows, columns=["spread"] + [f"{a}_{b}" for a in ("told", "blend") for b in ("f1", "diff", "lo", "hi")]).to_csv(DIR / "curve.csv", index=False)


def cmd_feat(a, pool, folds):
    P, M = grids(folds, pool)
    jobs = []
    for k in folds:
        C, _ = counts_of(k, P, M, a.seeds)
        for nm in a.names:
            jobs += [(k, nm, *q, C.get(nm), sd) for q in adapt.parts(k) for sd in a.fseeds]
    got, t0 = {}, time.time()
    for k, nm, sd, o in pool.imap_unordered(feat_part, jobs):
        for f, v in o.items():
            got.setdefault((nm, k), {}).setdefault(f, []).append(v)
    for (nm, k), o in got.items():
        lb.save(f"ct_{nm}", k, {f: np.mean(v, 0) for f, v in o.items()})
    print("done", f"{time.time() - t0:.0f} s; now: labels.py score --methods", *[f"ct_{n}" for n in a.names])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["inputs", "net", "score", "curve", "feat"])
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--fseeds", type=int, nargs="*", default=[0])
    p.add_argument("--names", nargs="*", default=["none", "c_mix", "c_net", "true"])
    p.add_argument("--kinds", nargs="*", default=["c_net", "c_fix"])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    for d in ("in", "net"):
        (DIR / d).mkdir(parents=True, exist_ok=True)
    folds = ["final"] if a.final else list(range(cv43.K))
    global E, SCORES
    if a.cmd != "inputs":
        E = lb.E = adapt.E = cv43.load_all()
        cv43.BY = "prob"
        SCORES = {(k, t, s): v for k in folds for t, R in zip("TH", cv43.load_fold(DET, k)) for s, v in R.items()}
    with mp.get_context("fork").Pool(a.jobs) as pool:
        if a.cmd == "inputs":
            for r in pool.imap_unordered(inputs_one, cv43.ALL):
                print(*r, flush=True)
        elif a.cmd == "net":
            t0, got = time.time(), {}
            jobs = [(k, *q, sd, {"c_net": 600, "c_fix": 300, "c_net2": 800}[nm], nm) for sd in a.seeds for nm in a.kinds for k in folds for q in adapt.parts(k)]
            for k, sd, nm, o, dt in pool.imap_unordered(net_part, jobs):
                g = got.setdefault((nm, sd, k), [0, {}])
                g[0] += 1
                g[1].update(o)
                if g[0] == 4:
                    np.savez(DIR / "net" / f"{nm}{sd}_fold{k}.npz", **g[1])
                    print(f"{nm} seed {sd} fold {k}: {time.time() - t0:.0f} s, one training {dt:.0f} s", flush=True)
        elif a.cmd == "score":
            cmd_score(a, pool, folds)
        elif a.cmd == "curve":
            cmd_curve(a, pool, folds)
        else:
            cmd_feat(a, pool, folds)


if __name__ == "__main__":
    main()
