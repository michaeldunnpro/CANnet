"""Decide together: a transformer over all marks of a movie, on top of the per-mark CNN decider.

Each DoG mark becomes a token (the fold CNN's log class probabilities and its DoG strength); every
token attends to its nearest marks in (time, y, x) and to a dilated set further out, with a learned
bias from the relative position (in the spirit of relation networks for object detection and point
transformers). A wave is many marks spreading over the cell, a puff a mark that recurs at one place
for a long time, a spark a brief isolated mark: properties of the set of marks, not of one crop.

Stacking without leakage: the per-mark CNN is trained in 3 folds over the training movies
(`pipeline.py clf --multi --wide --fold k`), so every training movie gets scores from a CNN that
never saw it (out-of-fold, as in stacked generalisation). Validation and test movies get the scores
of all 3 fold CNNs; the transformer runs on each and the probabilities are averaged.

    python setformer.py marks                      # all DoG marks of every movie + their classes
    python setformer.py logits                     # fold-CNN log-probabilities of every mark
    python setformer.py train --name sf1 [--fold k]   # k >= 0: leave out fold k (out-of-fold transformer)
    python setformer.py predict --name sf1         # -> out/.../set_scores/<name>/<movie>.npy (val + test)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as pl  # noqa: E402
from common import ALL, OUT, TEST, TRAIN, VAL, gt_sparks, load  # noqa: E402

AM = OUT / "allmarks"
LG = OUT / "fold_logits"
SS = OUT / "set_scores"
FOLD_NETS = ["cnn16mw_f0", "cnn16mw_f1", "cnn16mw_f2"]
NFOLD = 3
ST = 0.4            # time is scaled by this against pixels for "nearest" (events last ~2.5x longer than wide)
K_NEAR, DIL = 16, 6  # 16 nearest marks + 16 marks spread over the 96 nearest


def fold_of(sid):
    return TRAIN.index(sid) % NFOLD if sid in TRAIN else -1


# ---------------------------------------------------------------- data

def cmd_marks(a):
    """allmarks/<sid>.npz: every DoG mark (training movies were capped at 3000 marks for the CNN;
    the transformer needs all of them as context) with its class (pipeline.mark_classes)."""
    AM.mkdir(exist_ok=True)
    for sid in a.ids or ALL:
        f = AM / f"{sid}.npz"
        if f.exists():
            continue
        t0 = time.time()
        _, cls, ev = load(sid)
        if sid in TRAIN:
            Z = np.asarray(pl.Zof(sid), np.float32)
            pts, _ = pl.marks(Z)
            lab = pl.label_marks(pts, gt_sparks(cls, ev))
            k, eid = pl.mark_classes(pts, lab, cls, ev)
        else:  # validation and test movies kept every mark already
            pts = np.load(OUT / "cands" / f"{sid}.npz")["pts"]
            c = np.load(OUT / "cands_cls" / f"{sid}.npz")
            k, eid = c["cls"], c["eid"]
        np.savez(f, pts=pts.astype(np.float32), cls=k, eid=eid)
        print(f"{sid}: {len(pts)} marks, classes {np.bincount(k + 1, minlength=5).tolist()} (-1..3) "
              f"({time.time() - t0:.0f} s)", flush=True)


def cmd_logits(a):
    """fold_logits/<sid>.npz: log class probabilities (n_models, n, 4) of every mark: the one fold CNN
    that left this training movie out, or all fold CNNs for validation and test movies."""
    import torch
    torch.set_num_threads(a.threads)
    LG.mkdir(exist_ok=True)
    ck = {n: torch.load(OUT / "models" / f"clf_{n}.pt", map_location="cpu", weights_only=False) for n in a.nets}
    nets = {n: pl.load_any_clf(OUT / "models" / f"clf_{n}.pt") for n in a.nets}
    for sid in a.ids or ALL:
        f = LG / f"{sid}.npz"
        if f.exists():
            continue
        t0 = time.time()
        pts = np.load(AM / f"{sid}.npz")["pts"]
        Z = np.asarray(pl.Zof(sid), np.float32)
        Z16 = Z.astype(np.float16)
        use = [a.nets[fold_of(sid)]] if sid in TRAIN else a.nets
        L = np.zeros((len(use), len(pts), 4), np.float32)
        for i0 in range(0, len(pts), 3000):
            q = pts[i0:i0 + 3000]
            x = pl.crops3d(Z16, q)
            for j, n in enumerate(use):
                xin = np.concatenate([x, pl.crops_wide(Z, q)], 1) if ck[n]["meta"].get("wide") else x
                L[j, i0:i0 + len(q)] = np.log(pl.multi_scores(nets[n], xin) + 1e-6)
        np.savez(f, logp=L, nets=np.array(use))
        print(f"{sid}: {len(pts)} marks x {len(use)} nets ({time.time() - t0:.0f} s)", flush=True)


def graph(pts):
    """Neighbour index (n, 1 + 2 K) - self, K nearest, K dilated - and relative positions (n, 1 + 2K, 4)."""
    P = np.c_[pts[:, 0] * ST, pts[:, 1], pts[:, 2]]
    n = len(P)
    kk = min(n, K_NEAR * DIL + 1)
    _, idx = cKDTree(P).query(P, k=kk)
    idx = idx.reshape(n, -1)
    near = idx[:, 1:K_NEAR + 1]
    far = idx[:, 1::DIL][:, :K_NEAR]
    nb = np.concatenate([np.arange(n)[:, None], near, far], 1)
    if nb.shape[1] < 1 + 2 * K_NEAR:  # tiny movies: pad with self
        nb = np.concatenate([nb, np.repeat(nb[:, :1], 1 + 2 * K_NEAR - nb.shape[1], 1)], 1)
    d = pts[nb, :3] - pts[:, None, :3]
    rel = np.concatenate([d / np.array([20.0, 10.0, 10.0]), np.log1p(np.hypot(d[..., 0] * ST, np.hypot(d[..., 1], d[..., 2])))[..., None]], -1)
    return nb.astype(np.int64), rel.astype(np.float32)


def movie(sid):
    m = np.load(AM / f"{sid}.npz")
    lg = np.load(LG / f"{sid}.npz")["logp"]
    nb, rel = graph(m["pts"])
    s = np.log(np.maximum(m["pts"][:, 3], 1e-3)).astype(np.float32)
    cls = m["cls"].astype(np.int64)
    dup = (cls == -1) & (m["eid"][:, 1] > 0)  # a further mark on a spark (left out of the CNN's training)
    return dict(sid=sid, logp=lg, strength=s, nb=nb, rel=rel, cls=cls, dup=dup)


# ---------------------------------------------------------------- the model

def make_model(d=32, heads=4, layers=3):
    import torch
    from torch import nn

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.pos = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
            self.o = nn.Linear(d, d)
            self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

        def forward(self, h, nb, rel, drop=None):
            n, K = nb.shape
            q, k, v = self.qkv(self.ln1(h)).chunk(3, -1)
            pe = self.pos(rel)                                   # (n, K, d): where the neighbour sits
            k = (k[nb] + pe).view(n, K, heads, d // heads)
            v = (v[nb] + pe).view(n, K, heads, d // heads)
            att = torch.einsum("nhc,nkhc->nhk", q.view(n, heads, d // heads), k) / (d // heads) ** 0.5
            if drop is not None:
                att = att.masked_fill(drop[:, None, :], -1e4)
            out = torch.einsum("nhk,nkhc->nhc", att.softmax(-1), v).reshape(n, d)
            h = h + self.o(out)
            return h + self.ff(self.ln2(h))

    class SetFormer(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
            self.layers = nn.ModuleList([Layer() for _ in range(layers)])
            self.ln = nn.LayerNorm(d)
            self.head = nn.Linear(d, 4)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            self.config = dict(d=d, heads=heads, layers=layers)

        def forward(self, logp, strength, nb, rel, drop=None):
            x = torch.cat([logp - logp.mean(-1, keepdim=True), strength[:, None]], 1)
            h = self.inp(x)
            for layer in self.layers:
                h = layer(h, nb, rel, drop)
            return logp + self.head(self.ln(h))  # starts as the CNN's own decision

    return SetFormer()


def to_t(mv, j=0, flip=(1, 1), noise=0.0, g=None):
    import torch
    lp = torch.from_numpy(mv["logp"][j])
    if noise:
        lp = lp + noise * torch.randn(lp.shape, generator=g)
    rel = torch.from_numpy(mv["rel"]).clone()
    rel[..., 1] *= flip[0]
    rel[..., 2] *= flip[1]
    return lp, torch.from_numpy(mv["strength"]), torch.from_numpy(mv["nb"]), rel


def cmd_train(a):
    import torch
    from torch import nn
    from cascade import roc_auc
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    g = torch.Generator().manual_seed(a.seed)
    tr_ids = [s for s in TRAIN if fold_of(s) != a.fold]
    tr = [movie(s) for s in tr_ids]
    va = [movie(s) for s in VAL]
    y = np.concatenate([m["cls"] for m in tr])
    cnt = np.bincount(y[y >= 0], minlength=4).astype(np.float64)
    w = torch.tensor(cnt.sum() / (4 * np.maximum(cnt, 1)), dtype=torch.float32)
    net = make_model(a.d, a.heads, a.layers)
    lossf = nn.CrossEntropyLoss(weight=w, ignore_index=-1)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    steps = a.epochs * len(tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    print(f"{a.name}: {sum(p.numel() for p in net.parameters()):,} parameters, {len(tr)} training movies "
          f"({len(y)} marks, classes {cnt.astype(int).tolist()}), fold {a.fold}", flush=True)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        tot = 0.0
        for i in torch.randperm(len(tr), generator=g).tolist():
            mv = tr[i]
            flip = tuple(int(v) for v in (torch.randint(0, 2, (2,), generator=g) * 2 - 1))
            lp, s, nb, rel = to_t(mv, 0, flip, a.noise, g)
            drop = torch.rand(nb.shape, generator=g) < a.drop
            drop[:, 0] = False
            out = net(lp, s, nb, rel, drop)
            yc = np.where(mv["dup"], 0, mv["cls"]) if a.dup_neg else mv["cls"]  # set-level NMS (colloid lesson)
            loss = lossf(out, torch.from_numpy(yc))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss)
        if (ep + 1) % 5 == 0 or ep == a.epochs - 1:
            P0, P1, Y = predict_movies(net, va)
            msg = " ".join(f"{pl.CLASSES[c]} {roc_auc(P1[:, c], Y == c):.4f} ({roc_auc(P0[:, c], Y == c):.4f})"
                           for c in (1, 2, 3))
            print(f"  epoch {ep + 1}: loss {tot / len(tr):.3f}; val AUC set (cnn) {msg}  [{(time.time() - t0) / 60:.1f} min]",
                  flush=True)
    (OUT / "models").mkdir(exist_ok=True)
    torch.save(dict(kind="setformer", config=net.config, state_dict=net.state_dict(),
                    meta=dict(fold=a.fold, train_ids=tr_ids, st=ST, k=K_NEAR, dil=DIL)),
               OUT / "models" / f"set_{a.name}.pt")


def predict_movies(net, mvs):
    """-> CNN probabilities (fold average), set-transformer probabilities (average over the fold
    CNNs' inputs), labels; concatenated over the movies (labelled marks only)."""
    P0, P1, Y = [], [], []
    for mv in mvs:
        p0, p1 = predict_one(net, mv)
        k = mv["cls"] >= 0
        P0.append(p0[k])
        P1.append(p1[k])
        Y.append(mv["cls"][k])
    return np.concatenate(P0), np.concatenate(P1), np.concatenate(Y)


def predict_one(net, mv):
    import torch
    net.eval()
    p0, p1 = [], []
    with torch.no_grad():
        for j in range(len(mv["logp"])):
            outs = []
            for flip in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                lp, s, nb, rel = to_t(mv, j, flip)
                outs.append(net(lp, s, nb, rel))
            p1.append(torch.stack(outs).mean(0).softmax(-1).numpy())
            p0.append(np.exp(mv["logp"][j]))
    return np.mean(p0, 0), np.mean(p1, 0)


def load_set(name):
    import torch
    ck = torch.load(OUT / "models" / f"set_{name}.pt", map_location="cpu", weights_only=False)
    c = ck["config"]
    net = make_model(c["d"], c["heads"], c["layers"])
    net.load_state_dict(ck["state_dict"])
    return net.eval(), ck["meta"]


def cmd_predict(a):
    """set_scores/<name>/<sid>.npy (class probabilities, aligned with allmarks = cands for val/test)
    and set_scores/<name>_cnn/<sid>.npy (the fold CNNs' average, for comparison). With --oof, the
    training movies too, each from the transformer whose fold left it out (<name>_f<k>)."""
    import torch
    torch.set_num_threads(a.threads)
    (SS / a.name).mkdir(parents=True, exist_ok=True)
    (SS / f"{a.name}_cnn").mkdir(parents=True, exist_ok=True)
    nets = {}
    ids = list(VAL) + list(TEST) + (list(TRAIN) if a.oof else [])
    for sid in a.ids or ids:
        key = f"{a.name}_f{fold_of(sid)}" if (a.oof and sid in TRAIN) else a.name
        if key not in nets:
            nets[key] = load_set(key)[0]
        p0, p1 = predict_one(nets[key], movie(sid))
        np.save(SS / a.name / f"{sid}.npy", p1)
        np.save(SS / f"{a.name}_cnn" / f"{sid}.npy", p0)
        print(sid, key, flush=True)


# ---------------------------------------------------------------- a non-deep comparator

def gbm_features(mv, j=0):
    """Hand-made context for gradient boosting: the mark's own log-probabilities and strength, plus,
    over its 16 nearest and 16 dilated neighbours, each class's max and mean log-probability, the
    spread of the neighbours in time and in space, and their distances."""
    lp = mv["logp"][j]
    nb, rel = mv["nb"], mv["rel"]
    near, far = nb[:, 1:K_NEAR + 1], nb[:, K_NEAR + 1:]
    f = [lp - lp.mean(1, keepdims=True), mv["strength"][:, None]]
    for idx in (near, far):
        q = lp[idx]  # (n, K, 4)
        f += [q.max(1), q.mean(1)]
    for sl in (slice(1, K_NEAR + 1), slice(K_NEAR + 1, None)):
        r = rel[:, sl]
        f += [np.abs(r[..., :3]).mean(1), r[..., :3].std(1), r[..., 3:].mean(1)]
    return np.concatenate(f, 1).astype(np.float32)


def cmd_gbm(a):
    """HistGradientBoosting on gbm_features, trained on the out-of-fold training movies (fold -1: all;
    --oof: one model per fold for the training movies' own scores) -> set_scores/<name>/."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from cascade import roc_auc
    (SS / a.name).mkdir(parents=True, exist_ok=True)
    folds = list(range(NFOLD)) if a.oof else [-1]
    mvs = {s: movie(s) for s in list(TRAIN) + list(VAL) + list(TEST)}
    for k in [-1] + (folds if a.oof else []):
        tr = [s for s in TRAIN if fold_of(s) != k]
        X = np.concatenate([gbm_features(mvs[s]) for s in tr])
        y = np.concatenate([mvs[s]["cls"] for s in tr])
        X, y = X[y >= 0], y[y >= 0]
        cnt = np.bincount(y, minlength=4)
        sw = (len(y) / (4 * np.maximum(cnt, 1)))[y]
        t0 = time.time()
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                           random_state=a.seed).fit(X, y, sample_weight=sw)
        print(f"gbm fold {k}: {len(y)} marks, {X.shape[1]} features ({time.time() - t0:.0f} s)", flush=True)
        targets = [s for s in TRAIN if fold_of(s) == k] if k >= 0 else list(VAL) + list(TEST)
        for s in targets:
            mv = mvs[s]
            P = np.mean([m.predict_proba(gbm_features(mv, j)) for j in range(len(mv["logp"]))], 0)
            np.save(SS / a.name / f"{s}.npy", P.astype(np.float32))
        if k < 0:
            P = np.concatenate([np.load(SS / a.name / f"{s}.npy")[mvs[s]["cls"] >= 0] for s in VAL])
            P0 = np.concatenate([np.exp(mvs[s]["logp"]).mean(0)[mvs[s]["cls"] >= 0] for s in VAL])
            Y = np.concatenate([mvs[s]["cls"][mvs[s]["cls"] >= 0] for s in VAL])
            print("  val AUC gbm (cnn) " + " ".join(f"{pl.CLASSES[c]} {roc_auc(P[:, c], Y == c):.4f} "
                                                    f"({roc_auc(P0[:, c], Y == c):.4f})" for c in (1, 2, 3)), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["marks", "logits", "train", "predict", "gbm"])
    p.add_argument("--ids", nargs="*")
    p.add_argument("--nets", nargs="+", default=FOLD_NETS)
    p.add_argument("--name", default="sf1")
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--oof", action="store_true")
    p.add_argument("--d", type=int, default=32)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--noise", type=float, default=0.3, help="Gaussian noise on the input log-probabilities")
    p.add_argument("--drop", type=float, default=0.1, help="share of neighbours hidden per step")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--dup-neg", action="store_true", help="train: further marks on a spark count as nothing")
    p.add_argument("--lg", default="fold_logits", help="folder of fold logits under out/.../sparks_real (one per decider family)")
    a = p.parse_args(argv)
    global LG
    LG = OUT / a.lg
    {"marks": cmd_marks, "logits": cmd_logits, "train": cmd_train, "predict": cmd_predict, "gbm": cmd_gbm}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
