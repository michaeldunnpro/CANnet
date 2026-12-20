"""Learned non-maximum suppression: a small transformer over all the marks of a tile re-scores each
mark from its own CNN score and its neighbours' (the set-level idea from the Ca2+ spark SetFormer,
brought back to colloids and dusty plasma, where LoG + CNN keeps second marks next to a particle).

    python beyond_afm/archstudy/setnms.py DOMAIN [--net reg8ctx] [--cands ""|heatheat8_]

Each mark is a token: [CNN logit, log LoG strength, rank in tile, offset head dy, dx]. It attends to
itself and its K nearest marks in the tile, with a relative-position MLP (dy, dx, distance, logit
difference) added to keys and values (Relation Networks, Hu et al. 2018; Point Transformer, Zhao
et al. 2021). Output = CNN logit + a zero-initialised correction, so it starts as the CNN.
Trained on the `val` split (200 tiles the CNN never saw), scored on clf_val (300 tiles) with the
same matcher as archstudy.py eval; compared with the CNN alone and with greedy merging at 2 r_match.
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from archstudy import load_spotnet, merge_points, predict_crops
from common import DOMAINS, best_at, cached_set, native_pts, out_dir, score_points

K = 12


def scored(domain, net, cands, split):
    """CNN probability + offset of every mark of a split, cached."""
    O = out_dir(domain)
    f = O / f"setnms_{cands}{net}_{split}.npz"
    if f.exists():
        return dict(np.load(f))
    m, reg, _ = load_spotnet(O / f"clf_{net}.pt")
    cf = O / f"cands_{cands}{split}_h16.npz"
    if cf.exists():
        c = np.load(cf)
        p, o = predict_crops(m, c["crops"][:, :m.n_in], reg)
    else:  # e.g. the U-Net's `train` split (never seen by the CNN): mark, crop and score 100 tiles at a time
        c, p, o = fresh_cands(domain, split, m, reg, cands)
    o = np.zeros((len(p), 2), np.float32) if o is None else o
    pts = c["pts"]
    q = np.c_[np.round(pts[:, 0]) + np.clip(o[:, 0], -3, 3), np.round(pts[:, 1]) + np.clip(o[:, 1], -3, 3)]
    out = dict(frame=c["frame"], label=c["label"], p=p, off=o, strength=pts[:, 2], yx=native_pts(domain, q),
               yx0=pts[:, 3:5])
    np.savez(f, **out)
    return out


def fresh_cands(domain, split, m, reg, cands):
    from archstudy import TOP, context_channels
    from common import crops_at, label_points, propose
    X, meta = cached_set(domain, split)
    if cands:  # heatmap U-Net marks (archstudy.py cands --heat), as many per tile as in its clf_val set
        from archstudy import heat_cands
        from model import load_model
        heat = cands[4:].rstrip("_")
        hnet = load_model(out_dir(domain) / f"heat_{heat}.pt")[0]
        top = int(round(len(np.load(out_dir(domain) / f"cands_{cands}clf_val_h16.npz")["label"]) / 300))
        F, L, PTS, P, OFF = [], [], [], [], []
        for i0 in range(0, len(X), 100):
            hc = heat_cands(domain, hnet, X[i0:i0 + 100], top)
            fr = hc["frame"] + i0
            for i in range(i0, min(i0 + 100, len(X))):
                L.append(label_points(domain, hc["pts"][fr == i, 3:5], meta[i]["spots"])[0])
            p, o = predict_crops(m, hc["crops"][:, :m.n_in], reg)
            F.append(fr)
            PTS.append(hc["pts"])
            P.append(p)
            OFF.append(o if o is not None else np.zeros((len(p), 2), np.float32))
            print(f"  {split}: heat-marked and scored tiles {i0}-{min(i0 + 100, len(X))}", flush=True)
        c = dict(frame=np.concatenate(F), label=np.concatenate(L), pts=np.concatenate(PTS).astype(np.float32))
        return c, np.concatenate(P), np.concatenate(OFF)
    F, L, PTS, P, OFF = [], [], [], [], []
    for i0 in range(0, len(X), 100):
        C = []
        for i in range(i0, min(i0 + 100, len(X))):
            x = np.asarray(X[i])
            q = propose(domain, x, top=TOP[domain], w=3)
            pn = native_pts(domain, q)
            lab, _ = label_points(domain, pn, meta[i]["spots"])
            c = crops_at(x, q, 16, odd=True)
            C.append(np.clip(np.concatenate([c, context_channels(q, c.shape[-1])], 1), -6e4, 6e4).astype(np.float16))
            F.append(np.full(len(q), i, np.int32))
            L.append(lab)
            PTS.append(np.c_[q, pn])
        p, o = predict_crops(m, np.concatenate(C)[:, :m.n_in], reg)
        P.append(p)
        OFF.append(o if o is not None else np.zeros((len(p), 2), np.float32))
        print(f"  {split}: scored tiles {i0}-{min(i0 + 100, len(X))}", flush=True)
    c = dict(frame=np.concatenate(F), label=np.concatenate(L), pts=np.concatenate(PTS).astype(np.float32))
    return c, np.concatenate(P), np.concatenate(OFF)


def tile_graphs(d, r):
    """Per tile: index of the marks, neighbour table (n, 1 + K) and relative features."""
    out = []
    for fr in np.unique(d["frame"]):
        idx = np.flatnonzero(d["frame"] == fr)
        yx = d["yx"][idx]
        n = len(idx)
        k = min(n, K + 1)
        _, nb = cKDTree(yx).query(yx, k=k)
        nb = nb.reshape(n, -1)
        if k < K + 1:
            nb = np.concatenate([nb, np.repeat(nb[:, :1], K + 1 - k, 1)], 1)
        dy = (yx[nb, 0] - yx[:, None, 0]) / r
        dx = (yx[nb, 1] - yx[:, None, 1]) / r
        out.append((idx, nb, np.stack([dy, dx, np.hypot(dy, dx)], -1).astype(np.float32)))
    return out


def features(d):
    """Per mark: CNN logit / 4, log LoG strength relative to its tile's 90th percentile (as the CNN's
    context channel), rank of the logit in its tile / 20, offset head (dy, dx). Tile = the 64 x 64 native
    px a mark lies in (`group`; the synthetic tiles are 64 x 64, so group = frame there)."""
    lg = np.log(np.clip(d["p"], 1e-5, 1 - 1e-5) / np.clip(1 - d["p"], 1e-5, 1))
    grp = d.get("group", d["frame"])
    rel = np.zeros(len(lg))
    rank = np.zeros(len(lg))
    for gg in np.unique(grp):
        i = np.flatnonzero(grp == gg)
        rank[i[np.argsort(-lg[i])]] = np.arange(len(i)) / 20.0
        rel[i] = np.log(np.maximum(d["strength"][i], 1e-6) / (np.percentile(d["strength"][i], 90) + 1e-6))
    f = np.c_[lg / 4, rel, rank, d["off"]].astype(np.float32)
    return f, lg.astype(np.float32)


def make_model(d=32, heads=4, layers=2, nf=5):
    import torch
    from torch import nn

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
            self.pos = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
            self.o = nn.Linear(d, d)
            self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

        def forward(self, h, nb, rel):
            x = self.n1(h)
            pe = self.pos(rel)  # (n, K+1, d)
            q = self.q(x)[:, None]
            k = self.k(x)[nb] + pe
            v = self.v(x)[nb] + pe
            n, m, _ = k.shape
            a = (q.view(n, 1, heads, -1) * k.view(n, m, heads, -1)).sum(-1) / (d // heads) ** 0.5
            o = (a.softmax(1)[..., None] * v.view(n, m, heads, -1)).sum(1).reshape(n, d)
            h = h + self.o(o)
            return h + self.ffn(self.n2(h))

    class SetNMS(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(nf, d)
            self.layers = nn.ModuleList([Layer() for _ in range(layers)])
            self.head = nn.Linear(d, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        def forward(self, f, lg, nb, rel):
            dl = (lg[nb] - lg[:, None])[..., None] / 4
            r = torch.cat([rel, dl], -1)
            h = self.inp(f)
            for L in self.layers:
                h = L(h, nb, r)
            return lg + self.head(h)[:, 0]

    return SetNMS()


def match_targets(d, meta, r):
    """Targets as the benchmark counts hits (and as Hosang et al. 2017 train Gnet): marks in falling CNN
    score; a mark is positive if a true spot within r is still unclaimed, and claims the nearest one."""
    y = np.zeros(len(d["p"]), np.float32)
    for fr in np.unique(d["frame"]):
        idx = np.flatnonzero(d["frame"] == fr)
        sp = meta[int(fr)]["spots"]
        if not sp:
            continue
        g = np.array([(s["y"], s["x"]) for s in sp])
        free = np.ones(len(g), bool)
        for i in idx[np.argsort(-d["p"][idx])]:
            dist = np.hypot(g[:, 0] - d["yx"][i, 0], g[:, 1] - d["yx"][i, 1])
            dist[~free] = np.inf
            j = np.argmin(dist)
            if dist[j] <= r:
                free[j] = False
                y[i] = 1
    return y


def batches(d, r, target=None):
    import torch
    f, lg = features(d)
    G = tile_graphs(d, r)
    t = (d["label"] == 1).astype(np.float32) if target is None else target
    out = []
    for idx, nb, rel in G:
        out.append((torch.from_numpy(f[idx]), torch.from_numpy(lg[idx]), torch.from_numpy(nb),
                    torch.from_numpy(rel), torch.from_numpy(t[idx]), idx))
    return out


def run(net, B, aug=False, g=None):
    import torch
    outs = []
    for f, lg, nb, rel, y, idx in B:
        if aug:
            s = torch.where(torch.rand(2, generator=g) < 0.5, -1.0, 1.0)
            rel = torch.cat([rel[..., :2] * s, rel[..., 2:]], -1)
            if torch.rand(1, generator=g) < 0.5:
                rel = rel[..., [1, 0, 2]]
            f = f.clone()
            f[:, 3:5] = f[:, 3:5] * s
        outs.append(net(f, lg, nb, rel))
    return outs


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("domain")
    p.add_argument("--net", default="reg8ctx")
    p.add_argument("--cands", default="")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train", default="val", help="split to train on: val (200 tiles) or train (2000)")
    p.add_argument("--target", default="match", choices=["match", "label"],
                   help="match: score-ordered matching as the benchmark; label: nearest mark of each spot")
    p.add_argument("--d", type=int, default=32)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args(argv)
    import torch
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    g = torch.Generator().manual_seed(a.seed)
    D = DOMAINS[a.domain]
    r = D["r_match"]
    tr = scored(a.domain, a.net, a.cands, a.train)
    te = scored(a.domain, a.net, a.cands, "clf_val")
    tgt = match_targets(tr, cached_set(a.domain, a.train)[1], r) if a.target == "match" else None
    Btr, Bte = batches(tr, r, tgt), batches(te, r)
    print(f"{a.domain} {a.cands}{a.net}: train {len(tr['p'])} marks / {len(Btr)} tiles ({(tr['label'] == 1).sum()} true), "
          f"test {len(te['p'])} / {len(Bte)}", flush=True)
    net = make_model(a.d, layers=a.layers)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(Btr))
    lossf = torch.nn.BCEWithLogitsLoss()
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        for i in torch.randperm(len(Btr), generator=g).tolist():
            z = run(net, [Btr[i]], True, g)[0]
            loss = lossf(z, Btr[i][4])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    print(f"  trained {a.epochs} epochs ({(time.time() - t0) / 60:.1f} min)", flush=True)
    net.eval()
    with torch.no_grad():
        zs = np.zeros(len(te["p"]), np.float32)
        for z, b in zip(run(net, Bte), Bte):
            zs[b[5]] = z.numpy()
    X, meta = cached_set(a.domain, "clf_val")
    det = pd.DataFrame(dict(frame=te["frame"], y=te["yx"][:, 0], x=te["yx"][:, 1], score=te["p"]))
    rows, cut25 = [], None
    for name, dd in [("CNN", det), (f"CNN merged {2 * r:g} px", merge_points(det, 2 * r)),
                     ("CNN + set NMS", det.assign(score=1 / (1 + np.exp(-zs))))]:
        cv = score_points(a.domain, dd, meta, "score")
        b = best_at(cv)
        ok = pd.DataFrame(cv)
        ok = ok[ok.false_per_img <= 0.25].sort_values("recall")
        cut25 = float(ok.iloc[-1].cut) if len(ok) else None  # the set model's cut at 0.25 false per tile
        rows.append(dict(method=f"{a.cands}{a.net} {name}", target=a.target, train=a.train, **b))
        print(f"  {name:22s} " + "  ".join(f"{b[f'recall@{fp}']:.3f}" for fp in (1.0, 0.5, 0.25, 0.1)), flush=True)
    O = out_dir(a.domain)
    f = O / "setnms.csv"
    df = pd.DataFrame(rows).assign(seed=a.seed)
    df = pd.concat([pd.read_csv(f), df]) if f.exists() else df
    df.to_csv(f, index=False)
    torch.save(dict(state_dict=net.state_dict(), args=vars(a), cut25=cut25, d=a.d, layers=a.layers),
               O / f"setnms_{a.cands}{a.net}_{a.train}_s{a.seed}.pt")


def rescore(ck, frame, p, off, strength, yx, domain="colloids"):
    """Set-NMS probabilities of one frame's marks (any frame size; tiles = 64 x 64 native px blocks)."""
    import torch
    net = make_model(ck["d"], layers=ck["layers"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    tile = DOMAINS[domain]["tile"]
    grp = (yx[:, 0] // tile).astype(int) * 1000 + (yx[:, 1] // tile).astype(int)
    d = dict(frame=np.zeros(len(p), int), group=grp, p=p, off=off, strength=strength, yx=yx,
             label=np.zeros(len(p), int))
    (f, lg, nb, rel, _, idx), = batches(d, DOMAINS[domain]["r_match"])
    with torch.no_grad():
        z = net(f, lg, nb, rel).numpy()
    out = np.zeros(len(p), np.float32)
    out[idx] = 1 / (1 + np.exp(-z))
    return out


if __name__ == "__main__":
    sys.exit(main())
