"""Architecture study on the synthetic domains: classical marking + CNN deciding ("LoG + CNN"),
a CNN that also regresses the sub-pixel offset, a CenterNet-style heatmap U-Net, and U-Net width
variants, all scored by the same matcher on the same unseen tiles (clf_val).

    python beyond_afm/archstudy/archstudy.py cands DOMAIN            # LoG proposals -> crops + labels
    python beyond_afm/archstudy/archstudy.py clf DOMAIN --name cnn8 [--width 8] [--reg] [--half 16]
    python beyond_afm/archstudy/archstudy.py heat DOMAIN --name heat8 [--base 8] [--epochs 20]
    python beyond_afm/archstudy/archstudy.py eval DOMAIN

Training data: LoG + CNN learns on clf_train (3000 tiles, as the U-Net's classifier did); the
heatmap net on train (2000 tiles, as the U-Net did). val (200 tiles) only reports. Everything is
scored on clf_val (300 tiles). Outputs: out/beyond_afm/archstudy/<domain>/.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import ndimage

from common import (DOMAINS, REPO, best_at, cached_set, crops_at, label_points, native_pts, out_dir, propose,
                    score_points, subpixel)

TOP = {"dusty_plasma": 60, "calcium_sparks": 30, "colloids": 80, "solar_bright_points": 60}


def net_from_native(domain, y, x):
    D = DOMAINS[domain]
    if domain == "colloids":
        f = (D["tile"] - 1) / (D["tile"] * D["up"] - 1)
        return y / f, x / f
    return (y + 0.5) * D["up"] - 0.5, (x + 0.5) * D["up"] - 0.5


# ---------------------------------------------------------------- candidates

def context_channels(q, n):
    """Two constant channels: the mark's LoG response relative to the tile's strong marks (90th
    percentile of the top marks), and that tile level itself (log). A crop alone cannot tell an
    in-layer particle from a dimmer out-of-layer one; relative to the tile's brightest it can."""
    top = np.percentile(q[:, 2], 90) if len(q) else 1.0
    rel = (q[:, 2] / (top + 1e-6)).astype(np.float32)
    lvl = np.full(len(q), np.log(top + 1e-6), np.float32)
    return np.broadcast_to(np.stack([rel, lvl], 1)[:, :, None, None], (len(q), 2, n, n))


def build_cands(domain, split, half, top):
    X, meta = cached_set(domain, split)
    C, L, O, F, P = [], [], [], [], []
    for i, (x, m) in enumerate(zip(X, meta)):
        x = np.asarray(x)
        q = propose(domain, x, top=top, w=3)
        pn = native_pts(domain, q)
        lab, off = label_points(domain, pn, m["spots"])
        # offset target on the net grid, relative to the crop's centre pixel round(q)
        ty, tx = net_from_native(domain, pn[:, 0] + off[:, 0], pn[:, 1] + off[:, 1])
        o = np.c_[ty - np.round(q[:, 0]), tx - np.round(q[:, 1])].astype(np.float32)
        o[lab != 1] = 0
        c = crops_at(x, q, half, odd=True)
        C.append(np.clip(np.concatenate([c, context_channels(q, c.shape[-1])], 1), -6e4, 6e4).astype(np.float16))
        L.append(lab)
        O.append(o)
        F.append(np.full(len(q), i, np.int32))
        P.append(np.c_[q, pn])
    out = dict(crops=np.concatenate(C), label=np.concatenate(L), off=np.concatenate(O), frame=np.concatenate(F),
               pts=np.concatenate(P).astype(np.float32))
    np.savez(out_dir(domain) / f"cands_{split}_h{half}.npz", **out)
    lab = out["label"]
    print(f"{domain} {split}: {len(lab)} proposals ({len(lab) / len(X):.0f}/tile), {np.mean(lab == 1):.3f} true, "
          f"{np.mean(lab == -1):.3f} duplicates", flush=True)


def build_heat_cands(domain, split, half, top, heat):
    """Candidates marked by the heatmap U-Net instead of LoG: its top `top` local maxima per tile (by
    logit), labelled as build_cands does. Crops get the two tile-context channels (computed from the
    marks' heat probabilities) and the heat logit map itself (/5, clipped to +-2) as a 6th channel."""
    from model import load_model
    X, meta = cached_set(domain, split)
    net, _ = load_model(out_dir(domain) / f"heat_{heat}.pt")
    C, L, O, F, P = [], [], [], [], []
    for i0 in range(0, len(X), 200):
        H = heat_maps(net, X[i0:i0 + 200])
        for j, h in enumerate(H):
            i = i0 + j
            x, m = np.asarray(X[i]), meta[i]
            pk = h == ndimage.maximum_filter(h, 3)
            y, xx = np.nonzero(pk)
            o = np.argsort(-h[y, xx])[:top]
            y, xx = y[o], xx[o]
            yy, xs = subpixel(h, y, xx)
            q = np.c_[yy, xs, 1 / (1 + np.exp(-h[y, xx]))]
            pn = native_pts(domain, q)
            lab, off = label_points(domain, pn, m["spots"])
            ty, tx = net_from_native(domain, pn[:, 0] + off[:, 0], pn[:, 1] + off[:, 1])
            od = np.c_[ty - np.round(q[:, 0]), tx - np.round(q[:, 1])].astype(np.float32)
            od[lab != 1] = 0
            c = crops_at(x, q, half, odd=True)
            hc = crops_at(np.clip(h / 5, -2, 2)[None], q, half, odd=True)
            C.append(np.clip(np.concatenate([c, context_channels(q, c.shape[-1]), hc], 1), -6e4, 6e4).astype(np.float16))
            L.append(lab)
            O.append(od)
            F.append(np.full(len(q), i, np.int32))
            P.append(np.c_[q, pn])
    out = dict(crops=np.concatenate(C), label=np.concatenate(L), off=np.concatenate(O), frame=np.concatenate(F),
               pts=np.concatenate(P).astype(np.float32))
    np.savez(out_dir(domain) / f"cands_heat{heat}_{split}_h{half}.npz", **out)
    lab = out["label"]
    n_spots = sum(len(m["spots"]) for m in meta)
    print(f"{domain} {split} (heat {heat} marks): {len(lab)} proposals ({len(lab) / len(X):.0f}/tile), "
          f"{np.mean(lab == 1):.3f} true, {np.mean(lab == -1):.3f} duplicates; marks reach "
          f"{(lab == 1).sum() / max(1, n_spots):.3f} of {n_spots} spots", flush=True)


def heat_cands(domain, net, X, top, half=16):
    """Unlabelled heat-marked candidates on tiles X (for real images): build_heat_cands' marks and its
    6 crop channels (3 frames, tile context, heat logit), as a dict for clf_points."""
    C, F, P = [], [], []
    for i0 in range(0, len(X), 200):
        H = heat_maps(net, X[i0:i0 + 200])
        for j, h in enumerate(H):
            x = np.asarray(X[i0 + j])
            y, xx = np.nonzero(h == ndimage.maximum_filter(h, 3))
            o = np.argsort(-h[y, xx])[:top]
            y, xx = y[o], xx[o]
            yy, xs = subpixel(h, y, xx)
            q = np.c_[yy, xs, 1 / (1 + np.exp(-h[y, xx]))]
            c = crops_at(x, q, half, odd=True)
            hc = crops_at(np.clip(h / 5, -2, 2)[None], q, half, odd=True)
            C.append(np.clip(np.concatenate([c, context_channels(q, c.shape[-1]), hc], 1), -6e4, 6e4).astype(np.float16))
            F.append(np.full(len(q), i0 + j))
            P.append(np.c_[q, native_pts(domain, q)])
    return dict(crops=np.concatenate(C), frame=np.concatenate(F), pts=np.concatenate(P).astype(np.float32))


def cmd_cands(a):
    for split in a.splits:
        if a.heat:
            build_heat_cands(a.domain, split, a.half, a.top or 80, a.heat)
        else:
            build_cands(a.domain, split, a.half, a.top or TOP[a.domain])


# ---------------------------------------------------------------- classifier (+ offset head)

def make_classifier(in_ch, width, reg):
    import torch
    from torch import nn
    from cascade import SpotClassifier

    class SpotNet(SpotClassifier):
        """SpotClassifier with 3 outputs: logit, dy, dx (net px from the crop centre)."""

        def __init__(self, in_ch=3, width=8):
            super().__init__(in_ch, width)
            self.config["reg"] = True
            self.head = nn.Linear(self.head.in_features, 3)

        def forward(self, x):
            z = self.body(x)
            return self.head(torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1))

    return SpotNet(in_ch, width) if reg else SpotClassifier(in_ch, width)


def dihedral(x, k):
    """k in 0..7: rotate by 90 deg * (k % 4) (torch.rot90 on the last two axes), then flip x if k >= 4."""
    import torch
    x = torch.rot90(x, k % 4, (-2, -1))
    return x.flip(-1) if k >= 4 else x


def dihedral_off(o, k):
    """The same transform on offsets (dy, dx) about the crop centre (odd crops: exact)."""
    import torch
    dy, dx = o[:, 0], o[:, 1]
    for _ in range(k % 4):  # rot90 CCW: (row, col) -> (W-1-col, row) => (dy, dx) -> (-dx, dy)
        dy, dx = -dx, dy
    if k >= 4:
        dx = -dx
    return torch.stack([dy, dx], 1)


def inv_dihedral_off(o, k):
    import torch
    dy, dx = o[:, 0], o[:, 1]
    if k >= 4:
        dx = -dx
    for _ in range(k % 4):  # inverse of (dy, dx) -> (-dx, dy) is (dy, dx) -> (dx, -dy)
        dy, dx = dx, -dy
    return torch.stack([dy, dx], 1)


def predict_crops(net, crops, reg, batch=2048, ks=range(8)):
    """Dihedral test-time averaging (default all 8) -> probability, offset (net px)."""
    import torch
    net.eval()
    P, O = [], []
    with torch.no_grad():
        for i in range(0, len(crops), batch):
            xb = torch.from_numpy(np.asarray(crops[i:i + batch], np.float32))
            z, o = 0, 0
            for k in ks:
                out = net(dihedral(xb, k))
                if reg:
                    z = z + out[:, 0]
                    o = o + inv_dihedral_off(out[:, 1:], k)
                else:
                    z = z + out
            P.append(torch.sigmoid(z / len(ks)).numpy())
            if reg:
                O.append((o / len(ks)).numpy())
    p = np.concatenate(P) if P else np.zeros(0)
    return p, (np.concatenate(O) if O else np.zeros((len(p), 2))) if reg else None


def cmd_clf(a):
    import torch
    from torch import nn
    from cascade import roc_auc, save_clf
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    g = torch.Generator().manual_seed(a.seed)
    O = out_dir(a.domain)
    tr = [np.load(O / f"cands_{a.cands}{s}_h{a.half}.npz") for s in a.train]
    lo = -1 if a.dup_neg else 0  # --dup-neg: further marks on a spot (label -1) train as negatives
    keep = [t["label"] >= lo for t in tr]
    nch = None if a.ctx else 3
    x = torch.from_numpy(np.concatenate([t["crops"][k][:, :nch] for t, k in zip(tr, keep)]))  # float16: memory
    y = torch.from_numpy((np.concatenate([t["label"][k] for t, k in zip(tr, keep)]) == 1).astype(np.float32))
    off = torch.from_numpy(np.concatenate([t["off"][k] for t, k in zip(tr, keep)]))
    va = np.load(O / f"cands_{a.cands}val_h{a.half}.npz")
    kv = va["label"] >= lo
    net = make_classifier(x.shape[1], a.width, a.reg)
    pos = float(y.mean())
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    batch = 256
    steps = a.epochs * (len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    print(f"{a.domain} {a.name}: {sum(p.numel() for p in net.parameters()):,} parameters, {len(x)} train "
          f"({pos:.1%} true), {kv.sum()} val", flush=True)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x) - batch + 1, batch):
            idx = perm[i:i + batch]
            k = int(torch.randint(0, 8, (1,), generator=g))
            out = net(dihedral(x[idx].float(), k))
            if a.reg:
                loss = bce(out[:, 0], y[idx])
                m = y[idx] > 0
                if m.any():
                    loss = loss + a.reg_w * nn.functional.smooth_l1_loss(out[m, 1:], dihedral_off(off[idx][m], k), beta=0.5)
            else:
                loss = bce(out, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        p, o = predict_crops(net, va["crops"][kv][:20000, :nch], a.reg)
        msg = f"  epoch {ep + 1}: val AUC {roc_auc(p, va['label'][kv][:20000] == 1):.4f}"
        if a.reg:
            pos_v = va["label"][kv][:20000] == 1
            msg += f", offset error {np.mean(np.hypot(*(o[pos_v] - va['off'][kv][:20000][pos_v]).T)):.3f} net px " \
                   f"(no head: {np.mean(np.hypot(*va['off'][kv][:20000][pos_v].T)):.3f})"
        print(msg + f"  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    save_clf(net, "cnn", O / f"clf_{a.name}.pt", half=a.half, reg=a.reg, width=a.width, ctx=a.ctx, dup_neg=a.dup_neg,
             cands=a.cands)


def load_spotnet(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck.get("meta", ck)
    cfg = ck["config"]
    reg = bool(cfg.get("reg") or meta.get("reg"))
    net = make_classifier(cfg["in_ch"], cfg["width"], reg)
    net.load_state_dict(ck["state_dict"])
    net.n_in = cfg["in_ch"]
    return net, reg, int(meta.get("half", 16))


# ---------------------------------------------------------------- heatmap (CenterNet-style) U-Net

def heat_targets(domain, meta, G, s):
    """Gaussian bumps (sigma s net px) at the true spots, peak 1, max over overlapping spots."""
    yy, xx = np.mgrid[0:G, 0:G].astype(np.float32)
    T = np.zeros((len(meta), G, G), np.float32)
    for i, m in enumerate(meta):
        for sp in m["spots"]:
            cy, cx = net_from_native(domain, sp["y"], sp["x"])
            r = int(4 * s) + 1
            y0, y1, x0, x1 = max(0, int(cy) - r), min(G, int(cy) + r + 2), max(0, int(cx) - r), min(G, int(cx) + r + 2)
            if y0 >= y1 or x0 >= x1:
                continue
            g = np.exp(-((yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2) / (2 * s * s))
            T[i, y0:y1, x0:x1] = np.maximum(T[i, y0:y1, x0:x1], g)
    return T


def focal_heat_loss(logit, T, alpha=2, beta=4):
    """CenterNet's penalty-reduced pixel focal loss (peaks = pixels with target >= 0.99... here the
    target's per-spot maximum pixel is not on-grid, so pixels with T > 0.8 count as positives)."""
    import torch
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = (T > 0.8).float()
    lp = -((1 - p) ** alpha) * torch.log(p) * pos
    ln = -((1 - T) ** beta) * (p ** alpha) * torch.log(1 - p) * (1 - pos)
    return (lp.sum() + ln.sum()) / pos.sum().clamp_min(1)


def cmd_heat(a):
    import torch
    from model import build, save_model
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    D = DOMAINS[a.domain]
    X, meta = cached_set(a.domain, "train")
    Xv, metav = cached_set(a.domain, "val")
    G = X.shape[-1]
    s = a.heat_sigma * D["up"] * (D["sigma"] if a.domain == "calcium_sparks" else 1.0) / (3.4 if a.domain == "calcium_sparks" else 1.0)
    T = torch.from_numpy(heat_targets(a.domain, meta, G, s))
    X = torch.from_numpy(np.asarray(X))
    net = build("unet", in_ch=3, out_ch=1, base=a.base, depth=4, groups=min(8, a.base), seed=a.seed)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    batch = 16
    steps = a.epochs * (len(X) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    g = torch.Generator().manual_seed(a.seed)
    print(f"{a.domain} {a.name}: {sum(p.numel() for p in net.parameters()):,} parameters, target sigma {s:.2f} net px",
          flush=True)
    t0 = time.time()
    O = out_dir(a.domain)
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(X), generator=g)
        tot = 0
        for i in range(0, len(X) - batch + 1, batch):
            idx = perm[i:i + batch]
            xb, tb = X[idx], T[idx]
            if torch.rand(1, generator=g) < 0.5:
                xb, tb = xb.flip(-1), tb.flip(-1)
            if torch.rand(1, generator=g) < 0.5:
                xb, tb = xb.flip(-2), tb.flip(-2)
            loss = focal_heat_loss(net(xb)[:, 0], tb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        det = heat_points(a.domain, net, np.asarray(Xv))
        r = best_at(score_points(a.domain, det, metav, "score"), fps=(0.5,))
        print(f"  epoch {ep + 1}: loss {tot / (len(X) // batch):.4f}, val recall@0.5fp {r['recall@0.5']:.3f} "
              f"loc {r['loc@0.5']:.3f}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    save_model(net, O / f"heat_{a.name}.pt", heat_sigma=s)


def heat_maps(net, X, batch=32):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(np.asarray(X[i:i + batch], np.float32))
            z = (net(xb) + net(xb.flip(-1)).flip(-1) + net(xb.flip(-2)).flip(-2) + net(xb.flip(-1, -2)).flip(-1, -2)) / 4
            out.append(z[:, 0].numpy())
    return np.concatenate(out)  # logits: a sigmoid saturates at 1.0 and turns peaks into tied plateaus


def heat_points(domain, net, X, floor=0.02):
    H = heat_maps(net, X)
    floor = float(np.log(floor / (1 - floor)))
    rows = []
    for i, h in enumerate(H):
        pk = (h == ndimage.maximum_filter(h, 3)) & (h > floor)
        y, x = np.nonzero(pk)
        if not len(y):
            continue
        yy, xx = subpixel(h, y, x)
        pn = native_pts(domain, np.c_[yy, xx])
        rows.append(np.c_[np.full(len(y), i), pn, h[y, x]])
    return pd.DataFrame(np.concatenate(rows) if rows else np.zeros((0, 4)), columns=["frame", "y", "x", "score"])


# ---------------------------------------------------------------- evaluation

def log_points(domain, X, scale=1.0, top=None):
    rows = []
    for i, x in enumerate(X):
        q = propose(domain, np.asarray(x), top=top, scale=scale, w=None)
        pn = native_pts(domain, q)
        rows.append(np.c_[np.full(len(q), i), pn, q[:, 2]])
    return pd.DataFrame(np.concatenate(rows), columns=["frame", "y", "x", "score"])


def clf_points(domain, path, cands):
    net, reg, half = load_spotnet(path)
    p, o = predict_crops(net, cands["crops"][:, :net.n_in], reg)
    pts = cands["pts"]
    df = pd.DataFrame(dict(frame=cands["frame"], y=pts[:, 3], x=pts[:, 4], score=p))
    if reg:
        ny = np.round(pts[:, 0]) + np.clip(o[:, 0], -3, 3)
        nx = np.round(pts[:, 1]) + np.clip(o[:, 1], -3, 3)
        pn = native_pts(domain, np.c_[ny, nx])
        df2 = df.copy()
        df2["y"], df2["x"] = pn[:, 0], pn[:, 1]
        return df, df2
    return df, None


def unet_points_for(domain, weights, X, clf=None):
    """The prototype's U-Net (+ its own accept/reject classifier) on X, as in prototype/evaluate.py."""
    import torch
    from cascade import load_clf, load_net
    from evaluate import unet_points
    from halo_eval import predict
    net, _ = load_net(weights, 0)
    with torch.no_grad():
        P = predict(net, np.asarray(X))
    up = DOMAINS[domain]["up"]
    if clf is None:
        return unet_points(np.asarray(X), P, up, 0.2), P
    c, _ = load_clf(clf)
    return unet_points(np.asarray(X), P, up, 0.3, c), P


def merge_points(d, r):
    """Per tile, drop a detection within r native px of a higher-scoring one. The CNN never learned to
    reject a second mark on the same spot (those marks are left out of its training)."""
    from scipy.spatial import cKDTree
    keep = np.zeros(len(d), bool)
    for _, g in d.groupby("frame"):
        g = g.sort_values("score", ascending=False)
        yx = g[["y", "x"]].values
        tree, taken = cKDTree(yx), np.zeros(len(g), bool)
        for i in range(len(g)):
            if not taken[i]:
                keep[d.index.get_loc(g.index[i])] = True
                taken[tree.query_ball_point(yx[i], r)] = True
    return d[keep]


def cmd_eval(a):
    import torch
    torch.set_num_threads(a.threads)
    O = out_dir(a.domain)
    X, meta = cached_set(a.domain, "clf_val")
    res = []

    def add(name, det, col, cuts=None):
        cv = score_points(a.domain, det, meta, col, cuts)
        res.extend(dict(method=name, **r) for r in cv)
        b = best_at(cv)
        print(f"  {name:38s} " + "  ".join(f"{b[f'recall@{fp}']:.3f}" for fp in (1.0, 0.5, 0.25, 0.1)) +
              f"   faint@0.5 {b['faint@0.5']:.3f}  loc@0.5 {b['loc@0.5']:.3f}", flush=True)

    print(f"{a.domain}: recall at 1 / 0.5 / 0.25 / 0.1 false per tile", flush=True)
    for sc in (0.8, 1.0, 1.3):
        d = log_points(a.domain, X, sc)
        add(f"LoG (sigma x{sc})", d, "score")
        top = d.groupby("frame").score.transform(lambda v: np.percentile(v.nlargest(TOP[a.domain]), 90))
        add(f"LoG / tile top (sigma x{sc})", d.assign(score=d.score / top), "score")
    for f in sorted(O.glob("clf_*.pt")):
        name = f.stem[4:]
        half = load_spotnet(f)[2]
        import torch
        pre = torch.load(f, map_location="cpu", weights_only=False).get("meta", {}).get("cands", "")
        cands = np.load(O / f"cands_{pre}clf_val_h{half}.npz")
        d, d2 = clf_points(a.domain, f, cands)
        add(f"LoG + CNN {name}", d, "score")
        if d2 is not None:
            add(f"LoG + CNN {name} (offset head)", d2, "score")
        r = 2 * DOMAINS[a.domain]["r_match"]
        add(f"LoG + CNN {name} (merged {r:g} px)", merge_points(d.reset_index(drop=True), r), "score")
        if d2 is not None:
            add(f"LoG + CNN {name} (offset head, merged {r:g} px)", merge_points(d2.reset_index(drop=True), r), "score")
        if a.only_clf:
            continue
    if a.only_clf:
        df = pd.DataFrame(res)
        df.to_csv(O / "eval_clf.csv", index=False)
        rows = [dict(method=m, **best_at(g.to_dict("records"))) for m, g in df.groupby("method", sort=False)]
        pd.DataFrame(rows).to_csv(O / "eval_clf_best.csv", index=False)
        return
    for f in sorted(O.glob("heat_*.pt")):
        from model import load_model
        net, _ = load_model(f)
        add(f"heatmap U-Net {f.stem[5:]}", heat_points(a.domain, net, X), "score")
    base = REPO / "out" / "beyond_afm" / a.domain
    unets = {"U-Net w8 (prototype)": base / ("unet_s0" if a.domain == "colloids" else "unet") / "weights.pt"}
    for f in sorted(O.glob("unet_*/last.pt")):
        unets[f"U-Net {f.parent.name[5:]}"] = f
    for name, w in unets.items():
        if not w.exists():
            continue
        du, _ = unet_points_for(a.domain, w, X)
        add(name, du, "p_unet", np.round(np.arange(0.2, 0.991, 0.01), 2))
        if "prototype" in name and (base / "clf" / "clf_cnn8.pt").exists():
            dc, _ = unet_points_for(a.domain, w, X, base / "clf" / "clf_cnn8.pt")
            add(name.replace(")", ") + classifier"), dc, "p_clf", np.round(np.arange(0.01, 0.991, 0.01), 2))
    df = pd.DataFrame(res)
    df.to_csv(O / "eval.csv", index=False)
    rows = [dict(method=m, **best_at(g.to_dict("records"))) for m, g in df.groupby("method", sort=False)]
    pd.DataFrame(rows).to_csv(O / "eval_best.csv", index=False)
    print(f"wrote {O / 'eval_best.csv'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["cands", "clf", "heat", "eval"])
    p.add_argument("domain", choices=list(DOMAINS))
    p.add_argument("--name", default="cnn8")
    p.add_argument("--splits", nargs="+", default=["clf_train", "val", "clf_val"])
    p.add_argument("--train", nargs="+", default=["clf_train"])
    p.add_argument("--half", type=int, default=16)
    p.add_argument("--top", type=int, default=0)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--reg", action="store_true")
    p.add_argument("--ctx", action="store_true", help="also feed the two tile-context channels")
    p.add_argument("--reg-w", type=float, default=1.0)
    p.add_argument("--heat", default="", help="cands: mark with heat_<HEAT>.pt instead of LoG (top --top, default 80)")
    p.add_argument("--cands", default="", help="clf: candidate set prefix, e.g. heatheat8_")
    p.add_argument("--dup-neg", action="store_true", help="clf: train with duplicate marks (label -1) as negatives")
    p.add_argument("--base", type=int, default=8)
    p.add_argument("--heat-sigma", type=float, default=1.0, help="target sigma in native px (sparks: x SIGMA/3.4)")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--only-clf", action="store_true", help="eval: only the LoG + CNN rows (eval_clf.csv, eval_clf_best.csv)")
    a = p.parse_args(argv)
    {"cands": cmd_cands, "clf": cmd_clf, "heat": cmd_heat, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
