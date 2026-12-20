"""Our detectors on Dotti et al.'s real Ca2+ spark movies, scored by points on the same 9 test movies
as their published 3D U-Net.

    python beyond_afm/sparks_real/pipeline.py prep               # Z movies (float16) for all 43
    python beyond_afm/sparks_real/pipeline.py cands              # classical marks + crops + labels
    python beyond_afm/sparks_real/pipeline.py clf --name cnn16   # the deciding CNN
    python beyond_afm/sparks_real/pipeline.py net --kind seg|heat --name seg8   # 2D U-Nets on 5 frames
    python beyond_afm/sparks_real/pipeline.py eval               # all methods, point metric

Marking: local maxima (7 frames x 9 x 9 px window) of the DoG of Z (matched smoothing minus a broad
background) above 0.5. Deciding: a SpotClassifier (reject/cascade.py) on an 11-frame x 33 x 33 px
crop of Z around each mark (frames as channels). Label of a mark: on a spark (within +-1 frame,
+-2 px) -> 1, the strongest mark of each spark only (further marks on it are left out of training);
on a wave or puff or on nothing -> 0; on undefined regions -> left out.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import ndimage

from common import (ALL, NMS, OUT, REPO, TEST, TOL, TRAIN, VAL, dog, gt_sparks, load, match_points, peaks3d, pr_curve,
                    smooth, summarize, zscore)

sys.path[:0] = [str(REPO / "reject"), str(REPO / "unet")]
HT, HS = 5, 16  # crop half-size in frames and pixels
FLOOR = 0.25
MAX_TRAIN_MARKS = 3000


def zpath(sid):
    return OUT / "z" / f"{sid}.npy"


def Zof(sid):
    return np.load(zpath(sid), mmap_mode="r")


def cmd_prep(a):
    (OUT / "z").mkdir(parents=True, exist_ok=True)
    for sid in ALL:
        if zpath(sid).exists():
            continue
        t = time.time()
        F, _, _ = load(sid)
        np.save(zpath(sid), zscore(F).astype(np.float16))
        print(sid, F.shape, f"{time.time() - t:.0f} s", flush=True)


def marks(Z):
    D = dog(np.asarray(Z, np.float32))
    return peaks3d(D, FLOOR), D


def crops3d(Z, pts):
    T, H, W = Z.shape
    Zp = np.pad(np.asarray(Z), ((HT, HT), (HS, HS + 1), (HS, HS + 1)), mode="reflect")
    t, y, x = pts[:, 0].astype(int), pts[:, 1].astype(int), pts[:, 2].astype(int)
    return np.stack([Zp[a:a + 2 * HT + 1, b:b + 2 * HS + 1, c:c + 2 * HS + 1] for a, b, c in zip(t, y, x)]) \
        if len(pts) else np.zeros((0, 2 * HT + 1, 2 * HS + 1, 2 * HS + 1), np.float16)


def label_marks(pts, gt):
    ids, sp_d, other_d, ign_d = gt
    t, y, x = pts[:, 0].astype(int), pts[:, 1].astype(int), pts[:, 2].astype(int)
    k = sp_d[t, y, x]
    lab = np.zeros(len(pts), np.int8)
    lab[ign_d[t, y, x] & (k == 0)] = -1
    seen = set()
    for i in np.argsort(-pts[:, 3]):
        if k[i] > 0:
            lab[i] = 1 if k[i] not in seen else -1
            seen.add(k[i])
    return lab


def cmd_cands(a):
    (OUT / "cands").mkdir(parents=True, exist_ok=True)
    for sid in a.ids or ALL:
        f = OUT / "cands" / f"{sid}.npz"
        if f.exists():
            continue
        t0 = time.time()
        Z = np.asarray(Zof(sid), np.float32)
        _, cls, ev = load(sid)
        gt = gt_sparks(cls, ev)
        pts, _ = marks(Z)
        lab = label_marks(pts, gt)
        if sid not in TEST and sid not in VAL and len(pts) > MAX_TRAIN_MARKS:  # training movies: keep every
            rng = np.random.default_rng(int(sid))                              # labelled spark, sample the rest
            neg = np.nonzero(lab != 1)[0]
            keep = np.sort(np.r_[np.nonzero(lab == 1)[0],
                                 rng.choice(neg, min(len(neg), MAX_TRAIN_MARKS - int((lab == 1).sum())), replace=False)])
            pts, lab = pts[keep], lab[keep]
        np.savez(f, crops=crops3d(Z.astype(np.float16), pts), pts=pts.astype(np.float32), label=lab)
        print(f"{sid}: {len(pts)} marks, {np.sum(lab == 1)} on sparks (of {len(gt[0])}), {np.mean(lab == -1):.2f} left out "
              f"({time.time() - t0:.0f} s)", flush=True)


# ---------------------------------------------------------------- deciding CNN

WT, WS = 6, 2  # wide view: 11 means of 6 frames (+-33 frames), 66 x 66 px binned 2 x 2


def crops_wide(Z, pts):
    """A second, coarser crop around each mark with the same shape as crops3d's: 66 frames x 66 x 66 px
    averaged down to 11 x 33 x 33 (zero outside the movie). Puffs last longer and waves spread wider
    than sparks, which the 11-frame x 33 px crop cannot see (the tile-context idea from dusty plasma)."""
    n, m = 2 * HT + 1, 2 * HS + 1
    h, hs = n * WT // 2, m * WS // 2
    Zp = np.pad(np.asarray(Z, np.float32), ((h, h), (hs, hs), (hs, hs)))
    out = np.empty((len(pts), n, m, m), np.float16)
    for i, (t, y, x) in enumerate(np.asarray(pts)[:, :3].astype(int)):
        v = Zp[t:t + n * WT, y:y + m * WS, x:x + m * WS]
        out[i] = v.reshape(n, WT, m, WS, m, WS).mean((1, 3, 5))
    return out


def load_cands_wide(ids):
    """load_cands with the wide view appended as 11 more channels, filled in place (3.6 GB for train)."""
    n_per = [int((np.load(OUT / "cands" / f"{sid}.npz")["label"] >= 0).sum()) for sid in ids]
    n, m = 2 * HT + 1, 2 * HS + 1
    X = np.empty((sum(n_per), 2 * n, m, m), np.float16)
    L, i = [], 0
    for sid, k in zip(ids, n_per):
        z = np.load(OUT / "cands" / f"{sid}.npz")
        keep = z["label"] >= 0
        X[i:i + k, :n] = z["crops"][keep]
        X[i:i + k, n:] = crops_wide(Zof(sid), z["pts"][keep])
        L.append(z["label"][keep])
        i += k
    return X, np.concatenate(L)


def load_cands_multi(ids, wide=False, neg_limit=0):
    """Crops of every mark with a class (cands_cls: 0 nothing, 1 spark, 2 wave, 3 puff), filled in place;
    with wide, the wide view as 11 more channels. neg_limit > 0: every event mark but only a random
    neg_limit of the 'nothing' marks (chosen before any crop is loaded, to save memory)."""
    ks = [np.load(OUT / "cands_cls" / f"{sid}.npz")["cls"] for sid in ids]
    keeps = [k >= 0 for k in ks]
    if neg_limit:
        y = np.concatenate([k[k >= 0] for k in ks])
        neg = np.random.default_rng(0).permutation(np.flatnonzero(y == 0))[:neg_limit]
        sel = (y > 0)
        sel[neg] = True
        o = 0
        for j, k in enumerate(ks):
            c = int((k >= 0).sum())
            kk = np.zeros(len(k), bool)
            kk[np.flatnonzero(k >= 0)[sel[o:o + c]]] = True
            keeps[j] = kk
            o += c
    n_per = [int(k.sum()) for k in keeps]
    n, m = 2 * HT + 1, 2 * HS + 1
    X = np.empty((sum(n_per), 2 * n if wide else n, m, m), np.float16)
    i = 0
    for sid, keep, c in zip(ids, keeps, n_per):
        z = np.load(OUT / "cands" / f"{sid}.npz")
        X[i:i + c, :n] = z["crops"][keep]
        if wide:
            X[i:i + c, n:] = crops_wide(Zof(sid), z["pts"][keep])
        i += c
    return X, np.concatenate([k[kp] for k, kp in zip(ks, keeps)]).astype(np.int64)


def clf_input(name, Z, pts, crops=None):
    """Crops for a deciding CNN: the 11-frame crop, plus the wide view for nets named *wide*."""
    c = crops3d(np.asarray(Z, np.float16), pts) if crops is None else crops
    return np.concatenate([c, crops_wide(Z, pts)], axis=1) if "wide" in name else c


def load_cands(ids, keep_unlabelled=False):
    C, L, P, S = [], [], [], []
    for sid in ids:
        z = np.load(OUT / "cands" / f"{sid}.npz")
        k = slice(None) if keep_unlabelled else z["label"] >= 0
        C.append(z["crops"][k])
        L.append(z["label"][k])
        P.append(z["pts"][k])
        S.append(np.full(len(z["label"][k]), sid))
    return np.concatenate(C), np.concatenate(L), np.concatenate(P), np.concatenate(S)


def augment(x, g):
    """Random flips in y, x and time (a spark rises fast and decays slowly, so no time flip),
    plus 180-degree rotation; the strip is 64 x 512 px so no 90-degree turns."""
    import torch
    if torch.rand(1, generator=g) < 0.5:
        x = x.flip(-1)
    if torch.rand(1, generator=g) < 0.5:
        x = x.flip(-2)
    return x


def cnn_scores(net, crops, batch=1024):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), batch):
            xb = torch.from_numpy(np.asarray(crops[i:i + batch], np.float32))
            z = (net(xb) + net(xb.flip(-1)) + net(xb.flip(-2)) + net(xb.flip(-1, -2))) / 4
            out.append(torch.sigmoid(z).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def make_3d(width=8):
    """3D variant of SpotClassifier: the crop as one channel over (t, y, x); three stages of two
    3x3x3 convolutions (GroupNorm, LeakyReLU) and 2x max-pooling, global average + max pooling."""
    import torch
    from torch import nn

    class Spot3D(nn.Module):
        def __init__(self, width=8):
            super().__init__()
            self.config = dict(width=width, arch="3d")
            layers, c = [], 1
            for w in (width, 2 * width, 4 * width):
                layers += [nn.Conv3d(c, w, 3, padding=1, bias=False), nn.GroupNorm(min(4, w), w), nn.LeakyReLU(0.01),
                           nn.Conv3d(w, w, 3, padding=1, bias=False), nn.GroupNorm(min(4, w), w), nn.LeakyReLU(0.01),
                           nn.MaxPool3d(2)]
                c = w
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(2 * c, 1)

        def forward(self, x):
            z = self.body(x[:, None])
            return self.head(torch.cat([z.mean((2, 3, 4)), z.amax((2, 3, 4))], 1))[:, 0]

    return Spot3D(width)


def make_multi(in_ch, width=16, n_out=4):
    """SpotClassifier with one logit per class (0 nothing, 1 spark, 2 wave, 3 puff)."""
    import torch
    from torch import nn
    from cascade import SpotClassifier

    class MultiSpot(SpotClassifier):
        def __init__(self, in_ch, width, n_out):
            super().__init__(in_ch, width)
            self.config = dict(in_ch=in_ch, width=width, n_out=n_out, arch="multi")
            self.head = nn.Linear(self.head.in_features, n_out)

        def forward(self, x):
            z = self.body(x)
            return self.head(torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1))

    return MultiSpot(in_ch, width, n_out)


def multi_scores(net, crops, batch=1024):
    """Class probabilities (n, 4), logits averaged over the 4 flips."""
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), batch):
            xb = torch.from_numpy(np.asarray(crops[i:i + batch], np.float32))
            z = (net(xb) + net(xb.flip(-1)) + net(xb.flip(-2)) + net(xb.flip(-1, -2))) / 4
            out.append(torch.softmax(z, 1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 4))


def is_multi(net):
    return getattr(net, "config", {}).get("arch") in ("multi", "vit", "hvit", "tvit")


def spark_scores(net, crops):
    """Spark probability of each crop from a binary or a three-class decider."""
    return multi_scores(net, crops)[:, 1] if is_multi(net) else cnn_scores(net, crops)


def load_any_clf(path):
    import torch
    from cascade import load_clf
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from deciders import is_vit, make_vit
    if is_vit(ck.get("config", {})):
        net = make_vit(**ck["config"])
        net.load_state_dict(ck["state_dict"])
        return net.eval()
    if ck.get("config", {}).get("arch") == "multi":
        net = make_multi(**{k: v for k, v in ck["config"].items() if k != "arch"})
        net.load_state_dict(ck["state_dict"])
        return net.eval()
    if ck.get("config", {}).get("arch") == "3d":
        net = make_3d(ck["config"]["width"])
        net.load_state_dict(ck["state_dict"])
        return net
    return load_clf(path)[0]


def cmd_clf(a):
    import torch
    from torch import nn
    from cascade import SpotClassifier, roc_auc, save_clf
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    g = torch.Generator().manual_seed(a.seed)
    if a.multi:
        return train_multi(a, g)
    if a.wide:
        xc, y = load_cands_wide(TRAIN)
        xv, yv = load_cands_wide(VAL)
    else:
        xc, y, _, _ = load_cands(TRAIN)
        xv, yv, _, _ = load_cands(VAL)
    x = torch.from_numpy(xc)  # float16 in memory, float32 per batch
    y = torch.from_numpy(y.astype(np.float32))
    net = make_3d(a.width) if a.arch == "3d" else SpotClassifier(x.shape[1], a.width)
    pos = float(y.mean())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    batch = 128
    steps = a.epochs * (len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    print(f"{a.name}: {sum(p.numel() for p in net.parameters()):,} parameters, {len(x)} train ({pos:.1%} sparks), "
          f"{len(xv)} val ({yv.mean():.1%})", flush=True)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x) - batch + 1, batch):
            idx = perm[i:i + batch]
            loss = lossf(net(augment(x[idx].float(), g)), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        print(f"  epoch {ep + 1}: val AUC {roc_auc(cnn_scores(net, xv), yv == 1):.4f}  [{(time.time() - t0) / 60:.1f} min]",
              flush=True)
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    if a.arch == "3d":
        torch.save(dict(config=net.config, state_dict=net.state_dict(), meta=dict(ht=HT, hs=HS)), OUT / "models" / f"clf_{a.name}.pt")
    else:
        save_clf(net, "cnn", OUT / "models" / f"clf_{a.name}.pt", ht=HT, hs=HS, wide=bool(a.wide))


# ---------------------------------------------------------------- three classes (spark, wave, puff)

CLASSES = {1: "sparks", 2: "waves", 3: "puffs"}


def event_volumes(cls, ev):
    """Per class (1 spark, 2 wave, 3 puff): instance ids dilated by TOL, and the ignore mask."""
    vols = {c: ndimage.grey_dilation(np.where(cls == c, ev, 0), size=TOL) for c in CLASSES}
    return vols, ndimage.binary_dilation(cls == 4, np.ones(TOL, bool))


def mark_classes(pts, lab, cls, ev):
    """Class of each mark for the three-class decider: 1 spark (the strongest mark of each spark, as in
    label_marks), 2 on a wave, 3 on a puff, 0 on nothing, -1 left out (further marks on a spark, or on
    an undefined region). Every mark on a puff or wave is labelled with it (their events are long, so
    several marks per event are expected; the evaluation clusters them).
    -> class (int8), event id of the mark per class (n, 4: unused, spark, wave, puff)."""
    vols, ign = event_volumes(cls, ev)
    t, y, x = pts[:, 0].astype(int), pts[:, 1].astype(int), pts[:, 2].astype(int)
    eid = np.zeros((len(pts), 4), np.int32)
    for c, V in vols.items():
        eid[:, c] = V[t, y, x]
    out = np.zeros(len(pts), np.int8)
    out[ign[t, y, x]] = -1
    out[eid[:, 2] > 0] = 2
    out[eid[:, 3] > 0] = 3
    out[eid[:, 1] > 0] = np.where(lab[eid[:, 1] > 0] == 1, 1, -1)
    return out, eid


def cmd_cls(a):
    """cands_cls/<sid>.npz: per-mark class (mark_classes) and event ids, plus the marking ceiling."""
    (OUT / "cands_cls").mkdir(parents=True, exist_ok=True)
    rows = []
    for sid in a.ids or ALL:
        f = OUT / "cands_cls" / f"{sid}.npz"
        z = np.load(OUT / "cands" / f"{sid}.npz")
        _, cls, ev = load(sid)
        if not f.exists():
            k, eid = mark_classes(z["pts"], z["label"], cls, ev)
            np.savez(f, cls=k, eid=eid)
        k, eid = np.load(f)["cls"], np.load(f)["eid"]
        r = dict(movie=sid)
        for c, name in CLASSES.items():
            ids = np.unique(np.where(cls == c, ev, 0))
            ids = ids[ids > 0]
            r[f"{name}_n"] = len(ids)
            r[f"{name}_marked"] = len(np.intersect1d(ids, eid[:, c]))
            r[f"{name}_marks"] = int((k == c).sum())
        r["bg_marks"], r["left_out"] = int((k == 0).sum()), int((k == -1).sum())
        rows.append(r)
        print(r, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cands_cls" / "summary.csv", index=False)
    for part, ids in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        print(part, df[df.movie.isin(ids)].drop(columns="movie").sum().to_dict())



def fold_train(fold, nfold):
    """Training movies without fold `fold` of `nfold` (movie i of TRAIN is in fold i % nfold); all of
    TRAIN when fold < 0. Fold models give out-of-fold scores on every training movie."""
    return list(TRAIN) if fold < 0 else [s for i, s in enumerate(TRAIN) if i % nfold != fold]


def train_multi(a, g):
    """The three-class decider: cross-entropy with class weights N / (4 n_c) (each class weighs the
    same in total, as the binary decider's pos_weight does for sparks)."""
    import torch
    from torch import nn
    from cascade import roc_auc
    train_ids = fold_train(a.fold, a.nfold)
    xc, y = load_cands_multi(train_ids, a.wide)
    xv, yv = load_cands_multi(VAL, a.wide, a.val_neg)  # val_neg: only that many 'nothing' marks (memory)
    x, y = torch.from_numpy(xc), torch.from_numpy(y)
    cnt = torch.bincount(y, minlength=4).float()
    w = len(y) / (4 * cnt.clamp(min=1))
    if a.arch in ("vit", "hvit", "tvit"):
        from deciders import make_vit
        net = make_vit(x.shape[1], 4, d=a.d, depth=a.depth, arch=a.arch, drop_path=a.drop_path)
    else:
        net = make_multi(x.shape[1], a.width)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=a.smooth)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    batch = 128
    steps = a.epochs * (len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    print(f"{a.name}: {sum(p.numel() for p in net.parameters()):,} parameters, {len(x)} train, class counts "
          f"{cnt.int().tolist()} (nothing, spark, wave, puff), {len(xv)} val {np.bincount(yv, minlength=4).tolist()}",
          flush=True)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x) - batch + 1, batch):
            idx = perm[i:i + batch]
            loss = lossf(net(augment(x[idx].float(), g)), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        P = multi_scores(net, xv)
        aucs = " ".join(f"{CLASSES[c]} {roc_auc(P[:, c], yv == c):.4f}" for c in (1, 2, 3) if (yv == c).any())
        print(f"  epoch {ep + 1}: val AUC (one vs rest) {aucs}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind="multi", config=net.config, state_dict=net.state_dict(),
                    meta=dict(ht=HT, hs=HS, wide=bool(a.wide), seed=a.seed, class_weights=w.tolist(),
                              fold=a.fold, nfold=a.nfold, train_ids=train_ids, arch=a.arch, lr=a.lr, wd=a.wd,
                              smooth=a.smooth, epochs=a.epochs)),
               OUT / "models" / f"clf_{a.name}.pt")


# ---------------------------------------------------------------- three-class evaluation

GROW = {2: (90, 32, 170), 3: (40, 15, 15)}  # grow box (frames, px, px) for waves and puffs: ~ their 90th-pct half-extent
CUTS = np.round(np.arange(0.2, 0.96, 0.05), 2)
RANK_CUTS = np.round(np.arange(0.8, 4.001, 0.025), 3)  # eval3 --rank: -log10(share of the pool's marks at or above)


def class_field(S, pts, p, c, shape, pmin=CUTS[0]):
    """Each mark with class probability >= pmin grows a region (as grow_masks: the connected part of
    S >= half S(mark) inside the class's GROW box); -> volume holding, per voxel, the highest probability
    of a mark whose region covers it (so the union at any cut is field >= cut)."""
    R = np.zeros(shape, np.float32)
    for t, y, x, v in np.c_[pts[:, :3], p][p >= pmin]:
        t, y, x = int(t), int(y), int(x)
        sl = tuple(slice(max(0, q - b), min(n, q + b + 1)) for q, b, n in zip((t, y, x), GROW[c], shape))
        sub = S[sl]
        s0 = S[t, y, x]
        cen = (t - sl[0].start, y - sl[1].start, x - sl[2].start)
        reg = np.zeros(sub.shape, bool)
        if s0 > 0:
            lab, _ = ndimage.label(sub >= 0.5 * s0)
            if lab[cen] > 0:
                reg = lab == lab[cen]
        reg[cen] = True
        R[sl] = np.where(reg, np.maximum(R[sl], v), R[sl])
    return R


NMS3 = {2: (60, 30, 100), 3: (20, 10, 10)}  # one event per window (frames, px, px): ~ half a wave / puff


def class_points(pts, p, cut, c):
    """Marks with class probability >= cut, strongest first; a mark within the class's NMS3 window of a
    kept one is dropped (one point per event). -> (n, 4) t, y, x, probability."""
    from scipy.spatial import cKDTree
    k = np.nonzero(p >= cut)[0]
    if not len(k):
        return np.zeros((0, 4))
    k = k[np.argsort(-p[k])]
    q = pts[k, :3] / np.array(NMS3[c], float)
    tree = cKDTree(q)
    taken = np.zeros(len(k), bool)
    keep = []
    for i in range(len(k)):
        if not taken[i]:
            keep.append(i)
            taken[tree.query_ball_point(q[i], 1.0, p=np.inf)] = True
    keep = k[keep]
    return np.c_[pts[keep, :3], p[keep]]


def class_instances(R, pts, p, cut):
    """Union of the regions at a cut, split into connected regions = predicted events.
    -> instance volume, (n, 4) point per event (its most probable mark) + that probability."""
    k = p >= cut
    if not k.any():
        return np.zeros(R.shape, np.int32), np.zeros((0, 4))
    inst, n = ndimage.label(R >= cut, np.ones((3, 3, 3), bool))
    t, y, x = pts[k, :3].astype(int).T
    lab = inst[t, y, x]
    out = []
    for j in range(1, n + 1):
        m = np.nonzero(lab == j)[0]
        if len(m):
            b = m[np.argmax(p[k][m])]
            out.append([t[b], y[b], x[b], p[k][b]])
    return inst, np.array(out, float).reshape(-1, 4)


def event_counts(pts, cls, ev, c, vi=None):
    """Point per predicted instance of class c vs the labelled events of class c (dilated by TOL):
    -> predictions on an event, predictions on an undefined region (dropped), all predictions,
    events hit, all events. Several predictions on one event all count as correct (as in Dotti et al.'s
    metric, many-to-one)."""
    vols, ign = vi if vi is not None else event_volumes(cls, ev)
    ids = np.unique(np.where(cls == c, ev, 0))
    ids = ids[ids > 0]
    if not len(pts):
        return 0, 0, 0, 0, len(ids)
    t, y, x = pts[:, 0].astype(int), pts[:, 1].astype(int), pts[:, 2].astype(int)
    e = vols[c][t, y, x]
    drop = (e == 0) & ign[t, y, x]
    return int((e > 0).sum()), int(drop.sum()), len(pts), len(np.intersect1d(ids, e)), len(ids)


def dotti_class_points(sid, cname):
    f = REPO / "out" / "beyond_afm" / "sparks_real" / "dotti" / f"{sid}_inst_full.npz"
    inst = np.load(f)[cname]
    ids = np.unique(inst)
    ids = ids[ids > 0]
    out = []
    for k in ids:
        vox = np.argwhere(inst == k)
        j = np.argmin(((vox - vox.mean(0)) ** 2).sum(1))
        out.append([*vox[j], 1.0])
    return np.array(out, float).reshape(-1, 4)


def cmd_eval3(a):
    """Three-class deciders vs Dotti et al. per class. Sparks: the point metric of cmd_eval on the
    spark probability. Waves and puffs: marks above a cut, one per event window (class_points), each
    scored by event_counts, at every cut in CUTS.
    --ens NAME...: also the average of those nets' class probabilities (seed averaging)."""
    import torch
    torch.set_num_threads(a.threads)
    ids = a.ids or TEST
    nets = {n: load_any_clf(OUT / "models" / f"clf_{n}.pt") for n in a.nets}
    if a.jobs > 1:  # movies in parallel (fork), then the same aggregation
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.jobs) as pool:
            parts = pool.starmap(eval3_movie, [(a, nets, sid) for sid in ids])
    else:
        parts = [eval3_movie(a, nets, sid) for sid in ids]
    rows, spark_rows, n_sp = [], {}, 0
    for r, sr, k in parts:
        rows += r
        n_sp += k
        for n, v in sr.items():
            spark_rows.setdefault(n, []).extend(v)
    eval3_write(a, rows, spark_rows, n_sp)


def eval3_movie(a, nets, sid):
    rows, spark_rows, n_sp = [], {}, 0
    if True:
        t0 = time.time()
        Z = np.asarray(Zof(sid), np.float32)
        _, cls, ev = load(sid)
        gt = gt_sparks(cls, ev)
        n_sp += len(gt[0])
        vi = event_volumes(cls, ev)
        c = np.load(OUT / "cands" / f"{sid}.npz")
        if a.allmarks:  # every DoG mark (setformer.py marks): training movies' cands are a sample of 3000
            assert not nets, "--allmarks only with --scores (no crops are kept for all marks)"
            c = dict(pts=np.load(OUT / "allmarks" / f"{sid}.npz")["pts"])
        P = {}
        for n, net in nets.items():
            x = clf_input(n, Z, c["pts"], c["crops"])
            P[n] = multi_scores(net, x) if is_multi(net) else np.c_[np.zeros(len(x)), cnn_scores(net, x), np.zeros((len(x), 2))]
        if a.ens:
            P["ensemble " + "+".join(a.ens)] = np.mean([P[n] for n in a.ens], 0)
        for n in a.scores or []:  # class probabilities saved by another stage (setformer.py), aligned with cands
            P[n] = np.load(OUT / "set_scores" / n / f"{sid}.npy")
        for n, pp in P.items():
            r, _, _ = match_points(np.c_[c["pts"][:, :3], pp[:, 1]], gt)
            spark_rows.setdefault(n, []).append(r)
            if n in nets and not is_multi(nets[n]):
                continue
            for cc in (2, 3):
                for cut in (RANK_CUTS if a.rank else CUTS):
                    pts = class_points(c["pts"], pp[:, cc], cut, cc)
                    rows.append(dict(movie=sid, method=n, cls=CLASSES[cc], cut=cut,
                                     **dict(zip(["tp_pred", "dropped", "n_pred", "tp_gt", "n_gt"], event_counts(pts, cls, ev, cc, vi)))))
        if (REPO / "out" / "beyond_afm" / "sparks_real" / "dotti" / f"{sid}_inst_full.npz").exists():
            r, _, _ = match_points(dotti_instances_points(sid), gt)
            spark_rows.setdefault("Dotti 3D U-Net (their instances)", []).append(r)
            for cc in (2, 3):
                rows.append(dict(movie=sid, method="Dotti 3D U-Net (their instances)", cls=CLASSES[cc], cut=1.0,
                                 **dict(zip(["tp_pred", "dropped", "n_pred", "tp_gt", "n_gt"],
                                            event_counts(dotti_class_points(sid, CLASSES[cc]), cls, ev, cc, vi)))))
        print(f"{sid}: {len(c['pts'])} marks ({time.time() - t0:.0f} s)", flush=True)
    return rows, spark_rows, n_sp


def eval3_write(a, rows, spark_rows, n_sp):
    tag = a.tag or "test"
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"eval3_{tag}_per_movie.csv", index=False)
    g = df.groupby(["method", "cls", "cut"])[["tp_pred", "dropped", "n_pred", "tp_gt", "n_gt"]].sum().reset_index()
    g["precision"] = g.tp_pred / np.maximum(g.n_pred - g.dropped, 1)
    g["recall"] = g.tp_gt / np.maximum(g.n_gt, 1)
    g["f1"] = 2 * g.precision * g.recall / np.maximum(g.precision + g.recall, 1e-9)
    sp = []
    for n, rr in spark_rows.items():
        pr = pr_curve(np.concatenate(rr), n_sp)
        sp.append(pr.assign(method=n, cls="sparks"))
    curves = pd.concat([g] + [q.rename(columns={"n_det": "n_pred"}) for q in sp], ignore_index=True)
    curves.to_csv(OUT / f"eval3_{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    best = curves.loc[curves.groupby(["method", "cls"]).f1.idxmax()]
    print(best[["method", "cls", "cut", "precision", "recall", "f1"]].round(3).to_string(index=False))


def cut_from(tag, method, cname):
    """The cut with the best F1 of a method and class in eval3_<tag>.csv (the validation movies)."""
    d = pd.read_csv(OUT / f"eval3_{tag}.csv")
    d = d[(d.method == method) & (d.cls == cname)]
    return float(d.loc[d.f1.idxmax(), "cut"])


def cmd_masks3(a):
    """Instance masks of all three classes for Dotti et al.'s metric, each class at its validation cut
    (eval3 --tag val): one region per detection (grow_masks; waves and puffs: class_points, GROW boxes)."""
    import torch
    torch.set_num_threads(a.threads)
    out = OUT / "masks" / a.name
    out.mkdir(parents=True, exist_ok=True)
    nets = [load_any_clf(OUT / "models" / f"clf_{n}.pt") for n in a.nets or []]
    meth = a.method
    cuts = {c: (cut_from(a.cut_tag, meth, CLASSES[c]) if not a.cuts_json else None) for c in (1, 2, 3)}
    if a.spark_net:  # sparks from a binary decider at its own validation cut, puffs and waves from the ensemble
        snet = load_any_clf(OUT / "models" / f"clf_{a.spark_net}.pt")
        cuts[1] = cut_from(a.cut_tag, a.spark_net, "sparks")
    if a.spark_scores:  # sparks from another stage's saved scores (e.g. the fold-CNN average), at its own cut
        cuts[1] = cut_from(a.cut_tag, a.spark_scores, "sparks")
    src = dict(kv.split("=") for kv in a.class_src or [])  # e.g. sparks=sf1_cnn waves=sf1_cnn puffs=gbm1
    inv = {v: k for k, v in CLASSES.items()}
    for cname, nm in src.items():
        cuts[inv[cname]] = cut_from(a.cut_tag, nm, cname)
    if a.cuts_json:  # per class: source scores and probability cut (rankcuts.py: a share of marks chosen on 34 movies)
        cj = json.load(open(a.cuts_json))
        for cname, v in cj.items():
            src[cname] = v["src"]
            cuts[inv[cname]] = float(v["cut"])
    print("cuts:", {CLASSES[c]: v for c, v in cuts.items()}, flush=True)
    for sid in a.ids or TEST:
        Z = np.asarray(Zof(sid), np.float32)
        S = smooth(Z)
        c = np.load(OUT / "cands" / f"{sid}.npz")
        cache = OUT / "scores_cache" / f"{'+'.join(a.nets)}_{sid}.npy"  # class probabilities of the marks
        if a.scores:
            P = np.load(OUT / "set_scores" / a.scores[0] / f"{sid}.npy")
        elif a.cuts_json:  # every class comes from its own source below
            P = np.zeros((len(c["pts"]), 4), np.float32)
        elif cache.exists():
            P = np.load(cache)
        else:
            P = np.mean([multi_scores(net, clf_input(n, Z, c["pts"], c["crops"])) for n, net in zip(a.nets, nets)], 0)
            cache.parent.mkdir(exist_ok=True)
            np.save(cache, P)
        if a.spark_net:
            cs = OUT / "scores_cache" / f"{a.spark_net}_{sid}.npy"
            if cs.exists():
                P[:, 1] = np.load(cs)
            else:
                P[:, 1] = spark_scores(snet, clf_input(a.spark_net, Z, c["pts"], c["crops"]))
                np.save(cs, P[:, 1])
        if a.spark_scores:
            P = P.copy()
            P[:, 1] = np.load(OUT / "set_scores" / a.spark_scores / f"{sid}.npy")[:, 1]
        for cname, nm in src.items():
            P = P.copy()
            P[:, inv[cname]] = np.load(OUT / "set_scores" / nm / f"{sid}.npy")[:, inv[cname]]
        d = np.c_[c["pts"][:, :3], P[:, 1]]
        pts = {1: d[d[:, 3] >= cuts[1]]}
        res = dict(sparks=grow_masks(S, pts[1], Z.shape))
        for cc in (2, 3):
            pts[cc] = class_points(c["pts"], P[:, cc], cuts[cc], cc)
            res[CLASSES[cc]] = grow_masks(S, pts[cc], Z.shape, box=GROW[cc])
        # one class per voxel (Dotti et al.'s scorer adds the class volumes): a contested voxel goes to
        # the class whose detection there has the higher probability
        sv = np.stack([np.r_[0.0, np.sort(pts[cc][:, 3])[::-1]].astype(np.float32)[res[CLASSES[cc]]] for cc in (1, 2, 3)])
        owner = np.argmax(sv, 0)
        del sv
        for cc in (2, 3):
            if a.cc:  # touching regions -> one event (connected components, as Dotti et al. form puffs and waves)
                res[CLASSES[cc]] = ndimage.label(res[CLASSES[cc]] > 0)[0].astype(np.int32)
        for j, cc in enumerate((1, 2, 3)):  # after merging, so a carved-out event keeps one id
            res[CLASSES[cc]] = np.where(owner == j, res[CLASSES[cc]], 0).astype(np.int32)
        del owner
        np.savez_compressed(out / f"{sid}.npz", **res)
        print(sid, {k: int(v.max()) for k, v in res.items()}, flush=True)


# ---------------------------------------------------------------- 2D U-Nets on 5-frame stacks

K = 2  # frames t-K..t+K


def peak_points(cls, ev, Zs):
    """(t, y, x) of each spark: the maximum of the smoothed Z inside its mask."""
    sp = np.where(cls == 1, ev, 0)
    out = []
    for k, sl in enumerate(ndimage.find_objects(sp), 1):
        if sl is None:
            continue
        m = sp[sl] == k
        v = np.where(m, Zs[sl], -np.inf)
        i = np.unravel_index(np.argmax(v), v.shape)
        out.append([sl[0].start + i[0], sl[1].start + i[1], sl[2].start + i[2]])
    return np.array(out, float).reshape(-1, 3)


def targets(sid, kind, ht=2.0, hs=2.5):
    """Per-frame targets: seg = spark class mask (1), ignore = undefined; heat = 3D Gaussian bumps at
    the spark peaks (sigma ht frames, hs px). Waves and puffs are background in both."""
    _, cls, ev = load(sid)
    ign = cls == 4
    if kind == "seg":
        return (cls == 1).astype(np.float16), ign
    Zs = smooth(np.asarray(Zof(sid), np.float32))
    pk = peak_points(cls, ev, Zs)
    T = np.zeros(cls.shape, np.float32)
    tt, yy, xx = [np.arange(n, dtype=np.float32) for n in cls.shape]
    for t, y, x in pk:
        a0, a1 = max(0, int(t - 4 * ht)), min(cls.shape[0], int(t + 4 * ht) + 2)
        b0, b1 = max(0, int(y - 4 * hs)), min(cls.shape[1], int(y + 4 * hs) + 2)
        c0, c1 = max(0, int(x - 4 * hs)), min(cls.shape[2], int(x + 4 * hs) + 2)
        g = (np.exp(-(tt[a0:a1] - t) ** 2 / (2 * ht * ht))[:, None, None] *
             np.exp(-(yy[b0:b1] - y) ** 2 / (2 * hs * hs))[None, :, None] *
             np.exp(-(xx[c0:c1] - x) ** 2 / (2 * hs * hs))[None, None, :])
        T[a0:a1, b0:b1, c0:c1] = np.maximum(T[a0:a1, b0:b1, c0:c1], g)
    return T.astype(np.float16), ign


def focal_heat_loss(logit, T, alpha=2, beta=4):
    """CenterNet's penalty-reduced focal loss (as archstudy.py; pixels with target > 0.8 are positives)."""
    import torch
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = (T > 0.8).float()
    lp = -((1 - p) ** alpha) * torch.log(p) * pos
    ln = -((1 - T) ** beta) * (p ** alpha) * torch.log(1 - p) * (1 - pos)
    return (lp.sum() + ln.sum()) / pos.sum().clamp_min(1)


def stack_at(Z, t):
    idx = np.clip(np.arange(t - K, t + K + 1), 0, len(Z) - 1)
    return np.asarray(Z[idx], np.float32)


def cmd_net(a):
    import torch
    from model import build, save_model
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    movies = {sid: (np.asarray(Zof(sid), np.float16), *targets(sid, a.kind)) for sid in TRAIN}
    print(f"{a.kind} {a.name}: {len(movies)} training movies loaded", flush=True)
    net = build("unet", in_ch=2 * K + 1, out_ch=1, base=a.base, depth=4, groups=min(8, a.base), seed=a.seed)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * a.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    sids = list(movies)
    w = np.array([len(movies[s][0]) for s in sids], float)
    hot = {s: np.nonzero(np.asarray(movies[s][1]).reshape(len(movies[s][1]), -1).max(1) > 0.5)[0] for s in sids}
    pos_w = None
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        tot = 0
        for _ in range(a.steps):
            xb, tb, ib = [], [], []
            for _ in range(a.batch):
                s = sids[rng.choice(len(sids), p=w / w.sum())]
                Z, T, I = movies[s]
                # half the samples centred on a labelled spark frame, half anywhere
                if rng.random() < 0.5 and len(hot[s]):
                    t = int(rng.choice(hot[s]))
                else:
                    t = int(rng.integers(len(Z)))
                x0 = int(rng.integers(0, Z.shape[2] - 128 + 1))
                xb.append(stack_at(Z, t)[:, :, x0:x0 + 128])
                tb.append(np.asarray(T[t, :, x0:x0 + 128], np.float32))
                ib.append(I[t, :, x0:x0 + 128])
            xb, tb, ib = torch.from_numpy(np.stack(xb)), torch.from_numpy(np.stack(tb)), torch.from_numpy(np.stack(ib))
            if rng.random() < 0.5:
                xb, tb, ib = xb.flip(-1), tb.flip(-1), ib.flip(-1)
            if rng.random() < 0.5:
                xb, tb, ib = xb.flip(-2), tb.flip(-2), ib.flip(-2)
            out = net(xb)[:, 0]
            if a.kind == "seg":
                valid = (~ib).float()
                if pos_w is None:
                    pos_w = 20.0
                bce = torch.nn.functional.binary_cross_entropy_with_logits(out, tb, reduction="none",
                                                                           pos_weight=torch.tensor(pos_w))
                p = torch.sigmoid(out) * valid
                dice = 1 - (2 * (p * tb).sum() + 1) / (p.sum() + (tb * valid).sum() + 1)
                loss = (bce * valid).sum() / valid.sum() + dice
            else:
                loss = focal_heat_loss(out.masked_fill(ib, -20.0), tb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        print(f"  epoch {ep + 1}: loss {tot / a.steps:.4f}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
        (OUT / "models").mkdir(parents=True, exist_ok=True)
        save_model(net, OUT / "models" / f"{a.kind}_{a.name}.pt", kind=a.kind, k=K)


def net_volume(net, Z, batch=16):
    """Per-frame outputs stacked into a (T, H, W) probability volume, flip-averaged in y and x."""
    import torch
    net.eval()
    T = len(Z)
    out = np.zeros(Z.shape, np.float32)
    with torch.no_grad():
        for i in range(0, T, batch):
            xb = torch.from_numpy(np.stack([stack_at(Z, t) for t in range(i, min(T, i + batch))]))
            z = (net(xb) + net(xb.flip(-1)).flip(-1) + net(xb.flip(-2)).flip(-2) + net(xb.flip(-1, -2)).flip(-1, -2)) / 4
            out[i:i + len(xb)] = torch.sigmoid(z[:, 0]).numpy()
    return out


def volume_points(V, floor=0.02, s=(1.0, 1.0, 1.0), cap=100000):
    """Maxima of a (smoothed) probability volume. A tiny fixed jitter breaks ties on flat plateaus
    (float16 outputs), which would otherwise all count as maxima; at most `cap` strongest kept."""
    Vs = ndimage.gaussian_filter(V.astype(np.float32), s) if s else V.astype(np.float32)
    Vs = Vs + np.random.default_rng(0).uniform(0, 1e-6, Vs.shape).astype(np.float32)
    d = peaks3d(Vs, floor, NMS)
    return d[np.argsort(-d[:, 3])[:cap]] if len(d) > cap else d


# ---------------------------------------------------------------- evaluation

def dotti_points(sid, floor=0.02):
    """Their published 3D U-Net (raw class probabilities saved by dotti_infer.py) as a point detector:
    maxima of its spark probability."""
    f = REPO / "out" / "beyond_afm" / "sparks_real" / "dotti" / f"{sid}_raw.npz"
    p = np.load(f)["p"][1].astype(np.float32)
    return volume_points(p, floor)


def dotti_instances_points(sid):
    """Their own final output (their post-processing): one point per predicted spark instance, all
    with score 1 (a single operating point)."""
    f = REPO / "out" / "beyond_afm" / "sparks_real" / "dotti" / f"{sid}_inst_full.npz"
    z = np.load(f)
    inst = z["sparks"]
    ids = np.unique(inst)
    ids = ids[ids > 0]
    if not len(ids):
        return np.zeros((0, 4))
    com = ndimage.center_of_mass(np.ones_like(inst, np.float32), inst, ids)
    pts = np.array(com)
    # a centroid can fall outside a curved instance: use the instance voxel nearest to it
    out = []
    for k, (t, y, x) in zip(ids, pts):
        vox = np.argwhere(inst == k)
        j = np.argmin(((vox - [t, y, x]) ** 2).sum(1))
        out.append([*vox[j], 1.0])
    return np.array(out, float)


def cmd_eval(a):
    import torch
    from cascade import load_clf
    from model import load_model
    torch.set_num_threads(a.threads)
    ids = a.ids or TEST
    methods = {}
    clfs = {f.stem[4:]: load_any_clf(f) for f in sorted((OUT / "models").glob("clf_*.pt"))}
    nets = {f.stem: load_model(f)[0] for f in sorted((OUT / "models").glob("*.pt")) if f.stem.split("_")[0] in ("seg", "heat")}
    pooled = {}
    n_total = 0
    per_movie = []
    for sid in ids:
        t0 = time.time()
        Z = np.asarray(Zof(sid), np.float32)
        _, cls, ev = load(sid)
        gt = gt_sparks(cls, ev)
        n_total += len(gt[0])
        dets = {}
        S = smooth(Z)
        dets["classical: smoothed Z maxima"] = peaks3d(S, 0.3)
        c = np.load(OUT / "cands" / f"{sid}.npz")
        dets["classical: DoG maxima"] = c["pts"]
        for name, net in clfs.items():
            p = spark_scores(net, clf_input(name, Z, c["pts"], c["crops"]))
            dets[f"DoG + CNN {name}"] = np.c_[c["pts"][:, :3], p]
        for name, net in nets.items():
            V = net_volume(net, Z)
            dets[f"2D U-Net {name}"] = volume_points(V)
        if (REPO / "out" / "beyond_afm" / "sparks_real" / "dotti" / f"{sid}_raw.npz").exists():
            dp = dotti_points(sid)
            dets["Dotti 3D U-Net (spark prob. maxima)"] = dp
            # cross-check: their net marks, our CNN decides (score = their probability x our CNN's)
            Zh = Z.astype(np.float16)
            for name, net in clfs.items():
                p = spark_scores(net, clf_input(name, Zh, dp))
                dets[f"Dotti marks + CNN {name}"] = np.c_[dp[:, :3], p * dp[:, 3]]
        if (REPO / "out" / "beyond_afm" / "sparks_real" / "dotti" / f"{sid}_inst_full.npz").exists():
            dets["Dotti 3D U-Net (their instances)"] = dotti_instances_points(sid)
        for name, d in dets.items():
            rows, n, _ = match_points(d, gt)
            pooled.setdefault(name, []).append(rows)
            pr = pr_curve(rows, n)
            sm = summarize(pr, name)
            per_movie.append(dict(movie=sid, n_sparks=n, **sm))
        print(f"{sid}: {len(gt[0])} sparks, {len(dets)} methods ({time.time() - t0:.0f} s)", flush=True)
    rows = []
    curves = []
    for name, rr in pooled.items():
        pr = pr_curve(np.concatenate(rr), n_total)
        rows.append(summarize(pr, name))
        curves.append(pr.assign(method=name))
    df = pd.DataFrame(rows)
    tag = a.tag or "test"
    df.to_csv(OUT / f"eval_{tag}.csv", index=False)
    pd.concat(curves).to_csv(OUT / f"pr_{tag}.csv", index=False)
    pd.DataFrame(per_movie).to_csv(OUT / f"eval_{tag}_per_movie.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"{n_total} sparks in {len(ids)} movies")
    print(df.round(3).to_string(index=False))


def grow_masks(S, pts, shape, frac=0.5, box=(8, 10, 10)):
    """Point detections -> instance masks: the connected region of S >= frac x S(point) around each
    point, inside a box of +-8 frames, +-10 px; stronger points first, no overwriting."""
    M = np.zeros(shape, np.int32)
    for k, (t, y, x, _) in enumerate(pts[np.argsort(-pts[:, 3])], 1):
        t, y, x = int(t), int(y), int(x)
        sl = tuple(slice(max(0, c - b), min(n, c + b + 1)) for c, b, n in zip((t, y, x), box, shape))
        sub = S[sl]
        v = S[t, y, x]
        lab, _ = ndimage.label(sub >= frac * v) if v > 0 else (np.zeros(sub.shape, int), 0)
        c = (t - sl[0].start, y - sl[1].start, x - sl[2].start)
        reg = lab == lab[c] if lab[c] > 0 else np.zeros(sub.shape, bool)
        reg[c] = True
        free = M[sl] == 0
        M[sl][reg & free] = k
    return M


def cmd_masks(a):
    """Instance masks of one method at one cut for the given movies (default: test), for scoring with
    Dotti et al.'s own IoMin metric (beyond_afm/sparks_real/dotti_metric.py)."""
    import torch
    from cascade import load_clf
    from model import load_model
    torch.set_num_threads(a.threads)
    out = OUT / "masks" / a.name
    out.mkdir(parents=True, exist_ok=True)
    for sid in a.ids or TEST:
        Z = np.asarray(Zof(sid), np.float32)
        S = smooth(Z)
        if a.method.startswith("clf_"):
            c = np.load(OUT / "cands" / f"{sid}.npz")
            net = load_any_clf(OUT / "models" / f"{a.method}.pt")
            d = np.c_[c["pts"][:, :3], spark_scores(net, clf_input(a.method, Zof(sid), c["pts"], c["crops"]))]
        elif a.method == "dog":
            d = np.load(OUT / "cands" / f"{sid}.npz")["pts"]
        else:
            net, _ = load_model(OUT / "models" / f"{a.method}.pt")
            d = volume_points(net_volume(net, Z))
        d = d[d[:, 3] >= a.cut]
        M = grow_masks(S, d, Z.shape) if not a.ball else grow_masks(np.ones_like(S), d, Z.shape, box=(1, 2, 2))
        np.savez_compressed(out / f"{sid}.npz", sparks=M)
        print(sid, f"{len(d)} detections", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["prep", "cands", "cls", "clf", "net", "eval", "eval3", "masks", "masks3"])
    p.add_argument("--nets", nargs="*", default=["cnn16", "cnn16m"])
    p.add_argument("--ens", nargs="*", default=[])
    p.add_argument("--method", default="clf_cnn16")
    p.add_argument("--cc", action="store_true", help="masks3: puffs and waves as connected components of their regions")
    p.add_argument("--spark-net", default=None, help="masks3: take the spark class from this (binary) decider")
    p.add_argument("--spark-scores", default=None, help="masks3: take the spark class from set_scores/NAME")
    p.add_argument("--class-src", nargs="*", help="masks3: per class source, e.g. sparks=sf1_cnn puffs=gbm1 (set_scores/NAME)")
    p.add_argument("--cut", type=float, default=0.5)
    p.add_argument("--ball", action="store_true", help="masks = 3 frames x 5 x 5 px around each point")
    p.add_argument("--ids", nargs="*")
    p.add_argument("--name", default="cnn16")
    p.add_argument("--kind", default="seg")
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--arch", default="2d", choices=["2d", "3d", "vit", "hvit", "tvit"],
                   help="clf --multi: vit/hvit/tvit = transformer deciders (deciders.py)")
    p.add_argument("--d", type=int, default=64, help="transformer width")
    p.add_argument("--depth", type=int, default=4, help="transformer blocks")
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=1e-4, help="AdamW weight decay (clf --multi)")
    p.add_argument("--smooth", type=float, default=0.0, help="label smoothing (clf --multi)")
    p.add_argument("--val-neg", type=int, default=0, help="clf --multi: keep only this many 'nothing' val marks")
    p.add_argument("--multi", action="store_true", help="clf: three-class decider (spark, wave, puff vs nothing)")
    p.add_argument("--scores", nargs="+", default=None, help="eval3/masks3: class probabilities from out/.../set_scores/NAME/")
    p.add_argument("--cuts-json", default=None, help="masks3: {class: {src, cut}} from rankcuts.py (overrides --cut-tag)")
    p.add_argument("--rank", action="store_true", help="eval3: waves/puffs cut grid in -log10(share) units (scores from rankcuts.py ranks)")
    p.add_argument("--cut-tag", default="val", help="masks3: take cuts from eval3_<TAG>.csv")
    p.add_argument("--jobs", type=int, default=1, help="eval3: movies in parallel")
    p.add_argument("--allmarks", action="store_true", help="eval3: score all marks (out/.../allmarks), e.g. on training movies")
    p.add_argument("--fold", type=int, default=-1, help="clf --multi: leave out fold FOLD of the training movies")
    p.add_argument("--nfold", type=int, default=3)
    p.add_argument("--wide", action="store_true", help="append the 66-frame x 66 px wide view (name the net *wide*)")
    p.add_argument("--base", type=int, default=8)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--tag")
    a = p.parse_args(argv)
    {"prep": cmd_prep, "cands": cmd_cands, "cls": cmd_cls, "clf": cmd_clf, "net": cmd_net, "eval": cmd_eval, "eval3": cmd_eval3, "masks": cmd_masks,
     "masks3": cmd_masks3}[a.cmd](a)


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
