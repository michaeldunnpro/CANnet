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

from common import (ALL, NMS, OUT, REPO, TEST, TRAIN, VAL, dog, gt_sparks, load, match_points, peaks3d, pr_curve,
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


def load_any_clf(path):
    import torch
    from cascade import load_clf
    ck = torch.load(path, map_location="cpu", weights_only=False)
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
            p = cnn_scores(net, clf_input(name, Z, c["pts"], c["crops"]))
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
                p = cnn_scores(net, clf_input(name, Zh, dp))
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
            d = np.c_[c["pts"][:, :3], cnn_scores(net, clf_input(a.method, Zof(sid), c["pts"], c["crops"]))]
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
    p.add_argument("cmd", choices=["prep", "cands", "clf", "net", "eval", "masks"])
    p.add_argument("--method", default="clf_cnn16")
    p.add_argument("--cut", type=float, default=0.5)
    p.add_argument("--ball", action="store_true", help="masks = 3 frames x 5 x 5 px around each point")
    p.add_argument("--ids", nargs="*")
    p.add_argument("--name", default="cnn16")
    p.add_argument("--kind", default="seg")
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--arch", default="2d", choices=["2d", "3d"])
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
    {"prep": cmd_prep, "cands": cmd_cands, "clf": cmd_clf, "net": cmd_net, "eval": cmd_eval, "masks": cmd_masks}[a.cmd](a)


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
