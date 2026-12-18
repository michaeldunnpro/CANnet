#!/usr/bin/env python3
"""Second-stage accept/reject classifier for the core U-Net's detections
(experimental; the "false-positive reduction" stage of two-stage detectors).

The core U-Net proposes candidate regions (hysteresis with a permissive seed,
--seed-thr, default 0.3, extension seed - 0.2, so the classifier sees more borderline cases than
predict.py's 0.5 would give). For every candidate a small crop around its centre
is cut from the input stack and the U-Net's probability map, and a small CNN
answers one question: is this a real spot?

    python reject/cascade.py build --core out/train/joint/core_s0/last.pt \
        --shards out/train/synthetic/clf_sweep --out out/train/reject/cand_train_s0.npz
    python reject/cascade.py train --train out/train/reject/cand_train_s0.npz \
        --val out/train/reject/cand_val_s0.npz --out out/train/reject/clf_s0.pt
    python reject/cascade.py eval --core ... --clf out/train/reject/clf_s0.pt --halo ...

Labels follow halo_eval.py: a candidate is true when at least 20 % of it lies on
one synthetic spot's half-max label. Build the classifier's training candidates
on synthetic images the U-Net never trained on (here clf_sweep, seed 2): on its
own training images the U-Net makes few, unrepresentative mistakes.

Crop channels (CROP x CROP binned px, centred on the candidate's centroid):
  0-2  the prepared input frames (bias - 0.1 V, bias, bias + 0.1 V)
  3    the U-Net's core probability
  4    the candidate's own region mask (other regions in the crop are not marked)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(REPO / "unet"), str(REPO / "synthetic")]
import config as C  # noqa: E402
from data import load_shards  # noqa: E402
from halo_eval import (at_false_rate, defect_counts, frame_cache, load, predict,  # noqa: E402
                       real_cache, Channel)
from predict import halo_filter, hysteresis  # noqa: E402
from data import prepare_stack  # noqa: E402

CROP = 32


def load_net(path, channel=0):
    """A U-Net as a 1-channel net: for a joint core + halo model (train.py --target both)
    channel 0 is its core output and channel 1 its halo output."""
    net, meta = load(path)
    if net.config.get("out_ch", 1) == 2:
        return Channel(net, channel), meta
    return net, meta
FEATURES = ["max_prob", "mean_prob", "log_area", "centre_contrast", "frame_agreement", "compactness"]


# --------------------------------------------------------------------------
# candidates
# --------------------------------------------------------------------------

def candidates(X, P, seed_thr, low_thr, min_area, inst=None):
    """Regions of every probability map, with crops, hand features and (given the
    synthetic instance labels) true/false labels. Returns a dict of arrays."""
    crops, feats, labels, img_idx, regs = [], [], [], [], []
    h = CROP // 2
    for i, (x, p) in enumerate(zip(X, P)):
        lab = hysteresis(p, seed_thr, low_thr, min_area)
        n = lab.max()
        if not n:
            continue
        xp = np.pad(x, ((0, 0), (h, h), (h, h)), mode="reflect")
        pp = np.pad(p, h)
        lp = np.pad(lab, h)
        for k in range(1, n + 1):
            m = lab == k
            r, c = ndimage.center_of_mass(m)
            r, c = int(round(r)) + h, int(round(c)) + h
            sl = (slice(r - h, r + h), slice(c - h, c + h))
            crop = np.concatenate([xp[(slice(None),) + sl], pp[sl][None], (lp[sl] == k)[None].astype(np.float32)])
            crops.append(crop.astype(np.float32))
            # hand features: probability, size, contrast of the centre frame inside vs a ring
            # around it, agreement of the three frames' contrast, and how compact the region is
            ring = ndimage.binary_dilation(m, iterations=4) & ~ndimage.binary_dilation(m, iterations=1)
            con = [abs(float(f[m].mean() - f[ring].mean())) if ring.any() else 0.0 for f in x]
            per = m.sum() - ndimage.binary_erosion(m).sum()
            feats.append([  # contrast is unsigned: spots are bright or dark
                          float(p[m].max()), float(p[m].mean()), float(np.log(m.sum())), con[len(con) // 2],
                          float(np.std(con) / (abs(np.mean(con)) + 1)), float(per ** 2 / (4 * np.pi * m.sum()))])
            img_idx.append(i)
            regs.append(k)
            if inst is not None:
                area = m.sum()
                ks, ov = np.unique(inst[i][m], return_counts=True)
                ov = ov[ks > 0]
                labels.append(bool(len(ov) and ov.max() >= 0.2 * area))
    out = dict(crops=np.stack(crops) if crops else np.zeros((0, X.shape[1] + 2, CROP, CROP), np.float32),
               feats=np.array(feats, np.float32).reshape(-1, len(FEATURES)),
               image=np.array(img_idx), region=np.array(regs))
    if inst is not None:
        out["label"] = np.array(labels, bool)
    return out


def cmd_build(a):
    core, _ = load_net(a.core, 0)
    X, _, inst, dep = load_shards(a.shards, C.BIN, a.limit, sweep=True, target="core")
    t = time.time()
    P = predict(core, X)
    print(f"U-Net on {len(X)} images: {time.time() - t:.0f} s")
    cand = candidates(X, P, a.seed_thr, low(a.seed_thr), a.min_area, inst)
    lab = cand["label"]
    print(f"{len(lab)} candidates: {lab.sum()} true, {(~lab).sum()} false "
          f"({(~lab).sum() / len(X):.2f} false per image at seed {a.seed_thr})")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **cand)
    print(f"Wrote {a.out}")


# --------------------------------------------------------------------------
# classifiers
# --------------------------------------------------------------------------

class SpotClassifier(nn.Module):
    """Small CNN: three conv stages (3x3 conv, GroupNorm, LeakyReLU, max-pool), global
    average and max pooling, one linear layer. width 8 -> 8-16-32 channels, ~8k params."""

    def __init__(self, in_ch=5, width=8):
        super().__init__()
        self.config = dict(in_ch=in_ch, width=width)
        layers, c = [], in_ch
        for w in (width, 2 * width, 4 * width):
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.GroupNorm(min(4, w), w), nn.LeakyReLU(0.01),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.GroupNorm(min(4, w), w), nn.LeakyReLU(0.01),
                       nn.MaxPool2d(2)]
            c = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(2 * c, 1)

    def forward(self, x):
        z = self.body(x)
        return self.head(torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1))[:, 0]


class FeatureClassifier(nn.Module):
    """Baseline: logistic regression on the standardised hand features."""

    def __init__(self, n=len(FEATURES)):
        super().__init__()
        self.config = dict(n=n)
        self.register_buffer("mu", torch.zeros(n))
        self.register_buffer("sd", torch.ones(n))
        self.lin = nn.Linear(n, 1)

    def forward(self, f):
        return self.lin((f - self.mu) / self.sd)[:, 0]


def _flip_batch(x, g):
    if torch.rand(1, generator=g) < 0.5:
        x = x.flip(-1)
    if torch.rand(1, generator=g) < 0.5:
        x = x.flip(-2)
    return x


def train_classifier(kind, tr, va, epochs, seed, width=8, lr=3e-3, batch=128, log=print):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    y = torch.from_numpy(tr["label"].astype(np.float32))
    if kind == "cnn":
        x, xv = torch.from_numpy(tr["crops"]), torch.from_numpy(va["crops"])
        net = SpotClassifier(x.shape[1], width)
    else:
        x, xv = torch.from_numpy(tr["feats"]), torch.from_numpy(va["feats"])
        net = FeatureClassifier(x.shape[1])
        net.mu.copy_(x.mean(0))
        net.sd.copy_(x.std(0).clamp_min(1e-6))
    pos = float(y.mean())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6)))  # balance the classes
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * max(1, len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    log(f"{kind}: {sum(p.numel() for p in net.parameters()):,} parameters, {len(x)} train ({pos:.0%} true), "
        f"{len(xv)} validation")
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x) - batch + 1, batch):
            idx = perm[i:i + batch]
            xb = _flip_batch(x[idx], g) if kind == "cnn" else x[idx]
            loss = lossf(net(xb), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        pv = score(net, xv)
        auc = roc_auc(pv, va["label"])
        log(f"  epoch {ep + 1}: validation AUC {auc:.4f}")
    return net, auc  # last epoch: the validation set only reports, it picks nothing


@torch.no_grad()
def score(net, x, batch=1024):
    net.eval()
    x = torch.as_tensor(x)
    out = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch]
        z = net(xb)
        if isinstance(net, SpotClassifier):  # flip averaging, as for the U-Net
            z = (z + net(xb.flip(-1)) + net(xb.flip(-2)) + net(xb.flip(-1).flip(-2))) / 4
        out.append(torch.sigmoid(z))
    return torch.cat(out).numpy() if out else np.zeros(0)


def roc_auc(p, y):
    y = np.asarray(y, bool)
    r = np.argsort(np.argsort(p)) + 1  # ranks (ties are rare)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))


def save_clf(net, kind, path, **meta):
    torch.save(dict(kind=kind, config=net.config, state_dict=net.state_dict(), meta=meta), path)


def load_clf(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = (SpotClassifier if ck["kind"] == "cnn" else FeatureClassifier)(**ck["config"])
    net.load_state_dict(ck["state_dict"])
    return net.eval(), ck["kind"]


def cmd_train(a):
    parts = [dict(np.load(f)) for f in a.train]
    tr = {k: np.concatenate([q[k] for q in parts]) for k in ("crops", "feats", "label")}
    va = dict(np.load(a.val))
    t = time.time()
    net, auc = train_classifier(a.kind, tr, va, a.epochs, a.seed, a.width)
    print(f"last-epoch validation AUC {auc:.4f}, {time.time() - t:.0f} s")
    save_clf(net, a.kind, a.out, auc=auc, train=a.train)
    print(f"Wrote {a.out}")


# --------------------------------------------------------------------------
# evaluation: core alone (threshold sweep) vs core + halo vs core + classifier
# --------------------------------------------------------------------------

def match_regions(lab, inst, dep):
    """(good region flags, found spot flags, faint flags) with halo_eval's rules."""
    n = lab.max()
    good = np.zeros(n + 1, bool)
    if n:
        area = np.bincount(lab.ravel(), minlength=n + 1)
        for k in dep:
            ov = np.bincount(lab[inst == k], minlength=n + 1)
            good |= ov >= 0.2 * np.maximum(area, 1)
        good[0] = False
    return good


def synth_score(labs, inst, depths, faint=4.0):
    fp = found = total = ff = tf = 0
    for lab, li, dep in zip(labs, inst, depths):
        good = match_regions(lab, li, dep)
        fp += int(lab.max() - good.sum())
        pred = good[lab]
        for k, d in dep.items():
            m = li == k
            if m.sum() < 2:
                continue
            ok = pred[m].mean() >= 0.3
            total += 1
            found += ok
            if d < faint:
                tf += 1
                ff += ok
    return fp / len(labs), ff / max(1, tf), found / max(1, total)


def keep_regions(lab, keep_ids):
    out = np.where(np.isin(lab, keep_ids), lab, 0)
    return ndimage.label(out > 0)[0] if out.any() else out


def cmd_eval(a):
    torch.set_num_threads(a.threads) if a.threads else None
    min_area = max(1, C.MIN_AREA_PX // 4)
    core, _ = load_net(a.core, 0)
    X, _, inst, dep = load_shards(a.val, C.BIN, sweep=True, target="core")
    P = predict(core, X)
    rows = []

    def add(name, setting, labs):
        fp, rf, r = synth_score(labs, inst, dep)
        rows.append(dict(method=name, setting=setting, false_per_img=fp, recall_faint=rf, recall=r))

    for hi in [0.97, 0.93, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]:  # core alone
        add("core", hi, [hysteresis(p, hi, max(0.02, hi - 0.2), min_area) for p in P])
    halo_masks = None
    if a.halo:
        halo, _ = load_net(a.halo, 1)
        PH = predict(halo, X)
        halo_masks = [hysteresis(q, C.HALO_THRESHOLD, C.THRESHOLD_LOW, min_area) > 0 for q in PH]
        for hi in [0.97, 0.93, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]:
            add("core+halo", hi, [halo_filter(hysteresis(p, hi, max(0.02, hi - 0.2), min_area), hm, C.HALO_SUPPORT)[0]
                                  for p, hm in zip(P, halo_masks)])
    clfs = [(Path(c).stem, *load_clf(c)) for c in a.clf]
    cuts = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
    for name, clf, kind in clfs:
        for st in a.seed_thr:
            cand = candidates(X, P, st, low(st), min_area)
            s = score(clf, cand["crops"] if kind == "cnn" else cand["feats"])
            base = [hysteresis(p, st, low(st), min_area) for p in P]
            for cut in cuts:
                labs = [keep_regions(lab, cand["region"][cand["image"] == i][s[cand["image"] == i] >= cut])
                        for i, lab in enumerate(base)]
                add(f"core+{name} (seed {st})", cut, labs)
                if halo_masks is not None:  # both filters: a spot needs halo support and the classifier's yes
                    add(f"core+halo+{name} (seed {st})", cut,
                        [halo_filter(lab, hm, C.HALO_SUPPORT)[0] for lab, hm in zip(labs, halo_masks)])
    # summary at equal false-alarm rates
    summ = []
    for m in dict.fromkeys(r["method"] for r in rows):
        pts = [(r["setting"], r["false_per_img"], r["recall_faint"], r["recall"]) for r in rows if r["method"] == m]
        at_def = [r for r in rows if r["method"] == m and r["setting"] in (0.5,)]
        summ.append(dict(method=m, **{f"faint@{t}fp": at_false_rate(pts, t) for t in (0.25, 0.1, 0.05)},
                         **{f"recall@{t}fp": at_false_rate([(q[0], q[1], q[3]) for q in pts], t) for t in (0.1,)},
                         **({"false_per_img@0.5": at_def[0]["false_per_img"],
                             "faint@0.5": at_def[0]["recall_faint"]} if at_def else {})))
    for s_ in summ:
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in s_.items()))
    # real data: D1/D2 averaged per bias and the 82 D2 frames
    real_rows = []
    if not a.no_real:
        real = real_sets(Path(a.cache), core.config["in_ch"])
        for tag, Xr, flats, defects in real:
            Pr = predict(core, Xr)
            PHr = predict(halo, Xr) if a.halo else None
            # every variant is labelled at the U-Net's binned resolution, then upsampled
            variants = {"core": lambda i, lab: lab}
            if a.halo:
                variants["core+halo"] = lambda i, lab: halo_filter(
                    lab, hysteresis(PHr[i], C.HALO_THRESHOLD, C.THRESHOLD_LOW, min_area) > 0, C.HALO_SUPPORT)[0]
            for v, f in variants.items():
                for hi in (0.5, 0.8, 0.9):
                    labs = [up(f(i, hysteresis(Pr[i], hi, hi - 0.2, min_area)), fl.shape) for i, fl in enumerate(flats)]
                    real_rows.append(dict(data=tag, method=v, setting=hi, **real_counts(labs, defects)))
            for name, clf, kind in clfs:
                for st in a.seed_thr:
                    cand = candidates(Xr, Pr, st, low(st), min_area)
                    s = score(clf, cand["crops"] if kind == "cnn" else cand["feats"])
                    for cut in a.real_cuts:
                        labs, labs_h = [], []
                        for i, fl in enumerate(flats):
                            lab = keep_regions(hysteresis(Pr[i], st, low(st), min_area),
                                               cand["region"][cand["image"] == i][s[cand["image"] == i] >= cut])
                            labs.append(up(lab, fl.shape))
                            if a.halo:
                                labs_h.append(up(variants["core+halo"](i, lab), fl.shape))
                        real_rows.append(dict(data=tag, method=f"core+{name} (seed {st})", setting=cut,
                                              **real_counts(labs, defects)))
                        if a.halo:
                            real_rows.append(dict(data=tag, method=f"core+halo+{name} (seed {st})", setting=cut,
                                                  **real_counts(labs_h, defects)))
        for r in real_rows:
            print("  ".join(f"{k}={v}" for k, v in r.items()))
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        for path, data in ((out, rows), (out.with_name(out.stem + "_summary.csv"), summ),
                           (out.with_name(out.stem + "_real.csv"), real_rows)):
            if data:
                keys = list(dict.fromkeys(k for r in data for k in r))
                with open(path, "w", newline="") as fh:
                    w = csv.DictWriter(fh, keys, restval="")
                    w.writeheader()
                    w.writerows(data)
        print(f"Wrote {out} (+ _summary, _real)")


def low(seed_thr):
    """Extension threshold of the hysteresis, as halo_eval.py's threshold sweeps."""
    return max(0.02, seed_thr - 0.2)


def up(lab, shape):
    """Binned label image -> full resolution (nearest), cut to shape."""
    out = np.zeros(shape, lab.dtype)
    z = np.kron(lab, np.ones((2, 2), lab.dtype))[:shape[0], :shape[1]]
    out[:z.shape[0], :z.shape[1]] = z
    return out


def real_counts(labs, defects):
    hits = off = 0
    for lab in labs:
        h, o = defect_counts(lab, defects)
        hits += h
        off += o
    return dict(hits=hits, off=off)


def real_sets(cache, K):
    cache_d = real_cache(cache)
    frames = frame_cache(cache.with_name("real_frames_D2.pkl"))
    h = K // 2
    out = []
    for src in ("D1", "D2"):
        its = sorted([it for it in cache_d["items"] if it["source"] == src], key=lambda it: it["bias"])
        X = np.stack([prepare_stack([its[min(max(i + d, 0), len(its) - 1)]["flat"] for d in range(-h, h + 1)], 2)
                      for i in range(len(its))])
        out.append((src, X, [it["flat"] for it in its], cache_d["defects"][src]))
    Xf = np.stack([prepare_stack([frames[min(max(i + 2 * d, 0), len(frames) - 1)]["flat"] for d in range(-h, h + 1)], 2)
                   for i in range(len(frames))])
    out.append(("D2f", Xf, [it["flat"] for it in frames], cache_d["defects"]["D2"]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="candidate crops + labels from synthetic shards")
    b.add_argument("--core", required=True)
    b.add_argument("--shards", nargs="+", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--limit", type=int, default=None)
    b.add_argument("--seed-thr", type=float, default=0.3)
    b.add_argument("--min-area", type=int, default=max(1, C.MIN_AREA_PX // 4))
    t = sub.add_parser("train", help="train the accept/reject classifier")
    t.add_argument("--train", nargs="+", required=True, help="one or more candidate files (concatenated)")
    t.add_argument("--val", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--kind", default="cnn", choices=["cnn", "features"])
    t.add_argument("--width", type=int, default=8)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval", help="core alone / core + halo / core + classifier")
    e.add_argument("--core", required=True)
    e.add_argument("--halo", default=None)
    e.add_argument("--clf", nargs="+", required=True)
    e.add_argument("--val", nargs="+", default=[str(REPO / "out" / "train" / "synthetic" / "val_sweep")])
    e.add_argument("--seed-thr", type=float, nargs="+", default=[0.5, 0.3])
    e.add_argument("--real-cuts", type=float, nargs="+", default=[0.5, 0.8, 0.9])
    e.add_argument("--cache", default=str(REPO / "out" / "train" / "joint" / "real_cache.pkl"))
    e.add_argument("--no-real", action="store_true")
    e.add_argument("--threads", type=int, default=0)
    e.add_argument("--out", default=None)
    a = p.parse_args(argv)
    return {"build": cmd_build, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
