#!/usr/bin/env python3
"""Score trained sweep models (unet_lite checkpoints or the plain baseline from
unet/) on the metrics of the earlier architecture study.

    python unet_lite/benchmark.py out/train/lite/runs/*/last.pt --out out/train/lite/bench.csv

Every model gets flip averaging and the hysteresis thresholds of unet/predict.py
(seed 0.5, extend 0.3, at least 20 px at full resolution).

Synthetic validation (out/train/lite/val_sweep: real D2 backgrounds and spots,
which training never sees; exact half-max labels)
  recall, recall_faint  spot recall; faint = depth < 4 x pixel noise; a spot is
                        found when predicted regions cover >= 30 % of it
  false_per_img         predicted regions that are not a detection, per image
  faint@0.25fp, faint@0.1fp
                        faint recall with the seed threshold moved until there
                        are 0.25 (0.1) false regions per image: sensitivity at an
                        equal false-alarm rate (the study's headline metric)
  iou_deep, iou_faint   median IoU of found spots with their label
  dice                  pixel Dice at 0.5
Real data (full resolution; both defects stay put through each sweep)
  D1_iou, D2_iou        median IoU with the half-max region of the sorter's good spots
  D1_hits, D2_hits      bias steps x 2 defects with a predicted region on a defect
  D1_off, D2_off        predicted regions away from both defects
  D2f_hits, D2f_off     the same on the 82 single D2 frames (noisier)
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO / "unet"))
sys.path.insert(2, str(REPO / "synthetic"))
from model import count_macs, count_params, load_model  # noqa: E402
from data import flip, load_shards, pad_to_multiple, prepare_stack  # noqa: E402

THRESHOLD, THRESHOLD_LOW, MIN_AREA_PX = 0.5, 0.3, 20
FLIPS = [(), (-1,), (-2,), (-2, -1)]
DEFECT_RADIUS_PX = 20
FIELDS = ["model", "params", "mmacs", "epoch", "train_s", "recall", "recall_faint", "false_per_img", "iou_deep",
          "iou_faint", "dice", "faint@0.25fp", "faint@0.1fp", "D1_iou", "D1_missed", "D1_hits", "D1_off",
          "D2_iou", "D2_missed", "D2_hits", "D2_off", "D2f_hits", "D2f_off"]


@torch.no_grad()
def predict(net, X, tta=True, batch=16):
    net.eval()
    Xp, (h, w) = pad_to_multiple(X, 2 ** net.config["depth"])
    out = []
    for i in range(0, len(Xp), batch):
        t = torch.from_numpy(np.ascontiguousarray(Xp[i:i + batch]))
        p = 0
        for f in (FLIPS if tta else [()]):
            z = net(flip(t, f))
            p = p + (torch.flip(z, f) if f else z).sigmoid()
        out.append((p / (len(FLIPS) if tta else 1))[:, 0, :h, :w].numpy())
    return np.concatenate(out)


def hysteresis(prob, high, low, min_area):
    lab, n = ndimage.label(prob > min(low, high))
    if n == 0:
        return lab
    idx = np.arange(1, n + 1)
    peak = np.asarray(ndimage.maximum(prob, lab, idx))
    size = np.asarray(ndimage.sum(np.ones_like(prob), lab, idx))
    keep = np.zeros(n + 1, bool)
    keep[1:] = (peak >= high) & (size >= min_area)
    out, _ = ndimage.label(keep[lab])
    return out


def score_synthetic(probs, inst, depths, high, low, min_area, faint=4.0):
    found_f = total_f = found = total = fp = 0
    iou_deep, iou_faint = [], []
    for p, lab, dep in zip(probs, inst, depths):
        pl = hysteresis(p, high, low, min_area)
        n = pl.max()
        good = np.zeros(n + 1, bool)  # a region is a detection if >= 20 % of it lies on one spot
        if n:
            area = np.bincount(pl.ravel(), minlength=n + 1)
            for k in dep:
                ov = np.bincount(pl[lab == k], minlength=n + 1)
                good |= ov >= 0.2 * np.maximum(area, 1)
            good[0] = False
        pl = np.where(good[pl], pl, 0)
        pred = pl > 0
        fp += int(n - good.sum())
        for k, d in dep.items():
            m = lab == k
            if m.sum() < 2:
                continue
            ok = pred[m].mean() >= 0.3
            total += 1
            found += ok
            if d < faint:
                total_f += 1
                found_f += ok
            if ok:
                ks = np.unique(pl[m])
                reg = np.isin(pl, ks[ks > 0])
                (iou_faint if d < faint else iou_deep).append((reg & m).sum() / (reg | m).sum())
    return dict(recall=found / max(1, total), recall_faint=found_f / max(1, total_f), false_per_img=fp / len(probs),
                iou_deep=float(np.median(iou_deep)) if iou_deep else 0.0,
                iou_faint=float(np.median(iou_faint)) if iou_faint else 0.0)


def at_false_rate(probs, inst, depths, target, min_area):
    """Faint recall at `target` false regions per image (seed threshold swept, low = seed - 0.2)."""
    pts = []
    for hi in [0.97, 0.93, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05]:
        s = score_synthetic(probs, inst, depths, hi, max(0.02, hi - 0.2), min_area)
        pts.append((s["false_per_img"], s["recall_faint"]))
    pts.sort()
    fps = np.array([p[0] for p in pts])
    rec = np.maximum.accumulate(np.array([p[1] for p in pts]))
    if target <= fps[0]:
        return float(rec[0]) if fps[0] <= target * 1.05 else float("nan")
    return float(np.interp(target, fps, rec))


# --------------------------------------------------------------------------
# Real data
# --------------------------------------------------------------------------

def real_cache(path):
    path = Path(path)
    if path.exists():
        return pickle.loads(path.read_bytes())
    import common as cm
    import sort_spots as ss
    sargs = ss.parse_args(["x"])
    items = []
    for src in (1, 2):
        for img in cm.load_images([src]):
            fwhm = cm.default_fwhm_nm(img)
            flat, dets, _ = cm.flatten_and_detect(img, fwhm)
            refs = []
            for det in dets:
                m, hm, reg = ss.measure(img, flat, det, dets, fwhm, sargs)
                if reg is not None:
                    refs.append((bool(m["good"]), reg, (m["centroid_row"], m["centroid_col"])))
            items.append(dict(name=img.name, source=img.source, bias=img.bias, flat=flat.astype(np.float32), refs=refs))
    defects = {}  # defect positions: median position of the good spots in each half of the frame
    for src in ("D1", "D2"):
        cs = np.array([c for it in items if it["source"] == src for g, _, c in it["refs"] if g], float)
        top = cs[:, 0] < 128
        defects[src] = [tuple(np.median(cs[top], 0)), tuple(np.median(cs[~top], 0))]
    out = dict(items=items, defects=defects)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def frame_cache(path):
    path = Path(path)
    if path.exists():
        return pickle.loads(path.read_bytes())
    import common as cm
    items = []
    for img in cm.load_images([2], average=False):
        flat, _, _ = cm.flatten_and_detect(img, cm.default_fwhm_nm(img))
        items.append(dict(name=img.name, bias=img.bias, flat=flat.astype(np.float32)))
    items.sort(key=lambda it: (it["bias"], it["name"]))
    path.write_bytes(pickle.dumps(items))
    return items


def regions(p, shape, b=2):
    p = ndimage.zoom(p, b, order=1)
    full = np.zeros(shape, np.float32)
    hh, ww = min(p.shape[0], shape[0]), min(p.shape[1], shape[1])
    full[:hh, :ww] = p[:hh, :ww]
    return hysteresis(full, THRESHOLD, THRESHOLD_LOW, MIN_AREA_PX)


def defect_counts(lab, defects):
    if not lab.max():
        return 0, 0
    cents = ndimage.center_of_mass(lab > 0, lab, np.arange(1, lab.max() + 1))
    near = [[np.hypot(c[0] - d[0], c[1] - d[1]) < DEFECT_RADIUS_PX for d in defects] for c in cents]
    return sum(any(n[j] for n in near) for j in range(len(defects))), sum(not any(n) for n in near)


def score_real(net, cache, K):
    h = K // 2
    res = {}
    for src in ("D1", "D2"):
        its = sorted([it for it in cache["items"] if it["source"] == src], key=lambda it: it["bias"])
        X = np.stack([prepare_stack([its[min(max(i + d, 0), len(its) - 1)]["flat"] for d in range(-h, h + 1)], 2)
                      for i in range(len(its))])
        probs = predict(net, X)
        ious, hits, off = [], 0, 0
        for it, p in zip(its, probs):
            lab = regions(p, it["flat"].shape)
            for good, reg, _ in it["refs"]:
                if good:
                    ks = np.unique(lab[reg])
                    ks = ks[ks > 0]
                    ious.append(max([((lab == k) & reg).sum() / ((lab == k) | reg).sum() for k in ks], default=0.0))
            hi, of = defect_counts(lab, cache["defects"][src])
            hits += hi
            off += of
        res.update({f"{src}_iou": float(np.median(ious)), f"{src}_missed": int(sum(i == 0 for i in ious)),
                    f"{src}_hits": hits, f"{src}_off": off})
    return res


def score_frames(net, frames, defects, K):
    """D2 single frames; the same frame at the neighbouring bias is 2 places away (two frames per bias)."""
    h = K // 2
    X = np.stack([prepare_stack([frames[min(max(i + 2 * d, 0), len(frames) - 1)]["flat"] for d in range(-h, h + 1)], 2)
                  for i in range(len(frames))])
    probs = predict(net, X)
    hits = off = 0
    for it, p in zip(frames, probs):
        hi, of = defect_counts(regions(p, it["flat"].shape), defects)
        hits += hi
        off += of
    return dict(D2f_hits=hits, D2f_off=off)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", nargs="+")
    p.add_argument("--val", nargs="+", default=[str(REPO / "out" / "train" / "lite" / "val_sweep")])
    p.add_argument("--cache", default=str(REPO / "out" / "train" / "lite" / "real_cache.pkl"))
    p.add_argument("--no-real", action="store_true")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", default=None, help="append rows to this CSV")
    a = p.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    X, Y, inst, dep = load_shards(a.val, 2, sweep=True)
    cache = frames = None
    if not a.no_real:
        cache = real_cache(a.cache)
        frames = frame_cache(Path(a.cache).with_name("real_frames_D2.pkl"))
    min_area = max(1, MIN_AREA_PX // 4)
    for w in a.weights:
        t0 = time.time()
        net, meta = load_model(w)
        probs = predict(net, X)
        row = dict(model=str(w), params=count_params(net), mmacs=round(count_macs(net, (1, X.shape[1], 128, 128)) / 1e6, 1),
                   epoch=meta.get("epoch"), train_s=round(meta.get("train_s", float("nan")), 1))
        row.update(score_synthetic(probs, inst, dep, THRESHOLD, THRESHOLD_LOW, min_area))
        a_, b_ = probs > 0.5, Y[:, 0] > 0.5
        row["dice"] = float(2 * (a_ & b_).sum() / max(1, a_.sum() + b_.sum()))
        row["faint@0.25fp"] = at_false_rate(probs, inst, dep, 0.25, min_area)
        row["faint@0.1fp"] = at_false_rate(probs, inst, dep, 0.1, min_area)
        if cache is not None:
            row.update(score_real(net, cache, net.config["in_ch"]))
            row.update(score_frames(net, frames, cache["defects"]["D2"], net.config["in_ch"]))
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
              f"({time.time() - t0:.0f} s)", flush=True)
        if a.out:
            new = not Path(a.out).exists()
            with open(a.out, "a", newline="") as fh:
                wr = csv.DictWriter(fh, FIELDS, restval="", extrasaction="ignore")
                if new:
                    wr.writeheader()
                wr.writerow(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
