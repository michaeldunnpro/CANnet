#!/usr/bin/env python3
"""Benchmark trained models on the same metrics, for the architecture comparison.

    python unet_torch/benchmark.py runs/unet_base/weights.pt runs/attn/weights.pt ...
    python unet_torch/benchmark.py runs/*/weights.pt --out runs/benchmark.csv

Every model is run with flip averaging and the hysteresis thresholds of
predict.py. Metrics:

Synthetic validation (built only from D2, exact half-max labels)
  recall, recall_faint (depth < 4 x pixel noise), recall_lt1.5
                       spot recall at the default thresholds 0.5 / 0.3; a spot
                       is found when predicted regions cover >= 30 % of it
  false_per_img        predicted regions that are not a detection (less than 20 %
                       of the region lies on any one spot), per image
  faint@0.25fp, faint@0.1fp
                       faint recall when the seed threshold is lowered or raised
                       until there are 0.25 (0.1) false regions per image: this
                       compares sensitivity at an equal false-alarm rate
  peak_faint@0.25fp, peak_faint@0.1fp
                       the same at equal false-alarm rates, but counting local
                       maxima of the probability map instead of regions; this
                       metric also applies to the classical matched filter
                       (--matched-filter), the reference for pure detection
  iou_deep, iou_faint  median IoU of found spots (depth >= 4, < 4) with their label
  dice                 pixel Dice at 0.5

Real data (default thresholds, full resolution)
  D1_iou, D2_iou       median IoU with the half-max region of the sorter's good
                       spots (D2 is held out from training)
  D2_hits              images x defects (2 defects x 41 biases) with a predicted
                       region on a known defect position; the defects stay put
                       through the sweep, so this counts faint real detections
                       even where the classical detector gives no label
  D2_off               predicted regions away from both defects (likely false)
  D2f_hits, D2f_off    the same on the 82 single D2 frames (--frames): noisier
                       than the averages, so a stricter test of faint detection
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO / "synthetic"))
import config as C  # noqa: E402
from archs import load_model  # noqa: E402
from data import flip, load_shards, pad_to_multiple, prepare, prepare_pair, prepare_stack  # noqa: E402
from model import load_numpy_weights  # noqa: E402

FLIPS = [(), (-1,), (-2,), (-2, -1)]
DEFECT_RADIUS_PX = 20
FIELDS = ["model", "arch", "in_ch", "params", "epoch", "recall", "recall_faint", "recall_lt1.5", "false_per_img",
          "iou_deep", "iou_faint", "dice", "faint@0.25fp", "faint@0.1fp", "peak_faint@0.25fp", "peak_faint@0.1fp",
          "D1_iou", "D1_missed", "D1_hits", "D1_off", "D2_iou", "D2_missed", "D2_hits", "D2_off", "D2f_hits", "D2f_off"]  # a region within this distance of a defect position counts as on it


class Ensemble(torch.nn.Module):
    """Average of several models' logits (seed or architecture ensembles)."""

    def __init__(self, nets):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)
        self.config = dict(nets[0].config, arch="+".join(n.config.get("arch", "unet") for n in nets),
                           depth=max(n.config["depth"] for n in nets))

    def forward(self, x):
        return torch.stack([n(x) for n in self.nets]).mean(0)


def load_any(path):
    """A .pt or numpy .npz; "a.pt+b.pt+..." loads an ensemble."""
    if "+" in str(path):
        parts = [load_any(p) for p in str(path).split("+")]
        return Ensemble([n for n, _ in parts]), parts[0][1]
    if str(path).endswith(".npz"):
        net, meta = load_numpy_weights(path)
        return net, dict(meta, bin=meta.get("bin", 2))
    return load_model(path)


@torch.no_grad()
def predict(net, X, tta=True, batch=16):
    """X (N,C,h,w) prepared inputs -> probabilities (N,h,w)."""
    net.eval()
    m = 2 ** net.config["depth"]
    Xp, (h, w) = pad_to_multiple(X, m)
    out = []
    for i in range(0, len(Xp), batch):
        t = torch.from_numpy(np.ascontiguousarray(Xp[i:i + batch]))
        p = 0
        for f in (FLIPS if tta else [()]):
            z = net(flip(t, f))
            p = p + torch.flip(z, f).sigmoid() if f else p + z.sigmoid()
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
    found_f = total_f = found_vf = total_vf = found = total = fp = 0
    iou_deep, iou_faint = [], []
    for p, lab, dep in zip(probs, inst, depths):
        pl = hysteresis(p, high, low, min_area)
        n = pl.max()
        # A region is a true detection only if at least 20 % of it lies on one
        # spot, so a huge region swallowing a spot is a false region, not a hit.
        good = np.zeros(n + 1, bool)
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
            if d < 1.5:
                total_vf += 1
                found_vf += ok
            if ok:
                ks = np.unique(pl[m])
                reg = np.isin(pl, ks[ks > 0])
                iou = (reg & m).sum() / (reg | m).sum()
                (iou_faint if d < faint else iou_deep).append(iou)
    return dict(recall=found / max(1, total), recall_faint=found_f / max(1, total_f),
                **{"recall_lt1.5": found_vf / max(1, total_vf)}, false_per_img=fp / len(probs),
                iou_deep=float(np.median(iou_deep)) if iou_deep else 0.0,
                iou_faint=float(np.median(iou_faint)) if iou_faint else 0.0)


def at_false_rate(probs, inst, depths, target, min_area):
    """Faint recall at `target` false regions per image, by sweeping the seed
    threshold (low threshold = seed - 0.2) and interpolating."""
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


def peak_curve(maps, inst, depths, faint=4.0, targets=(0.25, 0.1)):
    """Detector-agnostic comparison (used for the U-Nets and the matched filter
    alike): candidates are local maxima of the map (7 x 7 neighbourhood); a spot
    is found if a candidate above the threshold lies on it, every candidate off
    all spots is a false alarm. Sweeping the threshold gives faint recall at
    the target false-alarm rates per image."""
    cand = []  # (value, spot depth or None)
    n_faint = 0
    for m, lab, dep in zip(maps, inst, depths):
        mx = ndimage.maximum_filter(m, 7)
        pk = np.argwhere((m == mx) & (m > np.percentile(m, 50)))
        near = ndimage.grey_dilation(lab, size=3)
        best = {}
        for r, c in pk:
            k = int(near[r, c])
            v = float(m[r, c])
            if k == 0:
                cand.append((v, None))
            elif k in dep:
                best[k] = max(best.get(k, -1), v)
        for k, d in dep.items():
            if d < faint and (lab == k).sum() >= 2:
                n_faint += 1
                cand.append((best.get(k, -np.inf), "f"))
    vals = np.array([c[0] for c in cand])
    is_fp = np.array([c[1] is None for c in cand])
    is_f = np.array([c[1] == "f" for c in cand])
    order = np.argsort(-vals)
    fp_cum = np.cumsum(is_fp[order]) / len(maps)
    tp_cum = np.cumsum(is_f[order]) / max(1, n_faint)
    return {f"peak_faint@{t}fp": float(tp_cum[fp_cum <= t].max(initial=0.0)) for t in targets}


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
            diff = ss.trace_retrace_diff(img)
            items.append(dict(name=img.name, source=img.source, bias=img.bias, flat=flat.astype(np.float32),
                              diff=diff.astype(np.float32), refs=refs))
    # Defect positions: median centroid of the good spots in each half of the frame
    defects = {}
    for src in ("D1", "D2"):
        cs = np.array([c for it in items if it["source"] == src for g, _, c in it["refs"] if g], float)
        top = cs[:, 0] < 128
        defects[src] = [tuple(np.median(cs[top], 0)), tuple(np.median(cs[~top], 0))]
    out = dict(items=items, defects=defects)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def frame_cache(path):
    """Single frames of D2 (Trace and Retrace averaged, frames not): noisier
    than the per-bias averages, so defect hits there probe faint detection."""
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


def score_frames(net, meta, frames, defects, high=C.THRESHOLD, low=C.THRESHOLD_LOW, min_area=C.MIN_AREA_PX):
    """D2 single-frame defect hits (of 2 x n frames) and off-defect regions."""
    b = meta.get("bin", 2)
    if meta.get("sweep", False):
        K = net.config["in_ch"]
        h = K // 2  # two frames per bias: the same frame at the neighbouring bias is 2 places away
        X = np.stack([prepare_stack([frames[min(max(i + 2 * d, 0), len(frames) - 1)]["flat"] for d in range(-h, h + 1)], b)
                      for i in range(len(frames))])
    else:
        X = np.stack([prepare(it["flat"], b)[None] for it in frames])
    probs = predict(net, X)
    hits = off = 0
    for it, p in zip(frames, probs):
        p = ndimage.zoom(p, b, order=1)[:it["flat"].shape[0], :it["flat"].shape[1]]
        lab = hysteresis(p, high, low, min_area)
        if lab.max():
            cents = ndimage.center_of_mass(lab > 0, lab, np.arange(1, lab.max() + 1))
            near = [[np.hypot(c[0] - d[0], c[1] - d[1]) < DEFECT_RADIUS_PX for d in defects] for c in cents]
            hits += sum(any(n[j] for n in near) for j in range(len(defects)))
            off += sum(not any(n) for n in near)
    return dict(D2f_hits=hits, D2f_off=off)


def score_real(net, meta, cache, high=C.THRESHOLD, low=C.THRESHOLD_LOW, min_area=C.MIN_AREA_PX):
    b = meta.get("bin", 2)
    two = net.config["in_ch"] == 2 and not meta.get("sweep", False)
    res = {}
    for src in ("D1", "D2"):
        its = sorted([it for it in cache["items"] if it["source"] == src], key=lambda it: it["bias"])
        sweep = meta.get("sweep", False)
        if sweep:
            K = net.config["in_ch"]
            h = K // 2
            X = np.stack([prepare_stack([its[min(max(i + d, 0), len(its) - 1)]["flat"] for d in range(-h, h + 1)], b)
                          for i in range(len(its))])
        else:
            X = np.stack([prepare_pair(it["flat"], it["diff"], b) if two else prepare(it["flat"], b)[None]
                          for it in its])
        probs = predict(net, X)
        ious, hits, off, nreg = [], 0, 0, 0
        for it, p in zip(its, probs):
            p = ndimage.zoom(p, b, order=1)
            full = np.zeros(it["flat"].shape, np.float32)
            hh, ww = min(p.shape[0], full.shape[0]), min(p.shape[1], full.shape[1])
            full[:hh, :ww] = p[:hh, :ww]
            lab = hysteresis(full, high, low, min_area)
            nreg += lab.max()
            for good, reg, _ in it["refs"]:
                if good:
                    ks = np.unique(lab[reg])
                    ks = ks[ks > 0]
                    ious.append(max([((lab == k) & reg).sum() / ((lab == k) | reg).sum() for k in ks],
                                    default=0.0))
            if lab.max():
                cents = ndimage.center_of_mass(lab > 0, lab, np.arange(1, lab.max() + 1))
                near = [[np.hypot(c[0] - d[0], c[1] - d[1]) < DEFECT_RADIUS_PX for d in cache["defects"][src]]
                        for c in cents]
                hits += sum(any(n[j] for n in near) for j in range(2))
                off += sum(not any(n) for n in near)
        res[f"{src}_iou"] = float(np.median(ious))
        res[f"{src}_missed"] = int(sum(i == 0 for i in ious))
        res[f"{src}_hits"] = hits
        res[f"{src}_off"] = off
    return res


def matched_filter_probs(X, sigmas=(1.5, 2.5, 4, 6, 9)):
    """Classical reference: multi-scale band-pass (difference-of-Gaussians) matched filter on the prepared
    image (the optimal linear detector for a Gaussian blob in white noise),
    |filtered| / its own noise, maximised over scales, mapped monotonically to
    0..1 so the same thresholds and hysteresis apply."""
    out = []
    for x in X[:, 0]:
        x = x - np.median(x, axis=1, keepdims=True)  # scan-line offsets
        best = np.zeros_like(x)
        for s in sigmas:
            # band-pass (difference of Gaussians) so slow background undulations do not trigger
            f = ndimage.gaussian_filter(x, s) - ndimage.gaussian_filter(x, 3 * s)
            snr = np.abs(f) / (1.4826 * np.median(np.abs(f)) + 1e-9)
            best = np.maximum(best, snr)
        out.append(best / (best + 10))
    return np.array(out, np.float32)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", nargs="*")
    p.add_argument("--val", nargs="+", default=[str(REPO / "synthetic_output" / "val2")])
    p.add_argument("--cache", default=str(REPO / "runs" / "real_cache.pkl"))
    p.add_argument("--out", default=None, help="append rows to this CSV")
    p.add_argument("--no-real", action="store_true")
    p.add_argument("--matched-filter", action="store_true", help="also score the classical matched filter")
    p.add_argument("--frames", action="store_true",
                   help="also count defect hits on the 82 single D2 frames (D2f_hits / D2f_off)")
    a = p.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    val = {}
    cache = None if a.no_real else real_cache(a.cache)
    frames = None
    rows = []
    if a.matched_filter:
        X, Y, inst, dep = load_shards(a.val, 2)
        probs = matched_filter_probs(X)
        row = dict(model="matched_filter", arch="classical", in_ch=1, params=0, epoch=0)
        row.update(score_synthetic(probs, inst, dep, 0.5, 0.3, 5))
        row["faint@0.25fp"] = at_false_rate(probs, inst, dep, 0.25, 5)
        row["faint@0.1fp"] = at_false_rate(probs, inst, dep, 0.1, 5)
        row.update(peak_curve(probs, inst, dep))
        rows.append(row)
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    for w in a.weights:
        net, meta = load_any(w)
        sweep = bool(meta.get("sweep", False))
        two = net.config["in_ch"] == 2 and not sweep
        b = meta.get("bin", 2)
        if (two, sweep, b) not in val:
            X, Y, inst, dep = load_shards(a.val, b, two_channel=two, sweep=sweep)
            val[(two, sweep, b)] = (X, Y, inst, dep)
        X, Y, inst, dep = val[(two, sweep, b)]
        probs = predict(net, X)
        min_area = max(1, C.MIN_AREA_PX // (b * b))
        row = dict(model=str(w), arch=net.config.get("arch", "unet"), in_ch=net.config["in_ch"],
                   params=sum(q.numel() for q in net.parameters()), epoch=meta.get("epoch"))
        row.update(score_synthetic(probs, inst, dep, C.THRESHOLD, C.THRESHOLD_LOW, min_area))
        a_, b_ = probs > 0.5, Y[:, 0] > 0.5
        row["dice"] = float(2 * (a_ & b_).sum() / max(1, a_.sum() + b_.sum()))
        row["faint@0.25fp"] = at_false_rate(probs, inst, dep, 0.25, min_area)
        row["faint@0.1fp"] = at_false_rate(probs, inst, dep, 0.1, min_area)
        row.update(peak_curve(probs, inst, dep))
        if cache is not None:
            row.update(score_real(net, meta, cache))
            if a.frames:
                frames = frames or frame_cache(Path(a.cache).with_name("real_frames_D2.pkl"))
                row.update(score_frames(net, meta, frames, cache["defects"]["D2"]))
        rows.append(row)
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    if a.out:
        new = not Path(a.out).exists()
        with open(a.out, "a", newline="") as fh:
            wr = csv.DictWriter(fh, FIELDS, restval="")
            if new:
                wr.writeheader()
            wr.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
