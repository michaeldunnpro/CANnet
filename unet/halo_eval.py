#!/usr/bin/env python3
"""Score a core (spot) model together with a halo model, the way predict.py
combines them, against the core model alone.

    python unet/halo_eval.py --halo out/train/unet_halo_k3_fp0_s0/weights.pt
    python unet/halo_eval.py --core unet/weights/unet_spots_sweep.pt --halo unet/weights/unet_halo_sweep.npz \
        --val out/train/synthetic/val_sweep --out out/train/halo_eval.csv

Both models get flip averaging and the hysteresis thresholds of predict.py
(seed 0.5, extend 0.3, at least 20 px at full resolution); halo regions use
--halo-threshold the same way. A core region is kept when at least --support of
its pixels lie inside a halo region (predict.py --halo-support).

Synthetic validation (make_synthetic.py data with halo labels; exact labels)
  recall, recall_faint  spot recall (faint: depth < 4 x pixel noise); found when
                        the kept regions cover >= 30 % of the half-max label
  false_per_img         kept regions that are not on a spot, per image
  faint@0.25fp, faint@0.1fp
                        faint recall with the seed threshold moved until there
                        are 0.25 (0.1) false regions per image, i.e. sensitivity
                        at an equal false-alarm rate: the fair test of whether the
                        halo filter adds information or only moves the threshold
  halo_dice, halo_iou   halo model vs the halo labels (pixel Dice at 0.5; median
                        IoU of found halos)
  tail_in_bg            share of the spot tails (halo label minus core label) that
                        the background mask still counts as background: spots
                        grown by ~3 px (core alone) or also the halo regions
Real data (Dataset 1 and 2 averaged per bias, and the 82 single Dataset 2 frames)
  D1_hits, D2_hits, D2f_hits   bias steps (frames) x 2 defects with a kept region
                               within 20 px of a defect
  D1_off, D2_off, D2f_off      kept regions away from both defects
  D1_halo_nm, D2_halo_nm       median equivalent diameter of the halo regions on
                               the defects (core: D1_core_nm, D2_core_nm)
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
from data import flip, load_shards, pad_to_multiple, prepare_stack  # noqa: E402
from predict import halo_filter, hysteresis, load_torch  # noqa: E402

FLIPS = [(), (-1,), (-2,), (-2, -1)]
DEFECT_RADIUS_PX = 20
NM_PER_PX = 86.0 / 256  # Dataset 1 and 2


def load(path):
    net, meta = load_torch(path)
    return net.eval(), meta


class Channel(torch.nn.Module):
    """One output channel of a joint core + halo model (train.py --target both), as a 1-channel net."""

    def __init__(self, net, c):
        super().__init__()
        self.net, self.c, self.config = net, c, dict(net.config, out_ch=1)

    def forward(self, x):
        return self.net(x)[:, self.c:self.c + 1]


@torch.no_grad()
def predict(net, X, batch=16):
    Xp, (h, w) = pad_to_multiple(X, 2 ** net.config["depth"])
    out = []
    for i in range(0, len(Xp), batch):
        t = torch.from_numpy(np.ascontiguousarray(Xp[i:i + batch]))
        p = 0
        for f in FLIPS:
            z = net(flip(t, f))
            p = p + (torch.flip(z, f) if f else z).sigmoid()
        out.append((p / len(FLIPS))[:, 0, :h, :w].numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------
# Synthetic validation
# --------------------------------------------------------------------------

def score_synthetic(probs, halos, inst, depths, high, low, min_area, support, faint=4.0):
    """halos: list of bool maps (None: core model alone)."""
    found_f = total_f = found = total = fp = 0
    for i, (p, lab, dep) in enumerate(zip(probs, inst, depths)):
        pl = hysteresis(p, high, low, min_area)
        if halos is not None:
            pl = halo_filter(pl, halos[i], support)[0]
        n = pl.max()
        good = np.zeros(n + 1, bool)  # a region is a detection if >= 20 % of it lies on one spot
        if n:
            area = np.bincount(pl.ravel(), minlength=n + 1)
            for k in dep:
                ov = np.bincount(pl[lab == k], minlength=n + 1)
                good |= ov >= 0.2 * np.maximum(area, 1)
            good[0] = False
        pred = good[pl]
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
    return dict(recall=found / max(1, total), recall_faint=found_f / max(1, total_f), false_per_img=fp / len(probs))


def curve(probs, halos, inst, depths, min_area, support):
    """(false regions per image, faint recall, recall) as the seed threshold moves (extend = seed - 0.2)."""
    pts = []
    for hi in [0.97, 0.93, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05]:
        s = score_synthetic(probs, halos, inst, depths, hi, max(0.02, hi - 0.2), min_area, support)
        pts.append((hi, s["false_per_img"], s["recall_faint"], s["recall"]))
    return pts


def at_false_rate(pts, target):
    pts = sorted(pts, key=lambda q: q[1])
    fps = np.array([q[1] for q in pts])
    rec = np.maximum.accumulate(np.array([q[2] for q in pts]))
    if target <= fps[0]:
        return float(rec[0]) if fps[0] <= target * 1.05 else float("nan")
    return float(np.interp(target, fps, rec))


def tail_in_background(probs, halos, inst_c, inst_h, high, low, min_area, support, margin=2):
    """Share of the spot-tail pixels (halo label minus core label) left in the background mask.
    margin: binned pixels (2 = 4 full-resolution px, about predict.py's --bg-margin-px 3)."""
    tot = core_only = with_halo = 0
    for i, p in enumerate(probs):
        tail = (inst_h[i] > 0) & (inst_c[i] == 0)
        if not tail.any():
            continue
        pl = hysteresis(p, high, low, min_area)
        if halos is not None:
            pl = halo_filter(pl, halos[i], support)[0]
        spots = ndimage.binary_dilation(pl > 0, iterations=margin) if pl.any() else pl > 0
        tot += tail.sum()
        core_only += (tail & ~spots).sum()
        if halos is not None:
            with_halo += (tail & ~(spots | halos[i])).sum()
    return core_only / max(1, tot), with_halo / max(1, tot)


# --------------------------------------------------------------------------
# Real data (same caches and definitions as the unet_lite study)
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


def full_res(p, shape, b=2):
    p = ndimage.zoom(p, b, order=1)
    full = np.zeros(shape, np.float32)
    hh, ww = min(p.shape[0], shape[0]), min(p.shape[1], shape[1])
    full[:hh, :ww] = p[:hh, :ww]
    return full


def defect_counts(lab, defects):
    if not lab.max():
        return 0, 0
    cents = ndimage.center_of_mass(lab > 0, lab, np.arange(1, lab.max() + 1))
    near = [[np.hypot(c[0] - d[0], c[1] - d[1]) < DEFECT_RADIUS_PX for d in defects] for c in cents]
    return sum(any(n[j] for n in near) for j in range(len(defects))), sum(not any(n) for n in near)


def eq_diam_on_defects(mask, defects):
    """Equivalent diameters (nm) of the regions of mask whose centre is near a defect."""
    lab, n = ndimage.label(mask)
    out = []
    for k in range(1, n + 1):
        m = lab == k
        c = ndimage.center_of_mass(m)
        if any(np.hypot(c[0] - d[0], c[1] - d[1]) < DEFECT_RADIUS_PX for d in defects):
            out.append(2 * np.sqrt(m.sum() / np.pi) * NM_PER_PX)
    return out


def score_real(core, halo, stacks, flats, defects, support, tag):
    pc, ph = predict(core, stacks), (predict(halo, stacks) if halo is not None else None)
    hits = off = 0
    cores, halos_nm = [], []
    for i, flat in enumerate(flats):
        lab = hysteresis(full_res(pc[i], flat.shape), C.THRESHOLD, C.THRESHOLD_LOW, C.MIN_AREA_PX)
        if ph is not None:
            hm = hysteresis(full_res(ph[i], flat.shape), C.HALO_THRESHOLD, C.THRESHOLD_LOW, C.MIN_AREA_PX) > 0
            lab = halo_filter(lab, hm, support)[0]
            halos_nm += eq_diam_on_defects(hm, defects)
        cores += eq_diam_on_defects(lab > 0, defects)
        h_, o_ = defect_counts(lab, defects)
        hits += h_
        off += o_
    row = {f"{tag}_hits": hits, f"{tag}_off": off}
    if tag != "D2f":
        row[f"{tag}_core_nm"] = float(np.median(cores)) if cores else float("nan")
        row[f"{tag}_halo_nm"] = float(np.median(halos_nm)) if halos_nm else float("nan")
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--core", default=str(C.BUNDLED_WEIGHTS), help="core (spot) model, .pt or .npz")
    p.add_argument("--halo", nargs="*", default=[], help="one or more halo models, .pt or .npz")
    p.add_argument("--joint", nargs="*", default=[],
                   help="joint core + halo models (train.py --target both), each scored alone and with its "
                        "own halo output, like --core alone and --core with each --halo")
    p.add_argument("--val", nargs="+", default=[str(REPO / "out" / "train" / "synthetic" / "val_sweep")],
                   help="synthetic validation folders with halo labels (one per halo model, or one for all)")
    p.add_argument("--support", type=float, nargs="+", default=[C.HALO_SUPPORT])
    p.add_argument("--cache", default=str(REPO / "out" / "train" / "lite" / "real_cache.pkl"),
                   help="real-data cache (made on first use; the D2 frames go next to it)")
    p.add_argument("--no-real", action="store_true")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", default=None, help="write one row per (halo model, support) to this CSV")
    a = p.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    min_area = max(1, C.MIN_AREA_PX // 4)
    if not a.halo and not a.joint:
        p.error("give --halo and/or --joint")
    core, cmeta = load(a.core)
    vals = a.val if len(a.val) == len(a.halo) else a.val[:1] * len(a.halo)
    # (core name, core net, halo name, halo path or net, validation folder); halo None = core alone
    pairs = []
    if a.halo:
        pairs += [(a.core, core, "none", None, vals[0])] + [(a.core, core, h, h, v) for h, v in zip(a.halo, vals)]
    for j in a.joint:
        jn, _ = load(j)
        if jn.config.get("out_ch", 1) != 2:
            p.error(f"{j} has {jn.config.get('out_ch', 1)} output channel(s), not 2 (core + halo)")
        pairs += [(j, Channel(jn, 0), "none", None, a.val[0]), (j, Channel(jn, 0), j + " (halo output)", Channel(jn, 1), a.val[0])]
    real = None
    if not a.no_real:
        cache = real_cache(a.cache)
        frames = frame_cache(Path(a.cache).with_name("real_frames_D2.pkl"))
        K = core.config["in_ch"]
        h = K // 2
        real = []
        for src in ("D1", "D2"):
            its = sorted([it for it in cache["items"] if it["source"] == src], key=lambda it: it["bias"])
            X = np.stack([prepare_stack([its[min(max(i + d, 0), len(its) - 1)]["flat"] for d in range(-h, h + 1)], 2)
                          for i in range(len(its))])
            real.append((src, X, [it["flat"] for it in its], cache["defects"][src]))
        Xf = np.stack([prepare_stack([frames[min(max(i + 2 * d, 0), len(frames) - 1)]["flat"]
                                      for d in range(-h, h + 1)], 2) for i in range(len(frames))])
        real.append(("D2f", Xf, [it["flat"] for it in frames], cache["defects"]["D2"]))

    rows = []
    cache_val = {}
    for cname, core, hname, hpath, vdir in pairs:
        if (cname, vdir) not in cache_val:
            X, _, inst_c, dep = load_shards([vdir], C.BIN, sweep=True, target="core")
            _, Yh, inst_h, _ = load_shards([vdir], C.BIN, sweep=True, target="halo")
            cache_val[cname, vdir] = (X, inst_c, inst_h, Yh, dep, predict(core, X))
        X, inst_c, inst_h, Yh, dep, pc = cache_val[cname, vdir]
        halo = ph = hm = None
        if hpath is not None:
            halo = load(hpath)[0] if isinstance(hpath, str) else hpath
            ph = predict(halo, X)
            hm = [hysteresis(q, C.HALO_THRESHOLD, C.THRESHOLD_LOW, min_area) > 0 for q in ph]
        for sup in (a.support if hpath is not None else [0.0]):
            row = dict(core=cname, halo=hname, val=vdir, support=sup if hpath is not None else "")
            row.update(score_synthetic(pc, hm, inst_c, dep, C.THRESHOLD, C.THRESHOLD_LOW, min_area, sup))
            pts = curve(pc, hm, inst_c, dep, min_area, sup)
            row["faint@0.25fp"] = at_false_rate(pts, 0.25)
            row["faint@0.1fp"] = at_false_rate(pts, 0.1)
            t_core, t_halo = tail_in_background(pc, hm, inst_c, inst_h, C.THRESHOLD, C.THRESHOLD_LOW, min_area, sup)
            row["tail_in_bg"] = t_halo if hpath is not None else t_core
            row["tail_in_bg_core_only"] = t_core
            if ph is not None:
                pa, ya = ph > 0.5, Yh[:, 0] > 0.5
                row["halo_dice"] = float(2 * (pa & ya).sum() / max(1, pa.sum() + ya.sum()))
                ious = []
                for q, lab in zip(hm, inst_h):
                    for k in np.unique(lab[lab > 0]):
                        m = lab == k
                        if q[m].mean() >= 0.3:
                            hl, _ = ndimage.label(q)
                            ks = np.unique(hl[m])
                            reg = np.isin(hl, ks[ks > 0])
                            ious.append((reg & m).sum() / (reg | m).sum())
                row["halo_iou"] = float(np.median(ious)) if ious else float("nan")
            if real is not None:
                for tag, Xr, flats, defects in real:
                    row.update(score_real(core, halo, Xr, flats, defects, sup, tag))
            rows.append(row)
            print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    if a.out:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, keys, restval="")
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
