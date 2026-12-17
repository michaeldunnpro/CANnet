#!/usr/bin/env python3
"""Give every detected spot a track index, so the same defect can be followed
through a bias sweep.

    python unet/tracking.py out/Dataset_1/quant/spots.csv
    python unet/tracking.py spots.csv --gate-scale 1.5 --merge-scale 2.5
    python unet/tracking.py spots.csv --mode sequential      # the tracker before 2026-12-17

predict.py calls this itself and writes the result as the track_id column of
spots.csv and as tracks.csv. Run it by hand to re-track an existing spots.csv
with other settings (it rewrites spots.csv in place and writes tracks.csv next
to it).

Default ("baseline" mode), for each dataset/source separately:

1. Baseline. Every spot is a circle of radius eq_diam_nm / 2 (the circle with the
   spot's area). Two images agree on a spot if its circles overlap: centre
   distance <= gate_scale x (r1 + r2), and at least --min-gate-nm, paired one to
   one (Hungarian assignment on the distances). The agreement of two images is
   the number of agreeing spots / the larger spot count, so 1 means the same set
   of spots. The most typical image is the one with the highest summed agreement
   with all other images that have spots (ties: the more confident spots, then
   the middle of the sweep); the baseline group is every image that agrees with
   it completely. The defects are that image's spots, placed at their median
   position and size over the group. Images with split or false spots (for
   example the ring regime at -2 V on a close-up) agree poorly with everything
   and drop out of the baseline by themselves.
2. Tracking. Starting at the most typical image and walking outward in bias
   (up, then down), each image's spots are paired with the defects as above
   (Hungarian, circle test); a defect moves to its spot when that is its only
   spot in the image, of similar size (0.75-1.5 x its radius) and within one
   radius of the baseline position, so slow drift is followed but split pieces
   do not pull it away. A spot left over within --merge-scale x (r_spot + r_defect) of a
   defect is a piece of it (a defect that comes out split) and gets its track
   id too, so one defect can have several rows in one image.
3. Anything else is linked by the sequential tracker below and kept as a new
   defect only if it is seen in at least --new-min-frac of the images with spots
   (and at least --new-min-images); otherwise its spots get track_id 0 (not a
   defect). So the number of defects is fixed by the baseline unless a spot
   persists over a good part of the sweep.

The sequential tracker (--mode sequential, and step 3):

1. The images are put in bias order (lowest to highest voltage; with
   --per-frame the frames at one bias follow each other by name), so
   "adjacent" means the neighbouring bias step, whatever order the sweep was
   measured in.
2. A spot may join a track only if its circle overlaps the circle of the
   track's last detection (gate as above).
3. Among the allowed pairs, closeness decides: spots and tracks are paired so
   that the summed centre distance is smallest (Hungarian assignment), each
   track taking at most one spot per image and each spot at most one track.
4. A spot with no allowed track starts a new track. A track stays open across
   images where its defect was not detected (near 0 V spots fade out), for at
   most --max-gap images (default: no limit; defects do not move apart from
   slow drift, so the circle test alone keeps tracks apart).

Track ids are 1, 2, ... per source, in order of first appearance in bias order
(ties by x); 0 = not a defect. They are not matched between datasets.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

MODE = "baseline"  # "baseline": defects from the most consistent images; "sequential": link step by step
GATE_SCALE = 1.0  # x (r_spot + r_track): 1.0 = the two circles touch
MIN_GATE_NM = 1.0  # floor for very small spots
MAX_GAP = None  # images a track may skip; None = no limit
MERGE_SCALE = 2.0  # baseline mode: a left-over spot within this x (r_spot + r_defect) is a piece of the defect
NEW_MIN_FRAC = 0.25  # baseline mode: a defect not in the baseline needs spots in this share of the images with spots ...
NEW_MIN_IMAGES = 3  # ... and in at least this many images


def _xy_r(rows):
    xy = np.array([[float(r["x_nm"]), float(r["y_nm"])] for r in rows], float).reshape(-1, 2)
    return xy, np.array([float(r["eq_diam_nm"]) / 2 for r in rows], float)


def _pairs(xa, ra, xb, rb, gate_scale, min_gate_nm):
    """One-to-one pairs (i, j) of circles a and b that pass the gate, closest first (Hungarian)."""
    if not len(xa) or not len(xb):
        return []
    dist = np.hypot(*(xa[:, None, :] - xb[None, :, :]).transpose(2, 0, 1))
    gate = np.maximum(gate_scale * (ra[:, None] + rb[None, :]), min_gate_nm)
    cost = np.where(dist <= gate, dist, 1e9)
    return [(int(i), int(j)) for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < 1e9]


def _sequential(steps, gate_scale, min_gate_nm, max_gap):
    """steps: list of spot-row lists in bias order. Returns tracks as lists of rows."""
    tracks = []  # dicts: x, y, rad, last_step, rows
    for k, spots in enumerate(steps):
        spots = sorted(spots, key=lambda r: float(r["x_nm"]))
        open_t = [t for t in tracks if max_gap is None or k - t["last_step"] - 1 <= max_gap]
        pairs = []
        if spots and open_t:
            sx, sr = _xy_r(spots)
            tx = np.array([[t["x"], t["y"]] for t in open_t])
            tr = np.array([t["rad"] for t in open_t])
            pairs = _pairs(sx, sr, tx, tr, gate_scale, min_gate_nm)
        taken = {i for i, _ in pairs}
        for i, j in pairs:
            t, r = open_t[j], spots[i]
            t.update(x=float(r["x_nm"]), y=float(r["y_nm"]), rad=float(r["eq_diam_nm"]) / 2, last_step=k)
            t["rows"].append(r)
        for i, r in enumerate(spots):
            if i not in taken:
                tracks.append(dict(x=float(r["x_nm"]), y=float(r["y_nm"]), rad=float(r["eq_diam_nm"]) / 2,
                                   last_step=k, rows=[r]))
    return [t["rows"] for t in tracks]


def find_baseline(steps, gate_scale=GATE_SCALE, min_gate_nm=MIN_GATE_NM):
    """The most consistent images of a sweep and the defects they agree on.

    steps: list of spot-row lists (one per image, bias order). Returns
    (index of the most typical image, indices of the baseline group, defects as
    dicts x, y, rad), or (None, [], []) if no image has spots."""
    idx = [k for k, s in enumerate(steps) if s]
    if not idx:
        return None, [], []
    circ = {k: _xy_r(sorted(steps[k], key=lambda r: float(r["x_nm"]))) for k in idx}
    n = len(idx)
    agree = np.zeros((n, n))
    for a in range(n):
        for b in range(a, n):
            (xa, ra), (xb, rb) = circ[idx[a]], circ[idx[b]]
            agree[a, b] = agree[b, a] = len(_pairs(xa, ra, xb, rb, gate_scale, min_gate_nm)) / max(len(xa), len(xb))
    conf = [np.mean([float(r.get("max_prob") or 1.0) for r in steps[k]]) for k in idx]
    mid = (n - 1) / 2
    m = max(range(n), key=lambda a: (round(agree[a].sum(), 9), round(conf[a], 9), -abs(a - mid)))
    group = [idx[a] for a in range(n) if agree[m, a] > 1 - 1e-9]
    xm, rm = circ[idx[m]]
    acc = [[(xm[i], rm[i])] for i in range(len(xm))]
    for k in group:
        if k != idx[m]:
            for i, j in _pairs(xm, rm, *circ[k], gate_scale, min_gate_nm):
                acc[i].append((circ[k][0][j], circ[k][1][j]))
    defects = [dict(x=float(np.median([p[0][0] for p in a])), y=float(np.median([p[0][1] for p in a])),
                    rad=float(np.median([p[1] for p in a]))) for a in acc]
    return idx[m], group, defects


def _baseline_tracks(steps, gate_scale, min_gate_nm, max_gap, merge_scale, new_min_frac, new_min_images):
    """Returns (tracks as lists of rows, rows that are not a defect, baseline info)."""
    m, group, defects = find_baseline(steps, gate_scale, min_gate_nm)
    if m is None:
        return [], [], None
    members = [[] for _ in defects]
    left = [[] for _ in steps]
    rad = np.array([d["rad"] for d in defects])
    home = np.array([[d["x"], d["y"]] for d in defects], float)
    for walk in (range(m, len(steps)), range(m - 1, -1, -1)):
        pos = np.array([[d["x"], d["y"]] for d in defects], float)
        for k in walk:
            spots = sorted(steps[k], key=lambda r: float(r["x_nm"]))
            if not spots:
                continue
            xy, r = _xy_r(spots)
            pairs = _pairs(xy, r, pos, rad, gate_scale, min_gate_nm)
            taken = {i for i, _ in pairs}
            n_here = np.zeros(len(defects), int)
            for i, j in pairs:
                members[j].append(spots[i])
                n_here[j] += 1
            for i, row in enumerate(spots):
                if i in taken:
                    continue
                d = np.hypot(*(pos - xy[i]).T)
                gate = np.maximum(merge_scale * (r[i] + rad), min_gate_nm)
                if (d <= gate).any():  # a piece of a defect that came out split
                    j = int(np.argmin(np.where(d <= gate, d / gate, np.inf)))
                    members[j].append(row)
                    n_here[j] += 1
                else:
                    left[k].append(row)
            for i, j in pairs:  # follow slow drift, but only on a whole, defect-sized spot near home
                if (n_here[j] == 1 and 0.75 * rad[j] <= r[i] <= 1.5 * rad[j]
                        and np.hypot(*(xy[i] - home[j])) <= rad[j]):
                    pos[j] = xy[i]
    n_with = sum(1 for s in steps if s)
    need = max(new_min_images, int(np.ceil(new_min_frac * n_with)))
    new, dropped = [], []
    for t in _sequential(left, gate_scale, min_gate_nm, max_gap):
        n_img = len({str(r["image"]) for r in t})
        (new if n_img >= need else dropped).append(t)
    info = dict(image=str(steps[m][0]["image"]), n_group=len(group), n_with_spots=n_with,
                n_defects=len(defects), n_new=len(new), n_dropped=sum(len(t) for t in dropped), need=need)
    return [t for t in members if t] + new, [r for t in dropped for r in t], info


def assign_tracks(rows, gate_scale=GATE_SCALE, min_gate_nm=MIN_GATE_NM, max_gap=MAX_GAP, images=None,
                  mode=MODE, merge_scale=MERGE_SCALE, new_min_frac=NEW_MIN_FRAC, new_min_images=NEW_MIN_IMAGES,
                  log=None):
    """Set row["track_id"] on every spot row (dicts with source, image, bias,
    x_nm, y_nm, eq_diam_nm; max_prob if present breaks ties in the baseline)
    and return the per-track summary rows. track_id 0 = not a defect.

    images: optional (source, bias, image) for every image, also those without
    spots, so that gaps and n_images count them; else only images with spots.
    log: optional print function for a one-line note on the baseline per source."""
    if mode not in ("baseline", "sequential"):
        raise ValueError(f"mode must be baseline or sequential, not {mode!r}")
    summary = []
    for src in dict.fromkeys(r["source"] for r in rows):
        srows = [r for r in rows if r["source"] == src]
        # image order: by bias, then name (several frames at one bias with --per-frame)
        names = [(float(r["bias"]), str(r["image"])) for r in srows]
        names += [(float(b), str(n)) for s_, b, n in (images or []) if s_ == src]
        images_src = sorted(dict.fromkeys(names))
        by_image = {}
        for r in srows:
            by_image.setdefault(str(r["image"]), []).append(r)
        steps = [by_image.get(img, []) for _, img in images_src]
        if mode == "sequential":
            tracks, dropped, info = _sequential(steps, gate_scale, min_gate_nm, max_gap), [], None
        else:
            tracks, dropped, info = _baseline_tracks(steps, gate_scale, min_gate_nm, max_gap, merge_scale,
                                                     new_min_frac, new_min_images)
        order = {img: k for k, (_, img) in enumerate(images_src)}
        tracks.sort(key=lambda t: (min(order[str(r["image"])] for r in t),
                                   min(float(r["x_nm"]) for r in t if order[str(r["image"])] ==
                                       min(order[str(q["image"])] for q in t))))
        for r in dropped:
            r["track_id"] = 0
        for n, t in enumerate(tracks, start=1):
            for r in t:
                r["track_id"] = n
            b = [float(r["bias"]) for r in t]
            summary.append(dict(source=src, track_id=n, n_spots=len({str(r["image"]) for r in t}),
                                bias_min=min(b), bias_max=max(b),
                                x_nm=float(np.median([float(r["x_nm"]) for r in t])),
                                y_nm=float(np.median([float(r["y_nm"]) for r in t])),
                                eq_diam_nm=float(np.median([float(r["eq_diam_nm"]) for r in t])),
                                n_images=len(images_src)))
        if log and info:
            log(f"  {src} baseline: {info['n_group']} of {info['n_with_spots']} images with spots agree on "
                f"{info['n_defects']} defect(s) (most typical image {info['image']}); "
                f"{info['n_new']} more defect(s) persist in >= {info['need']} images; "
                f"{info['n_dropped']} spot(s) not on a defect (track_id 0)")
    return summary


def write_tracks(summary, path):
    keys = ["source", "track_id", "n_spots", "n_images", "bias_min", "bias_max", "x_nm", "y_nm", "eq_diam_nm"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        for s in summary:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in s.items()})


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spots_csv", help="spots.csv written by predict.py (rewritten with track_id)")
    p.add_argument("--gate-scale", type=float, default=GATE_SCALE,
                   help="link if centre distance <= scale x (r_spot + r_track)")
    p.add_argument("--min-gate-nm", type=float, default=MIN_GATE_NM)
    p.add_argument("--max-gap", type=int, default=MAX_GAP, help="images a track may skip (default: no limit)")
    p.add_argument("--mode", default=MODE, choices=["baseline", "sequential"],
                   help="baseline: defects from the most consistent images, the rest merged or dropped (default); "
                        "sequential: link neighbouring biases step by step, every unmatched spot starts a track")
    p.add_argument("--merge-scale", type=float, default=MERGE_SCALE,
                   help="baseline: a left-over spot within scale x (r_spot + r_defect) is a piece of that defect")
    p.add_argument("--new-min-frac", type=float, default=NEW_MIN_FRAC,
                   help="baseline: a defect not in the baseline must have spots in this share of the images with spots")
    p.add_argument("--new-min-images", type=int, default=NEW_MIN_IMAGES)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    path = Path(args.spots_csv)
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        keys = list(reader.fieldnames)
    images = None
    bg = path.with_name("background.csv")  # one row per image, also without spots
    if bg.exists():
        with open(bg, newline="") as fh:
            images = [(r["source"], r["bias"], r["image"]) for r in csv.DictReader(fh)]
    summary = assign_tracks(rows, args.gate_scale, args.min_gate_nm, args.max_gap, images, args.mode,
                            args.merge_scale, args.new_min_frac, args.new_min_images, log=print)
    if "track_id" not in keys:
        keys.insert(keys.index("bias") + 1, "track_id")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    write_tracks(summary, path.with_name("tracks.csv"))
    for s in summary:
        print(f"  {s['source']} track {s['track_id']}: {s['n_spots']}/{s['n_images']} images, "
              f"{s['bias_min']:+.2f}..{s['bias_max']:+.2f} V at ({s['x_nm']:.1f}, {s['y_nm']:.1f}) nm")
    print(f"Wrote track_id to {path} and {path.with_name('tracks.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
