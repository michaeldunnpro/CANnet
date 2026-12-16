#!/usr/bin/env python3
"""Give every detected spot a track index, so the same defect can be followed
through a bias sweep.

    python unet_sweep/tracking.py unet_output/sweep_predictions/spots.csv
    python unet_sweep/tracking.py spots.csv --gate-scale 1.5 --max-gap 5

predict.py calls this itself and writes the result as the track_id column of
spots.csv and as tracks.csv. Run it by hand to re-track an existing spots.csv
with other settings (it rewrites spots.csv in place and writes tracks.csv next
to it).

How spots are linked (each dataset/source separately):

1. The images are put in bias order (lowest to highest voltage; with
   --per-frame the frames at one bias follow each other by name), so
   "adjacent" means the neighbouring bias step, whatever order the sweep was
   measured in.
2. Every spot is a circle of radius eq_diam_nm / 2 (the circle with the
   spot's area). A spot may join a track only if its circle overlaps the
   circle of the track's last detection: centre distance <= gate_scale x
   (r_spot + r_track), and at least --min-gate-nm.
3. Among the allowed pairs, closeness decides: spots and tracks are paired so
   that the summed centre distance is smallest (Hungarian assignment), each
   track taking at most one spot per image and each spot at most one track.
4. A spot with no allowed track starts a new track. A track stays open across
   images where its defect was not detected (near 0 V spots fade out), for at
   most --max-gap images (default: no limit; defects do not move apart from
   slow drift, so the circle test alone keeps tracks apart).

Track ids are 1, 2, ... per source, in order of first appearance in bias order
(ties by x). They are not matched between datasets.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

GATE_SCALE = 1.0  # x (r_spot + r_track): 1.0 = the two circles touch
MIN_GATE_NM = 1.0  # floor for very small spots
MAX_GAP = None  # images a track may skip; None = no limit


def assign_tracks(rows, gate_scale=GATE_SCALE, min_gate_nm=MIN_GATE_NM, max_gap=MAX_GAP, images=None):
    """Set row["track_id"] on every spot row (dicts with source, image, bias,
    x_nm, y_nm, eq_diam_nm) and return the per-track summary rows.

    images: optional (source, bias, image) for every image, also those without
    spots, so that gaps and n_images count them; else only images with spots."""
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
        tracks = []  # dicts: x, y, rad, last_step, rows
        for k, (_, img) in enumerate(images_src):
            spots = sorted(by_image.get(img, []), key=lambda r: float(r["x_nm"]))
            open_t = [t for t in tracks if max_gap is None or k - t["last_step"] - 1 <= max_gap]
            pairs = []
            if spots and open_t:
                sx = np.array([[float(r["x_nm"]), float(r["y_nm"])] for r in spots])
                sr = np.array([float(r["eq_diam_nm"]) / 2 for r in spots])
                tx = np.array([[t["x"], t["y"]] for t in open_t])
                tr = np.array([t["rad"] for t in open_t])
                dist = np.hypot(*(sx[:, None, :] - tx[None, :, :]).transpose(2, 0, 1))
                gate = np.maximum(gate_scale * (sr[:, None] + tr[None, :]), min_gate_nm)
                cost = np.where(dist <= gate, dist, 1e9)
                for i, j in zip(*linear_sum_assignment(cost)):
                    if cost[i, j] < 1e9:
                        pairs.append((i, j))
            taken = {i for i, _ in pairs}
            for i, j in pairs:
                t, r = open_t[j], spots[i]
                t.update(x=float(r["x_nm"]), y=float(r["y_nm"]), rad=float(r["eq_diam_nm"]) / 2, last_step=k)
                t["rows"].append(r)
            for i, r in enumerate(spots):
                if i not in taken:
                    tracks.append(dict(x=float(r["x_nm"]), y=float(r["y_nm"]), rad=float(r["eq_diam_nm"]) / 2,
                                       last_step=k, rows=[r]))
        for n, t in enumerate(tracks, start=1):  # already in order of first appearance
            for r in t["rows"]:
                r["track_id"] = n
            b = [float(r["bias"]) for r in t["rows"]]
            summary.append(dict(source=src, track_id=n, n_spots=len(t["rows"]),
                                bias_min=min(b), bias_max=max(b),
                                x_nm=float(np.median([float(r["x_nm"]) for r in t["rows"]])),
                                y_nm=float(np.median([float(r["y_nm"]) for r in t["rows"]])),
                                eq_diam_nm=float(np.median([float(r["eq_diam_nm"]) for r in t["rows"]])),
                                n_images=len(images_src)))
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
    summary = assign_tracks(rows, args.gate_scale, args.min_gate_nm, args.max_gap, images)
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
