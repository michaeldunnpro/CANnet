#!/usr/bin/env python3
"""Defect map: one drift model and one "true" area per defect for a whole session.

    python defect_map/run_map.py 1 2          # Dataset 1 + Dataset 2 (same scan window)
    python afm.py map 1 2                           # same, through the project script

The defects never move on the sample, so every frame of every dataset recorded on
the same scan window is a view of the same defect pattern, displaced only by
drift. This script

  1. runs the bundled U-Net on every frame (numpy, as `python afm.py run --per-frame`),
  2. finds the persistent defects and links them across datasets,
  3. fits one smooth drift path over the whole session (drift.py),
  4. shifts every frame back into sample coordinates and, for each defect, stacks
     the half-max region it shows at every bias into a membership map and a
     "true" area (truearea.py),
  5. draws that true area onto every frame at its drifted position (also at the
     biases where the defect is invisible) and reads the current inside it.

Output: out/defect_map/<Dataset_1+Dataset_2>/images and quant (see README.md).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import session as S  # noqa: E402
import drift as DR  # noqa: E402
import truearea as TA  # noqa: E402
import figures as FG  # noqa: E402

REGIMES = [("+1.0…+2.0 V", 1.0, 2.0), ("+0.2…+0.9 V", 0.2, 0.9), ("−0.6…0 V", -0.6, 0.05), ("−2.0…−1.5 V", -2.0, -1.5)]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", help="dataset numbers or folders recorded on the same scan window")
    p.add_argument("--out", default=None, help="output folder (default out/defect_map/<datasets>)")
    p.add_argument("--drift-vmin", default=str(DR.DRIFT_VMIN),
                   help="spots below this bias (V) are not used for the drift fit; 'none' uses all")
    p.add_argument("--smooth", type=float, default=None,
                   help="drift smoothing lambda (default: chosen by held-out-bias cross-validation)")
    p.add_argument("--boot", type=int, default=200, help="bootstrap fits for the drift uncertainty")
    p.add_argument("--gate-nm", type=float, default=6.0, help="max distance of a spot from its defect cluster")
    p.add_argument("--min-frames", type=int, default=10, help="frames a cluster needs to count as a defect")
    p.add_argument("--weights", default=None, help="U-Net weights (.npz; default bundled)")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    t0 = time.time()
    frames = S.read_frames(a.sources)
    window = S.check_one_window(frames)
    if window[2] < TA.MIN_SCAN_NM:
        sys.exit(f"The scan window is {window[2]:g} nm wide, but the defect map needs at least "
                 f"{TA.MIN_SCAN_NM:g} nm: each defect's true area is measured against a background ring "
                 f"{TA.ANNULUS_NM[0]:g}-{TA.ANNULUS_NM[1]:g} nm from its centre, and in a zoom scan the defect "
                 "fills the frame (Datasets 3 and 4 are 10 nm zooms on one defect). Map the 86 nm datasets "
                 "instead, e.g. python afm.py map 1 2.")
    datasets = list(dict.fromkeys(f.dataset for f in frames))
    name = "+".join(datasets)
    out = Path(a.out) if a.out else S.REPO / "out" / "defect_map" / name
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "quant").mkdir(parents=True, exist_ok=True)
    print(f"Session {name}: {len(frames)} frames over {frames[-1].t_min:.1f} min, scan window offset "
          f"({window[0]}, {window[1]}) nm, size {window[2]} nm")

    # 1. U-Net on every frame, spots
    maps = S.unet_maps(a.sources, frames, a.weights)
    rows, masks = S.detect_spots(frames, maps)
    spots = pd.DataFrame(rows)
    dx = maps[frames[0].name][3]

    # 2. persistent defects
    labels, rough = DR.identify_defects(spots, gate=a.gate_nm, min_frames=a.min_frames)
    spots["defect"] = labels
    if not (spots.defect != "").any():
        sys.exit("No persistent defect found: nothing to map.")
    print("defects:", ", ".join(f"{k} ({(spots.defect == k).sum()} detections)" for k in sorted(rough)))

    # 3. drift
    vmin = None if str(a.drift_vmin).lower() == "none" else float(a.drift_vmin)
    t_min = np.array([f.t_min for f in frames])
    est = DR.estimate(spots, t_min, vmin=vmin, lam=a.smooth, n_boot=a.boot)
    down = np.array([f.down for f in frames])
    disp = est["d"] + est["s"][None, :] * down[:, None]  # where the sample sits in each frame
    p = est["p"]
    print(f"drift smoothing {est['lam']}, {est['n_used']} spots used, residual sd "
          f"x {est['res_sd'][0]:.2f} y {est['res_sd'][1]:.2f} nm, down-scan offset ({est['s'][0]:+.2f}, {est['s'][1]:+.2f}) nm")
    for k in est["defects"]:
        print(f"  defect {k} at ({p[k][0]:.2f}, {p[k][1]:.2f}) nm in sample coordinates")
    spots["used_for_drift"] = False
    spots.loc[est["spot_index"], "used_for_drift"] = est["used"]
    spots["x_sample_nm"] = spots.x - disp[spots.fi, 0]
    spots["y_sample_nm"] = spots.y - disp[spots.fi, 1]
    spots[["apparent_offset_x_nm", "apparent_offset_y_nm"]] = np.nan
    spots.loc[est["spot_index"], "apparent_offset_x_nm"] = est["res_all"][:, 0]
    spots.loc[est["spot_index"], "apparent_offset_y_nm"] = est["res_all"][:, 1]
    seen = spots[spots.defect != ""].groupby("fi").defect.nunique()
    fdf = pd.DataFrame(dict(dataset=[f.dataset for f in frames], name=[f.name for f in frames],
                            bias=[f.bias for f in frames], t_min=t_min, down=down,
                            drift_x_nm=est["d"][:, 0], drift_y_nm=est["d"][:, 1],
                            drift_sd_x_nm=est["sd"][:, 0], drift_sd_y_nm=est["sd"][:, 1],
                            shift_x_nm=disp[:, 0], shift_y_nm=disp[:, 1],
                            n_defects_seen=[int(seen.get(i, 0)) for i in range(len(frames))]))

    # 4. aligned stacks, true areas
    canvas = TA.Canvas(maps[frames[0].name][0].shape, dx)
    st = TA.aligned_stacks(frames, maps, masks, disp, canvas)
    bg_mask = np.ones(canvas.shape, bool)
    wins, tas, vis_rows, def_rows, geo = {}, {}, [], [], {}
    for k in est["defects"]:
        w = TA.Window(canvas, p[k])
        bg_mask[w.slices(bg_mask.shape)[0]] = False
        wins[k] = w
    for k in est["defects"]:
        w = wins[k]
        ta = TA.true_area(w, st["flat"], frames, datasets)
        if ta is None:
            print(f"  defect {k}: never visible at SNR >= {TA.SNR_MIN}; skipped")
            continue
        tas[k] = ta
        # the window's centre pixel is not exactly p_k: offsets relative to p_k
        offx = w.off_x + (w.centre_nm[0] - p[k][0])
        offy = w.off_y + (w.centre_nm[1] - p[k][1])
        geo[k] = (p[k][0], p[k][1], offx, offy, ta["true"])
        vdf = pd.DataFrame(ta["visible"])
        vdf["defect"] = k
        vis_rows.append(vdf)
        row = dict(defect=k, x_nm=p[k][0], y_nm=p[k][1], n_visible_biases=int(vdf.visible.sum()))
        for nm_, m in (("core", ta["core"]), ("true", ta["true"]), ("union", ta["union"])):
            yy, xx = np.nonzero(m)
            row[f"{nm_}_eq_diam_nm"] = w.eqd(m)
            row[f"{nm_}_area_nm2"] = float(m.sum() * dx * dx)
            row[f"{nm_}_centroid_dx_nm"] = float(offx[m].mean())
            row[f"{nm_}_centroid_dy_nm"] = float(offy[m].mean())
        for ds in datasets:
            md = ta["memb_ds"][ds]
            row[f"true_eq_diam_nm_{ds}"] = w.eqd(md >= TA.MEMB_TRUE)
            row[f"union_eq_diam_nm_{ds}"] = w.eqd(md > 0)
        if len(datasets) >= 2:
            m1, m2 = ta["memb_ds"][datasets[0]], ta["memb_ds"][datasets[1]]
            row["true_iou_between_datasets"] = TA.iou(m1 >= TA.MEMB_TRUE, m2 >= TA.MEMB_TRUE)
            row["union_iou_between_datasets"] = TA.iou(m1 > 0, m2 > 0)
        def_rows.append(row)
        print(f"  defect {k}: visible at {row['n_visible_biases']} bias levels; eq. diameter core "
              f"{row['core_eq_diam_nm']:.1f}, true {row['true_eq_diam_nm']:.1f}, union {row['union_eq_diam_nm']:.1f} nm"
              + (f"; IoU between datasets {row['true_iou_between_datasets']:.2f}" if len(datasets) >= 2 else ""))
    vis = pd.concat(vis_rows, ignore_index=True)

    # 5. current inside the true area of every frame
    cur_rows = []
    zero = {}
    for ds in datasets:  # amplifier offset: background current of the 0 V frames
        z = [i for i, f in enumerate(frames) if f.dataset == ds and abs(f.bias) < 0.05]
        zero[ds] = float(np.nanmean([np.nanmedian(st["raw"][i][bg_mask]) for i in z])) if z else 0.0
    for i, f in enumerate(frames):
        bgc = float(np.nanmedian(st["raw"][i][bg_mask]))
        for k, w in wins.items():
            if k not in tas:
                continue
            R = w.cut(st["raw"][i])
            Mv = (w.cut(st["mask"][i]) > 0.5) & (w.rad < TA.NEAR_NM + 2)
            I_true, I_core = float(np.nanmean(R[tas[k]["true"]])), float(np.nanmean(R[tas[k]["core"]]))
            off = zero[f.dataset]
            den = bgc - off
            cur_rows.append(dict(dataset=f.dataset, name=f.name, bias=f.bias, t_min=f.t_min, defect=k,
                                 visible=bool(Mv.sum() >= 10), I_true_area_nA=I_true, I_core_nA=I_core,
                                 I_background_nA=bgc, I_offset_nA=off,
                                 ratio_true=(I_true - off) / den if abs(den) > 0.005 else np.nan,
                                 ratio_core=(I_core - off) / den if abs(den) > 0.005 else np.nan))
    cur = pd.DataFrame(cur_rows)
    # frame-to-frame repeat: half the difference of the two frames at a bias (contrast I - background)
    cur["contrast_nA"] = cur.I_true_area_nA - cur.I_background_nA
    cur["unc_repeat_contrast_nA"] = cur.groupby(["dataset", "defect", "bias"]).contrast_nA.transform(
        lambda v: np.abs(v.max() - v.min()) / 2 if len(v) > 1 else np.nan)

    # evidence maps over the whole window
    z_maps, titles = [], []
    for ds in datasets:
        zr, tr = [], []
        for lab_, lo, hi in REGIMES:
            sel = [i for i, f in enumerate(frames) if f.dataset == ds and lo - 1e-6 <= f.bias <= hi + 1e-6]
            acc = np.zeros(canvas.shape)
            wsum = np.zeros(canvas.shape)
            for i in sel:
                F = st["flat"][i]
                ok = np.isfinite(F)
                sm = ndimage.gaussian_filter(np.where(ok, F, 0.0), 1.5)
                ref = sm[ok & bg_mask]
                sig = 1.4826 * np.median(np.abs(ref - np.median(ref)))
                acc += np.where(ok, (sm - np.median(ref)) / sig ** 2, 0)
                wsum += ok / sig ** 2
            with np.errstate(invalid="ignore", divide="ignore"):
                zr.append(ndimage.gaussian_filter(np.nan_to_num(acc / np.sqrt(wsum)), 2))
            tr.append(f"{ds.replace('_', ' ')} {lab_}")
        z_maps.append(zr)
        titles.append(tr)

    # write
    q, im = out / "quant", out / "images"
    fdf.to_csv(q / "frames.csv", index=False)
    spots.drop(columns=["fi"]).to_csv(q / "spots.csv", index=False)
    pd.DataFrame(def_rows).to_csv(q / "defects.csv", index=False)
    vis.drop(columns=[c for c in ("region",) if c in vis.columns]).to_csv(q / "visible_regions.csv", index=False)
    cur.to_csv(q / "true_area_current.csv", index=False)
    np.savez_compressed(q / "maps.npz", **{f"{k}_membership": tas[k]["memb"] for k in tas},
                        **{f"{k}_offset_x_nm": geo[k][2] for k in geo}, **{f"{k}_offset_y_nm": geo[k][3] for k in geo},
                        **{f"{k}_centre_nm": np.array(geo[k][:2]) for k in geo})
    if est["cv"] is not None:
        est["cv"].to_csv(q / "drift_cv.csv", index=False)
    FG.drift_figure(im / "drift.png", fdf, spots, p, est["s"])
    for k in tas:
        vk = pd.DataFrame(tas[k]["visible"])
        regs = []
        for ds in datasets:
            V, Q, N = TA.bias_cube(wins[k], st["flat"], frames, ds)
            for b, qq, nn in zip(V, Q, N):
                r = TA.visible_region(wins[k], qq, nn)
                regs.append(r["region"] if r else None)
        vk["region"] = regs
        FG.atlas_figure(im / f"atlas_{k}.png", k, wins[k], tas[k], vk)
    for ds in datasets:
        idx = [i for i, f in enumerate(frames) if f.dataset == ds]
        flat_stack = np.array([maps[f.name][1] for f in frames])
        FG.overlay_figure(im / f"overlay_{ds}.png", frames, idx, flat_stack, geo, disp, masks, dx,
                          f"{ds.replace('_', ' ')}: true area of each defect (white, drift-tracked) and this "
                          "frame's U-Net region (cyan)")
    FG.current_figure(im / "true_area_current.png", cur)
    FG.evidence_figure(im / "evidence.png", canvas, z_maps, titles, geo)
    print(f"done in {time.time() - t0:.0f} s: figures in {im}, numbers in {q}")
    return dict(frames=frames, fdf=fdf, spots=spots, est=est, canvas=canvas, stacks=st, wins=wins, tas=tas,
                geo=geo, vis=vis, cur=cur, maps=maps, masks=masks, disp=disp, z_maps=z_maps, datasets=datasets)


if __name__ == "__main__":
    main()
