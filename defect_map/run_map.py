#!/usr/bin/env python3
"""Defect map: one drift model and one "true" area per defect for a whole session.

    python defect_map/run_map.py 1 2          # Dataset 1 + Dataset 2 (86 nm window)
    python defect_map/run_map.py 3 4          # Dataset 3 + Dataset 4 (10 nm zoom)
    python afm.py map 1 2                     # same, through the project script

The defects never move on the sample, so every frame of every dataset recorded on
the same scan window is a view of the same defect pattern, displaced only by
drift. This script uses only what the U-Net identifies (no current thresholds), and
sizes every length by the session's length scale L (the median diameter of the
confident detections), so it works at any zoom the net can be applied at:

  1. runs the bundled U-Net and halo model on every frame (numpy, as
     `python afm.py run --per-frame`) and takes L from the detections,
  2. finds the persistent defects and links them across datasets,
  3. fits one smooth drift path over the whole session (drift.py), then
     re-identifies the defects in drift-corrected coordinates and fits again,
  4. for each defect, stacks the U-Net region it shows at every bias into a
     membership map and a "true" area (truearea.py),
  5. tracks each defect frame by frame: onto the U-Net's own detection where the
     frame sees it, along the drift path (pulled towards the nearest detections)
     where it does not (drift.local_tracks),
  6. draws that true area onto every frame at its tracked position (also at the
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

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", help="dataset numbers or folders recorded on the same scan window")
    p.add_argument("--out", default=None, help="output folder (default out/defect_map/<datasets>)")
    p.add_argument("--drift-vmin", default=str(DR.DRIFT_VMIN),
                   help="spots below this bias (V) are not used for the drift fit; 'none' uses all")
    p.add_argument("--smooth", type=float, default=None,
                   help="drift smoothing lambda (default: chosen by held-out-bias cross-validation)")
    p.add_argument("--boot", type=int, default=200, help="bootstrap fits for the drift uncertainty")
    p.add_argument("--local-weight", type=float, default=DR.LOCAL_WEIGHT,
                   help="how far each frame's track moves from the smooth drift path to that frame's own "
                        f"U-Net detection (1 = onto it, 0 = drift path only; default {DR.LOCAL_WEIGHT:g})")
    p.add_argument("--local-fade", type=float, default=DR.LOCAL_FADE_MIN,
                   help="minutes over which a detection's offset fades back to the drift path in frames "
                        f"that do not see the defect (default {DR.LOCAL_FADE_MIN:g})")
    p.add_argument("--scale-nm", type=float, default=None,
                   help="length scale L (nm) that sizes every length of the map (default: median "
                        "diameter of the confident U-Net detections)")
    p.add_argument("--gate-nm", type=float, default=None,
                   help=f"max distance of a spot from its defect (default {TA.GATE:g} L)")
    p.add_argument("--min-frames", type=int, default=None,
                   help="frames a cluster needs to count as a defect (default 10, or a quarter of "
                        "the frames of a dataset with fewer than 40)")
    p.add_argument("--weights", default=None, help="U-Net weights (.npz; default bundled)")
    p.add_argument("--halo-weights", default=None, help="halo model weights (default bundled)")
    p.add_argument("--gif-ms", type=int, default=300,
                   help="milliseconds per frame of the overlay GIFs (0 = no GIFs)")
    p.add_argument("--no-halo", action="store_true",
                   help="core model alone: keep spots without halo support, halos not left out of the background")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    t0 = time.time()
    frames = S.read_frames(a.sources)
    window = S.check_one_window(frames)
    datasets = list(dict.fromkeys(f.dataset for f in frames))
    name = "+".join(datasets)
    out = Path(a.out) if a.out else S.REPO / "out" / "defect_map" / name
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "quant").mkdir(parents=True, exist_ok=True)
    print(f"Session {name}: {len(frames)} frames over {frames[-1].t_min:.1f} min, scan window offset "
          f"({window[0]}, {window[1]}) nm, size {window[2]} nm")

    # 1. U-Net (+ halo model) on every frame, spots, length scale
    maps, halos = S.unet_maps(a.sources, frames, a.weights, a.halo_weights, halo=not a.no_halo)
    rows, labs = S.detect_spots(frames, maps, halos)
    spots = pd.DataFrame(rows)
    if spots.empty:
        sys.exit("The U-Net found no spot in any frame: nothing to map.")
    dx = maps[frames[0].name][3]
    L = a.scale_nm or S.scale_length(spots, dx)
    gate = a.gate_nm or TA.GATE * L
    nfr = pd.Series([f.dataset for f in frames]).value_counts()
    min_frames = a.min_frames or int(min(10, max(3, nfr.min() // 4)))
    print(f"gate {gate:.2f} nm, grid half-width {TA.WIN * L:.1f} nm, a defect needs {min_frames} frames")

    # 2. persistent defects
    labels, rough = DR.identify_defects(spots, gate=gate, min_frames=min_frames, span=TA.SHIFT_SPAN * L,
                                        step=TA.SHIFT_STEP * L, row_nm=TA.ROW * L)
    spots["defect"] = labels
    if not (spots.defect != "").any():
        sys.exit("No persistent defect found: nothing to map.")
    print("defects:", ", ".join(f"{k} ({(spots.defect == k).sum()} detections)" for k in sorted(rough)))

    # 3. drift; then the defects again in sample coordinates, and the drift again
    vmin = None if str(a.drift_vmin).lower() == "none" else float(a.drift_vmin)
    t_min = np.array([f.t_min for f in frames])
    down = np.array([f.down for f in frames])
    for it in range(2):
        est = DR.estimate(spots, t_min, vmin=vmin, lam=a.smooth, n_boot=a.boot if it else 0,
                          huber_c=TA.CV_HUBER * L)
        disp = est["d"] + est["s"][None, :] * down[:, None]  # where the sample sits in each frame
        if it:
            break
        new, _ = DR.relabel(spots, disp, est["p"], gate, row_nm=TA.ROW * L)
        changed = int((new != spots.defect.values).sum())
        print(f"re-identified in sample coordinates: {changed} spot label(s) changed; "
              + ", ".join(f"{k} ({(new == k).sum()} detections)" for k in sorted(set(new) - {""})))
        spots["defect"] = new
    p = est["p"]
    print(f"drift smoothing {est['lam']}, {est['n_used']} spots used, residual sd "
          f"x {est['res_sd'][0]:.2f} y {est['res_sd'][1]:.2f} nm, down-scan offset ({est['s'][0]:+.2f}, {est['s'][1]:+.2f}) nm")
    for k in est["defects"]:
        print(f"  defect {k} at ({p[k][0]:.2f}, {p[k][1]:.2f}) nm in sample coordinates")
    track, loc_off, loc_ok = DR.local_tracks(spots, disp, p, t_min, gate, weight=a.local_weight,
                                             fade_min=a.local_fade)
    for k in est["defects"]:
        n = int(loc_ok[k].sum())
        d0 = np.hypot(*loc_off[k][loc_ok[k]].T) / max(a.local_weight, 1e-9) if n else np.array([])
        print(f"  defect {k}: track leans on {n} detections (local weight {a.local_weight:g}, fade "
              f"{a.local_fade:g} min); they lie median {np.median(d0):.2f}, max {np.max(d0):.2f} nm from "
              "the smooth drift path" if n and a.local_weight > 0 else f"  defect {k}: drift path only")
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

    # 4. true areas from the U-Net regions
    grids, tas, vis_rows, def_rows, geo, views = {}, {}, [], [], {}, {}
    for k in est["defects"]:
        g = TA.Grid(p[k], TA.WIN * L, dx)
        probs, regions = TA.frame_views(g, frames, maps, labs, spots, k, disp)
        ta = TA.true_area(g, probs, regions, frames, spots[spots.defect == k], datasets)
        if ta is None:
            print(f"  defect {k}: never seen; skipped")
            continue
        grids[k], tas[k], views[k] = g, ta, regions
        geo[k] = (p[k][0], p[k][1], g.off_x, g.off_y, ta["true"])
        vdf = pd.DataFrame(ta["visible"])
        vdf["defect"] = k
        vis_rows.append(vdf)
        row = dict(defect=k, x_nm=p[k][0], y_nm=p[k][1], n_visible_biases=int(vdf.visible.sum()))
        for nm_, m in (("core", ta["core"]), ("true", ta["true"]), ("union", ta["union"])):
            row[f"{nm_}_eq_diam_nm"] = g.eqd(m)
            row[f"{nm_}_area_nm2"] = float(m.sum() * dx * dx)
            row[f"{nm_}_centroid_dx_nm"] = float(g.off_x[m].mean()) if m.any() else np.nan
            row[f"{nm_}_centroid_dy_nm"] = float(g.off_y[m].mean()) if m.any() else np.nan
        for ds in datasets:
            md = ta["memb_ds"][ds]
            row[f"true_eq_diam_nm_{ds}"] = g.eqd(md >= TA.MEMB_TRUE)
            row[f"union_eq_diam_nm_{ds}"] = g.eqd(md > 0)
        if len(datasets) >= 2:  # over the pixels both datasets imaged (a zoom can cut a defect)
            d1, d2 = datasets[0], datasets[1]
            args = (ta["memb_ds"][d1], ta["cover_ds"][d1], ta["memb_ds"][d2], ta["cover_ds"][d2])
            row["true_iou_between_datasets"] = TA.iou_common(*args, level=TA.MEMB_TRUE)
            row["union_iou_between_datasets"] = TA.iou_common(*args, level=0)
        def_rows.append(row)
        n_out = int(vdf.get("size_outlier", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
        print(f"  defect {k}: visible at {row['n_visible_biases']} bias levels"
              + (f" ({n_out} oversized region(s) not used)" if n_out else "") + "; eq. diameter core "
              f"{row['core_eq_diam_nm']:.1f}, true {row['true_eq_diam_nm']:.1f}, union {row['union_eq_diam_nm']:.1f} nm"
              + (f"; IoU between datasets {row['true_iou_between_datasets']:.2f}" if len(datasets) >= 2 else ""))
    if not tas:
        sys.exit("No defect was seen after drift correction: nothing to map.")
    vis = pd.concat(vis_rows, ignore_index=True)

    # 5. current inside the true area of every frame; background = raw current outside every
    #    U-Net region, halo and placed union area, each grown by BG_MARGIN x L
    grow = TA.BG_MARGIN * L / dx
    bgc = np.full(len(frames), np.nan)
    for i, f in enumerate(frames):
        raw, fdx = maps[f.name][2], maps[f.name][3]
        excl = labs[f.name] > 0
        if halos:
            excl |= halos[f.name]
        for k, g in grids.items():
            excl |= g.place(tas[k]["union"], track[k][i], raw.shape, fdx)
        bg = ndimage.distance_transform_edt(~excl) > grow * dx / fdx
        if bg.mean() >= 0.05:
            bgc[i] = float(np.median(raw[bg]))
    zero = {}
    for ds in datasets:  # amplifier offset: background current of the 0 V frames
        z = [bgc[i] for i, f in enumerate(frames) if f.dataset == ds and abs(f.bias) < 0.05]
        z = [v for v in z if np.isfinite(v)]
        zero[ds] = float(np.mean(z)) if z else 0.0
        if not z:
            print(f"  {ds}: no 0 V frame with enough background; amplifier offset taken as 0")
    cur_rows = []
    for i, f in enumerate(frames):
        for k, g in grids.items():
            R = g.sample(maps[f.name][2], track[k][i], maps[f.name][3])
            t, c = tas[k]["true"], tas[k]["core"]
            inside = np.isfinite(R[t])
            I_true = float(np.mean(R[t][inside])) if inside.any() else np.nan
            I_core = float(np.nanmean(R[c])) if np.isfinite(R[c]).any() else np.nan
            off = zero[f.dataset]
            den = bgc[i] - off
            ok = np.isfinite(den) and abs(den) > 0.005
            cur_rows.append(dict(dataset=f.dataset, name=f.name, bias=f.bias, t_min=f.t_min, defect=k,
                                 visible=views[k][i] is not None,
                                 x_track_nm=float(p[k][0] + track[k][i][0]), y_track_nm=float(p[k][1] + track[k][i][1]),
                                 frac_true_area_in_frame=float(inside.mean()),
                                 I_true_area_nA=I_true, I_core_nA=I_core, I_background_nA=bgc[i], I_offset_nA=off,
                                 ratio_true=(I_true - off) / den if ok else np.nan,
                                 ratio_core=(I_core - off) / den if ok else np.nan))
    cur = pd.DataFrame(cur_rows)
    # frame-to-frame repeat: half the difference of the two frames at a bias (contrast I - background)
    cur["contrast_nA"] = cur.I_true_area_nA - cur.I_background_nA
    cur["unc_repeat_contrast_nA"] = cur.groupby(["dataset", "defect", "bias"]).contrast_nA.transform(
        lambda v: np.abs(v.max() - v.min()) / 2 if v.notna().sum() > 1 else np.nan)

    # evidence maps: drift-corrected mean U-Net probability over the whole session, per bias group
    canvas = TA.Canvas(np.array(maps[frames[0].name][0].shape) * dx, dx, disp)
    groups = TA.bias_groups([f.bias for f in frames])
    z_maps, titles = [], []
    for ds in datasets:
        zr, tr = [], []
        for lab_, lo, hi in groups:
            sel = [i for i, f in enumerate(frames) if f.dataset == ds and lo - 1e-6 <= f.bias <= hi + 1e-6]
            acc = np.zeros(canvas.shape)
            cnt = np.zeros(canvas.shape)
            for i in sel:
                v = canvas.sample(maps[frames[i].name][0], disp[i], maps[frames[i].name][3])
                ok = np.isfinite(v)
                acc[ok] += v[ok]
                cnt += ok
            with np.errstate(invalid="ignore", divide="ignore"):
                zr.append(np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan))
            tr.append(f"{ds.replace('_', ' ')} {lab_}")
        z_maps.append(zr)
        titles.append(tr)

    # write
    q, im = out / "quant", out / "images"
    fdf.to_csv(q / "frames.csv", index=False)
    spots.drop(columns=["fi"]).to_csv(q / "spots.csv", index=False)
    pd.DataFrame(def_rows).to_csv(q / "defects.csv", index=False)
    vis.drop(columns=[c for c in ("region",) if c in vis.columns]).to_csv(q / "visible_regions.csv", index=False)
    pd.Series(dict(length_scale_nm=L, pixel_nm=dx, gate_nm=gate, grid_half_width_nm=TA.WIN * L,
                   background_margin_nm=TA.BG_MARGIN * L, min_frames=min_frames, halo_model=bool(halos),
                   drift_vmin_V=vmin, drift_smoothing=est["lam"], local_weight=a.local_weight,
                   local_fade_min=a.local_fade)).to_csv(q / "settings.csv", header=["value"],
                                                                           index_label="setting")
    cur.to_csv(q / "true_area_current.csv", index=False)
    np.savez_compressed(q / "maps.npz", **{f"{k}_membership": tas[k]["memb"] for k in tas},
                        **{f"{k}_offset_x_nm": geo[k][2] for k in geo}, **{f"{k}_offset_y_nm": geo[k][3] for k in geo},
                        **{f"{k}_centre_nm": np.array(geo[k][:2]) for k in geo})
    if est["cv"] is not None:
        est["cv"].to_csv(q / "drift_cv.csv", index=False)
    FG.drift_figure(im / "drift.png", fdf, spots, p, est["s"])
    for k in tas:
        FG.atlas_figure(im / f"atlas_{k}.png", k, grids[k], tas[k], pd.DataFrame(tas[k]["visible"]))
    flat_stack = [maps[f.name][1] for f in frames]
    for ds in datasets:
        idx = [i for i, f in enumerate(frames) if f.dataset == ds]
        FG.overlay_figure(im / f"overlay_{ds}.png", frames, idx, flat_stack, geo, track,
                          {n: lb > 0 for n, lb in labs.items()}, {f.name: maps[f.name][3] for f in frames},
                          f"{ds.replace('_', ' ')}: true area of each defect (white, tracked) and this "
                          "frame's U-Net region (cyan)")
        if a.gif_ms > 0:
            FG.overlay_gif(im / f"overlay_{ds}.gif", frames, idx, flat_stack, geo, track,
                           {n: lb > 0 for n, lb in labs.items()}, {f.name: maps[f.name][3] for f in frames},
                           f"{ds.replace('_', ' ')}: true area (white, tracked), U-Net region (cyan)",
                           ms=a.gif_ms)
    FG.current_figure(im / "true_area_current.png", cur)
    FG.evidence_figure(im / "evidence.png", canvas, z_maps, titles, geo, L)
    print(f"done in {time.time() - t0:.0f} s: figures in {im}, numbers in {q}")
    return dict(frames=frames, fdf=fdf, spots=spots, est=est, canvas=canvas, grids=grids, tas=tas, L=L,
                geo=geo, vis=vis, cur=cur, maps=maps, labs=labs, halos=halos, disp=disp, z_maps=z_maps,
                datasets=datasets)


if __name__ == "__main__":
    main()
