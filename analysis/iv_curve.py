#!/usr/bin/env python3
"""I-V curve of one defect from the neighbouring-bias U-Net read-off.

    python analysis/iv_curve.py 1 2 --xy 55 55            # defect near (55, 55) nm in D1 and D2
    python analysis/iv_curve.py 1 2 --xy 22 26 --rerun   # re-run the U-Net first

For every dataset: uses out/<dataset>/quant/spots.csv and background.csv (from
./afm.sh run or unet/predict.py; runs unet/predict.py first if they are missing), takes the detected spots within --radius-nm of --xy,
re-centres on their median position and follows the defect through the sweep. At each
bias the spot current is the mean over a fixed disk (median detected diameter) at the
detected position, or at the position interpolated over bias where the U-Net found no
spot, so every bias gets a point with the same footprint. Background is predict.py's
background_nA (mean outside all detected spots).

Uncertainties (only totals are written; all from unet/predict.py):
  unc_total_spot_nA        sqrt(noise**2 + repeat**2) of the disk mean. noise = pixel/line
                           noise from the half Trace - Retrace map; repeat = frame-to-frame
                           repeatability, the standard error of the disk mean over the two
                           frames (runs) at that bias = half their difference.
  unc_total_background_nA  the same two components for the background mean.
  unc_total_contrast_nA    the two totals above in quadrature (spot - background).
  unc_total_ratio          the two totals propagated through the ratio (relative errors in
                           quadrature); the 0 V offset I0 is taken as exact.
Ratio = (spot - I0) / (background - I0), with I0 = background current at 0 V (amplifier
offset), left out where |background - I0| <= --ratio-min-pA.

Outputs in --out: iv.csv (one row per dataset and bias) and iv.png.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "unet"), str(REPO / "synthetic")]
import common as cm  # noqa: E402
import predict  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", help="dataset numbers or folders, as for predict.py")
    p.add_argument("--xy", type=float, nargs=2, required=True, metavar=("X_NM", "Y_NM"),
                   help="rough defect position (x_nm, y_nm as in spots.csv)")
    p.add_argument("--radius-nm", type=float, default=10.0, help="match radius around the defect")
    p.add_argument("--pred-dir", default=None,
                   help="folder holding <dataset>/quant/spots.csv (default: out/, as ./afm.sh run writes it)")
    p.add_argument("--weights", default=None, help="passed to predict.py")
    p.add_argument("--rerun", action="store_true", help="run predict.py even if its CSVs exist")
    p.add_argument("--ratio-min-pA", type=float, default=3.0)
    p.add_argument("--out", default=str(REPO / "out" / "iv_curve"))
    p.add_argument("--show", action="store_true")
    return p.parse_args(argv)


def disk_mask(im, x, y, diam):
    ny, nx = im.raw.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    return np.hypot((xx + 0.5) * im.dx - x, (yy + 0.5) * im.dy - y) <= diam / 2


def track(src, pred, xy, radius, ratio_min):
    spots = pd.read_csv(pred / "quant" / "spots.csv")
    bg = pd.read_csv(pred / "quant" / "background.csv").set_index("image")
    near = spots[np.hypot(spots.x_nm - xy[0], spots.y_nm - xy[1]) < radius]
    if near.empty:
        sys.exit(f"{src}: no detected spot within {radius} nm of {xy}")
    x0, y0 = near.x_nm.median(), near.y_nm.median()
    det = {}
    for name, g in spots.groupby("image"):
        dist = np.hypot(g.x_nm - x0, g.y_nm - y0)
        if dist.min() < radius:
            det[name] = g.loc[dist.idxmin()]
    diam = float(np.median([r.eq_diam_nm for r in det.values()]))
    db = np.array([r.bias for r in det.values()])
    o = np.argsort(db)
    dxs = np.array([r.x_nm for r in det.values()])[o]
    dys = np.array([r.y_nm for r in det.values()])[o]
    db = db[o]

    def pos(name, bias):
        if name in det:
            return det[name].x_nm, det[name].y_nm
        return float(np.interp(bias, db, dxs)), float(np.interp(bias, db, dys))

    rows = []
    for im in cm.load_images([src], average=True):
        x, y = pos(im.name, im.bias)
        rc = predict.region_current(im, disk_mask(im, x, y, diam))  # mean and total uncertainty
        rows.append(dict(dataset=im.source, image=im.name, bias=round(im.bias, 3), detected=im.name in det,
                         x_nm=x, y_nm=y, disk_diam_nm=diam,
                         spot_nA=rc["mean_current_nA"], unc_total_spot_nA=rc["unc_total_nA"],
                         background_nA=bg.loc[im.name, "background_nA"],
                         unc_total_background_nA=bg.loc[im.name, "unc_total_background_nA"]))
    t = pd.DataFrame(rows).sort_values("bias").reset_index(drop=True)
    t["contrast_nA"] = t.spot_nA - t.background_nA
    t["unc_total_contrast_nA"] = np.hypot(t.unc_total_spot_nA, t.unc_total_background_nA)
    zero = t.bias.abs() < 0.01
    i0 = float(t.loc[zero, "background_nA"].iloc[0]) if zero.any() else 0.0
    t["I0_nA"] = i0
    s, b = t.spot_nA - i0, t.background_nA - i0
    t["ratio"] = np.where(b.abs() > ratio_min * 1e-3, s / b, np.nan)
    t["unc_total_ratio"] = t.ratio.abs() * np.hypot(t.unc_total_spot_nA / s.abs(),
                                                    t.unc_total_background_nA / b.abs())
    print(f"{src}: defect at ({x0:.1f}, {y0:.1f}) nm, detected at {len(det)} of {len(t)} biases, "
          f"disk {diam:.1f} nm, I(0 V) offset {i0 * 1e3:.1f} pA, "
          f"median ratio at >= +0.6 V {t.loc[t.bias >= 0.6, 'ratio'].median():.2f}")
    return t


def plot(t, path, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    c_spot, c_bg = "#1f5fa8", "#7a7a7a"
    marks, styles = "osD^v", ["-", "--", "-.", ":"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw=dict(wspace=0.4))

    def series(ax, d, y, e, color, k, scale=1.0, hollow=None):
        ax.plot(d.bias, y * scale, color=color, lw=1, ls=styles[k % 4])
        ax.errorbar(d.bias, y * scale, yerr=e * scale, fmt="none", ecolor=color, elinewidth=0.7)
        h = np.zeros(len(d), bool) if hollow is None else hollow
        ax.scatter(d.bias[~h], (y * scale)[~h], s=14, marker=marks[k % 5], color=color, zorder=3)
        ax.scatter(d.bias[h], (y * scale)[h], s=14, marker=marks[k % 5], facecolor="white",
                   edgecolor=color, zorder=3)

    handles = []
    for k, (ds, d) in enumerate(t.groupby("dataset", sort=False)):
        h = ~d.detected.values.astype(bool)
        series(axs[0], d, d.background_nA, d.unc_total_background_nA, c_bg, k)
        series(axs[0], d, d.spot_nA, d.unc_total_spot_nA, c_spot, k, hollow=h)
        z = d.bias <= 0.6
        series(axs[1], d[z], d.background_nA[z], d.unc_total_background_nA[z], c_bg, k, 1e3)
        series(axs[1], d[z], d.spot_nA[z], d.unc_total_spot_nA[z], c_spot, k, 1e3, hollow=h[z.values])
        r = d.ratio.notna().values
        series(axs[2], d[r], d.ratio[r], d.unc_total_ratio[r], c_spot, k, hollow=h[r])
        handles.append(Line2D([], [], color="k", marker=marks[k % 5], ls=styles[k % 4], label=ds))
    handles += [Line2D([], [], color=c_spot, lw=1, label="defect (disk)"),
                Line2D([], [], color=c_bg, lw=1, label="background"),
                Line2D([], [], color=c_spot, marker="o", ls="none", mfc="white", label="no U-Net spot")]
    axs[0].legend(handles=handles, loc="upper left", frameon=False, fontsize=8)
    axs[0].set(xlabel="Sample bias (V)", ylabel="Mean current (nA)", title="Full sweep")
    axs[1].axhline(t.I0_nA.mean() * 1e3, color="k", lw=0.6, ls=":")
    axs[1].set(xlabel="Sample bias (V)", ylabel="Mean current (pA)", title="Low-current range (dotted: 0 V offset)")
    axs[2].axhline(1, color="k", lw=0.6, ls=":")
    axs[2].set(xlabel="Sample bias (V)", ylabel="(defect - I0) / (background - I0)", title="Relative current")
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables = []
    for src in args.sources:
        pred = Path(args.pred_dir) / cm.dataset_name(src) if args.pred_dir else cm.out_dir(src)
        bg_csv = pred / "quant" / "background.csv"
        n_have = len(pd.read_csv(bg_csv)) if bg_csv.exists() else 0
        n_need = len(cm.load_images([src], average=True))
        if args.rerun or n_have < n_need:  # missing, or an earlier run on only some biases
            argv_p = [str(src), "--out", str(pred), "--max-figures", "0"]
            if args.weights:
                argv_p += ["--weights", args.weights]
            predict.main(argv_p)
        tables.append(track(src, pred, args.xy, args.radius_nm, args.ratio_min_pA))
    t = pd.concat(tables, ignore_index=True)
    t.to_csv(out / "iv.csv", index=False, float_format="%.5g")
    plot(t, out / "iv.png", args.show)
    print(f"Wrote {out / 'iv.csv'} and {out / 'iv.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
