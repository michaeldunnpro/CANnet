"""Figures written by run_map.py into out/defect_map/<session>/images/."""
from __future__ import annotations

import numpy as np
import pandas as pd

DATASET_MARKERS = ["o", "^", "s", "D"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def drift_figure(path, frames_df, spots_df, p, s):
    """Drift path (x, y) vs time with the per-frame defect displacements it was fitted to."""
    plt = _plt()
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
    lab = spots_df[spots_df.defect != ""]
    for j, c in enumerate("xy"):
        ax = axs[j]
        t, d, sd = frames_df.t_min.values, frames_df[f"drift_{c}_nm"].values, frames_df[f"drift_sd_{c}_nm"].values
        ax.fill_between(t, d - 2 * sd, d + 2 * sd, color="0.8", lw=0, label="±2 sd (bootstrap)")
        ax.plot(t, d, color="k", lw=1.2, label="drift d(t)")
        for used, mk, nm in ((True, "o", "spot, used for the fit"), (False, "x", "spot not used (bias ≤ cut-off)")):
            g = lab[lab.used_for_drift == used]
            if len(g):
                disp = g[c].values - np.array([p[k][j] for k in g.defect]) - s[j] * g.down.values
                sc = ax.scatter(g.t_min, disp, c=g.bias, cmap="coolwarm", vmin=frames_df.bias.min(),
                                vmax=frames_df.bias.max(), s=10, marker=mk, label=nm)
        for ds, g in frames_df.groupby("dataset", sort=False):
            ax.axvspan(g.t_min.min(), g.t_min.max(), color="C0", alpha=0.04)
            if j == 0:
                ax.text(g.t_min.mean(), 1.02, ds.replace("_", " "), transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
        ax.set_ylabel(f"{c} displacement (nm)")
    axs[1].set_xlabel("time since the first frame (min)")
    axs[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.colorbar(sc, ax=axs, label="bias (V)", shrink=0.7)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def atlas_figure(path, k, win, ta, vis_df):
    """Membership map with core / true / union contours, the U-Net region at every
    bias (colour = bias), and the size and offset of that region vs bias."""
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4))
    e = [win.off_x.min(), win.off_x.max(), win.off_y.max(), win.off_y.min()]
    ax = axs[0]
    im = ax.imshow(ta["memb"], cmap="viridis", vmin=0, vmax=1, extent=e)
    ax.contour(win.off_x, win.off_y, ta["memb"], [1e-3, 0.25, 0.5], colors=["w", "c", "m"], linewidths=[0.8, 1.2, 0.8])
    ax.set_title(f"defect {k}: membership (fraction of visible biases)", fontsize=8)
    ax.set_xlabel("x from centre (nm)")
    ax.set_ylabel("y from centre (nm)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax = axs[1]
    ax.imshow(np.zeros_like(ta["memb"]), cmap="gray_r", vmin=0, vmax=1, extent=e)
    cmap = plt.get_cmap("coolwarm")
    b0, b1 = vis_df.bias.min(), vis_df.bias.max()
    for r in vis_df[vis_df.visible].itertuples():
        reg = r.region if hasattr(r, "region") else None
        if isinstance(reg, np.ndarray) and reg.any():
            out = bool(getattr(r, "size_outlier", False) is True)
            ax.contour(win.off_x, win.off_y, reg.astype(float), [0.5], linewidths=0.6,
                       colors=["0.6" if out else cmap((r.bias - b0) / max(b1 - b0, 1e-9))], linestyles=["--" if out else "-"])
    ax.contour(win.off_x, win.off_y, ta["true"].astype(float), [0.5], colors="k", linewidths=1.5)
    ax.set_title("U-Net region per bias (colour; grey dashed: oversized, not used)\nand true area (black)", fontsize=8)
    ax.set_xlabel("x from centre (nm)")
    ax = axs[2]
    for i, (ds, g) in enumerate(vis_df[vis_df.visible].groupby("dataset", sort=False)):
        ax.plot(g.bias, g.eq_diam_nm, DATASET_MARKERS[i % 4] + "-", ms=3, lw=0.8, label=f"{ds} eq. diameter")
        ax.plot(g.bias, g.cx_nm, DATASET_MARKERS[i % 4] + ":", ms=3, lw=0.8, label=f"{ds} x offset")
    ax.axhline(win.eqd(ta["true"]), color="k", lw=0.8, ls="--", label="true-area eq. diameter")
    ax.set_xlabel("bias (V)")
    ax.set_ylabel("nm")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def overlay_figure(path, frames, idx, stack_img, defects_geo, disp, frame_masks, dx, title):
    """Every frame of one dataset with each defect's true area (white, tracked)
    and the U-Net region of that frame (cyan)."""
    plt = _plt()
    n = len(idx)
    ncol = 9
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(1.6 * ncol, 1.7 * nrow + 0.4), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, i in zip(axs.flat, idx):
        img = stack_img[i]
        d = dx[frames[i].name] if isinstance(dx, dict) else dx  # pixel size (nm) of this frame
        lo, hi = np.nanpercentile(img, [2, 98])
        ext = [0, img.shape[1] * d, img.shape[0] * d, 0]
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=ext)
        m = frame_masks[frames[i].name]
        if m.any():
            yy = (np.arange(m.shape[0]) + 0.5) * d
            ax.contour((np.arange(m.shape[1]) + 0.5) * d, yy, m.astype(float), [0.5], colors="c", linewidths=0.5)
        for k, (cx, cy, offx, offy, mask) in defects_geo.items():
            dk = disp[k] if isinstance(disp, dict) else disp  # per-defect track, or one shift for all
            ax.contour(cx + dk[i][0] + offx, cy + dk[i][1] + offy, mask.astype(float), [0.5],
                       colors="w", linewidths=0.7)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_title(f"{frames[i].bias:+.1f} V  {frames[i].name}", fontsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def current_figure(path, cur_df):
    """Offset-corrected current ratio defect / background inside the true area, every frame."""
    plt = _plt()
    ks = sorted(cur_df.defect.unique())
    fig, axs = plt.subplots(1, len(ks), figsize=(3.6 * len(ks), 3.0), squeeze=False)
    for ax, k in zip(axs[0], ks):
        g0 = cur_df[cur_df.defect == k]
        for i, (ds, g) in enumerate(g0.groupby("dataset", sort=False)):
            for vis, fill in ((True, None), (False, "none")):
                h = g[g.visible == vis]
                ax.plot(h.bias, h.ratio_true, DATASET_MARKERS[i % 4], ms=3.5, color=f"C{i}", mfc=fill,
                        ls="none", label=f"{ds}, {'visible' if vis else 'not visible'}")
        ax.axhline(1, color="0.5", lw=0.6)
        ax.set_ylim(0, 2.5)
        ax.set_xlabel("bias (V)")
        ax.set_ylabel("(I_true area − I0) / (I_background − I0)")
        ax.set_title(f"defect {k}", fontsize=8)
        ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evidence_figure(path, canvas, z_maps, titles, defects_geo, L):
    """Drift-corrected mean U-Net probability over the whole session, per bias group."""
    plt = _plt()
    nr, nc = len(z_maps), len(z_maps[0])
    fig, axs = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.5 * nr), squeeze=False)
    e = canvas.extent
    for i in range(nr):
        for j in range(nc):
            ax = axs[i, j]
            im = ax.imshow(z_maps[i][j], cmap="magma", vmin=0, vmax=1, extent=e)
            for k, (cx, cy, offx, offy, mask) in defects_geo.items():
                ax.contour(cx + offx, cy + offy, mask.astype(float), [0.5], colors="c", linewidths=0.6)
                ax.text(cx, cy - 1.1 * L, k, ha="center", fontsize=7, color="c")
            ax.set_title(titles[i][j], fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.colorbar(im, ax=axs, shrink=0.6, label="mean U-Net probability")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def overlay_gif(path, frames, idx, stack_img, defects_geo, disp, frame_masks, dx, title, ms=300, dpi=100):
    """Animated version of overlay_figure: one GIF frame per scan frame, in recording
    order, with the tracked true area (white), this frame's U-Net region (cyan)
    and a bias trace marking where in the sweep the frame sits."""
    plt = _plt()
    from PIL import Image

    biases = np.array([frames[i].bias for i in idx])
    images = []
    for j, i in enumerate(idx):
        img = stack_img[i]
        d = dx[frames[i].name] if isinstance(dx, dict) else dx
        lo, hi = np.nanpercentile(img, [2, 98])
        ext = [0, img.shape[1] * d, img.shape[0] * d, 0]
        fig = plt.figure(figsize=(4.6, 5.4), dpi=dpi)
        ax = fig.add_axes([0.12, 0.30, 0.84, 0.61])
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=ext)
        m = frame_masks[frames[i].name]
        if m.any():
            yy = (np.arange(m.shape[0]) + 0.5) * d
            ax.contour((np.arange(m.shape[1]) + 0.5) * d, yy, m.astype(float), [0.5], colors="c", linewidths=1.0)
        for k, (cx, cy, offx, offy, mask) in defects_geo.items():
            dk = disp[k] if isinstance(disp, dict) else disp  # per-defect track, or one shift for all
            ax.contour(cx + dk[i][0] + offx, cy + dk[i][1] + offy, mask.astype(float), [0.5],
                       colors="w", linewidths=1.2)
            tx, ty = cx + dk[i][0], cy + dk[i][1]
            if ext[0] <= tx <= ext[1] and ext[3] <= ty <= ext[2]:
                ax.text(tx, ty, k, color="w", fontsize=8, ha="center", va="center")
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_xlabel("x (nm)", fontsize=8)
        ax.set_ylabel("y (nm)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(f"{frames[i].bias:+.2f} V   {frames[i].name}   t = {frames[i].t_min:.1f} min", fontsize=8)
        fig.suptitle(title, fontsize=8)
        bx = fig.add_axes([0.12, 0.09, 0.84, 0.11])
        bx.plot(np.arange(len(idx)), biases, color="0.6", lw=0.8)
        bx.plot(j, biases[j], "o", color="tab:red", ms=4)
        bx.set_ylabel("bias (V)", fontsize=7)
        bx.set_xlabel("frame", fontsize=7)
        bx.tick_params(labelsize=6)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    if not images:
        return
    # one fixed palette for all frames (grey ramp + the overlay colours): smaller file than
    # per-frame palettes, and the few red/cyan pixels are not merged into greys
    ramp = [(v, v, v) for v in np.linspace(0, 255, 96).astype(int)]
    tints = [tuple(int(round(255 - t * (255 - c))) for c in base)
             for base in ((0, 191, 191), (214, 39, 40), (0, 255, 255)) for t in (0.25, 0.5, 0.75, 1.0)]
    cols = ramp + tints
    palimg = Image.new("P", (1, 1))
    palimg.putpalette([c for rgb in cols for c in rgb] + [0] * 3 * (256 - len(cols)))
    pal = [im.quantize(palette=palimg, dither=Image.Dither.NONE) for im in images]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=True)
