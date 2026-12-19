"""Figures for the colloid experiment, from synth_eval.csv and run_video.py's results.

    python beyond_afm/colloids/figures.py
"""
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import OUT, load_frames  # noqa: E402
from run_video import D_EXPECTED  # noqa: E402

COL = {"U-Net + classifier": "#1f6fb4", "U-Net alone": "#7fb2e0",
       "trackpy d=5": "#c2410c", "trackpy d=7": "#f59e0b", "trackpy d=11": "#a3a3a3",
       "trackpy walkthrough": "#525252"}


def colour(name):
    return next((c for k, c in COL.items() if name.startswith(k)), "k")


def fig_synth(out):
    df = pd.read_csv(OUT / "synth_eval.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for m, g in df.groupby("method", sort=False):
        g = g.sort_values("false_per_img")
        ax[0].plot(g.false_per_img, g.recall, color=colour(m), label=m, lw=1.8)
        ax[1].plot(g.false_per_img, g["recall_depth_4-8"], color=colour(m), lw=1.8)
    for a, t in zip(ax, ["all particles", "faint particles (peak 4-8 x noise)"]):
        a.set_xlim(0, 1.0)
        a.set_ylim(0, 1)
        a.set_xlabel("false detections per 64 x 64 px tile")
        a.set_title(t, fontsize=10)
        a.axvline(0.25, color="0.8", lw=0.8, ls="--")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("recall (within 1.5 px)")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Synthetic colloid tiles with known positions (300 tiles, 1,332 particles)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig1_synthetic_recall.png", dpi=150)


def fig_video(out):
    r = pd.read_pickle(OUT / "video" / "results.pkl")
    summ = pd.read_csv(OUT / "video" / "summary.csv")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for name, em in r["msd"].items():
        ax[0].plot(em.index, em.values, color=colour(name), label=name, lw=1.6)
    t = np.linspace(0, 1, 10)
    ax[0].fill_between(t, 4 * D_EXPECTED[0] * t, 4 * D_EXPECTED[1] * t, color="green", alpha=0.15,
                       label="Stokes-Einstein, 20-25 C")
    ax[0].set_xlabel("lag time (s)")
    ax[0].set_ylabel("ensemble MSD (um^2)")
    ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("mean squared displacement", fontsize=10)
    names = list(summ.method)
    y = np.arange(len(names))
    ax[1].barh(y, summ.tracks_ge25, color=[colour(n) for n in names])
    ax[1].set_yticks(y, [n.replace(" (", "\n(") for n in names], fontsize=7)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("tracks of >= 25 frames")
    ax[1].set_title("track count", fontsize=10)
    for name, ln in r["lens"].items():
        v = np.sort(ln.values)[::-1]
        ax[2].plot(np.arange(1, len(v) + 1), v, color=colour(name), lw=1.6)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("track rank")
    ax[2].set_ylabel("track length (frames)")
    ax[2].set_title("track lengths (longest first)", fontsize=10)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig2_video_tracking.png", dpi=150)

    # overlay on one real frame (a 160 x 220 px crop with the fibre)
    fr = load_frames()[100]
    sets = r["sets"]
    keys = [k for k in sets if k.startswith("U-Net + classifier")] + \
           [k for k in sets if k.startswith("trackpy walkthrough")] + [k for k in sets if k.startswith("trackpy d=5")]
    y0, x0, h, w = 0, 400, 160, 240
    fig, ax = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4.1))
    for a, k in zip(ax, keys):
        d = sets[k]
        d = d[(d.frame == 100) & (d.y >= y0) & (d.y < y0 + h) & (d.x >= x0) & (d.x < x0 + w)]
        a.imshow(fr[y0:y0 + h, x0:x0 + w], cmap="gray")
        a.scatter(d.x - x0, d.y - y0, s=40, facecolors="none", edgecolors=colour(k), lw=1.2)
        a.set_title(f"{k}\n{len(d)} in crop", fontsize=9)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out / "fig3_frame100_overlay.png", dpi=150)


def main():
    out = OUT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_synth(out)
    if (OUT / "video" / "results.pkl").exists():
        fig_video(out)
    print(f"Wrote figures to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
