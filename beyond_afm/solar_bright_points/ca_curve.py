"""Ca II H agreement vs number of detections kept, for the U-Net (ranked by peak probability) and
the LoG (ranked by its score), on the real Hinode frames written by real_hinode.py run. Also the
figure for the README."""
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from real_hinode import OUT, contrast_at  # noqa: E402

CA_BRIGHT = 50.0


def main():
    global OUT
    from pathlib import Path
    if len(sys.argv) > 1:
        OUT = Path(sys.argv[1])
    z = np.load(OUT / "frames.npz")
    g, ca, qm = z["g"], z["ca"], z["quiet"]
    can = np.stack([1000 * c / np.median(c[qm]) for c in ca])
    U = pd.read_csv(OUT / "dets_U_Net.csv")
    L = pd.read_csv(OUT / "dets_LoG_synthetic_0_25_fp_cut.csv")
    Lall = pd.read_csv(OUT / "dets_LoG_same_count_as_U_Net.csv")
    L = pd.concat([L, Lall]).drop_duplicates(["frame", "y", "x"])
    R = pd.read_csv(OUT / "dets_random_quiet_Sun_points.csv")
    def frac(d, col, k):
        out = []
        for t, dd in d.groupby("frame"):
            dd = dd.nlargest(k, col) if col else dd.head(k)
            out.append(contrast_at(can[t], dd[["y", "x"]].values))
        c = np.concatenate(out)
        return float(np.nanmean(c > CA_BRIGHT))
    ks = [25, 50, 100, 200, 400, 600, 800]
    rows = [dict(k=k, unet=frac(U, "p", k), log=frac(L, "score", k)) for k in ks]
    rand = frac(R, None, 800)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ca_curve.csv", index=False)
    print(df.round(3).to_string(index=False), "\nrandom", round(rand, 3))

    fig, ax = plt.subplots(1, 4, figsize=(19, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1]))
    ax[0].plot(df.k, df.unet, "o-", color="#1f6fb4", label="U-Net (by peak probability)")
    ax[0].plot(df.k, df.log, "s-", color="#c2410c", label="LoG (by score)")
    ax[0].axhline(rand, color="0.6", ls="--", label="random quiet-Sun points")
    ax[0].set_xlabel("detections kept per frame (strongest first)")
    ax[0].set_ylabel("fraction bright in Ca II H")
    ax[0].set_ylim(0, 1)
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].spines[["top", "right"]].set_visible(False)
    t, r0, c0, s = 10, 850, 100, 160
    Ueq = U[U.frame == t].nlargest(100, "p")
    Leq = L[L.frame == t].nlargest(100, "score")
    for a, im, d, col, title in [(ax[1], g[t], Ueq, "#38bdf8", "G band, U-Net (top 100 / frame)"),
                                 (ax[2], g[t], Leq, "#f59e0b", "G band, LoG (top 100 / frame)"),
                                 (ax[3], can[t], Ueq, "#38bdf8", "Ca II H, U-Net marks")]:
        a.imshow(im[r0:r0 + s, c0:c0 + s], cmap="gray")
        d = d[(d.y >= r0) & (d.y < r0 + s) & (d.x >= c0) & (d.x < c0 + s)]
        a.scatter(d.x - c0, d.y - r0, s=60, facecolors="none", edgecolors=col, lw=1.2)
        a.set_title(title, fontsize=10)
        a.axis("off")
    fig.suptitle("Hinode/SOT 2007-03-01 10:00 UT, quiet Sun beside NOAA 10944 (8.7 x 8.7 arcsec crop)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "hinode_real.png", dpi=110)
    return 0


if __name__ == "__main__":
    sys.exit(main())
