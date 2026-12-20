"""Example frames from the boosted bright-point decider (round 7), for looking at.

For one hour, the middle scored frame is drawn three times, each with the top k candidates of the frame:
  1. G band, LoG's own top k (the candidates' order)
  2. G band, the decider's top k
  3. |Stokes V| (circular polarisation, the magnetogram the labels come from), the decider's top k
Markers show the magnetogram label: magnetic (|V| above the hour's upper threshold), not magnetic
(below the lower one) or unsure (between). A second row repeats the three panels for a zoomed box
(drawn on the first row). The frame is chosen by position, not by score.

Deciders (decide_more.py's best per kind of day, round 7):
  quiet3  hand + context features, trained on the quiet hours of 2007-09-10 and 2007-01-04
          (1 January 2007 was never used for training or choosing)
  test    hand + context + out-of-fold CNN score, trained on 2007-09-10, 2007-02-27 (plage), 2007-01-04

    python beyond_afm/solar_bright_points/show_examples.py [--sets quiet3 test] [--k 30]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decide_more as DM  # noqa: E402
import magnetic_rescore as MR  # noqa: E402
import real_benchmark as RB  # noqa: E402

FIG = DM.REPO / "out" / "beyond_afm" / "solar_real" / "examples"
CHOICE = {"quiet3": dict(train=["train", "quiet2"], kind="hand+ctx", title="Quiet Sun, 1 Jan 2007 05 UT (day never seen in training)"),
          "test": dict(train=["train", "plage", "quiet2"], kind="hand+ctx+cnn",
                       title="Sunspot region NOAA 10944, 1 Mar 2007 10 UT (held-out test hour)")}
LAB = {1: ("magnetic", "o", "#00B4D8"), 0: ("not magnetic", "x", "#F4A300"), -1: ("unsure", "^", "#E8E8E8")}


def decider_scores(nm, seeds=2):
    c = CHOICE[nm]
    names = list(dict.fromkeys(c["train"] + [nm]))
    D = {s: pd.read_pickle(DM.OUT / f"{s}.pkl") for s in names}
    X = pd.concat([DM.design(c["kind"], s, D) for s in c["train"]]).values
    y = np.concatenate([D[s].label.values for s in c["train"]])
    k = y >= 0
    Xt = DM.design(c["kind"], nm, D).values
    return np.mean([DM.gb(s).fit(X[k], y[k]).predict_proba(Xt)[:, 1] for s in range(seeds)], 0), D[nm]


def zoom_box(pts, lab, shape, size=192):
    """The box of the given size holding the most magnetic-labelled picks (ties: the most picks)."""
    best, arg = (-1, -1), (0, 0)
    for y0 in range(24, shape[0] - size - 23, 16):
        for x0 in range(24, shape[1] - size - 23, 16):
            m = size // 6  # count only picks well inside the box, so the cluster is not cut by its edge
            inb = (pts[:, 0] >= y0 + m) & (pts[:, 0] < y0 + size - m) & (pts[:, 1] >= x0 + m) & (pts[:, 1] < x0 + size - m)
            sc = (int((inb & (lab == 1)).sum()), int(inb.sum()))
            if sc > best:
                best, arg = sc, (y0, x0)
    return arg[0], arg[1], size


def pixel_scale(role):
    """Arcsec per G-band pixel, from the first frame's FITS header."""
    from astropy.io import fits
    f = sorted((RB.DATA / role / "g").glob("*.fits*"))[0]
    with fits.open(f) as h:
        hd = h[0].header if h[0].data is not None else h[1].header
    return abs(float(hd["CDELT1"]))


def make_figure(nm, k=30):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    s, F = decider_scores(nm)
    z = np.load(MR.OUT / f"{nm}.npz")
    role, xr, _ = MR.SETS[nm]
    G, kk, frames, masks, vmax = RB.load(role, xr)
    V = np.abs(np.load(RB.DATA / role / "v_on_g.npz")["v"].astype(np.float32))
    fr = z["frame"]
    t = int(np.unique(fr)[len(np.unique(fr)) // 2])
    i = np.nonzero(fr == t)[0]
    lab = F.label.values
    log_top = i[np.argsort(-z["pts"][i, 2])[:k]]
    dec_top = i[np.argsort(-s[i])[:k]]
    g = G[t].astype(np.float32)
    lo, hi = np.nanpercentile(g[masks[t]], [0.5, 99.8])
    v = np.nan_to_num(V[t])
    vhi = np.nanpercentile(v[masks[t]], 99.5)
    y0, x0, size = zoom_box(z["pts"][dec_top, :2], lab[dec_top], g.shape)
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.9), gridspec_kw=dict(wspace=0.04, hspace=0.12))
    panels = [("G band: LoG's top %d" % k, g, "gray", (lo, hi), log_top),
              ("G band: decider's top %d" % k, g, "gray", (lo, hi), dec_top),
              ("|Stokes V|: decider's top %d" % k, v, "magma", (0, vhi), dec_top)]
    for col, (ttl, img, cmap, (a, b), top) in enumerate(panels):
        nmag = int((lab[top] == 1).sum())
        for row in range(2):
            ax = axs[row, col]
            ax.imshow(img, cmap=cmap, vmin=a, vmax=b, origin="lower", interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            for L, (name, mk, colr) in LAB.items():
                p = z["pts"][top[lab[top] == L]]
                ms, lw = (24, 1.0) if row == 0 else (75, 1.5)
                for halo in (True, False):  # a dark rim under each marker keeps it visible on bright granules
                    kw = dict(s=ms, marker=mk, linewidths=lw + 1.3 if halo else lw, zorder=3 if halo else 4,
                              label=None if halo else name)
                    cc = "black" if halo else colr
                    if mk == "x":
                        ax.scatter(p[:, 1], p[:, 0], c=cc, **kw)
                    else:
                        ax.scatter(p[:, 1], p[:, 0], facecolors="none", edgecolors=cc, **kw)
            if row == 0:
                ax.set_title(f"{ttl}\n{nmag} of {k} magnetic", loc="left")
                ax.add_patch(Rectangle((x0, y0), size, size, fill=False, ec="white", lw=0.8, ls="--"))
            else:
                ax.set_xlim(x0 - 0.5, x0 + size - 0.5)
                ax.set_ylim(y0 - 0.5, y0 + size - 0.5)
    px = pixel_scale(role)
    axs[1, 0].plot([x0 + 8, x0 + 8 + 2 / px], [y0 + 10, y0 + 10], color="white", lw=2)
    axs[1, 0].text(x0 + 8 + 1 / px, y0 + 16, '2"', color="white", ha="center", va="bottom")
    axs[1, 0].set_ylabel("zoom (dashed box)")
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    rim = [pe.Stroke(linewidth=2.6, foreground="black"), pe.Normal()]
    handles = [Line2D([], [], ls="", marker=mk, ms=6, mew=1.2, mfc="none", mec=colr, color=colr, path_effects=rim)
               for _, mk, colr in LAB.values()]
    fig.legend(handles, [n for n, _, _ in LAB.values()], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.3, columnspacing=1.5)
    fig.suptitle(CHOICE[nm]["title"], x=0.125, ha="left", y=0.99, fontsize=plt.rcParams["axes.titlesize"])
    info = dict(set=nm, frame=t, k=k, log_magnetic=int((lab[log_top] == 1).sum()),
                decider_magnetic=int((lab[dec_top] == 1).sum()), zoom=(y0, x0, size))
    return fig, info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="*", default=["quiet3", "test"])
    p.add_argument("--k", type=int, default=30)
    a = p.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8, "legend.frameon": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight"})
    FIG.mkdir(parents=True, exist_ok=True)
    for nm in a.sets:
        fig, info = make_figure(nm, a.k)
        f = FIG / f"examples_{nm}.png"
        fig.savefig(f)
        print(f, info)


if __name__ == "__main__":
    sys.exit(main())
