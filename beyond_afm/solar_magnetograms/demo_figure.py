"""The demo picture: G band in, predicted magnetogram out, measured magnetogram beside it, unseen regions.

    python beyond_afm/solar_magnetograms/demo_figure.py --hours r9_nov30 quiet3 ... --arm unet_s0 --out fig.png
    python beyond_afm/solar_magnetograms/demo_figure.py --hours r9_jan27 ... --before unet_cal_s0 --arm unet_more_s0 --out fig.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
from evaluate import maps  # noqa: E402

PX = 0.1074  # arcsec


def window(d, i, size):
    """The size x size window with the most strong field that is fully covered by V (sunspots allowed)."""
    from scipy import ndimage
    cov = ndimage.uniform_filter(d["ok"][i].astype(np.float32), size)
    s = ndimage.uniform_filter(((np.abs(d["v"][i]) > C.STRONG) & ~d["spot"]).astype(np.float32), size)
    h = size // 2
    s = np.where(cov > min(0.995, cov[h:-h, h:-h].max() - 0.01), s, -1)[h:-h, h:-h]
    r, c = np.unravel_index(np.argmax(s), s.shape)
    return slice(r, r + size), slice(c, c + size)


def draw(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if a.helpers:
        ns = {}
        exec(open(a.helpers).read(), ns)
        ns["apply_figure_style"](frame="boxed")
    fold = {h: o for o, f in enumerate(C.folds()) for h in f} | dict(C.extra_tests())
    labels = dict(q.split("=", 1) for q in a.labels)
    cols = ["G band image (input)", "Predicted |V|", "Measured |V|", "Measured V, with sign"]
    if a.before:  # an earlier net's map instead of the signed one
        cols = ["G band image (input)", "Predicted |V|, before", "Predicted |V|, now", "Measured |V|"]
    n = len(a.hours)
    fig, ax = plt.subplots(n, 4, figsize=(7.2, 1.78 * n + 0.75), squeeze=False)
    for r, h in enumerate(a.hours):
        d = C.load(h)
        i = len(d["v"]) // 2
        p = maps(a.arm, h, fold[h])[0][i]
        sl = window(d, i, a.size)
        g2 = tuple(slice(2 * s.start, 2 * s.stop) for s in sl)
        k = d["ok"][i] & ~d["spot"]
        rr = C.score_frame(p, d["v"][i], d["ok"][i], d["spot"])["r_1"]
        ax[r, 0].imshow(d["g"][i, 1][g2], cmap="gray", vmin=0.45, vmax=1.7, origin="lower", interpolation="none")
        for q in (ax[r, 2], ax[r, 3]):  # where no magnetogram was taken
            q.set_facecolor("#5b7a99")
        gap = ~d["ok"][i][sl]
        kw = dict(origin="lower", interpolation="none")
        now, meas = (ax[r, 2], ax[r, 3]) if a.before else (ax[r, 1], ax[r, 2])
        im = now.imshow(p[sl], cmap="inferno", vmin=0, vmax=4, **kw)
        meas.imshow(np.ma.array(np.abs(d["v"][i][sl]), mask=gap), cmap="inferno", vmin=0, vmax=4, **kw)
        shown = [(now, rr)]
        if a.before:
            b = maps(a.before, h, fold[h])[0][i]
            ax[r, 1].imshow(b[sl], cmap="inferno", vmin=0, vmax=4, **kw)
            shown.append((ax[r, 1], C.score_frame(b, d["v"][i], d["ok"][i], d["spot"])["r_1"]))
        else:
            im2 = ax[r, 3].imshow(np.ma.array(d["v"][i][sl], mask=gap), cmap="gray", vmin=-4, vmax=4, **kw)
        ax[r, 0].set_ylabel(labels.get(h, h), fontsize=8)
        for q, t in shown:
            q.text(0.03, 0.04, f"r = {t:.2f}", transform=q.transAxes, color="w", fontsize=8, va="bottom",
                   bbox=dict(facecolor="k", alpha=0.55, lw=0, pad=1.5))
        for q in ax[r]:
            q.set_xticks([]), q.set_yticks([])
        if r == 0:
            for q, t in zip(ax[0], cols):
                q.set_title(t, fontsize=9)
            L = 10 / PX * 2
            ax[0, 0].plot([20, 20 + L], [26, 26], color="w", lw=2.5)
            ax[0, 0].text(20 + L / 2, 36, "10 arcsec", color="w", fontsize=8, ha="center", va="bottom")
    fig.subplots_adjust(left=0.05, right=0.99, top=1 - 0.28 / fig.get_figheight(), bottom=0.5 / fig.get_figheight(), wspace=0.03, hspace=0.04)
    y = 0.36 / fig.get_figheight()
    c1 = fig.colorbar(im, cax=fig.add_axes([0.48 if a.before else 0.36, y, 0.3, 0.07 / fig.get_figheight()]), orientation="horizontal", ticks=[0, 1, 2, 3, 4])
    c2 = None if a.before else fig.colorbar(im2, cax=fig.add_axes([0.77, y, 0.2, 0.07 / fig.get_figheight()]), orientation="horizontal", ticks=[-4, 0, 4])
    for c, t in ((c1, "|V| (percent of intensity)"), (c2, "V (percent)"))[:1 if a.before else 2]:
        c.set_label(t, fontsize=8, labelpad=1)
        c.ax.tick_params(labelsize=7, pad=1, length=2)
    fig.savefig(a.out, dpi=300)
    if a.helpers:
        ns["check_figure"](fig, a.out, final_width_in=7.2, min_pt=7)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hours", nargs="+", required=True)
    p.add_argument("--labels", nargs="*", default=[], help="hour=row label")
    p.add_argument("--arm", default="unet_s0")
    p.add_argument("--before", help="an earlier arm, shown beside --arm instead of the signed map")
    p.add_argument("--size", type=int, default=320, help="window, map px (0.107 arcsec)")
    p.add_argument("--helpers", help="optional figure-style helper file")
    p.add_argument("--out", required=True)
    draw(p.parse_args())


if __name__ == "__main__":
    main()
