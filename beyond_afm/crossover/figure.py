"""The AFM figure of the crossover README: defects found by the U-Net and by trees one image at a time, and by the trees with all bias images decided together.

    python beyond_afm/crossover/figure.py out.png     # after afm.py table, afm.py trees --strict and joint.py afm --strict
"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import afm  # noqa: E402

BLUE, ORANGE, GREY = "#0F5FA8", "#C2410C", "#6B6B6B"
FALSE = (0, 1, 2, 4, 8, 16)
STRIP, DEFECT, HALF = (8, 10, 12, 13, 14, 16, 18), 0, 18  # frames of Dataset 2


def counts(t, s):
    f = np.sort(s[t.defect.values == -1])[::-1]
    return [int(((s > f[k]) & (t.label.values == 1)).sum()) for k in FALSE]


def load():
    T = afm.load_table(True)
    S = pickle.load(open(afm.OUT / "afm_scores_strict.pkl", "rb"))
    J = pickle.load(open(afm.OUT / "joint_afm_strict.pkl", "rb"))
    return T, S, J


def draw(T, S, J):
    import matplotlib.pyplot as plt
    from common import crops_at
    from data import bin_image
    fig = plt.figure(figsize=(7.2, 4.7))
    g = fig.add_gridspec(2, 1, height_ratios=(1, 2.1), hspace=0.42, left=0.08, right=0.98, top=0.90, bottom=0.11)
    top, low = g[0].subgridspec(1, len(STRIP), wspace=0.06), g[1].subgridspec(1, 2, wspace=0.16)
    t = T[T.data == 2].reset_index(drop=True)
    alone, joint = t.unet_here.values, J[2, "trees: hand features"][1]
    cut = {k: np.sort(s[t.defect == -1])[::-1][1] for k, s in (("a", alone), ("j", joint))}
    F = afm.frames(2)
    known = t[(t.label == 1) & (t.defect == DEFECT)]
    axs = []
    for j, f in enumerate(STRIP):
        q = known.iloc[np.argsort(np.abs(known.frame - f).values, kind="stable")[:5]]
        y, x = q.y.median(), q.x.median()
        im = bin_image(F[f]["flat"], 2)
        im = (im - np.median(im)) / (1.4826 * np.median(np.abs(im - np.median(im))))
        ax = fig.add_subplot(top[j])
        ax.imshow(crops_at(im[None], np.array([[y, x]]), HALF)[0, 0], cmap="gray", vmin=-6, vmax=6, extent=(-HALF, HALF, HALF, -HALF))
        m = t[(t.frame == f) & (t.defect == DEFECT) & (t.label == 1)]
        a, b = (alone[m.index] > cut["a"]).any(), (joint[m.index] > cut["j"]).any()
        if a or b:
            ax.plot(m.x - x, m.y - y, "o", ms=17, mfc="none", mec="#5BB0F5" if a else "#FF8A3D", mew=1.4, ls="none")
        ax.set(xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel(f"{F[f]['bias']:+.1f} V")
        axs.append(ax)
        print(f, F[f]["bias"], "alone" if a else "together" if b else "missed", len(m))
    axs[0].text(0, 1.10, "One defect of Dataset 2 as its contrast fades: found by the U-Net (blue), only by deciding together (orange)", transform=axs[0].transAxes)
    low_ax = []
    for i, (d, name) in enumerate(((2, "Dataset 2 (learned on Dataset 1)"), (1, "Dataset 1 (learned on Dataset 2)"))):
        t = T[T.data == d].reset_index(drop=True)
        ax = fig.add_subplot(low[i])
        n = int((t.label == 1).sum())
        L = [("Trees, images decided together", J[d, "trees: hand features"][1], ORANGE, "o", "-", 2.0),
             ("U-Net of the program", t.unet_here.values, BLUE, "s", "-", 1.6),
             ("Trees, one image at a time", J[d, "trees: hand features"][0], GREY, "^", "--", 1.2)]
        for lab, s, c, m, ls, lw in L:
            v = counts(t, s)
            print(name, lab, v, "of", n)
            ax.plot(range(len(FALSE)), v, color=c, marker=m, ls=ls, lw=lw, ms=4.5, label=lab)
        ax.axhline(n, color="#9A9A9A", lw=0.8, ls=":")
        ax.text(0.0, n + 0.4, f"{n} marked at all", color=GREY, va="bottom", fontsize=plt.rcParams["legend.fontsize"])
        ax.set(xticks=range(len(FALSE)), xticklabels=FALSE, xlabel=f"False marks allowed in all {t.frame.max() + 1} images", title=name, ylim=(n - 14, n + 2.5))
        if i == 0:
            ax.set_ylabel("Defect sightings found")
            ax.legend(loc="lower right")
        low_ax.append(ax)
    return fig, axs[0], low_ax


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    fig, *_ = draw(*load())
    fig.savefig(sys.argv[1], dpi=300)
