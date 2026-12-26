"""Four Kodaikanal plates, the maps of the network and the best classical segmentation (kodaikanal_classical.py), with the polarities Mount Wilson drew

    python beyond_afm/solar_history/kodaikanal_figure.py FOLDER OUT.png"""
import sys

import kodaikanal as K
import kodaikanal_classical as C
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from scipy import ndimage

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("solar_magnetograms", "solar_evolution")]
WAY, REACH = ("log", 6, 20, True), 12                     # kodaikanal_classical.py score
DAYS = ("1920-10-12", "1921-04-18", "1922-03-04", "1924-08-31")

if __name__ == "__main__":
    import old_maps as M
    folder, out = sys.argv[1:]
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titlelocation": "left"})
    Q = {str(q["t"].date()): q for q in K.table()}
    T = K.answers({d: q["t"] for d, q in Q.items()})
    v = (np.arange(410) - 204.5) / 200
    disk, box = np.hypot(*np.meshgrid(v, v)) < .95, [-1.025, 1.025] * 2
    fig, ax = plt.subplots(3, 4, figsize=(13, 10.9), layout="constrained")
    fig.get_layout_engine().set(rect=(.045, .075, .955, .925))
    for (a, b, c), d in zip(ax.T, DAYS):
        t, p = Q[d]["t"], K.picture(folder, Q[d]).reshape(410, 2, 410, 2).mean((1, 3))
        o, s = np.load(K.HOME / "maps" / f"{t:%Y%m%d}.npy").astype(np.float32)
        lo, hi = np.percentile(p[disk], [1, 99.6])
        a.imshow(np.where(disk, p, np.nan), origin="lower", cmap="gray", vmin=lo, vmax=hi, extent=box)
        im = b.imshow(np.where(disk, 100 * np.exp(s) * np.tanh(o / 2), np.nan), origin="lower", cmap="RdBu_r", vmin=-60, vmax=60, extent=box)
        m = C.tidy(C.bright(p, *WAY[:2]), *WAY[2:])
        g = C.signs(m, t, M.O.M.tilt(t), REACH)
        c.imshow(np.where(disk, g * np.where(m, 60, 12), np.nan), origin="lower", cmap="RdBu_r", vmin=-60, vmax=60, extent=box, interpolation="nearest")
        far, near = ndimage.distance_transform_edt(g == 0, return_indices=True)
        y, x = (np.round(T[d][:, j] * 200 + 204.5).astype(int) for j in (3, 4))
        right = np.where(far[y, x] <= 10, g[near[0][y, x], near[1][y, x]], 0) == T[d][:, 0]
        for sign, m in ((1, "o"), (-1, "s")):
            k = T[d][:, 0] == sign
            for q in (b, c):
                q.scatter(T[d][k, 4], T[d][k, 3], s=70, facecolors="none", edgecolors="k", lw=1.1, marker=m)
        a.set_title(f"{t.day} {t:%B %Y}")
        b.set_title(f"{int((np.sign(T[d][:, 1]) == T[d][:, 0]).sum())} of {len(T[d])} spots right")
        c.set_title(f"{int(right.sum())} of {len(right)} spots right")
        for q in (a, b, c):
            q.set_axis_off()
            q.set(xlim=(-1, 1), ylim=(-1, 1))
    fig.colorbar(im, ax=ax[1], pad=.01, extend="both", shrink=.8).set_label("Predicted field (gauss)\nred plus, blue minus")
    fig.colorbar(im, ax=ax[2], pad=.01, shrink=.8).ax.set_visible(False)
    for y, label in ((.845, "H-alpha film"), (.537, "Our network"), (.23, "Classical segmentation\n+ sunspot rule for the sign")):
        fig.text(.024, y, label, rotation=90, ha="center", va="center", fontsize=12, weight="bold", linespacing=1.4)
    fig.text(.04, .008, "All 95 spots on 11 days: network 83 right, classical 70. Classical: bright patches (dark colours) by Laplacian of Gaussian; it finds no plus or minus itself, so the western half of\n"
             "each region gets the sign that led in that sunspot cycle (Hale's law; the network is told that sign too, but decides itself which side leads). Film: Kodaikanal Solar Observatory, Indian Institute of Astrophysics.", fontsize=9, va="bottom")
    fig.legend(handles=[plt.Line2D([], [], ls="", marker=m, mfc="none", mec="k", ms=8, label=f"{n} at Mount Wilson") for m, n in (("o", "plus"), ("s", "minus"))], loc="lower center", bbox_to_anchor=(.5, .045), ncols=2, frameon=False)
    fig.savefig(out, dpi=170)
