"""Four Kodaikanal plates above the maps of the network, with the polarities Mount Wilson drew

    python beyond_afm/solar_history/kodaikanal_figure.py FOLDER OUT.png"""
import sys

import kodaikanal as K
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("solar_magnetograms", "solar_evolution")]
DAYS = ("1920-10-12", "1921-04-18", "1922-03-04", "1924-08-31")

if __name__ == "__main__":
    folder, out = sys.argv[1:]
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titlelocation": "left"})
    Q = {str(q["t"].date()): q for q in K.table()}
    T = K.answers({d: q["t"] for d, q in Q.items()})
    v = (np.arange(410) - 204.5) / 200
    disk, box = np.hypot(*np.meshgrid(v, v)) < .95, [-1.025, 1.025] * 2
    fig, ax = plt.subplots(2, 4, figsize=(13, 7.2), layout="constrained")
    for (a, b), d in zip(ax.T, DAYS):
        t, p = Q[d]["t"], K.picture(folder, Q[d]).reshape(410, 2, 410, 2).mean((1, 3))
        o, s = np.load(K.HOME / "maps" / f"{t:%Y%m%d}.npy").astype(np.float32)
        lo, hi = np.percentile(p[disk], [1, 99.6])
        a.imshow(np.where(disk, p, np.nan), origin="lower", cmap="gray", vmin=lo, vmax=hi, extent=box)
        im = b.imshow(np.where(disk, 100 * np.exp(s) * np.tanh(o / 2), np.nan), origin="lower", cmap="RdBu_r", vmin=-60, vmax=60, extent=box)
        for sign, m in ((1, "o"), (-1, "s")):
            k = T[d][:, 0] == sign
            b.scatter(T[d][k, 4], T[d][k, 3], s=70, facecolors="none", edgecolors="k", lw=1.1, marker=m)
        a.set_title(f"{t.day} {t:%B %Y}")
        b.set_title(f"{int((np.sign(T[d][:, 1]) == T[d][:, 0]).sum())} of {len(T[d])} spots right")
        for q in (a, b):
            q.set_axis_off()
            q.set(xlim=(-1, 1), ylim=(-1, 1))
    fig.colorbar(im, ax=ax[1], pad=.01, extend="both", shrink=.8).set_label("Predicted field (gauss)\nred plus, blue minus")
    fig.legend(handles=[plt.Line2D([], [], ls="", marker=m, mfc="none", mec="k", ms=8, label=f"{n} at Mount Wilson") for m, n in (("o", "plus"), ("s", "minus"))], loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(out, dpi=170)
