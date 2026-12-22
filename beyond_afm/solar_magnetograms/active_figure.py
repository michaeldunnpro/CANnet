"""Before/after the fifty active-region hours: maps of 27 Dec 2006, and predicted over measured strength per active hour.

    python beyond_afm/solar_magnetograms/active_figure.py out.png      # after evaluate.py score --tag _v7 and --extra --tag _extra_v7
"""
import datetime as dt
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import evaluate as E  # noqa: E402

ARMS = {"calcium_mean": "Previous version", "calcium_ar_mean": "With 50 more training hours"}
HOUR, FOLD = "r9_dec27", 3

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "legend.fontsize": 8, "legend.frameon": False,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False})
H = pd.concat([pd.read_csv(C.OUT / f"scores_hour{t}_v7.csv").assign(extra=bool(t)) for t in ("", "_extra")])
g = H[H.arm == "calcium_mean"].set_index("hour")
active = g.index[g.strong >= 0.05]  # measured |V| above 1 % on at least 5 % of the area outside spots
P = H[H.hour.isin(active)].pivot(index="hour", columns="arm", values="strong_ratio")[list(ARMS)].sort_values("calcium_mean")
days = [dt.date.fromisoformat(C.meta(h)["date"][:10]) for h in P.index]
labels = [f"{d.day} {d:%b %Y}" + (" *" if g.extra[h] else "") for d, h in zip(days, P.index)]

fig = plt.figure(figsize=(7.2, 6.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.75], hspace=0.16, wspace=0.05)
d = C.load(HOUR)
i = len(d["v"]) // 2
maps = [("Measured, 27 Dec 2006", np.abs(d["v"][i]))] + [(t, E.maps(a, HOUR, FOLD)[0][i]) for a, t in ARMS.items()]
axes = []
for k, (t, a) in enumerate(maps):
    ax = fig.add_subplot(gs[0, k])
    a = np.where(d["ok"][i], C.smooth_ok(a, d["ok"][i], 0.5 / 0.107 / 2.355), np.nan)
    im = ax.imshow(a[60:-60, 60:-60], cmap="gray", vmin=0, vmax=5, origin="lower")
    ax.set(xticks=[], yticks=[], title=t)
    axes.append(ax)
fig.colorbar(im, ax=axes, fraction=0.016, pad=0.01).set_label("|V| (% of intensity)")
ax = fig.add_subplot(gs[1, :])
y = np.arange(len(P))
ax.axvspan(1 / 1.5, 1.5, color="#EEEEEE", zorder=0)
ax.axvline(1, color="#6B6B6B", lw=0.8, zorder=1)
ax.hlines(y, P.min(axis=1), P.max(axis=1), color="#BBBBBB", lw=1, zorder=2)
for (a, t), style in zip(ARMS.items(), (dict(mfc="white", mec="#6B6B6B"), dict(color="#1F6FB4"))):
    ax.plot(P[a], y, "o", ms=5, label=t, zorder=3, **style)
ax.set_xscale("log")
ax.set_xticks([0.5, 0.67, 0.8, 1, 1.25, 1.5], ["0.5", "0.67", "0.8", "1", "1.25", "1.5"])
ax.minorticks_off()
ax.set(xlim=(0.45, 1.8), ylim=(-0.8, len(P) - 0.2), xlabel="Predicted / measured strength where the field is strongest",
       title="Active hours of regions not used in training (grey: within 1.5 times; * extra test hours)")
ax.set_yticks(y, labels)
ax.legend(loc="lower right")
fig.savefig(sys.argv[1], dpi=400, bbox_inches="tight")
