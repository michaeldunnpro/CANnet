"""One dot per held-out region and predictor: correlation of predicted with measured |V| at 1 arcsec.

    python beyond_afm/solar_magnetograms/scores_figure.py --out scores.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

NAME = {"10944": "NOAA 10944, Feb-Mar 2007", "10923": "NOAA 10923, Nov 2006", "nov30_06": "Region of 30 Nov 2006",
        "dec27_jan01": "Region of 27 Dec 2006", "jan06_09": "Region of 6 Jan 2007", "jan27_feb01": "Region of 1 Feb 2007",
        "2007-01-02": "Quiet, 2 Jan 2007", "2007-01-04": "Quiet, 4 Jan 2007", "2007-02-08": "Quiet, 8 Feb 2007",
        "2007-04-16": "Quiet, 16 Apr 2007", "2007-04-19": "Quiet, 19 Apr 2007", "2007-04-23": "Quiet, 23 Apr 2007",
        "2007-09-10": "Quiet, 10 Sep 2007 (Na D)", "2007-09-30": "Region of 30 Sep 2007 (Na D)",
        "2011-11-30": "Region of 30 Nov 2011 (Na D)"}
ARMS = [("bright", "blurred brightness", "#8a8a8a", "s"), ("spots", "spot pipeline", "#1f77b4", "o"),
        ("hybrid_s0", "U-Net + spot map", "#d95f02", "D"), ("repeat", "second real magnetogram", "#222222", "|")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--col", default="r_1")
    p.add_argument("--helpers")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = {}
    if a.helpers:
        exec(open(a.helpers).read(), ns)
        ns["apply_figure_style"]()
    H = pd.read_csv(C.OUT / "scores_hour.csv")
    G = H.groupby(["arm", "group"])[[a.col, "strong"]].mean().reset_index()
    P = G.pivot(index="group", columns="arm", values=a.col)
    P["strong"] = G[G.arm == "spots"].set_index("group").strong
    P = P.sort_values("strong")
    y = np.arange(len(P))
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.hlines(y, 0, 1, color="#e6e6e6", lw=0.8, zorder=0)
    for arm, lab, col, m in ARMS:
        ax.scatter(P[arm], y, c=col, marker=m, s=70 if m == "|" else 30, label=lab, zorder=3, linewidths=1.6 if m == "|" else 0)
    ax.set_yticks(y, [f"{NAME[str(g)]}  ({100 * s:.1f}%)" for g, s in zip(P.index, P.strong)])
    ax.set_xlim(-0.02, 1.03)
    ax.set_xlabel("Correlation with the measured |V|, 1 arcsec resolution, outside sunspots")
    ax.set_title("Held-out regions (share of the field with |V| above 1% in brackets)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.3, -0.3), ncol=4, columnspacing=1.2, handletextpad=0.3)
    fig.savefig(a.out, dpi=300)
    if a.helpers:
        ns["check_figure"](fig, a.out, final_width_in=7.2, min_pt=7)


if __name__ == "__main__":
    main()
