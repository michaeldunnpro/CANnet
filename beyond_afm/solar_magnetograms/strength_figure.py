"""Predicted / measured field strength of every held-out hour, before and after a change.

    python beyond_afm/solar_magnetograms/evaluate.py score --arms unet_s0 --raw --tag _raw     # the first pass
    python beyond_afm/solar_magnetograms/evaluate.py score --arms ... unet_cal_s0         # after calibrate.py
    python beyond_afm/solar_magnetograms/strength_figure.py --out strength.png
    python beyond_afm/solar_magnetograms/strength_figure.py --before scores_hour.csv:unet_cal_s0 --arm unet_more_s0 \
        --labels "before" "with more training regions" --out strength_more.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", default="unet_cal_s0")
    p.add_argument("--before", default="scores_hour_raw.csv:unet_s0", help="score file:arm")
    p.add_argument("--scores", default="scores_hour.csv", help="score file of --arm")
    p.add_argument("--labels", nargs=2, default=["first version", "after the fix"])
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
    g = lambda f, arm: pd.read_csv(C.OUT / f).query("arm == @arm").set_index("hour")[["strong_ratio", "strong"]]  # noqa: E731
    old, new = g(*a.before.split(":", 1)), g(a.scores, a.arm)
    P = pd.DataFrame(dict(old=old.strong_ratio, new=new.strong_ratio, strong=new.strong)).sort_values("strong")
    print(P.round(3).to_string())
    y = np.arange(len(P))
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.axvspan(1 / 1.5, 1.5, color="#eef3ee", zorder=0, lw=0)
    ax.axvline(1, color="#6B6B6B", lw=0.8, zorder=1)
    ax.hlines(y, P.old, P.new, color="#c8c8c8", lw=1.2, zorder=2)
    ax.scatter(P.old, y, facecolors="white", edgecolors="#6B6B6B", marker="s", s=28, linewidths=1.1, label=a.labels[0], zorder=3)
    ax.scatter(P.new, y, c="#d95f02", marker="D", s=30, label=a.labels[1], zorder=4, linewidths=0)
    ax.set_xscale("log")
    t = [0.25, 0.5, 1, 2, 4, 8]
    ax.set_xticks(t, [f"{q:g}x" for q in t])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(0.22, 9)
    ax.set_ylim(-0.7, len(P) - 0.3)
    import datetime as dt
    M = [C.meta(h) for h in P.index]
    day = [dt.datetime.fromisoformat(m["date"][:19]) for m in M]
    ax.set_yticks(y, [f"{d.day} {d:%b %Y, %H:%M}{' (Na D)' if m['nad'] else ''}  ({100 * s:.1f}%)" for d, m, s in zip(day, M, P.strong)])
    ax.set_xlabel("Predicted / measured |V| where the prediction is strongest (top 5%)")
    ax.set_title("Field strength on unseen regions (share of the field above 1% in brackets)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, -0.2), ncol=2)
    fig.savefig(a.out, dpi=300)
    if a.helpers:
        ns["check_figure"](fig, a.out, final_width_in=7.2, min_pt=7)


if __name__ == "__main__":
    main()
