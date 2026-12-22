"""The drift of the filter magnetograph's scale, and predicted / measured strength per unseen hour before and after.

    python beyond_afm/solar_magnetograms/scale_figure.py --scores scores_hour_v4.csv --before unet_more_s0 --arm unet_scale_s0 --out scale.png
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", default="scores_hour_v4.csv")
    p.add_argument("--before", default="unet_more_s0")
    p.add_argument("--arm", default="unet_scale_s0")
    p.add_argument("--helpers")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as md
    import matplotlib.pyplot as plt
    ns = {}
    if a.helpers:
        exec(open(a.helpers).read(), ns)
        ns["apply_figure_style"]()
    fig, (l, r) = plt.subplots(1, 2, figsize=(7.2, 4.6), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.75))
    S = json.loads((HERE / "scale.json").read_text())
    d = [dt.datetime.fromisoformat(c[0]) for c in S["curve"]]
    k, s = np.array([c[1:] for c in S["curve"]]).T
    k0 = k[0]
    l.fill_between(d, k0 / k * np.exp(-s), k0 / k * np.exp(s), color="#dcdcdc", lw=0)
    l.plot(d, k0 / k, color="#6B6B6B", lw=1.2, label="fitted drift")
    R = [q for q in S["rasters"] if q["set"] == "Fe6302 -120 mA, shuttered"]
    l.scatter([dt.datetime.fromisoformat(q["t0"][:19]) for q in R], [k0 / q["k"] for q in R], c="#d95f02", s=16, zorder=3, lw=0, label="one map pair")
    l.set_ylim(0, 1.45)
    l.xaxis.set_major_locator(md.MonthLocator(bymonth=[11, 1, 3, 5]))
    l.xaxis.set_major_formatter(md.DateFormatter("%b %Y"))
    l.set_ylabel("Magnetograph signal for the same field\n(first map pair's date = 1)")
    l.set_title("The magnetograph lost sensitivity")
    l.legend(loc="lower left")
    H = pd.read_csv(C.OUT / a.scores)
    g = lambda arm: H[H.arm == arm].set_index("hour").strong_ratio  # noqa: E731
    P = pd.DataFrame(dict(old=g(a.before), new=g(a.arm))).sort_values("new")
    print(P.round(2).to_string())
    y = np.arange(len(P))
    r.axvspan(1 / 1.5, 1.5, color="#eef3ee", zorder=0, lw=0)
    r.axvline(1, color="#6B6B6B", lw=0.8, zorder=1)
    r.hlines(y, P.old, P.new, color="#c8c8c8", lw=1.2, zorder=2)
    r.scatter(P.old, y, facecolors="white", edgecolors="#6B6B6B", marker="s", s=18, linewidths=1, label="before", zorder=3)
    r.scatter(P.new, y, c="#d95f02", marker="D", s=20, label="retrained", zorder=4, lw=0)
    r.set_xscale("log")
    r.set_xticks([0.5, 1, 2], ["0.5x", "1x", "2x"])
    r.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    r.set_xlim(0.38, 2.6)
    r.set_ylim(-0.7, len(P) - 0.3)
    day = [dt.datetime.fromisoformat(C.meta(h)["date"][:19]) for h in P.index]
    r.set_yticks(y, [f"{q.day} {q:%b %Y, %H:%M}" for q in day])
    r.tick_params(axis="y", labelsize=7)
    r.set_xlabel("Predicted / measured strength\n(where the prediction is strongest)")
    r.set_title("Strength on 22 unseen hours")
    r.legend(loc="lower right")
    for q, t in ((l, "a"), (r, "b")):
        if a.helpers:
            ns["panel_letter"](q, t)
    fig.savefig(a.out, dpi=300)
    if a.helpers:
        ns["check_figure"](fig, a.out, final_width_in=7.2, min_pt=7)


if __name__ == "__main__":
    main()
