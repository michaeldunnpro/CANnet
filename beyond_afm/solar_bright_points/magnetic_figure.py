"""Summary figure + table of the magnetogram benchmark (real_benchmark.py, magnetic_rescore.py bench).

    python beyond_afm/solar_bright_points/magnetic_figure.py [--T 10]

Columns: the 1 March 2007 test hour and 2 March 2007 08 UT (NOAA 10944 moat, Fe I 6302 V);
16 November 2006 20 UT (a different sunspot, NOAA 10923, Fe I 6302 V); the held-out right half
of 2007-09-10 13 UT (quiet Sun, Na I D1 V). No net was trained or validated on any of them.
"Best LoG" is, at every count, the best of six LoG variants (sigma 1, 1.5, 2; raw or per-tile
score), chosen on the scored data itself: a generous baseline. Nets with several seeds are averaged.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "prototype"), str(HERE.parent), str(HERE)]
import real_benchmark as RB  # noqa: E402

SHOW = [  # (method in the CSVs, label, colour, style)
    ("random quiet points", "random points", "0.6", ":"),
    ("top-hat brightness", "top-hat brightness", "0.35", "--"),
    ("best LoG", "best LoG (picked on the data)", "k", "--"),
    ("Gaussian paste", "U-Net, Gaussian paste (round 2)", "#b8860b", "-"),
    ("magnetic labels", "U-Net, magnetogram labels", "#1f77b4", "-"),
    ("magnetic labels + plage day", "U-Net, magnetogram labels + 27 Feb", "#17becf", "-."),
    ("LoG + magnetic CNN (plain)", "LoG + magnetogram-taught CNN", "#d62728", "-"),
    ("LoG + magnetic CNN (plain, + plage day)", "LoG + CNN, + 27 Feb", "#7b2d8e", "-."),
]


def gather(d):
    d = Path(d)
    parts = [pd.read_csv(d / "classical.csv")] + [pd.read_csv(f) for f in sorted(d.glob("net_*.csv"))]
    df = pd.concat(parts, ignore_index=True)
    # seeds: "<method> s1" etc. are averaged with "<method>"
    df["method"] = df.method.str.replace(r" s\d+$", "", regex=True)
    df = df.groupby(["method", "k", "T"], as_index=False, sort=False).mean(numeric_only=True)
    log = df[df.method.str.startswith("LoG sigma")]
    best = log.groupby(["k", "T"], as_index=False).agg(n_per_frame=("n_per_frame", "mean"), precision=("precision", "max"),
                                                       recall=("recall", "max"), ref_per_frame=("ref_per_frame", "first"))
    return pd.concat([df, best.assign(method="best LoG")], ignore_index=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, default=10.0)
    p.add_argument("--out", default=str(RB.OUT / "magnetic_summary"))
    a = p.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    days = {"1 Mar 2007 10 UT\nNOAA 10944 moat, Fe I 6302": "",
            "2 Mar 2007 08 UT\nNOAA 10944 moat, Fe I 6302": "_test2",
            "16 Nov 2006 20 UT\nNOAA 10923 moat, Fe I 6302": "_nov16",
            "10 Sep 2007 13 UT, held-out half\nquiet Sun, Na I D1": "_clf"}
    days = {t: gather(str(RB.OUT) + suf) for t, suf in days.items() if Path(str(RB.OUT) + suf, "classical.csv").exists()}
    fig, ax = plt.subplots(2, len(days), figsize=(4.6 * len(days), 8), sharex="col")
    rows = []
    for j, (title, df) in enumerate(days.items()):
        d = df[df["T"] == a.T]
        for m, lab, c, ls in SHOW:
            g = d[d.method == m].sort_values("k")
            if not len(g):
                continue
            lw = 2.2 if ls in ("-", "-.") and c not in ("0.6", "0.35") else 1.3
            ax[0, j].plot(g.k, g.precision, color=c, ls=ls, lw=lw, marker="o", ms=3, label=lab)
            ax[1, j].plot(g.k, g.recall, color=c, ls=ls, lw=lw, marker="o", ms=3, label=lab)
            for _, r in g[g.k.isin([30, 75, 150])].iterrows():
                rows.append(dict(day=title.split("\n")[0], method=lab, k=int(r.k), precision=r.precision, recall=r.recall))
        ax[0, j].set_title(title, fontsize=10)
        if j == 0:
            ax[0, j].set_ylabel(f"precision: share on |V| >= {a.T:g} noise")
            ax[1, j].set_ylabel("recall: share of magnetic bright points found")
        ax[1, j].set_xlabel("detections per frame (scored area)")
        for q in ax[:, j]:
            q.grid(alpha=0.3)
    ax[1, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Hinode G-band bright points scored against the magnetogram (detectors see only G band)", fontsize=11)
    fig.tight_layout()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"magnetic_benchmark_T{a.T:g}.png", dpi=130)
    t = pd.DataFrame(rows).pivot_table(index=["day", "method"], columns="k", values=["precision", "recall"], sort=False)
    t.round(3).to_csv(out / f"magnetic_benchmark_T{a.T:g}.csv")
    pd.set_option("display.width", 200)
    print(t.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
