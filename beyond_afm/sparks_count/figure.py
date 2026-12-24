"""Figure of the count study: how good a count has to be, and how good the counts are.  python figure.py OUT.png"""
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import counts as ct  # noqa: E402

C = pd.read_csv(ct.DIR / "curve.csv")
D = pd.read_csv(ct.DIR / "counts.csv", dtype={"sid": str})
S = pd.read_csv(ct.DIR / "scores.csv", dtype={"sid": str})
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(13, 4.3), constrained_layout=True)
z = {n: np.log((g.set_index("sid").est.clip(0) + 1) / (g.set_index("sid").n + 1)) for n, g in D.groupby("count")}
f = {m: ct.lb.f1(g[list(ct.cv43.KEYS)].to_numpy(float).sum(0)) for m, g in S.groupby("method")}
a = ax[0]
a.plot(C.spread, C.blend_f1, color="#0b4f8a", lw=2)
a.fill_between(C.spread, f["c_own cut"] + C.blend_lo, f["c_own cut"] + C.blend_hi, color="#0b4f8a", alpha=.15, lw=0)
a.axhline(f["c_own cut"], color="#777", lw=1, ls="--")
a.text(1.0, f["c_own cut"] - .002, "no count", ha="right", va="top", color="#555")
a.text(.30, .619, "simulated count, errors\nunrelated to the detector's", color="#0b4f8a")
a.plot(z["c_mix"].std(), f["c_mix cut"], "o", color="#c1121f", ms=8)
a.annotate("the count nets", (z["c_mix"].std(), f["c_mix cut"]), (.12, .582), color="#c1121f", arrowprops=dict(arrowstyle="-", color="#c1121f"))
a.set(xlabel="Error of the count (spread of its log)", ylabel="Spark score (F1, held-out movies)", title="What a count is worth")
lim = (-.12, 6)
for a, nm, col, t in ((ax[1], "c_mix", "#c1121f", "Count from the nets against the labels"),):
    g = D[D["count"] == nm]
    x = np.array(lim)
    a.fill_between(x, x - np.log(1.5), x + np.log(1.5), color="#999", alpha=.2, lw=0)
    a.plot(np.log1p(g.n), np.log1p(g.est.clip(0)), "o", color=col, ms=5, alpha=.8)
    tk = [0, 3, 10, 30, 100, 300]
    a.set(xlim=lim, ylim=lim, xticks=np.log1p(tk), yticks=np.log1p(tk), xticklabels=tk, yticklabels=tk, xlabel="Sparks labelled in the movie",
          ylabel="Sparks estimated", title=t)
    a.text(5.9, 4.9, "within 1.5 times", ha="right", va="top", color="#555", rotation=0)
a = ax[2]
u, v = z["c_own"], z["c_net"].loc[z["c_own"].index]
a.axhline(0, color="#ccc", lw=1)
a.axvline(0, color="#ccc", lw=1)
a.plot(u, v, "o", color="#0b4f8a", ms=5, alpha=.8)
tk = [.2, .5, 1, 2, 5]
a.set(xticks=np.log(tk), yticks=np.log(tk), xticklabels=[f"{q:g}x" for q in tk], yticklabels=[f"{q:g}x" for q in tk], xlabel="Detector's own count / labelled",
      ylabel="Count net (raw movie only) / labelled", title=f"Both are wrong on the same movies (r = {np.corrcoef(u, v)[0, 1]:.2f})")
fig.savefig(sys.argv[1], dpi=180)
print({n: round(float(np.corrcoef(z["c_own"], q.loc[z["c_own"].index])[0, 1]), 2) for n, q in z.items() if n != "true"})
