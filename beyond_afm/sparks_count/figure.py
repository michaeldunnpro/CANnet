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
h = (z["c_net2"].std(), f["c_net2 cut, w=0.5"])
a.plot(*h, "o", color="#c1121f", ms=8)
a.text(h[0] + .03, h[1] + .003, "the count net\n(not beyond chance)", color="#c1121f")
a.set(xlabel="Error of the count (spread of its log)", ylabel="Spark score (F1, held-out movies)", title="What a count is worth")
lim = (-.12, 6)
a, g, x, tk = ax[1], D[D["count"] == "c_net2"], np.array(lim), [0, 3, 10, 30, 100, 300]
a.fill_between(x, x - np.log(1.5), x + np.log(1.5), color="#999", alpha=.2, lw=0)
a.plot(np.log1p(g.n), np.log1p(g.est.clip(0)), "o", color="#c1121f", ms=5, alpha=.8)
a.set(xlim=lim, ylim=lim, xticks=np.log1p(tk), yticks=np.log1p(tk), xticklabels=tk, yticklabels=tk, xlabel="Sparks labelled in the movie",
      ylabel="Sparks the count net estimates", title="The net's counts against the labels")
near = int((abs(z["c_net2"]) <= np.log(1.5)).sum())
a.text(5.85, .15, f"grey: within 1.5 times\n({near} of {len(g)} movies)", ha="right", va="bottom", color="#555")
a = ax[2]
u, v = z["c_own"], z["c_net2"].loc[z["c_own"].index]
a.axhline(0, color="#ccc", lw=1)
a.axvline(0, color="#ccc", lw=1)
a.plot(u, v, "o", color="#0b4f8a", ms=5, alpha=.8)
tk = [.2, .5, 1, 2, 5]
a.set(xticks=np.log(tk), yticks=np.log(tk), xticklabels=[f"{q:g}x" for q in tk], yticklabels=[f"{q:g}x" for q in tk], xlabel="Detector's own count / labelled",
      ylabel="Count net / labelled", title="Net and detector err partly together")
a.text(.03, .97, f"r = {np.corrcoef(u, v)[0, 1]:.2f}", transform=a.transAxes, va="top", color="#555")
fig.savefig(sys.argv[1], dpi=180)
print({n: round(float(np.corrcoef(z["c_own"], q.loc[z["c_own"].index])[0, 1]), 2) for n, q in z.items() if n != "true"})
