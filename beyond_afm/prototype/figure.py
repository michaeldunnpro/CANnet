"""One figure per domain: recall curves (U-Net + classifier, U-Net alone, best LoG per input) and
four unseen synthetic tiles with the true spots and each method's detections at 0.25 false per tile."""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from proto import domain, log_detect, out_dir, to_native  # noqa: E402

FP = 0.25


def cut(df, m):
    g = df[(df.method == m) & (df.false_per_img <= FP)].sort_values("recall")
    return float(g.cut.iloc[-1]) if len(g) else np.inf


def figure(name, n_show=4, eval_set="clf_val"):
    from evaluate import load_clf, load_net, load_val, predict, unet_points
    import torch
    dom = domain(name)
    O = out_dir(name)
    df = pd.read_csv(O / "synth_eval.csv")
    best = pd.read_csv(O / "synth_eval_best.csv")
    # the LoG variants that win at the 0.25 budget (one per input), drawn as curves
    logs = []
    for _, r in best[best.method.str.startswith("best LoG")].iterrows():
        for c in ("variant@0.25", "variant@0.5", "variant@1.0"):
            if isinstance(r[c], str) and r[c] and r[c] not in logs:
                logs.append(r[c])
    X, base, meta = load_val(O / "synthetic" / eval_set)
    rng = np.random.default_rng(5)
    idx = [i for i in rng.permutation(len(X)) if len(meta[i]["spots"]) >= 2][:n_show]
    net, _ = load_net(O / "unet" / "weights.pt", 0)
    clf, _ = load_clf(O / "clf" / "clf_cnn8.pt")
    with torch.no_grad():
        P = predict(net, X[idx])
    dc = unet_points(X[idx], P, dom.UP, 0.3, clf)
    dc = dc[dc.p_clf >= cut(df, "U-Net + classifier")]
    import re
    from evaluate import NORMS
    lg = logs[0]
    norm, inp, s = re.match(r"LoG(/\w+)? on (\w+), sigma (.*)", lg).groups()
    norm = norm or ""
    lcut = cut(df, lg)

    fig = plt.figure(figsize=(4 * (n_show + 1.3), 4.2))
    ax0 = fig.add_axes([0.04, 0.14, 0.17, 0.72])
    col = {"U-Net + classifier": "#1f6fb4", "U-Net alone": "#7fb2e0"}
    for m, g in df.groupby("method", sort=False):
        if m in col or m in logs:
            g = g.sort_values("false_per_img")
            ax0.plot(g.false_per_img, g.recall, lw=1.8, label=m,
                     color=col.get(m, ["#c2410c", "#f59e0b", "#7c3aed"][logs.index(m) % 3] if m in logs else "k"))
    ax0.set_xlim(0, 1.5)
    ax0.set_ylim(0, 1)
    ax0.axvline(FP, color="0.8", ls="--", lw=0.8)
    ax0.set_xlabel("false detections per tile")
    ax0.set_ylabel("recall")
    ax0.legend(frameon=False, fontsize=7, loc="lower right")
    ax0.spines[["top", "right"]].set_visible(False)
    for j, i in enumerate(idx):
        a = fig.add_axes([0.25 + j * 0.75 / n_show, 0.05, 0.75 / n_show - 0.01, 0.82])
        img = base["raw"][i]
        a.imshow(img, cmap="gray")
        g = np.array([(q["y"], q["x"]) for q in meta[i]["spots"]]).reshape(-1, 2)
        a.scatter(g[:, 1], g[:, 0], s=160, facecolors="none", edgecolors="r", lw=1.0, label="true")
        d = dc[dc.frame == j]
        a.scatter(d.x, d.y, s=60, marker="+", color="#38bdf8", lw=1.4, label="U-Net + clf")
        q = log_detect(base[inp][i], float(s))
        q = q[q[:, 2] / NORMS[norm](base[inp][i], float(s), q) >= lcut]
        a.scatter(q[:, 1], q[:, 0], s=40, marker="x", color="#f59e0b", lw=1.2, label="best LoG")
        a.set_xlim(-0.5, img.shape[1] - 0.5)
        a.set_ylim(img.shape[0] - 0.5, -0.5)
        a.axis("off")
        if j == 0:
            a.legend(frameon=True, fontsize=7, loc="upper left")
    fig.suptitle(f"{name.replace('_', ' ')}: synthetic tiles (red = true spots), each method at {FP} false per tile",
                 fontsize=11)
    fig.savefig(O / f"{name}_prototype.png", dpi=110)
    print(f"Wrote {O / f'{name}_prototype.png'}")
