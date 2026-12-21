"""LoG proposes, a small CNN taught by the magnetograms decides: the core + classifier cascade
with a classical detector as the core.

    python beyond_afm/solar_bright_points/magnetic_rescore.py build
    python beyond_afm/solar_bright_points/magnetic_rescore.py train [--aug] [--seed 0]
    python beyond_afm/solar_bright_points/magnetic_rescore.py bench [--aug]

Candidates: LoG (sigma 1.5 px) maxima of the G-band frame, the brightest 1500 per frame. Each is a
32 x 32 px crop (about 1.2 x 1.2 Mm) of the three G-band frames t - 1 min, t, t + 1 min. Label from
the Stokes V map (magnetograms.py) within 2 px: |V| >= 6 noise units -> magnetic, < 3 -> not,
in between -> left out (Na I D1; 10 and 5 for the more sensitive Fe I 6302). The CNN is reject/cascade.py's SpotClassifier (3 conv stages,
average + max pooling), width 16.

Splits as in magnetic_sets.py: train = 2007-09-10 12 UT; val = 13 UT left half; in-domain test =
13 UT right half; test = 2007-03-01 10 UT (sunspot moat, Fe I 6302 V), scored by real_benchmark.py.

--plage: also train on 2007-02-27 13 UT (the test's sunspot region two days earlier, Fe I 6302).

--aug: image-quality randomisation for the day-to-day change (contrast x 0.75-1.33, Gaussian blur
0-1 px, extra noise up to 10 % of the quiet-Sun granulation contrast), on top of the flips/rotations.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "prototype"), str(HERE.parent), str(HERE), str(REPO / "reject"), str(REPO / "unet")]
from proto import log_detect  # noqa: E402
import real_benchmark as RB  # noqa: E402
from magnetic_sets import THRESH  # noqa: E402

OUT = REPO / "out" / "beyond_afm" / "solar_real" / "rescore"
H = 16
SIGMA = 1.5
SETS = {"train": ("train", (0.0, 1.0), 1500), "val": ("clf", (0.0, 0.5), 1500),
        "clf_right": ("clf", (0.5, 1.0), 1000), "test": ("test", (0.0, 1.0), 1000),
        "plage": ("plage", (0.0, 1.0), 1000), "test2": ("test2", (0.0, 1.0), 1000),
        "nov16": ("nov16", (0.0, 1.0), 1000), "train11": ("train11", (0.0, 1.0), 1500),
        "quiet2": ("quiet2", (0.0, 1.0), 1500),
        "quiet3": ("quiet3", (0.0, 1.0), 1500)}
from more_hours import registry as _more  # noqa: E402
SETS.update({r: (r, (0.0, 1.0), 1000) for r in _more()})
BENCH_DIR = {"test": RB.OUT, "clf_right": Path(str(RB.OUT) + "_clf"), "test2": Path(str(RB.OUT) + "_test2"),
             "nov16": Path(str(RB.OUT) + "_nov16")}


def candidates(g, mask, top):
    d = log_detect(g, SIGMA)
    d = d[mask[d[:, 0].astype(int), d[:, 1].astype(int)]]
    return d[np.argsort(-d[:, 2])][:top]


def crops_at(stack, pts):
    pad = np.pad(stack, ((0, 0), (H, H), (H, H)), mode="reflect")
    yi, xi = pts[:, 0].astype(int), pts[:, 1].astype(int)
    return np.stack([pad[:, y:y + 2 * H, x:x + 2 * H] for y, x in zip(yi, xi)]) if len(pts) else np.zeros((0, 3, 2 * H, 2 * H))


def collect(name):
    role, xr, top = SETS[name]
    G, k, frames, masks, vmax = RB.load(role, xr)
    v_pos, v_neg = THRESH[role]
    C, Y, F, P = [], [], [], []
    for t in frames:
        d = candidates(G[t], masks[t], top)
        v = vmax[t][d[:, 0].astype(int), d[:, 1].astype(int)]
        C.append(((crops_at(np.stack([G[t - k], G[t], G[t + k]]), d) - 1000) / 100).astype(np.float16))
        Y.append(np.where(v >= v_pos, 1, np.where(v < v_neg, 0, -1)).astype(np.int8))
        F.append(np.full(len(d), t))
        P.append(d)
    out = dict(crops=np.concatenate(C), label=np.concatenate(Y), frame=np.concatenate(F), pts=np.concatenate(P))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{name}.npz", **out)
    lab = out["label"]
    print(f"{name}: {len(lab)} candidates from {len(frames)} frames: {np.mean(lab == 1):.2f} magnetic, "
          f"{np.mean(lab == 0):.2f} not, {np.mean(lab == -1):.2f} uncertain", flush=True)


def cmd_build(a):
    for n in a.only or SETS:
        collect(n)


def _augment(x, g, aug):
    import torch
    import torch.nn.functional as F
    q = int(torch.randint(0, 8, (1,), generator=g))
    x = torch.rot90(x, q % 4, (-2, -1))
    if q >= 4:
        x = x.flip(-1)
    if aug:
        n = x.shape[0]
        s = torch.empty(n, 1, 1, 1).uniform_(0.75, 1.33, generator=g)
        x = x * s
        sig = float(torch.empty(1).uniform_(0.0, 1.0, generator=g))
        if sig > 0.2:
            r = torch.arange(-3, 4, dtype=torch.float32)
            k1 = torch.exp(-0.5 * (r / sig) ** 2)
            k1 = k1 / k1.sum()
            c = x.shape[1]
            x = F.conv2d(F.pad(x, (3, 3, 0, 0), mode="reflect"), k1.view(1, 1, 1, 7).repeat(c, 1, 1, 1), groups=c)
            x = F.conv2d(F.pad(x, (0, 0, 3, 3), mode="reflect"), k1.view(1, 1, 7, 1).repeat(c, 1, 1, 1), groups=c)
        x = x + torch.randn(x.shape, generator=g) * torch.empty(n, 1, 1, 1).uniform_(0, 0.1, generator=g)
    return x


def tag(a):
    return ("aug" if a.aug else "plain") + ("_plage" if a.plage else "") + (f"_s{a.seed}" if a.seed else "")


def cmd_train(a):
    import torch
    from torch import nn
    from cascade import SpotClassifier, roc_auc, save_clf, score
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    g = torch.Generator().manual_seed(a.seed)
    tr, va = dict(np.load(OUT / "train.npz")), np.load(OUT / "val.npz")
    if a.plage:
        pl = np.load(OUT / "plage.npz")
        tr = {k: np.concatenate([tr[k], pl[k]]) for k in ("crops", "label")}
    keep, keepv = tr["label"] >= 0, va["label"] >= 0
    x = torch.from_numpy(tr["crops"][keep].astype(np.float32))
    y = torch.from_numpy(tr["label"][keep].astype(np.float32))
    xv, yv = va["crops"][keepv].astype(np.float32), va["label"][keepv].astype(bool)
    net = SpotClassifier(x.shape[1], a.width)
    pos = float(y.mean())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    batch = 256
    steps = a.epochs * (len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    print(f"{tag(a)}: {sum(p.numel() for p in net.parameters()):,} parameters, {len(x)} train ({pos:.0%} magnetic), "
          f"{len(xv)} val", flush=True)
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x) - batch + 1, batch):
            idx = perm[i:i + batch]
            loss = lossf(net(_augment(x[idx], g, a.aug)), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        print(f"  epoch {ep + 1}: val AUC {roc_auc(score(net, xv), yv):.4f}", flush=True)
    save_clf(net, "cnn", OUT / f"clf_{tag(a)}.pt", sigma=SIGMA, crop=2 * H)


def cmd_bench(a):
    from cascade import load_clf, score
    net = load_clf(OUT / f"clf_{tag(a)}.pt")[0]
    for name in a.roles:
        out = BENCH_DIR[name]
        out.mkdir(parents=True, exist_ok=True)
        role, xr, _ = SETS[name]
        G, k, frames, masks, vmax = RB.load(role, xr)
        refs = {T: RB.reference(G, frames, masks, vmax, T) for T in RB.TS}
        z = np.load(OUT / f"{name}.npz")
        p = score(net, z["crops"].astype(np.float32))
        lab = z["label"]
        from cascade import roc_auc
        auc = roc_auc(p[lab >= 0], lab[lab >= 0] == 1)
        rows = []
        nm0 = "LoG + magnetic CNN (" + ", ".join(["aug" if a.aug else "plain"] + (["+ plage day"] if a.plage else [])) + ")"
        for nm, s in ((nm0, p),):
            dets = {t: np.c_[z["pts"][z["frame"] == t][:, :2], s[z["frame"] == t]] for t in frames}
            r = RB.score(dets, frames, masks, vmax, refs).assign(method=nm + (f" s{a.seed}" if a.seed else ""))
            r.to_csv(out / f"net_rescore_{tag(a)}.csv", index=False)
            rows.append(r)
        d = pd.concat(rows)
        print(f"{name}: candidate AUC {auc:.3f}")
        print(d[d.k.isin([30, 75, 150])].pivot_table(index="T", columns="k", values=["precision", "recall"]).round(3).to_string())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--only", nargs="*")
    for n in ("train", "bench"):
        t = sp.add_parser(n)
        t.add_argument("--aug", action="store_true")
        t.add_argument("--plage", action="store_true", help="also train on the 2007-02-27 sunspot-region hour")
        t.add_argument("--seed", type=int, default=0)
        t.add_argument("--width", type=int, default=16)
        t.add_argument("--epochs", type=int, default=15)
        t.add_argument("--threads", type=int, default=4)
        t.add_argument("--roles", nargs="*", default=["test", "clf_right"], help="bench: sets to score")
    a = p.parse_args(argv)
    return {"build": cmd_build, "train": cmd_train, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
