"""Idea 2 of the crossover: a U-Net that predicts how strong the spot at each pixel is, against the same U-Net asked yes or no.

The magnetogram nets regress asinh(|V| / scale) and never decide what counts as a spot. Here the target is
asinh(strength / 2) * bump, strength = spot peak / pixel noise, and the loss is smooth L1 with the strong places weighted up.
Twins with the same images, steps, optimiser and width (8 channels):

    dusty_plasma  yesno        CenterNet heatmap of EVERY particle with strength >= 3, in the laser sheet or not
                  strength     strength map of every particle
                  (heat8 of archstudy: heatmap of the in-sheet particles only, the older design, trained longer)
    colloids      yesno        heatmap of the in-focus particles (archstudy's heat8, trained again here)
                  strength     strength map of the in-focus particles
                  varied       yesno, with the neighbour frames 1 to 8 frames away in training (idea 6)
    cafm          yesno        half-max regions, BCE + Dice (the repo's U-Net recipe)
                  strength     strength inside the half-max regions

    python beyond_afm/crossover/strength.py data cafm                       # caches in $CROSS_TMP (/dev/shm/crossover)
    python beyond_afm/crossover/strength.py train dusty_plasma --mode strength --seed 0
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "archstudy")]
import common as A  # noqa: E402  (archstudy/common.py: puts prototype/, unet/ and reject/ on the path)
from archstudy import focal_heat_loss, net_from_native  # noqa: E402

TMP = Path(os.environ.get("CROSS_TMP", "/dev/shm/crossover"))
OUT = REPO / "out" / "beyond_afm" / "crossover"
HALF_STRENGTH = 2.0  # asinh(strength / 2)
SEEDS = dict(train=0, val=1, clf_train=2, clf_val=3)  # prototype/run_domain.py adds 100


# ---------------------------------------------------------------- data

def all_particles(split, n):
    """Every particle of the dusty tiles, in the sheet or not: the generator is run again with its own seeds and its spot
    list is recorded. -> per tile an array (y, x, amplitude / noise). Checked against the stored in-sheet spots."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(k, min(250, n - 250 * k), 100 + SEEDS[split]) for k in range((n + 249) // 250)]
    with ProcessPoolExecutor(4) as ex:
        return [q for part in ex.map(_dusty_shard, jobs) for q in part]


def _dusty_shard(job):
    import dusty_plasma.synth as S
    k, n, seed = job
    rng = np.random.default_rng([seed, k])
    real_lattice, real_add = S.lattice, S.add_spot
    rec = {}

    def lattice(r, a):
        rec["P"], rec["amp"] = real_lattice(r, a), []
        return rec["P"]

    def add_spot(img, am, y, x, *a):
        rec["amp"].append((y, x, am))
        return real_add(img, am, y, x, *a)
    S.lattice, S.add_spot = lattice, add_spot
    out = []
    for _ in range(n):
        ex = S.make_one(rng)
        C = np.array(rec["amp"])
        P = rec["P"]
        i0 = np.flatnonzero((C[:, 0] == P[0, 0]) & (C[:, 1] == P[0, 1]))[0]  # centre frame: drawn at the lattice points
        c = C[i0:i0 + len(P)]
        assert np.array_equal(c[:, :2], P)
        out.append(np.c_[P, c[:, 2] / ex["noise"]].astype(np.float32))
    return out


def spots(domain, split):
    """Per tile (y, x native px, strength). dusty_plasma: all particles; colloids: the labelled in-focus ones."""
    meta = json.load(open(A.out_dir(domain) / f"meta_{split}.json"))
    if domain == "colloids":
        return [np.array([(s["y"], s["x"], s["depth"]) for s in m["spots"]], np.float32).reshape(-1, 3) for m in meta]
    f = TMP / f"particles_{split}.npy"
    if not f.exists():
        TMP.mkdir(parents=True, exist_ok=True)
        P = all_particles(split, len(meta))
        for m, p in zip(meta, P):  # every stored in-sheet spot is one of them, with the same strength
            g = np.array([(s["y"], s["x"], s["depth"]) for s in m["spots"]]).reshape(-1, 3)
            d = np.abs(g[:, None] - p[None]).max(2).min(1)
            assert len(d) == 0 or d.max() < 1e-2, d.max()
        np.save(f, np.array(P, dtype=object), allow_pickle=True)
    return list(np.load(f, allow_pickle=True))


def bump_maps(domain, S, G, s=2.0, floor=3.0, strength=True):
    """Gaussian bumps (sigma s net px): height 1, or asinh(strength / 2)."""
    yy, xx = np.mgrid[0:G, 0:G].astype(np.float32)
    T = np.zeros((len(S), G, G), np.float32)
    r = int(4 * s) + 1
    for i, q in enumerate(S):
        for y, x, a in q:
            if a < floor and not strength:
                continue
            cy, cx = net_from_native(domain, y, x)
            y0, y1, x0, x1 = max(0, int(cy) - r), min(G, int(cy) + r + 2), max(0, int(cx) - r), min(G, int(cx) + r + 2)
            if y0 >= y1 or x0 >= x1:
                continue
            g = np.exp(-((yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2) / (2 * s * s))
            T[i, y0:y1, x0:x1] = np.maximum(T[i, y0:y1, x0:x1], g * (np.arcsinh(a / HALF_STRENGTH) if strength else 1))
    return T


def cafm_set(split):
    """(X float16, instances, depth lists) of the AFM shards, cached: reading them takes minutes."""
    f = TMP / f"cafm_{split}.npz"
    if not f.exists():
        import cafm_backport as B
        TMP.mkdir(parents=True, exist_ok=True)
        X, inst, dep = B.load(split)
        np.savez(f, X=X.astype(np.float16), inst=inst, dep=json.dumps([{int(k): float(v) for k, v in d.items()} for d in dep]))
    z = np.load(f)
    return z["X"], z["inst"], [{int(k): v for k, v in d.items()} for d in json.loads(str(z["dep"]))]


def cafm_targets(inst, dep, strength):
    T = np.zeros(inst.shape, np.float32)
    for i, d in enumerate(dep):
        for k, v in d.items():
            T[i][inst[i] == k] = np.arcsinh(v / HALF_STRENGTH) if strength else 1
    return T


# ---------------------------------------------------------------- training

def strength_loss(z, T):
    import torch.nn.functional as F
    w = 1 + 10 * T.clamp(0, 2)  # empty sky is 90 % of the pixels
    return (F.smooth_l1_loss(z, T, reduction="none", beta=0.3) * w).sum() / w.sum()


def cmd_train(a):
    import torch
    from losses import make_loss
    from model import build, save_model
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    strong = a.mode == "strength"
    if a.domain == "cafm":
        X, inst, dep = cafm_set("clf_sweep")
        T = cafm_targets(inst, dep, strong)
        seg = make_loss("bce_dice", pos_weight=2.0)
        lossf = strength_loss if strong else lambda z, t: seg(z[:, None], t[:, None])
        lr = 6e-3
    else:
        if a.mode == "varied":  # idea 6: the yes/no net, taught with neighbour frames at uneven spacing
            from tiles import varied_tiles
            X, S = varied_tiles()
        else:
            X = np.load(A.out_dir(a.domain) / "X_train.npy", mmap_mode="r")
            S = spots(a.domain, "train")
        T = bump_maps(a.domain, S, X.shape[-1], strength=strong)
        lossf = strength_loss if strong else focal_heat_loss
        lr = 3e-3
    X, T = torch.from_numpy(np.nan_to_num(np.clip(np.asarray(X, np.float32), -6e4, 6e4)).astype(np.float16)), torch.from_numpy(T)
    net = build("unet", in_ch=3, out_ch=1, base=8, depth=4, groups=8, seed=a.seed).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = a.epochs * (len(X) // 16)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    g = torch.Generator().manual_seed(a.seed)
    name = f"{a.domain}_{a.mode}_s{a.seed}"
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        tot, perm = 0, torch.randperm(len(X), generator=g)
        for i in range(0, len(X) - 15, 16):
            xb, tb = X[perm[i:i + 16]].float(), T[perm[i:i + 16]]
            for d in (-1, -2):
                if torch.rand(1, generator=g) < 0.5:
                    xb, tb = xb.flip(d), tb.flip(d)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                z = net(xb.contiguous(memory_format=torch.channels_last))
            loss = lossf(z.float()[:, 0], tb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 12.0)
            opt.step()
            sch.step()
            tot += float(loss.detach())
        print(f"{name} epoch {ep + 1}: loss {tot / (len(X) // 16):.4f} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    save_model(net, OUT / f"net_{name}.pt")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["data", "train"])
    p.add_argument("domain", choices=["dusty_plasma", "colloids", "cafm"])
    p.add_argument("--mode", default="strength", choices=["strength", "yesno", "varied"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=10)
    a = p.parse_args(argv)
    if a.cmd == "train":
        return cmd_train(a)
    if a.domain == "cafm":
        for s in ("clf_sweep", "val_sweep"):
            print(s, cafm_set(s)[0].shape, flush=True)
    else:
        for s in ("train", "clf_val"):
            print(s, len(spots(a.domain, s)), flush=True)


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
