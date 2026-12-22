"""Pixel-map predictors: a U-Net from the G-band triplet to |V| (and the relative polarity).

    python beyond_afm/solar_magnetograms/nets.py --arm unet  --folds 0 1 2 3 4 5
    python beyond_afm/solar_magnetograms/nets.py --arm hybrid --folds 0 ...

Arms:
  unet    G band only: three frames a minute apart, two G px per map px (pixel-unshuffled, so no detail is
          lost), plus two constant planes from the header (mu, and whether the magnetogram line is Na D).
  hybrid  the same plus the spot pipeline's painted map (spot_maps.py; cross-fitted for the training hours).

Output 0 is asinh(|V| / 0.3 %), trained with a Huber loss. Output 1 is the polarity. Brightness cannot say
which pole is which, so its loss is the better of the two global signs of each tile: the net is only asked
which patches share a polarity. Output 2 is the log of the EXPECTED |V| / 0.3 % (quasi-Poisson loss, whose
optimum is the mean). Output 0 aims at the typical value of a pixel, and where the exact place of a flux patch
is uncertain the typical value is weak, so maps made from it add up to too little field. Output 2 does not have
that bias, and is what the strength scale is read from (key "mean" in the saved files).

Fixed schedule, no validation stopping: nothing about the held-out regions is looked at in training.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "unet")]
import common as C  # noqa: E402

TILE = 128
MEAN_W = 0.1
LOG_MAX = 5.0  # cap of the log output: 0.3 % x e^5 = 45 % of I, above any field


def inputs(d, spots=None):
    """-> (n, c, H/2, W/2) float16."""
    g = (d["g"] - 1) * 5
    n, k, H, W = g.shape
    x = g.reshape(n, k, H // 2, 2, W // 2, 2).transpose(0, 1, 3, 5, 2, 4).reshape(n, 4 * k, H // 2, W // 2)
    h = np.ones((n, 2, H // 2, W // 2), np.float32)
    h[:, 0] *= (d["meta"]["mu"] - 0.8) * 3
    h[:, 1] *= d["meta"]["nad"]
    parts = [x, h] + ([C.to_y(spots)[:, None]] if spots is not None else [])
    return np.concatenate(parts, 1).astype(np.float16)


def load_hour(h, arm, o):
    d = C.load(h)
    s = np.load(C.OUT / "spots" / f"outer{o}" / f"{h}.npy").astype(np.float32) if arm == "hybrid" else None
    return inputs(d, s), d


def turn(X, q, torch):
    """Flip columns (q & 1), rows (q & 2), transpose (q & 4); the 2 x 2 sub-pixel channels turn along."""
    n, T1, T2 = len(X), X.shape[2], X.shape[3]
    sub = X[:, :12].reshape(n, 3, 2, 2, T1, T2)
    if q & 1:
        sub, X = sub.flip(3).flip(5), X.flip(3)
    if q & 2:
        sub, X = sub.flip(2).flip(4), X.flip(2)
    if q & 4:
        sub, X = sub.permute(0, 1, 3, 2, 5, 4), X.transpose(2, 3)
        T1, T2 = T2, T1
    return torch.cat([sub.reshape(n, 12, T1, T2), X[:, 12:]], 1).contiguous(memory_format=torch.channels_last)


def turn_map(V, q):
    if q & 1:
        V = V.flip(-1)
    if q & 2:
        V = V.flip(-2)
    return V.transpose(-1, -2) if q & 4 else V


def tta(net, x, torch):
    """Mean over the 4 flips of the |V| output and of the expected |V|; polarity from the unflipped pass."""
    out = mean = 0
    for q in range(4):
        z = net(turn(x, q, torch)).float()
        if q == 0:
            pol = z[:, 1]
        out = out + turn_map(z[:, 0], q)  # a flip undoes itself
        mean = mean + turn_map(z[:, 2].clamp(max=LOG_MAX).exp(), q)
    return out / 4, pol, mean / 4


def run(arm, o, steps, batch, base, seed, threads, tag="", extra=False):
    import torch
    import torch.nn.functional as TF
    from model import UNet
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    F = C.folds()
    tr = [h for j, f in enumerate(F) if j != o for h in f]
    if extra:  # training-only hours, never of a region that this fold holds out
        out_g = {C.meta(h)["group"] for h in F[o]}
        add = [h for h in C.extra_hours() if C.meta(h)["group"] not in out_g]
        print(f"fold {o}: {len(tr)} + {len(add)} extra training hours: {add}", flush=True)
        tr = tr + add
    grp = [C.meta(h)["group"] for h in tr]
    # every region weighs the same, and so do the hours inside it; tiles need 60 % of V coverage
    w = np.array([1 / (len(set(grp)) * grp.count(g)) for g in grp])
    data = []
    for h in tr:
        x, d = load_hour(h, arm, o)
        cum = [np.pad(ok.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0))) for ok in d["ok"]]
        cov = [c[TILE:, TILE:] - c[:-TILE, TILE:] - c[TILE:, :-TILE] + c[:-TILE, :-TILE] for c in cum]
        data.append((x, d["v"].astype(np.float16), d["ok"], [np.argwhere(c > 0.6 * TILE * TILE).astype(np.int16) for c in cov]))
    net = UNet(in_ch=data[0][0].shape[1], out_ch=3, base=base, depth=4, seed=seed).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.15)
    amp = torch.autocast("cpu", dtype=torch.bfloat16)
    t0, run_l = time.time(), []
    for it in range(steps):
        X, V, M = [], [], []
        for i in rng.choice(len(data), batch, p=w):
            x, v, ok, pos = data[i]
            f = rng.integers(len(x))
            if not len(pos[f]):
                f = next(q for q in range(len(x)) if len(pos[q]))
            r, c = pos[f][rng.integers(len(pos[f]))]
            sl = (slice(r, r + TILE), slice(c, c + TILE))
            a, b, m = x[f][(slice(None), *sl)].astype(np.float32), v[f][sl].astype(np.float32), ok[f][sl]
            a[:12] = a[:12] * rng.uniform(0.85, 1.2) + rng.normal(0, 0.05)  # contrast (seeing, focus) and level
            X.append(a), V.append(b), M.append(m)
        X, V, M = (torch.from_numpy(np.stack(q)) for q in (X, V, M))
        X, V, M = X.contiguous(memory_format=torch.channels_last), V.float(), M.float()
        q = int(rng.integers(8))  # flips and quarter turns
        X, V, M = turn(X, q, torch), turn_map(V, q), turn_map(M, q)
        with amp:
            z = net(X)
        z = z.float()
        y = torch.asinh(V.abs() / C.SCALE)
        l_abs = (TF.smooth_l1_loss(z[:, 0], y, reduction="none", beta=0.3) * M).sum() / M.sum()
        wp = M * (V.abs() - 0.4).clamp(0, 1.6) * 10  # polarity only where there is a clear field
        s = torch.sign(V)
        lp = [(wp * TF.softplus(-e * s * z[:, 1])).sum((1, 2)) / (wp.sum((1, 2)) + 50) for e in (1, -1)]
        l_pol = torch.minimum(*lp).mean()
        lm = z[:, 2].clamp(max=LOG_MAX)
        l_mean = ((lm.exp() - V.abs() / C.SCALE * lm) * M).sum() / M.sum()
        loss = l_abs + 0.2 * l_pol + MEAN_W * l_mean
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(), sch.step()
        run_l.append((l_abs.item(), l_pol.item(), l_mean.item()))
        if (it + 1) % 250 == 0:
            m = np.mean(run_l[-250:], 0)
            print(f"{arm} fold {o} step {it + 1}: |V| loss {m[0]:.4f}, polarity {m[1]:.3f}, mean {m[2]:.3f}, {time.time() - t0:.0f} s", flush=True)
    out = C.OUT / f"{arm}{tag}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    net.save(out / f"fold{o}.pt", held_out=F[o], arm=arm)
    for h in F[o]:
        predict(net, h, arm, o, out)
    print(f"{arm} fold {o}: done, held out {F[o]}, {time.time() - t0:.0f} s", flush=True)


def predict(net, h, arm, o, out):
    """Save the net's |V|, polarity and expected |V| for every frame of an hour."""
    import torch
    net.eval()
    x, _ = load_hour(h, arm, o)
    P, S, E = [], [], []
    with torch.no_grad():
        for f in range(len(x)):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                a, s, e = tta(net, torch.from_numpy(x[f:f + 1].astype(np.float32)), torch)
            P.append(a[0].float().numpy()), S.append(torch.tanh(s[0].float() / 2).numpy()), E.append(e[0].float().numpy() * C.SCALE)
    np.savez(out / f"{h}.npz", p=np.maximum(C.from_y(np.stack(P)), 0).astype(np.float16), pol=np.stack(S).astype(np.float16),
             mean=np.stack(E).astype(np.float16))


def predict_extra(arm, o, seed, tag):
    """The extra hours of this fold's held-out regions: no net of the fold has seen them either."""
    import torch
    from model import UNet
    torch.set_num_threads(1)
    out = C.OUT / f"{arm}{tag}_s{seed}"
    net = None
    for h, f in C.extra_tests():
        if f == o:
            net = net or UNet.load(out / f"fold{o}.pt")[0]
            predict(net, h, arm, o, out)
            print(f"{out.name} fold {o}: {h}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=["unet", "hybrid"], default="unet")
    p.add_argument("--folds", type=int, nargs="+", required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--tag", default="", help="added to the output folder name, e.g. _cal")
    p.add_argument("--extra", action="store_true", help="also train on the hours of extra_hours.py")
    p.add_argument("--predict-extra", action="store_true", help="no training: saved nets on the extra hours of their held-out regions")
    a = p.parse_args()
    for o in a.folds:
        if a.predict_extra:
            predict_extra(a.arm, o, a.seed, a.tag)
            continue
        run(a.arm, o, a.steps, a.batch, a.base, a.seed, a.threads, a.tag, a.extra)


if __name__ == "__main__":
    main()
