"""The U-Net of nets.py plus one strength factor per frame, read from the whole G-band frame.

The U-Net normalizes its features (GroupNorm) inside the tile it sees, so how strong the contrast of the scene is gets lost,
and it sees 14 arcsec at a time. Here a small second network without any normalization looks at tiles spread over the frame,
averages what it finds, and gives ONE number g: the |V| map is multiplied by exp(g). A second loss asks that the summed
strength of a tile's strongest 5 % is right.

    --arm region   the factor comes from 6 tiles anywhere in the frame (training), from the whole frame (prediction)
    --arm calcium  no factor; the U-Net also gets the Ca II H image of calcium.py (hours without one: an empty channel)
    --arm calmean  as calcium, plus the mean of up to five Ca II H images within 3 minutes (calcium.py more, average)
    --arm blue     as calcium, plus the blue continuum of blue.py where there is one
    --arm local    the twin: same network, same losses, but the factor comes from the tile itself

    python beyond_afm/solar_magnetograms/region_net.py train --arm region --folds 0 1 2 3 4 5 --seed 0
    python beyond_afm/solar_magnetograms/region_net.py tiled --tag _scale --folds 0 1 2 3 4 5 --seed 0    # nets.py's nets, same tiled prediction

All predict in overlapping tiles of the training size: GroupNorm over a whole frame is not what the nets were trained with.
Output: out/beyond_afm/solar_magnetograms/{region,local,calcium,calmean}_s<seed>/, and unet_scale_tiled_s<seed>/ for `tiled`.
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as TF
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "unet")]
import common as C  # noqa: E402
from model import UNet  # noqa: E402
from nets import LOG_MAX, MEAN_W, TILE, load_hour, turn, turn_map  # noqa: E402

VIEW = 6          # tiles per frame that the factor is read from in training
CAP = 0.8         # factors of 0.45 to 2.2, a bit more than the hours are off by
PULL = 0.05       # pulls the log factor to 0, or it runs to the cap while the map makes up for it
STRENGTH_W = 0.1  # weight of the summed-strength loss
JITTER = 0.05     # contrast changes shared by all tiles of a frame; nets.py uses 0.85 to 1.2, which would hide the scene's contrast
CALCIUM = ("calcium", "calmean", "blue")
MAX_APART = 330.0  # s


class RegionNet(nn.Module):
    def __init__(self, in_ch, base, seed):
        super().__init__()
        self.config = dict(in_ch=in_ch, base=base, seed=seed)
        self.unet = UNet(in_ch=in_ch, out_ch=3, base=base, depth=4, seed=seed)
        self.look = nn.Sequential(nn.Conv2d(in_ch, 24, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.ReLU(),
                                  nn.Conv2d(48, 48, 3, padding=1), nn.ReLU())
        self.even = nn.BatchNorm1d(96, momentum=0.02)  # over FRAMES, so differences between frames survive
        self.gain = nn.Sequential(nn.Linear(96, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.gain[2].weight), nn.init.zeros_(self.gain[2].bias)

    def pooled(self, x):
        f = self.look(x).float()
        return torch.cat([f.mean((2, 3)), (f ** 2).mean((2, 3))], 1)

    def factor(self, s):
        """s: (n, 96), pooled over the whole view -> log factor, at most exp(CAP) either way."""
        a, b = s.chunk(2, 1)
        g = self.gain(self.even(torch.log(torch.cat([a, (b + 1e-6).sqrt()], 1) + 0.01)))[:, 0]
        return CAP * torch.tanh(g / CAP)


def blue(h):
    """(n, 2, H, W): contrast of the blue continuum in the unit of the G band channels, and where there is one; None without any (blue.py)."""
    f = HERE.parent / "data" / "blue" / f"{h}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    if not z["ok"].any():
        return None
    return np.stack([np.where(z["ok"], (z["blue"].astype(np.float32) - 1) * 5, 0), z["ok"]], 1).astype(np.float16)


def blue_tests():
    """[(hour, fold)] of the training-only hours with a blue continuum, each region held out by one fold: with train --hold-blue
    their nets never see it. More regions to compare on than the SP test has."""
    fold = {C.meta(h)["group"]: o for o, f in enumerate(C.folds()) for h in f}
    hs = [h for h in C.extra_hours() if blue(h) is not None]
    new = sorted({C.meta(h)["group"] for h in hs} - set(fold))
    fold.update({g: i % C.N_FOLDS for i, g in enumerate(new)})
    return [(h, fold[C.meta(h)["group"]]) for h in hs]


def frames(h, o, arm):
    """load_hour; for `calcium` two more channels: log of the Ca II H brightness, and where there is one."""
    x, d = load_hour(h, "unet", o)
    if arm not in CALCIUM:
        return x, d
    c, k = np.zeros((2, len(x), 1, *x.shape[2:]), np.float16)
    f = HERE.parent / "data" / "calcium" / f"{h}.npz"
    if f.exists():
        z = np.load(f)
        k[:, 0] = z["ok"]
        c[:, 0] = np.where(z["ok"], 2 * np.log(np.clip(z["ca"].astype(np.float32), 0.2, 10)), 0)
    if arm == "calcium":
        return np.concatenate([x, c, k], 1), d
    if arm == "blue":
        b = blue(h)
        return np.concatenate([x, c, k, np.zeros((len(x), 2, *x.shape[2:]), np.float16) if b is None else b], 1), d
    m = c.copy()  # one image only: that one
    f = f.with_name(f"{h}_mean.npz")
    if f.exists():
        z = np.load(f)
        m[:, 0] = np.where(z["ok"], 2 * np.log(np.clip(z["ca"].astype(np.float32), 0.2, 10)), 0)
    return np.concatenate([x, c, k, m], 1), d


def frames_shared(h, o, arm):
    """`frames`, with the network's input kept in a file that all trainings map into memory: with 80 hours, four at a time would not fit otherwise."""
    if arm not in CALCIUM:
        return frames(h, o, arm)
    f = HERE.parent / "data" / "net_inputs" / arm / f"{h}.npy"
    src = [C.PAIRS / f"{h}.npz", HERE.parent / "data" / "calcium" / f"{h}.npz", HERE.parent / "data" / "calcium" / f"{h}_mean.npz"]
    if not f.exists() or any(q.exists() and q.stat().st_mtime > f.stat().st_mtime for q in src):
        f.parent.mkdir(parents=True, exist_ok=True)
        t = f.with_name(f"{h}.{os.getpid()}.tmp")
        with open(t, "wb") as q:
            np.save(q, np.ascontiguousarray(frames(h, o, arm)[0]))
        t.replace(f)
    d = C.load(h)
    d.pop("g")
    return np.load(f, mmap_mode="r"), d


def scaled(z, g):
    return torch.asinh(torch.sinh(z.clamp(-1, 7)) * torch.exp(g)[:, None, None])


def times(h):
    """Seconds of each frame's G image."""
    from calcium import g_frames, stamp
    return np.array([stamp(f.name).timestamp() for f in g_frames(h)])


def spread_out(q, x, f, t, sl, rng):
    """Swap the two neighbouring images in a tile's channels for others of the hour, up to MAX_APART from the middle one."""
    for side, ch in ((-1, slice(0, 4)), (1, slice(8, 12))):
        gap = (t - t[f]) * side
        at = np.flatnonzero((gap > 0) & (gap <= MAX_APART))
        if len(at):
            q[ch] = x[rng.choice(at)][(slice(4, 8), *sl)]


def has_tile(h):
    """Whether any place of the hour's frames has a measured field under more than 60 % of a tile."""
    from scipy import ndimage
    with np.load(C.PAIRS / f"{h}.npz") as z:
        ok = z["ok"]
    q = TILE // 2
    return any((ndimage.uniform_filter(k.astype(np.float32), TILE, mode="constant")[q:-q, q:-q] > 0.61).any() for k in ok)


def train(a, o):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    F = C.folds()
    out_g = {C.meta(h)["group"] for h in F[o]} | ({C.meta(h)["group"] for h, f in blue_tests() if f == o} if a.hold_blue else set())
    tr = [h for j, f in enumerate(F) if j != o for h in f] + [h for h in C.extra_hours() if C.meta(h)["group"] not in out_g]
    tr = [h for h in tr if has_tile(h)]
    grp = [C.meta(h)["group"] for h in tr]
    w = np.array([1 / (len(set(grp)) * grp.count(g)) for g in grp])
    data, more = [], []
    rng_blue = np.random.default_rng(a.seed + 1000)  # its own, so that `calcium` and `blue` see the same tiles in the same order
    for h in tr:
        x, d = frames_shared(h, o, "calcium" if a.arm == "blue" else a.arm)
        more.append(blue(h) if a.arm == "blue" else None)
        cum = [np.pad(ok.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0))) for ok in d["ok"]]
        cov = [c[TILE:, TILE:] - c[:-TILE, TILE:] - c[TILE:, :-TILE] + c[:-TILE, :-TILE] for c in cum]
        data.append((x, d["v"].astype(np.float16), d["ok"], [np.argwhere(c > 0.6 * TILE * TILE).astype(np.int16) for c in cov], d["spot"], times(h) if a.spread else None))
    net = RegionNet(data[0][0].shape[1] + 2 * (a.arm == "blue"), a.base, a.seed).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW([dict(params=net.unet.parameters()), dict(params=[q for m in (net.look, net.even, net.gain) for q in m.parameters()])], 1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-3, 2e-3 * a.look_lr], total_steps=a.steps, pct_start=0.15)
    t0, log = time.time(), []
    n_view = VIEW if a.arm == "region" else 0
    for it in range(a.steps):
        X, V, M, S, Y = [], [], [], [], []
        for i in rng.choice(len(data), a.batch, p=w):
            x, v, ok, pos, spot, t = data[i]
            f = rng.integers(len(x))
            if not len(pos[f]):
                f = next(q for q in range(len(x)) if len(pos[q]))
            r, c = pos[f][rng.integers(len(pos[f]))]
            k = rng.uniform(1 - JITTER, 1 + JITTER)
            apart = a.spread and rng.random() < a.spread
            blind = a.arm in CALCIUM and rng.random() < 0.15  # must also work without Ca II H
            no_blue = more[i] is None or rng_blue.random() < 0.15  # and without the blue continuum

            def cut(r, c):
                q = x[f][:, r:r + TILE, c:c + TILE].astype(np.float32)
                if apart:
                    spread_out(q, x, f, t, (slice(r, r + TILE), slice(c, c + TILE)), rng)
                q[:12] *= k
                if blind:
                    q[14:] = 0
                if a.arm == "blue":
                    b = np.zeros((2, TILE, TILE), np.float32) if no_blue else more[i][f][:, r:r + TILE, c:c + TILE].astype(np.float32)
                    b[0] *= k
                    q = np.concatenate([q, b])
                return q
            sl = (slice(r, r + TILE), slice(c, c + TILE))
            X.append(cut(r, c)), V.append(v[f][sl].astype(np.float32)), M.append(ok[f][sl]), S.append(~spot[sl])
            Y += [cut(rng.integers(x.shape[2] - TILE + 1), rng.integers(x.shape[3] - TILE + 1)) for _ in range(n_view)]
        X, V, M, S = (torch.from_numpy(np.stack(q)) for q in (X, V, M, S))
        q = int(rng.integers(8))
        X, V, M, S = turn(X.contiguous(memory_format=torch.channels_last), q, torch), turn_map(V, q).float(), turn_map(M, q).float(), turn_map(S, q).float()
        Y = turn(torch.from_numpy(np.stack(Y)), q, torch) if n_view else X
        with torch.autocast("cpu", dtype=torch.bfloat16):
            z, s = net.unet(X), net.pooled(Y) if a.arm in ("region", "local") else torch.zeros(len(X), 96)
        z = z.float()
        g = net.factor(s.view(a.batch, -1, 96).mean(1)) * (a.arm in ("region", "local"))
        y = torch.asinh(V.abs() / C.SCALE)
        p = scaled(z[:, 0], g)
        l_abs = (TF.smooth_l1_loss(p, y, reduction="none", beta=0.3) * M).sum() / M.sum()
        # summed strength of each tile's strongest predicted 5 %, outside spots
        m = M * S
        P = torch.sinh(p.clamp(0, 7)) * m
        top = (P >= torch.quantile(P.detach().flatten(1), 0.95, dim=1)[:, None, None]) * m
        area = top.sum((1, 2))
        meas = (V.abs() / C.SCALE * top).sum((1, 2)) / (area + 1)
        use = ((area > 200) & (meas > 1.5)).float()  # 0.45 % of intensity
        lr = torch.log(((P * top).sum((1, 2)) / (area + 1) + 0.1) / (meas + 0.1))
        l_str = (TF.smooth_l1_loss(lr, torch.zeros_like(lr), reduction="none", beta=0.2) * use).sum() / (use.sum() + 1)
        wp = M * (V.abs() - 0.4).clamp(0, 1.6) * 10
        sg = torch.sign(V)
        l_pol = torch.minimum(*[(wp * TF.softplus(-e * sg * z[:, 1])).sum((1, 2)) / (wp.sum((1, 2)) + 50) for e in (1, -1)]).mean()
        lm = z[:, 2].clamp(max=LOG_MAX)
        l_mean = ((lm.exp() - V.abs() / C.SCALE * lm) * M).sum() / M.sum()
        loss = l_abs + 0.2 * l_pol + MEAN_W * l_mean + a.strength_w * l_str + PULL * (g ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(), sch.step()
        log.append((l_abs.item(), l_str.item(), g.detach().std().item(), g.detach().mean().item()))
        if (it + 1) % a.every == 0:
            q = np.mean(log[-a.every:], 0)
            print(f"{a.arm} fold {o} step {it + 1}: |V| loss {q[0]:.4f}, strength {q[1]:.3f}, log factor {q[3]:.2f} +- {q[2]:.2f}, {time.time() - t0:.0f} s", flush=True)
    if a.trial:
        return
    out = C.OUT / f"{a.arm}{a.tag}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(config=net.config, state_dict=net.state_dict(), held_out=F[o], arm=a.arm), out / f"fold{o}.pt")
    also = blue_tests() if a.hold_blue else []
    for h in dict.fromkeys(F[o] + [h for h, f in C.extra_tests() + also if f == o]):
        predict(net, h, o, out, a.arm)
    print(f"{a.arm} fold {o}: done, held out {F[o]}, {time.time() - t0:.0f} s", flush=True)


def blended(net, X, arm):
    """One frame (1, c, H, W) in overlapping tiles of the training size -> asinh(|V| / SCALE), polarity score, log factor.
    For `region` one factor per frame, else one per tile (or none)."""
    H, W = X.shape[2:]
    b = np.hanning(TILE + 2)[1:-1] + 1e-3
    b = torch.from_numpy(np.outer(b, b).astype(np.float32))
    at = [(r, c) for r in sorted({*range(0, H - TILE + 1, TILE // 2), H - TILE}) for c in sorted({*range(0, W - TILE + 1, TILE // 2), W - TILE})]
    A, B, D = torch.zeros(H, W), torch.zeros(H, W), torch.zeros(H, W)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        g = net.factor(net.pooled(X)) if arm == "region" else None
        for k in range(0, len(at), 12):
            T = torch.cat([X[:, :, r:r + TILE, c:c + TILE] for r, c in at[k:k + 12]]).contiguous(memory_format=torch.channels_last)
            z = (net if arm == "plain" else net.unet)(T).float()
            if arm == "local":
                g = net.factor(net.pooled(T))
            p = z[:, 0] if g is None else scaled(z[:, 0], g.expand(len(T)))
            for (r, c), q, s in zip(at[k:k + 12], p, z[:, 1]):
                A[r:r + TILE, c:c + TILE] += q * b
                D[r:r + TILE, c:c + TILE] += s * b
                B[r:r + TILE, c:c + TILE] += b
    return (A / B).numpy(), (D / B).numpy(), 0.0 if g is None else float(g.mean())


def predict(net, h, o, out, arm):
    net.eval()
    x, _ = frames(h, o, arm)
    P, S, G = zip(*(blended(net, torch.from_numpy(x[f:f + 1].astype(np.float32)), arm) for f in range(len(x))))
    np.savez(out / f"{h}.npz", p=np.maximum(C.from_y(np.stack(P)), 0).astype(np.float16), pol=np.tanh(np.stack(S) / 2).astype(np.float16), log_factor=np.array(G, np.float32))


def tiled(a, o):
    """The nets of nets.py, unchanged, predicting in tiles."""
    torch.set_num_threads(1)
    net = UNet.load(C.OUT / f"unet{a.tag}_s{a.seed}" / f"fold{o}.pt")[0]
    out = C.OUT / f"unet{a.tag}_tiled_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    for h in C.folds()[o] + [h for h, f in C.extra_tests() if f == o]:
        predict(net, h, o, out, "plain")
    print(f"tiled fold {o} done", flush=True)


def saved(a, o):
    ck = torch.load(C.OUT / f"{a.arm}{a.tag}_s{a.seed}" / f"fold{o}.pt", weights_only=False)
    net = RegionNet(**ck["config"])
    net.load_state_dict(ck["state_dict"])
    return net


def sp_test(a, o):
    """Saved nets on the hours tested against SP maps: each hour by the fold that never saw its region."""
    torch.set_num_threads(1)
    out = C.OUT / f"{a.arm}{a.tag}_s{a.seed}"
    net = saved(a, o)
    for h in [h for h, f in C.sp_tests() if f == o]:
        if not (out / f"{h}.npz").exists():
            predict(net, h, o, out, a.arm)
    print(f"{out.name} fold {o}: SP test hours done", flush=True)


def sp_all(a):
    """Regions that no fold saw: the mean of all six folds' nets (as one would use them on a new image)."""
    torch.set_num_threads(1)
    old = {C.meta(h)["group"] for f in C.folds() for h in f}
    out = C.OUT / f"{a.arm}{a.tag}_x6_s{a.seed}"
    out.mkdir(exist_ok=True)
    nets = [saved(a, o) for o in range(C.N_FOLDS)]
    for h in [h for h, _ in C.sp_tests() if C.meta(h)["group"] not in old]:
        with tempfile.TemporaryDirectory() as t:
            Z = []
            for o, net in enumerate(nets):
                predict(net, h, o, Path(t), a.arm)
                with np.load(Path(t) / f"{h}.npz") as z:
                    Z.append((C.to_y(z["p"].astype(np.float32)), z["pol"].astype(np.float32)))
        np.savez(out / f"{h}.npz", p=C.from_y(np.mean([z[0] for z in Z], 0)).astype(np.float16), pol=np.mean([z[1] for z in Z], 0).astype(np.float16))
    print(f"{out.name}: done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["train", "tiled", "sp-test", "sp-all"])
    p.add_argument("--arm", choices=["region", "local", "none", *CALCIUM], default="region")
    p.add_argument("--folds", type=int, nargs="+", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--every", type=int, default=250)
    p.add_argument("--tag", default="")
    p.add_argument("--hold-blue", action="store_true", help="also hold out the regions of the hours with a blue continuum (blue_tests)")
    p.add_argument("--strength-w", type=float, default=STRENGTH_W)
    p.add_argument("--look-lr", type=float, default=1.0, help="learning rate of the factor branch, relative")
    p.add_argument("--spread", type=float, default=0.0, help="share of tiles whose neighbouring images are taken further away in time")
    p.add_argument("--trial", action="store_true", help="stop after training, save nothing")
    a = p.parse_args()
    if a.cmd == "sp-all":
        return sp_all(a)
    for o in a.folds:
        {"train": train, "tiled": tiled, "sp-test": sp_test}[a.cmd](a, o)


if __name__ == "__main__":
    main()
