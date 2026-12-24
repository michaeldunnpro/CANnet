"""A net whose hidden layer is the calcium release (README idea 4).

A small 3D U-Net reads the movie (2 x 2 px binned) and proposes three release movies: sparks, puffs and
waves. A fixed diffusion-and-decay layer (release.py's D and k) turns each into the fluorescence it would
cause. Two demands: the three together must reproduce voxels of the movie that were hidden from the net
(physics, needs no labels), and where the experts drew an event, the matching release must dominate
(labels). --plain is the same net with the diffusion layer taken out: it outputs fluorescence directly.

    python relnet.py train --name phys --fold 0       # folds 0-2 over the 30 training movies
    python relnet.py scores --name phys               # per candidate features -> events/<sid>_<name>.npy
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "sparks_real")]
import release as R  # noqa: E402
from common import ALL, OUT, TRAIN, load, smooth  # noqa: E402

MD = OUT / "relnet"
CROP = (64, 32, 64)
NF = 3


def binned(sid):
    """Signal (unit noise) and expert class per voxel, 2 x 2 px binned; class 4 = undefined."""
    f = MD / f"{sid}_in.npz"
    if not f.exists():
        Z = R.Zc(sid)
        T, H, W = Z.shape
        z = (Z.reshape(T, H // 2, 2, W // 2, 2).sum((2, 4)) / 2).astype(np.float16)
        _, cls, _ = load(sid)
        c = cls.reshape(T, H // 2, 2, W // 2, 2).transpose(0, 1, 3, 2, 4).reshape(T, H // 2, W // 2, 4)
        np.savez(f, z=z, c=np.where((c == 4).any(-1), 4, c.max(-1)).astype(np.uint8))
    d = np.load(f)
    return d["z"], d["c"]


def make_net(plain, w=8):
    import torch
    from torch import nn
    import torch.nn.functional as F
    ph = json.load(open(R.PHYS))

    def block(i, o):
        return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU(),
                             nn.Conv3d(o, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU())

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1, self.e2, self.e3, self.e4 = block(2, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 4 * w)
            self.d3, self.d2, self.d1 = block(8 * w, 2 * w), block(4 * w, w), block(2 * w, w)
            self.out = nn.Conv3d(w, 3, 1)
            nn.init.constant_(self.out.bias, -4.0)
            self.gain = nn.Parameter(torch.ones(3))
            self.thr = nn.Parameter(torch.zeros(3))
            self.plain = plain

        def physics(self, q):
            """(B, 3, T, H, W) release -> fluorescence, padded FFT in space, recursion in time."""
            B, C, T, H, W = q.shape
            py, px = H + 12, W + 20
            wy = (2 * np.pi * torch.fft.fftfreq(py)[:, None]) ** 2
            wx = (2 * np.pi * torch.fft.rfftfreq(px)[None]) ** 2
            a = torch.exp(-ph["k"] - ph["Dy"] / 4 * wy - ph["Dx"] / 4 * wx).float()
            h = torch.exp(-0.5 * (R.S0 / 2) ** 2 * (wy + wx)).float()
            f = torch.fft.rfft2(q.float(), s=(py, px)) * h
            out, cur = [], 0
            for t in range(T):
                cur = f[:, :, t] + a * cur
                out.append(cur)
            return torch.fft.irfft2(torch.stack(out, 2), s=(py, px))[..., :H, :W].clamp(min=0)

        def forward(self, z, vis):
            x1 = self.e1(torch.stack([z * vis / 3, vis], 1))
            x2 = self.e2(F.avg_pool3d(x1, 2))
            x3 = self.e3(F.avg_pool3d(x2, 2))
            x4 = self.e4(F.avg_pool3d(x3, 2))

            def up(a, b):
                return torch.cat([F.interpolate(a, scale_factor=2, mode="nearest"), b], 1)
            q = F.softplus(self.out(self.d1(up(self.d2(up(self.d3(up(x4, x3)), x2)), x1))))
            x = q if self.plain else self.physics(q)
            lg = self.gain.view(1, 3, 1, 1, 1) * torch.log(x + 0.05) + self.thr.view(1, 3, 1, 1, 1)
            return q, x, torch.cat([torch.zeros_like(lg[:, :1]), lg], 1)

    return Net()


def cmd_train(a):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    ids = [s for i, s in enumerate(TRAIN) if i % NF != a.fold]
    D = [binned(s) for s in ids]
    where = [[np.argwhere(c[::2, ::2, ::2] == k) * 2 for _, c in D] for k in (1, 2, 3)]
    cnt = sum(np.bincount(c.ravel(), minlength=5)[:4] for _, c in D).astype(float)
    cw = torch.tensor((cnt.sum() / cnt) ** 0.5, dtype=torch.float32)
    cw = cw / cw[0]
    net = make_net(a.plain)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.2)
    print(a.name, a.fold, sum(p.numel() for p in net.parameters()), "parameters; class weights", cw.tolist(), flush=True)
    t0, log = time.time(), []
    for st in range(a.steps):
        zs, cs = [], []
        for b in range(a.batch):
            k = b % 4  # a quarter each: centred on a spark, a wave, a puff, anywhere
            if k < 3:
                nk = np.array([len(w) for w in where[k]], float) ** 0.5  # movies weighted by the root of their share
                m = rng.choice(len(D), p=nk / nk.sum())
                p = where[k][m][rng.integers(len(where[k][m]))] + rng.integers(-16, 17, 3)
            else:
                m = rng.integers(len(D))
                p = np.array([rng.integers(n) for n in D[m][0].shape])
            z, c = D[m]
            o = [int(np.clip(pp - cc // 2, 0, max(n - cc, 0))) for pp, cc, n in zip(p, CROP, z.shape)]
            sl = tuple(slice(oo, oo + cc) for oo, cc in zip(o, CROP))
            zz, c1 = z[sl].astype(np.float32), c[sl]
            if zz.shape != CROP:
                pd = [(0, cc - n) for cc, n in zip(CROP, zz.shape)]
                zz, c1 = np.pad(zz, pd), np.pad(c1, pd, constant_values=4)
            fy, fx = rng.integers(2) * 2 - 1, rng.integers(2) * 2 - 1
            zs.append(zz[:, ::fy, ::fx].copy())
            cs.append(c1[:, ::fy, ::fx].copy())
        z, c = torch.from_numpy(np.stack(zs)), torch.from_numpy(np.stack(cs)).long()
        vis = (torch.rand_like(z) > 0.2).float()
        q, x, lg = net(z, vis)
        hid = 1 - vis
        hid[:, :6] = 0  # what was released before the crop began is not explained
        rec = (((z - x.sum(1)) ** 2).clamp(max=100) * hid).sum() / hid.sum()
        ce = F.cross_entropy(lg, torch.where(c == 4, -100, c), weight=cw)
        loss = ce + a.rec * rec + a.sparse * q.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        log.append((float(ce), float(rec), float((z ** 2 * hid).sum() / hid.sum())))
        if (st + 1) % 100 == 0:
            m = np.mean(log[-100:], 0)
            print(f"  {st + 1}: class loss {m[0]:.3f}, hidden voxels {m[1]:.3f} (of {m[2]:.3f}) [{(time.time() - t0) / 60:.1f} min]", flush=True)
    torch.save(dict(state=net.state_dict(), plain=a.plain, fold=a.fold, log=log), MD / f"{a.name}_f{a.fold}.pt")


NFEATS = [f"{a}_{c}" for a in ("pmax", "pmean", "ppk", "logx") for c in ("sp", "wv", "pf")] + ["pmean_no", "ring_wv", "ring_sp"]


def score_one(args):
    sid, name = args
    import torch
    from scipy import ndimage
    torch.set_num_threads(1)
    f = R.EV / f"{sid}_{name}.npy"
    if f.exists():
        return sid, "cached"
    t0 = time.time()
    k = TRAIN.index(sid) % NF if sid in TRAIN else 0
    ck = torch.load(MD / f"{name}_f{k}.pt", weights_only=False)
    net = make_net(ck["plain"])
    net.load_state_dict(ck["state"])
    net.eval()
    z, _ = binned(sid)
    T, H, W = z.shape
    P, X = np.zeros((4, T, H, W), np.float16), np.zeros((3, T, H, W), np.float16)
    L, LEAD = 128, 24
    with torch.no_grad():
        for t in range(0, T, L - 2 * LEAD):
            s0 = max(0, min(t, T - L))
            zz = z[s0:s0 + L].astype(np.float32)
            n = len(zz)
            zz = np.pad(zz, ((0, L - n), (0, 0), (0, 0)))
            _, x, lg = net(torch.from_numpy(zz)[None], torch.ones(1, *zz.shape))
            p = torch.softmax(lg, 1)[0].numpy()[:, :n]
            i0 = 0 if s0 == 0 else LEAD
            P[:, s0 + i0:s0 + n], X[:, s0 + i0:s0 + n] = p[:, i0:], x[0].numpy()[:, i0:n]
            if s0 + L >= T:
                break
    S = smooth(R.Zc(sid) + R.OFF)
    lab = R.basins_of(sid, S)
    pk = np.load(R.EV / f"{sid}.npz")["peaks"]
    pkv = S[tuple(pk.T)]
    core = np.where(S >= np.r_[np.inf, 0.5 * pkv].astype(np.float32)[lab], lab, 0)[:, ::2, ::2]
    idx = np.arange(1, len(pk) + 1)
    Ps = [ndimage.gaussian_filter(p.astype(np.float32), (1, 0.7, 0.7)) for p in P]
    b = (pk[:, 0], np.minimum(pk[:, 1] // 2, H - 1), np.minimum(pk[:, 2] // 2, W - 1))
    ring = [ndimage.maximum_filter(Ps[c], (9, 9, 25))[b] for c in (2, 1)]
    out = np.stack([np.nan_to_num(ndimage.maximum(Ps[c], core, idx)) for c in (1, 2, 3)]
                   + [np.nan_to_num(ndimage.mean(Ps[c], core, idx)) for c in (1, 2, 3)]
                   + [Ps[c][b] for c in (1, 2, 3)]
                   + [np.log(np.nan_to_num(ndimage.mean(X[c - 1].astype(np.float32), core, idx)) + 0.05) for c in (1, 2, 3)]
                   + [np.nan_to_num(ndimage.mean(Ps[0], core, idx))] + ring, 1).astype(np.float32)
    np.save(f, out)
    return sid, f"{len(out)} candidates ({time.time() - t0:.0f} s)"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["prep", "train", "scores"])
    p.add_argument("--name", default="phys")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--rec", type=float, default=0.5)
    p.add_argument("--sparse", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--ids", nargs="*")
    a = p.parse_args()
    MD.mkdir(parents=True, exist_ok=True)
    if a.cmd == "prep":
        for s in ALL:
            binned(s)
    elif a.cmd == "train":
        cmd_train(a)
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.jobs) as pool:
            for sid, msg in pool.imap_unordered(score_one, [(s, a.name) for s in a.ids or ALL]):
                print(sid, msg, flush=True)


if __name__ == "__main__":
    main()
