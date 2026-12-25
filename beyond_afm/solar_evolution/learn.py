"""A small network after the physics: it sees the days of the week as physics.py brought them to one moment, and learns from SDO's magnetograms where to believe which day, and what comes and goes.

It starts as the physics alone (its last layer is zero) and can only correct that. It has no image, does not know the solar cycle, and treats plus and minus alike: every example is also shown with all
signs turned, or north and south. Any number of days, any gaps: all days go through the same first layers and are then weighed against each other place by place.

    python beyond_afm/solar_evolution/learn.py pack            days with a magnetogram and the maps around them, carried to each (in /dev/shm)
    python beyond_afm/solar_evolution/learn.py teach SEED      -> data/solar_evolution/net/sSEED.pt
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch import nn

import evolve as V
import maps as E
import physics as P

PACK, NETS = "/dev/shm/evolution", E.HERE / "net"
TILE, TOP = 128, 1500


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GELU(), nn.Conv2d(b, b, 3, padding=1))
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x):
        return nn.functional.gelu(self.skip(x) + self.f(x))


class Follow(nn.Module):
    def __init__(self, c=24, heads=4, w=(40, 56, 72)):
        super().__init__()
        self.c, self.h = c, heads
        self.day = nn.Sequential(nn.Conv2d(5, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, c, 3, padding=1), nn.GELU())
        self.weigh = nn.Conv2d(c, heads, 1)
        self.a, self.b, self.m = Block(2 * c + 2 * heads + 3, w[0]), Block(w[0], w[1]), Block(w[1], w[2])
        self.u, self.v = Block(w[2] + w[1], w[1]), Block(w[1] + w[0], w[0])
        self.out = nn.Conv2d(w[0], 2, 1)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, x, seen, base):
        """x: batch, days, 5 (odds, log strength, cosine of view, days later, days away), rows, columns, the day itself first; seen: batch, days, rows, columns; base: the physics' answer"""
        p = nn.functional.avg_pool2d  # all layers at half the maps' resolution: what is corrected is smooth, the fine grain is that of the physics' answer
        x, seen, b0 = p(x.flatten(0, 1), 2).unflatten(0, x.shape[:2]), p(seen, 2), p(base, 2)
        B, N, _, H, L = x.shape
        f = self.day(x.flatten(0, 1))
        w = torch.softmax(self.weigh(f).view(B, N, self.h, H, L) - 1e3 * (1 - seen[:, :, None]), 1)
        f = f.view(B, N, self.c, H, L)
        q = (f.view(B, N, self.h, self.c // self.h, H, L) * w[:, :, :, None]).sum(1).flatten(1, 2)
        e = torch.einsum("bnhij,bncij->bhcij", w, x[:, :, :2]).flatten(1, 2)
        a = self.a(torch.cat([q, e, f[:, 0], b0, x[:, 0, 2:3]], 1))
        b = self.b(p(a, 2))
        m = self.m(p(b, 2))
        up = lambda z: nn.functional.interpolate(z, scale_factor=2, mode="bilinear", align_corners=False)  # noqa: E731
        return base + up(self.out(self.v(torch.cat([up(self.u(torch.cat([up(m), b], 1))), a], 1))))


def inputs(d, O, S, U):
    """Per day: log odds, log of upright strength, cosine of view, days later and days away"""
    one = np.ones_like(U)
    return np.stack([O / 2, np.log((S + 10) / 100), U, one * d[:, None, None] / 6, one * np.abs(d)[:, None, None] / 6], 1).astype(np.float32)


def loss(p, y, on):
    a = y.abs()
    w = a.clamp(max=500) * (a > 30)
    sign = (w * nn.functional.binary_cross_entropy_with_logits(p[:, 0], (y > 0).float(), reduction="none")).sum() / w.sum().clamp(min=1)
    s, l = a.clamp(max=TOP) / 100, p[:, 1].clamp(-6, 4)  # Poisson: the mean strength comes out right  # noqa: E741
    return sign, ((l.exp() - s * l) * on).sum() / on.sum()


WINDOWS = ((3, 3, 0), (6, 0, 0), (6, 0, 1), (6, 0, 2), (6, 0, 3), (3, 3, 1))  # days before, after, and how many days up to the moment have no map
OFTEN = (.35, .3, .12, .08, .05, .1)


def pack(day):
    """All maps from 9 days before a day with a magnetogram to 3 after it, carried to it, small enough for memory"""
    import truth as T
    f = f"{PACK}/{day}.npz"
    d, O, S, U = V.week(T.time(day), 9, 3)
    a = np.minimum(np.abs(v := T.field(day)), 500) * (np.abs(v) > 30) * (P.R < .92)
    c = np.cumsum(ndimage.uniform_filter(a, 41)[::4, ::4].ravel() ** .5).astype(np.float32)  # where tiles are drawn
    np.savez(f, d=d, O=np.round(O * 30).astype(np.int8), S=np.round(np.log(np.maximum(S, 0) + 10) * 40 - 80).clip(0, 255).astype(np.uint8), U=np.round(U * 250).astype(np.uint8), v=v.astype(np.float16), c=c)
    return day, len(d)


def unpack(day):
    z = np.load(f"{PACK}/{day}.npz")
    return {k: z[k] for k in z.files}


def draw(rng, z):
    """A tile of a day with a random choice of the days around it; z: pack of that day"""
    d = z["d"]
    before, after, lead = WINDOWS[rng.choice(len(WINDOWS), p=OFTEN)]
    ok = lambda x: -before - lead - .6 < x < after + .6 and not -lead + .5 < x < (lead - .5 if after else 9)  # noqa: E731
    k = [i for i in range(1, len(d)) if ok(d[i]) and rng.random() > .15]
    own = not lead
    i, j = divmod(int(np.searchsorted(z["c"], rng.random() * z["c"][-1])), 103)
    i, j = (int(np.clip(4 * u + rng.integers(-24, 25) - TILE // 2, 0, 410 - TILE)) for u in (i, j))
    t = np.s_[i:i + TILE, j:j + TILE]
    O, S, U = (np.stack([z[n][(q, *t)] for q in [0, *k]]).astype(np.float32) for n in "OSU")
    O, S, U, d = O / 30, np.exp((S + 80) / 40) - 10, U / 250, d[[0, *k]]
    if not own:
        O[0], S[0], U[0], d[0] = 0, 0, 0, 0
    o, s = V.add(d, O, S, U, t)
    b = np.stack([o, np.log(np.maximum(s, .3) / 100)])
    x, v = inputs(d, O, S, U), z["v"][t].astype(np.float32)
    if rng.random() < .5:  # plus and minus
        x[:, 0], b[0], v = -x[:, 0], -b[0], -v
    if rng.random() < .5:  # north and south
        x, b, v, U = x[..., ::-1, :], b[:, ::-1], v[::-1], U[:, ::-1]
    return x, (U > 0).astype(np.float32), b.astype(np.float32), v


def batch(L):
    """Tiles with different numbers of days, filled up with days that were not seen"""
    n = max(len(q[0]) for q in L)
    fill = lambda a: np.concatenate([a, np.zeros((n - len(a), *a.shape[1:]), np.float32)])  # noqa: E731
    return [torch.from_numpy(np.ascontiguousarray(np.stack(a))) for a in ([fill(q[0]) for q in L], [fill(q[1]) for q in L], [q[2] for q in L], [q[3] for q in L])]


def teach(seed, steps=2000, share=1., size=12):
    """share: weight of the strength beside the sign"""
    torch.set_num_threads(1), torch.manual_seed(int(seed))
    rng, net, steps = np.random.default_rng(int(seed)), Follow(), int(steps)
    Z = [unpack(p.stem) for p in sorted(Path(PACK).glob("*.npz"))]
    print(seed, len(Z), "days,", sum(len(z["d"]) for z in Z), "maps,", sum(p.numel() for p in net.parameters()), "weights", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.02)
    sch, t0, H, order = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps), time.time(), [], []
    NETS.mkdir(parents=True, exist_ok=True)
    for b in range(steps):
        while len(order) < size:
            order += rng.permutation(len(Z)).tolist()
        q, order = [draw(rng, Z[k]) for k in order[:size]], order[size:]
        x, seen, base, y = batch(q)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            p = net(x, seen, base)
        (a, s), (a0, s0) = loss(p.float(), y, x[:, 0, 2] * 0 + 1), loss(base, y, x[:, 0, 2] * 0 + 1)
        opt.zero_grad(), (a + float(share) * s).backward(), nn.utils.clip_grad_norm_(net.parameters(), 1), opt.step(), sch.step()
        H.append([u.item() for u in (a, a0, s, s0)])
        if (b + 1) % 100 == 0:
            print(seed, b + 1, "sign %.3f (physics %.3f) strength %.3f (%.3f)" % tuple(np.mean(H[-100:], 0)), f"{time.time() - t0:.0f} s", flush=True)
            torch.save({k: u.half() for k, u in net.state_dict().items()}, NETS / f"s{seed}.pt")


def load(f):
    q = torch.load(f)
    n = Follow()
    n.load_state_dict({k: a.float() for k, a in q.items()})
    return n.eval()


def answer(nets, d, O, S, U):
    """Log odds for plus and strength along the line of sight (gauss) at the moment of evolve.week"""
    o, s = V.add(d, O, S, U)
    b = np.stack([o, np.log(np.maximum(s, .3) / 100)]).astype(np.float32)
    n = 416  # a multiple of 8
    pad = lambda a: torch.from_numpy(np.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, n - 410)] * 2))[None]  # noqa: E731
    with torch.no_grad():
        q = torch.stack([m(pad(inputs(d, O, S, U)), pad((U > 0).astype(np.float32)), pad(b))[0, :, :410, :410] for m in nets]).mean(0).numpy()
    return q[0], 100 * np.exp(np.clip(q[1], -6, 4))


def packs(cpus=4):
    import truth as T
    Path(PACK).mkdir(exist_ok=True)
    L = [d for d in T.measured() if T.taught(d) and len(E.around(T.time(d), 6, 3)) >= 4 and not Path(f"{PACK}/{d}.npz").exists()]
    with ProcessPoolExecutor(int(cpus)) as p:
        n = [k for _, k in p.map(pack, L)]
    print(len(n), "days,", np.mean(n).round(1), "maps each")


if __name__ == "__main__":
    dict(pack=packs, teach=teach)[sys.argv[1]](*sys.argv[2:])
