"""A second, small network that sees the whole Sun at once: it takes the map of full_disk_strength.py (a tile there sees .48 radii) and says, on a coarse grid, how far the
log odds for plus should move. For the field outside active regions, whose sign follows large patterns: what the regions left behind, the poles, the cycle.

Taught on maps of images that the first network had not been taught on (full_disk_two_films.py again).
"""
import datetime as dt
import json
import time

import numpy as np
import torch
from torch import nn

import full_disk_film as F
import full_disk_strength as W

MIN = (1964.8, 1976.2, 1986.7, 1996.6, 2008.9, 2019.9)
R, N = np.hypot(F.Y, F.X), 104
ON = (R < .97).astype(np.float32)


def pool(a):
    """410 x 410 -> 104 x 104, means"""
    return np.pad(a, 3)[:416, :416].reshape(N, 4, N, 4).mean((1, 3))


def spread(c):
    return nn.functional.interpolate(c, scale_factor=4, mode="bilinear", align_corners=False)[..., 3:413, 3:413]


def inputs(o, s, when, b0):
    """o: log odds for plus, s: strength (gauss). Signs are turned so that the leading sign in the north is plus; second answer: that turn"""
    y = when.year + (when.month - .5) / 12
    phase = y - max(m for m in MIN if m <= y)
    z = np.sqrt(np.maximum(1 - R**2, 0))
    b = np.radians(b0)
    lat = np.arcsin(np.clip(F.Y * np.cos(b) + z * np.sin(b), -1, 1))
    turn = float(W.leading(when, 25.))
    p, f = np.tanh(np.clip(o, -8, 8) / 2) * turn, np.minimum(s, 600) / 100
    n = pool(ON) + 1e-3
    q = lambda a: pool(a * ON) / n  # noqa: E731
    C = [q(p), q(p * f), q(f), q(p * f * (f < .6)) * 3, pool(ON), q(lat), q(np.sign(lat)), q(F.X.astype(np.float32)), q(1 - z), pool(ON) * (phase / 11), pool(ON) * np.sin(2 * np.pi * phase / 11)]
    return np.stack(C).astype(np.float32), turn


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class Whole(nn.Module):
    def __init__(self, w=24, c=11):
        super().__init__()
        self.down = nn.ModuleList([block(c, w), block(w, 2 * w), block(2 * w, 3 * w), block(3 * w, 4 * w)])
        self.up = nn.ModuleList([block(7 * w, 3 * w), block(5 * w, 2 * w), block(3 * w, w)])
        self.drop, self.out, self.gain = nn.Dropout2d(.2), nn.Conv2d(w, 1, 1), nn.Parameter(torch.ones(1))
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, x, o):
        S, a = [], x
        for i, d in enumerate(self.down):
            a = d(a if i == 0 else nn.functional.max_pool2d(a, 2))
            S.append(a)
        a = self.drop(a)
        for u, s in zip(self.up, S[-2::-1]):
            a = u(torch.cat([nn.functional.interpolate(a, scale_factor=2, mode="nearest"), s], 1))
        return self.gain * o + spread(self.out(a))[:, 0]


ODD = [0, 1, 3, 5, 6]  # channels that change sign when north and south are exchanged and all signs turned over: signed field, latitude


def teach(name, keep, out, seed=0, steps=2500, batch=16):
    """keep(day): days used"""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Q, P, V = json.load(open(f"{W.SET}/list.json")), np.load(f"{W.SET}/{name}.npy", mmap_mode="r"), np.load(f"{W.SET}/field_again.npy", mmap_mode="r")
    L = [k for k, q in enumerate(Q) if keep(q["day"])]
    X, T = {}, {}
    for k in L:
        X[k], T[k] = inputs(P[k, 0].astype(np.float32), 100 * np.exp(np.clip(P[k, 1].astype(np.float32), -6, 4)), dt.datetime.fromisoformat(Q[k]["time"]), Q[k]["b0"])
    net, t0, A = Whole(), time.time(), []
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    print(out.stem, len(L), "images", sum(p.numel() for p in net.parameters()), "weights", flush=True)
    edge = torch.from_numpy((R < .95).astype(np.float32))
    for b in range(steps):
        x, o, y = [], [], []
        for k in rng.choice(L, batch, replace=False):
            a, l, v = X[k].copy(), P[k, 0].astype(np.float32) * T[k], V[k].astype(np.float32) * T[k]  # noqa: E741
            if rng.random() < .5:  # north for south, all signs turned over
                a, l, v = a[:, ::-1].copy(), -l[::-1], -v[::-1]  # noqa: E741
                a[ODD] *= -1
            if rng.random() < .5:  # noise of the first network's answer
                g = rng.uniform(.5, 1.5)
                a[:4], l = a[:4] * (g if g < 1 else 1), l * g  # noqa: E741
            x.append(a), o.append(l), y.append(v)
        x, o, y = (torch.from_numpy(np.stack(q).copy()) for q in (x, o, y))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            p = net(x, o.clamp(-8, 8))
        w = y.abs().clamp(max=500) * (y.abs() > 30) * edge
        e = (w * nn.functional.binary_cross_entropy_with_logits(p.float(), (y > 0).float(), reduction="none")).sum() / w.sum()
        opt.zero_grad()
        e.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        sch.step()
        with torch.no_grad():
            A.append((e.item(), float((w * ((p > 0) == (y > 0))).sum() / w.sum()), float((w * ((o > 0) == (y > 0))).sum() / w.sum())))
        if (b + 1) % 100 == 0:
            print(out.stem, b + 1, "loss %.3f right %.3f, before %.3f" % tuple(np.mean(A[-100:], 0)), f"{time.time() - t0:.0f} s", flush=True)
    torch.save(net.state_dict(), out)


def load(f):
    n = Whole()
    n.load_state_dict(torch.load(f))
    return n.eval()


def move(o, s, when, b0, nets):
    """The map after the look at the whole Sun: mean over networks and over the picture as it is and with north and south exchanged"""
    x, turn = inputs(o, s, when, b0)
    l, x2 = np.clip(o * turn, -8, 8), x[:, ::-1].copy()  # noqa: E741
    x2[ODD] *= -1
    with torch.no_grad():
        t = [torch.from_numpy(a[None].astype(np.float32).copy()) for a in (x, l, x2, -l[::-1])]
        return turn * np.mean([(n(t[0], t[1])[0].numpy() - n(t[2], t[3])[0].numpy()[::-1]) / 2 for n in nets], 0)
