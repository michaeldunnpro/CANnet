"""The network of full_disk_net.py taught on both observatories' film, with a second answer: how strong the field is, so that the areas of regions are learnt and not read off brightness.

Teaching set on disk as two arrays, H-alpha (820 x 820, steps of .01) and field (410 x 410, laid on the film), so that several networks can be taught at once.
"""
import datetime as dt
import json
import sys
import time

import numpy as np
import torch
from torch import nn

import full_disk as D
import full_disk_net as N

SET, TOP = "/dev/shm/film_set", 1000.  # gauss; stronger field counts as this
SIZE = N.SIZE
Y, X = D.GRID


def leading(when, lat):
    """Leading sign, as full_disk_net.cycle but with the two cycles side by side round a minimum: for 1.3 years after it regions within 14 degrees of the equator are still the
    old cycle's, and from .6 years before it those further out are the new one's. Set on 268 regions of the teaching days of 1975-78 and 1985-88: right in 96.6 % of them, by the older rule 95.1 %"""
    y, high = when.year + (when.month - .5) / 12, np.abs(lat) >= 14
    n = 13 + sum(np.where(high, y >= m - .6, y >= m + 1.3) for m in (1901.7, 1913.6, 1923.6, 1933.8, 1944.1, 1954.3, 1964.8, 1976.2, 1986.7, 1996.6, 2008.9, 2019.9))
    return np.where(np.asarray(lat) >= 0, 1, -1) * np.where(n % 2, 1, -1)


class Net(N.Net):
    """Two answers for each place: log odds for the leading sign, log of the strength in units of 100 gauss"""
    def __init__(self, width=N.WIDTH, more=0, wide=0):
        """more: further inputs added to the seven through a 1 x 1 convolution (full_disk_extra.py); wide: further inputs of the first convolution itself (full_disk_added.py)"""
        super().__init__(width)
        if wide:
            c = self.down[0][0]
            self.down[0][0] = nn.Conv2d(7 + wide, c.out_channels, 3, padding=1, bias=False)
        w = self.out.in_channels
        self.out = nn.Conv2d(w, 2, 1)
        if more:
            self.first = nn.Conv2d(more, 7, 1)
            nn.init.zeros_(self.first.weight), nn.init.zeros_(self.first.bias)
        self.more = more

    def forward(self, x):
        if self.more:
            x = x[:, :7] + self.first(x[:, 7:])
        S = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else nn.functional.max_pool2d(x, 2))
            S.append(x)
        x = self.drop(x)
        for u, s in zip(self.up, S[-2::-1]):
            x = u(torch.cat([nn.functional.interpolate(x, scale_factor=2, mode="nearest"), s], 1))
        return self.out(x)

    @classmethod
    def begin(cls, seed, more=0):
        """From the network taught on 1996 to 2026"""
        q = {k: v.float() for k, v in torch.load(sorted(N.KEEP.glob("s*.pt"))[seed]).items()}
        net = cls(q["down.0.0.weight"].shape[0], more)
        out = {"weight": q.pop("out.weight"), "bias": q.pop("out.bias")}
        net.load_state_dict(q, strict=False)
        with torch.no_grad():
            net.out.weight[0], net.out.bias[0] = out["weight"][0], out["bias"][0]
            net.out.weight[1], net.out.bias[1] = 0, float(np.log(.12))
        return net


class Tiles:
    def extra(self, k, cut, lead, rng):
        """Further inputs of a tile of image k for full_disk_added.py; cut(map) cuts them as the field is cut"""

    def __init__(self, keep, field="field", more=""):
        """keep(day) says whether a day is used; field: "field" as laid by brightness or "field_again" as laid by the strength a first network sees. Kanzelhoehe's images, fewer and better, count twice"""
        T = [t for t in json.load(open(f"{SET}/list{more}.json"))]
        self.ha = np.load(f"{SET}/ha{more}.npy", mmap_mode="r")
        self.v = np.load(f"{SET}/{field}{more}.npy", mmap_mode="r")
        self.Q = []
        r = np.hypot(X, Y)[::2, ::2]
        for k, t in enumerate(T):
            if not keep(t["day"]):
                continue
            a = np.abs(self.v[k].astype(np.float32))
            w = np.minimum(a, 500) * (r < .92) * (a > 30)
            w = D.ndimage.uniform_filter(w, 21)[::4, ::4].ravel()
            if w.max() > 4:
                self.Q += [(k, np.cumsum(w**.5).astype(np.float32), dt.datetime.fromisoformat(t["time"]).date(), t["b0"])] * (2 if t["kind"] == "kso" else 1)

    def draw(self, q, rng, bend=True):
        k, c, when, b0 = self.Q[q]
        i, j = divmod(int(np.searchsorted(c, rng.random() * c[-1])), 103)
        i, j = (2 * int(np.clip(u * 4 + rng.integers(-12, 13), 30, 380)) for u in (i, j))
        south, m = N.latitude((i - 409.5) * D.STEP, (j - 409.5) * D.STEP, b0) < 0, None
        if bend and rng.random() < .8:
            a, s, z = rng.uniform(-.21, .21), rng.uniform(.85, 1.2, 2), rng.uniform(-.1, .1)
            m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array([[s[0], z], [0, s[1]]])
        h = SIZE // 2
        a, b = max(i - 150, 0), max(j - 150, 0)  # the part of the image that a bent tile can touch
        ha = np.zeros((820, 820), np.float32)
        ha[a:i + 150, b:j + 150] = self.ha[k, a:i + 150, b:j + 150] / np.float32(100)
        x = N.tile(ha, i, j, south, b0, bend=m)
        cut = lambda a: N.cut(a, i // 2, j // 2, h, m)[::-1 if south else 1]  # noqa: E731
        lead = float(leading(when, N.latitude((i - 409.5) * D.STEP, (j - 409.5) * D.STEP, b0)))
        v = cut(np.asarray(self.v[k], np.float32)) * lead
        x[:4] = x[:4] * rng.uniform(.7, 1.4) + rng.uniform(-.2, .2) * x[6]
        e = self.extra(k, cut, lead, rng)
        return x if e is None else np.concatenate([x, e]), v.astype(np.float32)


def loss(p, y, on):
    a = y.abs()
    w = a.clamp(max=500) * (a > 30)
    sign = (w * nn.functional.binary_cross_entropy_with_logits(p[:, 0], (y > 0).float(), reduction="none")).sum() / w.sum()
    s, l = a.clamp(max=TOP) / 100, p[:, 1].clamp(-6, 4)  # Poisson: the mean strength comes out right  # noqa: E741
    return sign, ((l.exp() - s * l) * on).sum() / on.sum()


def train(name, seed, steps, keep, out, batch=16, share=.25, start=None, field="field", top=2e-3, more="", tiles=None, wide=0):
    """start: weights to go on from, else full_disk_net.py's; tiles: another teaching set, with `wide` further inputs"""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    T, rng, net = tiles or Tiles(keep, field, more), np.random.default_rng(seed), load(start, wide) if start else Net.begin(seed)
    print(name, len(T.Q), "images", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, top, total_steps=steps)
    order, t0, L = [], time.time(), []
    net.train()
    for b in range(steps):
        while len(order) < batch:
            order += rng.permutation(len(T.Q)).tolist()
        q, order = [T.draw(k, rng) for k in order[:batch]], order[batch:]
        x, y = (torch.from_numpy(np.stack([a[i] for a in q])) for i in (0, 1))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            p = net(x)
        a, s = loss(p.float(), y, x[:, 6])
        opt.zero_grad()
        (a + share * s).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        sch.step()
        L.append((a.item(), s.item()))
        if (b + 1) % 100 == 0:
            print(name, b + 1, "sign %.3f strength %.3f" % tuple(np.mean(L[-100:], 0)), f"{time.time() - t0:.0f} s", flush=True)
    torch.save({k: v.half() for k, v in net.state_dict().items()}, out)


def load(f, wide=0):
    """wide: add that many inputs, which do nothing until taught"""
    q = torch.load(f)
    c = q["down.0.0.weight"]
    if wide:
        c = q["down.0.0.weight"] = torch.cat([c, torch.zeros(len(c), wide, 3, 3, dtype=c.dtype)], 1)
    n = Net(c.shape[0], q["first.weight"].shape[1] if "first.weight" in q else 0, c.shape[1] - 7)
    n.load_state_dict({k: v.float() for k, v in q.items()})
    return n.eval()


def maps(ha, when, b0, nets, stride=64, rule=leading, extra=None, signed=()):
    """extra: further inputs, maps with a value per two pixels; signed: those of them that hold plus and minus. The whole disk, a value per two pixels: log odds for plus and, for networks that answer it, log of the strength (100 gauss). As full_disk_map.log_odds, fewer tiles"""
    n, h = SIZE // 2, SIZE // 4
    w = np.outer(*[np.sin(np.pi * (np.arange(n) + .5) / n) ** 2] * 2)
    P = [(i, j) for i in range(10, 820, stride) for j in range(10, 820, stride) if np.hypot(i - 410, j - 410) * D.STEP < 1]
    lat = [float(N.latitude((i - 409.5) * D.STEP, (j - 409.5) * D.STEP, b0)) for i, j in P]
    X = torch.from_numpy(np.stack([N.tile(ha, i, j, q < 0, b0) for (i, j), q in zip(P, lat)]))
    if extra is not None:
        E = np.stack([[N.cut(a, i // 2, j // 2, n)[::-1 if q < 0 else 1] * (float(rule(when, q)) if c in signed else 1) for c, a in enumerate(extra)] for (i, j), q in zip(P, lat)])
        X = torch.cat([X, torch.from_numpy(E.astype(np.float32))], 1)
    R = torch.stack([N.predict(m, X) for m in nets]).mean(0).numpy()
    R = R[:, None] if R.ndim == 3 else R
    A, S = np.zeros((R.shape[1], 410 + n, 410 + n)), np.zeros((410 + n, 410 + n))
    for (i, j), q, o in zip(P, lat, R):
        o = np.concatenate([o[:1] * float(rule(when, q)), o[1:]])
        s = np.s_[i // 2:i // 2 + n, j // 2:j // 2 + n]  # the sums have a margin of h
        A[(slice(None), *s)] += (o[:, ::-1] if q < 0 else o) * w
        S[s] += w
    out = (A / np.maximum(S, 1e-9))[:, h:h + 410, h:h + 410]
    return out if len(out) > 1 else out[0]


if __name__ == "__main__":
    sys.exit("used by full_disk_two_films.py")
