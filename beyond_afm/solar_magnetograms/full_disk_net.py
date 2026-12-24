"""The network of full_disk.py: H-alpha of a whole region -> which polarity lies where, plus and minus included.

    python beyond_afm/solar_magnetograms/full_disk_net.py train SEED EPOCHS     on the days of full_disk.py
    python beyond_afm/solar_magnetograms/full_disk_net.py check                 on the held-out days

Images cannot tell plus from minus (polarity_fresh.py), but the sunspot cycle can: every region is turned to one standard form, the southern
half mirrored to the north and signs taken against the usual leading polarity of that cycle and half (Hale's law). The network says how likely
the field at a place has the LEADING sign. It sees 460 arcsec round the place, so also the other half of a region that a narrow view misses.
Held out: every fifth stretch of 28 days, for choosing the length of training. The views of the thread method are never trained on.
"""
import datetime as dt
import json
import sys
import time

import numpy as np
import torch
from torch import nn

import full_disk as D

SIZE, KEEP = 192, D.X.DATA / "full_disk_net"


def cycle(when, lat):
    """Leading sign (Hale), as in signed.py; lat may be an array."""
    turns = (when.year > 2008) + ((when.year == 2008) & (np.abs(lat) >= 20))
    return np.where(lat >= 0, 1, -1) * (1 - 2 * turns)


def latitude(y, x, b0):
    b = np.radians(b0)
    z = np.sqrt(np.maximum(1 - x * x - y * y, 0))
    return np.degrees(np.arcsin(np.clip(y * np.cos(b) + z * np.sin(b), -1, 1)))


def tile(ha, i, j, south, b0, size=SIZE):
    """Channels round grid pixel (i, j), standard form: H-alpha at 2.4 arcsec folded into 4 channels, |latitude|, west position"""
    h = size // 2
    a = np.zeros((size, size), np.float32)
    i0, j0 = i - h, j - h
    s = np.s_[max(i0, 0):min(i0 + size, ha.shape[0]), max(j0, 0):min(j0 + size, ha.shape[1])]
    a[s[0].start - i0:s[0].stop - i0, s[1].start - j0:s[1].stop - j0] = ha[s]
    y, x = (np.mgrid[i0:i0 + size, j0:j0 + size] - D.HALF + .5) * D.STEP
    lat = latitude(y, x, b0)
    on = a > 0
    a = np.where(on, np.clip((a - 1) * 5, -3, 3), 0)
    if south:
        a, lat, x, on = a[::-1], -lat[::-1], x[::-1], on[::-1]
    f = [a[p::2, q::2] for p in (0, 1) for q in (0, 1)]
    return np.stack(f + [lat[::2, ::2] / 30, x[::2, ::2], on[::2, ::2]]).astype(np.float32)


def truth(v, i, j, south, when, b0, size=SIZE):
    h = size // 2
    s = np.pad(v, h)[i:i + size, j:j + size]
    s = s * cycle(when, latitude((i - D.HALF + .5) * D.STEP, (j - D.HALF + .5) * D.STEP, b0))
    s = s[::-1] if south else s
    return s.reshape(h, 2, h, 2).mean((1, 3)).astype(np.float32)


class Net(nn.Module):
    def __init__(self, w=(32, 48, 72, 96)):
        super().__init__()
        c = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.GroupNorm(8, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1, bias=False), nn.GroupNorm(8, b), nn.SiLU())  # noqa: E731
        self.down = nn.ModuleList([c(a, b) for a, b in zip((7, *w), w)])
        self.up = nn.ModuleList([c(a + b, b) for a, b in zip(w[:0:-1], w[-2::-1])])
        self.drop, self.out = nn.Dropout2d(.2), nn.Conv2d(w[0], 1, 1)

    def forward(self, x):
        S = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else nn.functional.max_pool2d(x, 2))
            S.append(x)
        x = self.drop(x)
        for u, s in zip(self.up, S[-2::-1]):
            x = u(torch.cat([nn.functional.interpolate(x, scale_factor=2, mode="nearest"), s], 1))
        return self.out(x)[:, 0]


def days():
    """Good days (H-alpha bright where the field is strong): file, date, held out?"""
    out = []
    for f in sorted(D.STORE.glob("2*.npz")):
        when = dt.datetime.strptime(f.stem, "%Y%m%d").date()
        with np.load(f) as q:
            r = float(q["r"])
        if r > .3:
            out.append((f, when, (when.toordinal() // 28) % 5 == 0))
    return out


class Tiles:
    def __init__(self, T):
        self.Q = []
        for f, when, _ in T:
            with np.load(f) as q:
                ha, v, b0 = q["ha"].astype(np.float32), q["v"].astype(np.float32), float(q["b0"])
            y, x = D.GRID
            w = np.minimum(np.abs(v), 500) * (np.hypot(x, y) < .85) * (np.abs(v) > 60) * (np.abs(latitude(y, x, b0)) < 45)
            w = D.ndimage.uniform_filter(w, 41)[::8, ::8].ravel()  # tiles where there is field
            if w.max() > 4:
                self.Q.append((ha, v, b0, when, np.cumsum(w ** .5 * (w > 2)), v.shape[0] // 8 + (v.shape[0] % 8 > 0)))

    def draw(self, k, rng, jitter=True):
        ha, v, b0, when, c, n = self.Q[k]
        p = int(np.searchsorted(c, rng.random() * c[-1]))
        i, j = (int(np.clip(u * 8 + rng.integers(-24, 25), 60, v.shape[0] - 60)) for u in divmod(p, n))
        south = latitude((i - D.HALF + .5) * D.STEP, (j - D.HALF + .5) * D.STEP, b0) < 0
        x, y = tile(ha, i, j, south, b0), truth(v, i, j, south, when, b0)
        if jitter:
            x[:4] = x[:4] * rng.uniform(.7, 1.4) + rng.uniform(-.2, .2) * x[6]
        return x, y


def loss(o, y):
    w = torch.clamp(y.abs(), max=500) * (y.abs() > 30)
    return (w * nn.functional.binary_cross_entropy_with_logits(o, (y > 0).float(), reduction="none")).sum() / w.sum()


def right(o, y):
    """Share of the field with the right plus or minus, per tile; and if all were called leading"""
    w = y.abs() * (y.abs() > 30)
    s = w.sum((1, 2))
    return (w * ((o > 0) == (y > 0))).sum((1, 2)) / s, (w * (y > 0)).sum((1, 2)) / s


def held_out():
    H = Tiles([t for t in days() if t[2]])
    rng = np.random.default_rng(1)
    B = [H.draw(k, rng, False) for k in range(len(H.Q)) for _ in range(4)]
    return torch.from_numpy(np.stack([b[0] for b in B])), torch.from_numpy(np.stack([b[1] for b in B]))


def predict(net, X):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(x) for x in X.split(32)])


def train(seed, epochs, per=4, batch=16):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    T = Tiles([t for t in days() if not t[2]])
    XV, YV = held_out()
    net = Net()
    print(len(T.Q), "days for training,", len(XV) // 4, "held out,", sum(p.numel() for p in net.parameters()), "weights", flush=True)
    n = len(T.Q) * per // batch
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=n * epochs)
    KEEP.mkdir(exist_ok=True)
    for e in range(epochs):
        t0, L = time.time(), 0
        net.train()
        o = rng.permutation(np.repeat(np.arange(len(T.Q)), per))
        for b in range(n):
            q = [T.draw(k, rng) for k in o[b * batch:(b + 1) * batch]]
            x, y = (torch.from_numpy(np.stack([a[i] for a in q])) for i in (0, 1))
            l = loss(net(x), y)  # noqa: E741
            opt.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            sch.step()
            L += l.item() / n
        P = predict(net, XV)
        r, one = right(P, YV)
        print(f"{e} train {L:.3f} held out {loss(P, YV).item():.3f} right {r.mean():.3f} all leading {one.mean():.3f} {time.time() - t0:.0f} s", flush=True)
    torch.save({k: v.half() for k, v in net.state_dict().items()}, KEEP / f"s{seed}.pt")


def nets(folder=KEEP):
    out = []
    for f in sorted(folder.glob("s*.pt")):
        n = Net()
        n.load_state_dict({k: v.float() for k, v in torch.load(f).items()})
        out.append(n.eval())
    return out


def check():
    X, Y = held_out()
    P = torch.stack([predict(n, X) for n in nets()]).mean(0)
    r, one = right(P, Y)
    mixed = (one > .2) & (one < .8)
    print(json.dumps(dict(tiles=len(X), right=r.mean().item(), all_leading=one.mean().item(), mixed=int(mixed.sum()), right_mixed=r[mixed].mean().item(), leading_mixed=one[mixed].mean().item(),
                          following_side_found=float(((P <= 0) & (Y < -30)).sum() / (Y < -30).sum()))))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(int(sys.argv[2]), int(sys.argv[3]))
    else:
        check()
