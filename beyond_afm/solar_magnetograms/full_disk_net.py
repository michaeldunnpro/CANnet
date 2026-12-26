"""The network of full_disk.py: H-alpha of a whole region -> which polarity lies where, plus and minus included.

    python beyond_afm/solar_magnetograms/full_disk_net.py train NAME SEED STEPS [bend|days|regions]     on the days of full_disk.py, into data/NAME/
    python beyond_afm/solar_magnetograms/full_disk_net.py check NAME [NAME ...]                           on the held-out days, side by side

Images cannot tell plus from minus (polarity_fresh.py), but the sunspot cycle can: every region is turned to one standard form, the southern
half mirrored to the north and signs taken against the usual leading polarity of that cycle and half (Hale's law). The network says how likely
the field at a place has the LEADING sign. It sees 460 arcsec round the place, so also the other half of a region that a narrow view misses.
Held out: every fifth stretch of 28 days, for choosing the size and length of training. The views of the thread method are never trained on.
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
WIDTH, BEND = 32, False


def cycle(when, lat):
    """Leading sign (Hale): plus in the north in cycle 23, turned over from cycle to cycle. A new cycle starts at high latitudes. lat may be an array."""
    y, high = when.year + (when.month - 1) / 12, np.abs(lat) >= 20
    n = 13 + sum(np.where(high, y >= h, y >= a) for h, a in ((1901, 1902.2), (1913, 1914.1), (1923, 1924.1), (1933.2, 1934.3), (1943.5, 1944.6), (1953.7, 1954.8), (1964.2, 1965.2), (1975.6, 1976.6), (1986.1, 1987.1), (1996, 1997), (2008, 2009), (2019, 2020.5)))
    return np.where(lat >= 0, 1, -1) * np.where(n % 2, 1, -1)


def latitude(y, x, b0):
    b = np.radians(b0)
    z = np.sqrt(np.maximum(1 - x * x - y * y, 0))
    return np.degrees(np.arcsin(np.clip(y * np.cos(b) + z * np.sin(b), -1, 1)))


def cut(v, i, j, size, bend=None):
    """Square round pixel (i, j), zero outside the image; bend: 2 x 2 matrix that turns and stretches it"""
    g = size // 2 + (0 if bend is None else size // 4)
    out = np.zeros((2 * g, 2 * g), np.float32)
    a, b, c, d = max(i - g, 0), min(i + g, v.shape[0]), max(j - g, 0), min(j + g, v.shape[1])
    out[a - i + g:b - i + g, c - j + g:d - j + g] = v[a:b, c:d]
    if bend is None:
        return out
    return D.ndimage.affine_transform(out, bend, g - .5 - bend @ np.full(2, size / 2 - .5), (size, size), order=1)


def tile(ha, i, j, south, b0, size=SIZE, bend=None):
    """Channels round grid pixel (i, j), standard form: H-alpha at 2.4 arcsec folded into 4 channels, |latitude|, west position"""
    h = size // 2
    i0, j0, a = i - h, j - h, cut(ha, i, j, size, bend)
    y, x = (np.mgrid[i0:i0 + size, j0:j0 + size] - D.HALF + .5) * D.STEP
    lat = latitude(y, x, b0)
    on = a > 0
    a = np.where(on, np.clip((a - 1) * 5, -3, 3), 0)
    if south:
        a, lat, x, on = a[::-1], -lat[::-1], x[::-1], on[::-1]
    f = [a[p::2, q::2] for p in (0, 1) for q in (0, 1)]
    return np.stack(f + [lat[::2, ::2] / 30, x[::2, ::2], on[::2, ::2]]).astype(np.float32)


def truth(v, i, j, south, when, b0, size=SIZE, bend=None):
    h, s = size // 2, cut(v, i, j, size, bend)
    s = s * cycle(when, latitude((i - D.HALF + .5) * D.STEP, (j - D.HALF + .5) * D.STEP, b0))
    s = s[::-1] if south else s
    return s.reshape(h, 2, h, 2).mean((1, 3)).astype(np.float32)


class Net(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        w = [round(width * k / 8) * 8 for k in (1, 1.5, 2.25, 3)]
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
    """Days with an image: file, date, tilt of the Sun's axis, use. Every fifth stretch of 28 days is held out; its middle 14 days are scored ("check"),
    and a week on either side is left out, so that no region seen in teaching is scored within 14 days."""
    out = []
    for t in json.loads(D.LIST.read_text()):
        f = D.STORE / f"{t['day']}.npy"
        if t.get("r", 0) > D.GOOD and f.exists():
            when = dt.datetime.strptime(t["day"], "%Y%m%d").date()
            s, k = divmod(when.toordinal(), 28)
            s %= 5
            use = ("check" if 7 <= k < 21 else "") if s == 0 else "" if (s == 1 and k < 7) or (s == 4 and k >= 21) else "teach"
            if use == "check" and not dt.date(2000, 1, 1) <= when < dt.date(2010, 11, 1):
                use = "other years"  # other cameras, after 2010 other sunspot cycles and SDO/HMI's field
            out.append((f, when, t["b0"], use))
    return out


class Tiles:
    def __init__(self, T):
        self.Q = []
        y, x = D.GRID
        for f, when, b0, _ in T:
            q = np.load(f, mmap_mode="r")  # left on disk; the tiles alone are read
            v = q[1].astype(np.float32)
            w = np.minimum(np.abs(v), 500) * (np.hypot(x, y) < .85) * (np.abs(v) > 60) * (np.abs(latitude(y, x, b0)) < 45)
            w = D.ndimage.uniform_filter(w, 41)[::8, ::8].ravel()  # tiles where there is field
            if w.max() > 4:
                self.Q.append((q[0], q[1], b0, when, np.cumsum(w ** .5 * (w > 2)).astype(np.float32), v.shape[0] // 8 + (v.shape[0] % 8 > 0)))

    def place(self, k, rng):
        _, v, b0, _, c, n = self.Q[k]
        p = int(np.searchsorted(c, rng.random() * c[-1]))
        i, j = (int(np.clip(u * 8 + rng.integers(-24, 25), 60, v.shape[0] - 60)) for u in divmod(p, n))
        return i, j, latitude((i - D.HALF + .5) * D.STEP, (j - D.HALF + .5) * D.STEP, b0) < 0

    def draw(self, k, rng, jitter=True):
        ha, v, b0, when, _, _ = self.Q[k]
        i, j, south = self.place(k, rng)
        m = None
        if jitter and BEND and rng.random() < .8:  # turned by up to 12 degrees, stretched by up to 20 % either way
            c, s, k = rng.uniform(-.21, .21), rng.uniform(.85, 1.2, 2), rng.uniform(-.1, .1)
            m = np.array([[np.cos(c), -np.sin(c)], [np.sin(c), np.cos(c)]]) @ np.array([[s[0], k], [0, s[1]]])
        x, y = tile(ha, i, j, south, b0, bend=m), truth(v, i, j, south, when, b0, bend=m)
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


def held_out(per=4, use="check"):
    H = Tiles([t for t in days() if t[3] == use])
    rng = np.random.default_rng(1)
    B = [H.draw(k, rng, False) for k in range(len(H.Q)) for _ in range(per)]
    return torch.from_numpy(np.stack([b[0] for b in B])), torch.from_numpy(np.stack([b[1] for b in B])), np.repeat([q[3].toordinal() // 28 for q in H.Q], per)


def predict(net, X):
    net.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        return torch.cat([net(x).float() for x in X.split(32)])


LOOKS = ((0, 0), (16, 0), (-16, 0), (0, 16), (0, -16), (32, 32), (-32, -32), (32, -32), (-32, 32))


def look(nets, ha, i, j, south, b0, looks=LOOKS):
    """Log odds for the leading sign round (i, j), standard form, a value per two pixels: mean over networks and over tiles shifted by a few pixels"""
    X = torch.from_numpy(np.stack([tile(ha, i - p if south else i + p, j + q, south, b0) for p, q in looks]))
    n = SIZE // 2
    A, W = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    for (p, q), o in zip(looks, torch.stack([predict(m, X) for m in nets]).mean(0).numpy()):
        p, q = p // 2, q // 2
        k = np.s_[max(p, 0):n + min(p, 0), max(q, 0):n + min(q, 0)]
        A[k] += o[max(-p, 0):n - max(p, 0), max(-q, 0):n - max(q, 0)]
        W[k] += 1
    return A / W


def train(name, seed, steps, way="", batch=16):
    """way: "bend", turned and stretched copies; "days", a random half of the days; "regions", half of the 28-day stretches, all days of each"""
    global BEND
    BEND = way == "bend"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    T = [t for t in days() if t[3] == "teach"]
    if way == "days":
        T = [T[k] for k in np.random.default_rng(0).permutation(len(T))[:len(T) // 2]]
    if way == "regions":
        T = [t for t in T if t[1].toordinal() // 28 % 5 < 3]
    T = Tiles(T)
    XV, YV, _ = held_out(2)
    net = Net()
    print(len(T.Q), "days for training,", len(XV) // 2, "held out,", sum(p.numel() for p in net.parameters()), "weights", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    out = D.X.DATA / name
    out.mkdir(exist_ok=True)
    order, t0, L = [], time.time(), []
    for b in range(steps):
        net.train()
        while len(order) < batch:
            order += rng.permutation(len(T.Q)).tolist()
        q, order = [T.draw(k, rng) for k in order[:batch]], order[batch:]
        x, y = (torch.from_numpy(np.stack([a[i] for a in q])) for i in (0, 1))
        with torch.autocast("cpu", dtype=torch.bfloat16):  # three times as fast on processors with AMX
            p = net(x)
        l = loss(p.float(), y)  # noqa: E741
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        sch.step()
        L.append(l.item())
        if (b + 1) % 250 == 0 or b + 1 == steps:
            P = predict(net, XV)
            r, one = right(P, YV)
            print(f"{b + 1} train {np.mean(L[-250:]):.3f} held out {loss(P, YV).item():.3f} right {r.mean():.3f} all leading {one.mean():.3f} {time.time() - t0:.0f} s", flush=True)
    torch.save({k: v.half() for k, v in net.state_dict().items()}, out / f"s{seed}.pt")


def nets(folder=KEEP):
    out = []
    for f in sorted(folder.glob("s*.pt")):
        q = torch.load(f)
        n = Net(q["down.0.0.weight"].shape[0])
        n.load_state_dict({k: v.float() for k, v in q.items()})
        out.append(n.eval())
    return out


def check(names):
    """Plus and minus right per 28-day stretch, stretches weighted alike; differences against the first name, bootstrap over stretches."""
    for use in ("check", "other years"):
        H, rng = Tiles([t for t in days() if t[3] == use]), np.random.default_rng(1)
        if not H.Q:
            continue
        P = [(k, *H.place(k, rng)) for k in range(len(H.Q)) for _ in range(4)]
        Y = torch.from_numpy(np.stack([truth(H.Q[k][1], i, j, south, H.Q[k][3], H.Q[k][2]) for k, i, j, south in P]))
        S = np.array([H.Q[k][3].toordinal() // 28 for k, *_ in P])
        one = right(Y, Y)[1].numpy()
        k, rng, R = (one > .2) & (one < .8), np.random.default_rng(0), {}
        mean = lambda q, k: np.array([q[(S == s) & k].mean() for s in np.unique(S[k])])  # noqa: E731, B023
        print(f"== {'2000 to 2010' if use == 'check' else use}: {len(P)} tiles, {len(np.unique(S))} stretches, all leading {mean(one, k | ~k).mean():.3f}")
        for n in names:
            m = nets(D.X.DATA / n)
            for lab, looks in (("", LOOKS[:1]), (" nine looks", LOOKS)):
                O = torch.from_numpy(np.stack([look(m, H.Q[k][0], i, j, south, H.Q[k][2], looks) for k, i, j, south in P]))
                R[n + lab] = a = right(O, Y)[0].numpy()
                print(f"{n}{lab}: right {mean(a, k | ~k).mean():.3f}; both polarities there: {int(k.sum())} tiles {mean(a, k).mean():.3f}; loss {loss(O, Y).item():.3f}", flush=True)
        first = next(iter(R))
        for n in list(R)[1:]:
            d = mean(R[n] - R[first], S > 0)
            b = [rng.choice(d, len(d)).mean() for _ in range(4000)]
            print(f"   {n} minus {first}: {d.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}], better in {(d > 0).sum()} of {len(d)}")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), *sys.argv[5:])
    else:
        check(sys.argv[2:])
