"""Neighbouring patches together: does an H-alpha image show which of them have the SAME sign and which OPPOSITE ones, also where it does not show which is plus?

The network of full_disk_strength.py decides plus or minus place by place. Here the same network, taught in the same way on the same days from the same start, gets a third answer: for every place and 32 others round
it (8 directions, 10 to 49 thousand km away) the log odds that both have the same sign. That answer needs no sunspot cycle and does not change if all signs are turned over.

    python beyond_afm/solar_magnetograms/full_disk_pairs.py gather                teaching set in /dev/shm
    python beyond_afm/solar_magnetograms/full_disk_pairs.py teach both 0          (and 1) sign, strength and pairs
    python beyond_afm/solar_magnetograms/full_disk_pairs.py teach pairs 0         (and 1) pairs alone
    python beyond_afm/solar_magnetograms/full_disk_pairs.py maps both choose      answers for the days for choosing, and the images up to 3 days before and after
    python beyond_afm/solar_magnetograms/full_disk_pairs.py test both             the test below

PROTOCOL, written on 25 December 2026 before any of these networks was scored. Days for choosing (12 stretches of solar_evolution/evaluate.py, never taught on).
- Patches: connected measured field above 30 G of one sign, 4 pixels or more, within .95 radii. Unsure: solar_evolution's map (the best there is, a week of images) is less than 80 % sure. Pairs of unsure patches
  whose middles are less than 50,000 km apart, each counted by the flux of the weaker one. A pair's log odds: mean of the answers over all places of the one and the other.
- Today: the relation that follows from the plus and minus of the present network's map (one image).
- Main question: with the threshold set so that pairs that are alike are right as often as today (separately below and above 20,000 km), how many of the opposite pairs are right? The idea goes on if
  that is at least .05 more than today and the 95 % interval of the gain (stretches drawn anew) lies above 0. If not, it is dropped. The better of "both" and "pairs" counts.
- Beside it: area under the curve (.5 is chance), for one image and for the week's map.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solar_evolution"))
import full_disk as D  # noqa: E402
import full_disk_map as M  # noqa: E402
import full_disk_net as N  # noqa: E402
import full_disk_strength as W  # noqa: E402
import full_disk_today as K  # noqa: E402
import full_disk_two_films as Q  # noqa: E402

NETS, OUT = D.X.DATA / "full_disk_pairs_net", Path("/dev/shm/pairs_out")
RADII = (3, 6, 10, 14)  # pixels of 3,480 km
OFFSETS = [(round(r * np.sin(a)), round(r * np.cos(a))) for r in RADII for a in np.arange(8) * np.pi / 8]
GROUP = np.repeat(np.arange(len(RADII)), 8)
OTHER = [OFFSETS.index((dy, -dx) if dy else (0, dx)) for dy, dx in OFFSETS]  # the same pair in a mirrored (north-south) map
DEEP = 6


def shifted(a, o):
    """a at p + o, 0 outside; last two axes"""
    dy, dx = o
    h, w = a.shape[-2:]
    if isinstance(a, np.ndarray):
        out = np.zeros_like(a)
    else:
        out = a.new_zeros(a.shape)
    out[..., max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)] = a[..., max(dy, 0):h - max(-dy, 0), max(dx, 0):w - max(-dx, 0)]
    return out


class Net(W.Net):
    """Log odds for the leading sign, log strength, then log odds that p and p + o are alike, for all OFFSETS"""
    def __init__(self, width=N.WIDTH):
        super().__init__(width)
        w = self.out.in_channels
        self.near, self.a, self.b = nn.Conv2d(w, len(OFFSETS), 1), nn.Conv2d(w, DEEP, 1), nn.Conv2d(w, DEEP, 1)
        self.scale = nn.Parameter(torch.ones(len(RADII), DEEP))
        nn.init.zeros_(self.near.weight), nn.init.zeros_(self.near.bias)

    @classmethod
    def begin(cls, f):
        """From a network with two answers: at first the relation is what follows from its signs"""
        q = {k: v.float() for k, v in torch.load(f).items()}
        n = cls(q["down.0.0.weight"].shape[0])
        n.load_state_dict(q, strict=False)
        with torch.no_grad():
            for c in (n.a, n.b):
                c.weight[1:] *= .3
                c.weight[0], c.bias[0] = q["out.weight"][0], q["out.bias"][0]
        return n

    def forward(self, x):
        keep = {}
        h = self.out.register_forward_hook(lambda m, i, o: keep.update(f=i[0]))
        o = super().forward(x)
        h.remove()
        f = keep["f"].float()
        with torch.autocast("cpu", enabled=False):
            near, a, b = self.near(f), self.a(f), self.b(f)
            r = torch.stack([near[:, k] + (a * shifted(b, s) * self.scale[g][None, :, None, None]).sum(1) for k, (s, g) in enumerate(zip(OFFSETS, GROUP))], 1)
        return torch.cat([o.float(), r], 1)


class Tiles(W.Tiles):
    def extra(self, k, cut, lead, rng):
        if not hasattr(self, "odds"):
            self.odds = np.load(f"{W.SET}/odds_pairs.npy", mmap_mode="r")
        return np.abs(cut(np.abs(np.asarray(self.odds[k], np.float32)) / 20))[None]


def pair_loss(r, y, unsure):
    """Alike and opposite count the same at every distance; pairs of which both places are unsure count four times"""
    a = y.abs().clamp(max=300) * (y.abs() > 30)
    A = {}
    for k, (s, g) in enumerate(zip(OFFSETS, GROUP)):
        w = torch.minimum(a, shifted(a, s)) * (1 + 3 * unsure * shifted(unsure, s))
        same = y * shifted(y, s) > 0
        l = nn.functional.softplus(torch.where(same, -r[:, k], r[:, k]))  # noqa: E741
        for t, m in enumerate((same, ~same)):
            c = A.setdefault((g, t), [0, 0])
            c[0], c[1] = c[0] + (w * m * l).sum(), c[1] + (w * m).sum()
    return sum(c / d.clamp(min=1) for c, d in A.values()) / len(A)


def honest(days):
    """Log odds of these days (in steps of 1/20) by networks that had not seen them (solar_evolution/estimates.py)"""
    torch.set_num_threads(1)
    import estimates as G
    import maps as E
    out, nets = [], {}
    for d in days:
        if (E.MAPS / f"{d}.npz").exists():
            out.append(np.load(E.MAPS / f"{d}.npz")["odds"])
            continue
        p = G.part(d)
        nets[p] = nets.get(p) or [W.load(G.NETS / f"{p}_s{k}.pt") for k in (0, 1)]
        t = K.time(d)
        out.append(np.clip(np.round(W.maps(K.read(d), t, M.tilt(t), nets[p])[0] * 20), -127, 127).astype(np.int8))
    return out


def gather():
    """All days with a magnetogram in the stretches for teaching"""
    import truth as T
    L = [d for d in T.measured() if T.taught(d) and (K.STORE / f"h_{d}.npy").exists()]
    Path(W.SET).mkdir(exist_ok=True)
    np.save(f"{W.SET}/ha_pairs.npy", np.stack([np.load(K.STORE / f"h_{d}.npy") for d in L]))
    np.save(f"{W.SET}/field_pairs.npy", np.stack([np.load(K.STORE / f"v_{d}.npy") for d in L]))
    with ProcessPoolExecutor(4, get_context("spawn")) as p:
        np.save(f"{W.SET}/odds_pairs.npy", np.stack([o for q in p.map(honest, [L[k:k + 10] for k in range(0, len(L), 10)]) for o in q]))
    Path(f"{W.SET}/list_pairs.json").write_text(json.dumps([dict(day=d, time=str(K.time(d)), b0=M.tilt(K.time(d)), kind="hmi") for d in L]))
    print(len(L), "days", L[0], "to", L[-1])


def teach(name, seed, steps=1800, batch=16):
    seed, steps = int(seed), int(steps)
    torch.set_num_threads(1), torch.manual_seed(seed)
    T, rng, net = Tiles(lambda d: True, more="_pairs"), np.random.default_rng(seed), Net.begin(Q.NETS / f"fold{seed + 1}_more_s0.pt")
    print(name, seed, len(T.Q), "images", sum(p.numel() for p in net.parameters()), "weights", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.02)
    sch, order, t0, H = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps), [], time.time(), []
    NETS.mkdir(exist_ok=True), net.train()
    for b in range(steps):
        while len(order) < batch:
            order += rng.permutation(len(T.Q)).tolist()
        q, order = [T.draw(k, rng) for k in order[:batch]], order[batch:]
        x, y = (torch.from_numpy(np.stack([a[i] for a in q])) for i in (0, 1))
        x, u = x[:, :7], (x[:, 7] < np.log(4)).float()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            p = net(x)
        (a, s), r = W.loss(p[:, :2], y, x[:, 6]), pair_loss(p[:, 2:], y, u)
        opt.zero_grad(), (r + (a + .25 * s if name == "both" else 0)).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1), opt.step(), sch.step()
        H.append((a.item(), s.item(), r.item()))
        if (b + 1) % 50 == 0:
            print(name, seed, b + 1, "sign %.3f strength %.3f pairs %.3f" % tuple(np.mean(H[-100:], 0)), f"{time.time() - t0:.0f} s", flush=True)
            torch.save({k: v.half() for k, v in net.state_dict().items()}, NETS / f"{name}_s{seed}.pt")


def load(f):
    q = torch.load(f)
    n = Net(q["down.0.0.weight"].shape[0])
    n.load_state_dict({k: v.float() for k, v in q.items()})
    return n.eval()


def answer(ha, when, b0, nets, stride=64):
    """The whole disk, north up: log odds for plus, log strength, log odds that p and p + o are alike. As full_disk_strength.maps"""
    n, h = N.SIZE // 2, N.SIZE // 4
    w = np.outer(*[np.sin(np.pi * (np.arange(n) + .5) / n) ** 2] * 2)
    both = np.stack([w, w] + [w * shifted(w, s) for s in OFFSETS])
    P = [(i, j) for i in range(10, 820, stride) for j in range(10, 820, stride) if np.hypot(i - 410, j - 410) * D.STEP < 1]
    lat = [float(N.latitude((i - 409.5) * D.STEP, (j - 409.5) * D.STEP, b0)) for i, j in P]
    X = torch.from_numpy(np.stack([N.tile(ha, i, j, q < 0, b0) for (i, j), q in zip(P, lat)]))
    R = torch.stack([N.predict(m, X) for m in nets]).mean(0).numpy()
    A, S = np.zeros((2, len(both), 410 + n, 410 + n), np.float32)
    for (i, j), q, o in zip(P, lat, R):
        o, k = o * both, both
        o[0] *= float(W.leading(when, q))
        if q < 0:  # mirrored: p and p + (dy, dx) were p and p + (-dy, dx), which is p' and p' + (dy, -dx) with p' = p + (-dy, dx)
            f, g = o[:, ::-1], both[:, ::-1]
            o, k = f.copy(), g.copy()
            for c, (dy, dx) in enumerate(OFFSETS):
                if dy:
                    o[2 + OTHER[c]], k[2 + OTHER[c]] = shifted(f[2 + c], (dy, -dx)), shifted(g[2 + c], (dy, -dx))
        s = np.s_[:, i // 2:i // 2 + n, j // 2:j // 2 + n]
        A[s] += o
        S[s] += k
    return (A / np.maximum(S, 1e-6))[:, h:h + 410, h:h + 410]


if __name__ == "__main__":
    dict(gather=gather, teach=teach)[sys.argv[1]](*sys.argv[2:])
