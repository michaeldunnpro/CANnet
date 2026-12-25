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

RESULT on 127 days in 12 stretches: passed. Opposite pairs right .434 today, "both" .716 (+.282 [+.247, +.315]), "pairs" .726, "both" averaged over the week .768; distance alone .201. Area under the curve
.68 / .64 today (below / above 20,000 km), .88 / .83 "both", .88 / .86 over the week.

WHOLE SUN (solve). Chosen on the same days: relations of "both" averaged over the week, on top of solar_evolution's map, gain 4, lean 0: .823 -> .830 of the field right (+.0065 [+.0029, +.0104]). Rule for the
last score, written before any test day was drawn: this one setting, once, on all 24 test stretches (days used before for other questions); a gain counts if its 95 % interval lies above 0.
    maps both test week; mean both test; test both both_week --test; whole both_week week test 4 0
SCORED ONCE, 258 days in 24 stretches: opposite pairs right .412 today, .696 one image, .742 over the week; whole Sun .861 -> .865 (+.0036 [+.0014, +.0060]). Why so little: `groups`, and README.md.
"""
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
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



def draw(q):
    name, L = q
    torch.set_num_threads(1)
    nets = [load(f) for f in sorted(NETS.glob(f"{name}_s*.pt"))]
    for d in L:
        t = K.time(d)
        np.save(OUT / name / f"{d}.npy", np.clip(np.round(answer(K.read(d), t, M.tilt(t), nets) * 20), -127, 127).astype(np.int8))


@cache
def scoring():
    """solar_evolution/evaluate.py; this folder has an evaluate.py of its own"""
    f = importlib.util.spec_from_file_location("evolution_evaluate", Path(__file__).resolve().parents[1] / "solar_evolution" / "evaluate.py")
    m = importlib.util.module_from_spec(f)
    f.loader.exec_module(m)
    return m


def chosen(which):
    V = scoring()
    import truth as T
    return [d for d in T.measured() if V.kind(d) == which and (V.OUT / f"model_{d}.npy").exists()]


def near(day):
    """Days with an image up to 3 days before and after -> how many days later"""
    import maps as E
    return E.around(K.time(day), 3, 3)


def maps(name, which, week="", cpus=4):
    """Answers for the days; week: for the days round them too"""
    (OUT / name).mkdir(exist_ok=True, parents=True)
    L = sorted({n for d in chosen(which) for n in (near(d) if week else [d]) if (K.STORE / f"h_{n}.npy").exists() and not (OUT / name / f"{n}.npy").exists()})
    with ProcessPoolExecutor(int(cpus), get_context("spawn")) as p:
        list(p.map(draw, [(name, L[k:k + 4]) for k in range(0, len(L), 4)]))
    print(name, which, len(L), "images", flush=True)


def week(day, name="both", cpus=4):
    """Answers for one day and the days round it, and their mean -> OUT/NAME_week/DAY.npy (for solar_evolution/history.py)"""
    for f in (name, f"{name}_week"):
        (OUT / f).mkdir(exist_ok=True, parents=True)
    L = [n for n in near(day) if (K.STORE / f"h_{n}.npy").exists() and not (OUT / name / f"{n}.npy").exists()]
    with ProcessPoolExecutor(int(cpus), get_context("spawn")) as p:
        list(p.map(draw, [(name, L[k:k + 2]) for k in range(0, len(L), 2)]))
    mean_one((name, day))


def mean_one(q):
    import physics as P
    name, d = q
    A, W_ = 0, 0
    for n, x in near(d).items():
        f = OUT / name / f"{n}.npy"
        if f.exists():
            a, m = P.carry(np.load(f).astype(np.float32) / 20, M.tilt(K.time(d)), x, M.tilt(K.time(n)))
            w = np.exp(-abs(x) / 4) * m**2
            A, W_ = A + w * a, W_ + w
    np.save(OUT / f"{name}_week" / f"{d}.npy", np.clip(np.round(A / (W_ + 1e-9) * 20), -127, 127).astype(np.int8))


def mean(name, which, cpus=4):
    """The pairs' log odds averaged over the week, every day's turned to the middle one, as solar_evolution/evolve.py does with the signs -> version NAME_week"""
    (OUT / f"{name}_week").mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(cpus)) as p:
        list(p.map(mean_one, [(name, d) for d in chosen(which)]))


BINS, EDGES = ((0, 20), (20, 50)), np.arange(-8, 8.01, .02)


def alike(a, b):
    """Log odds that two places have the same sign, from the log odds for plus of each"""
    return 2 * np.arctanh(np.clip(np.tanh(a / 2) * np.tanh(b / 2), -.9999, .9999))


def patches(v):
    """Labels of connected field of one sign above 30 G, 4 pixels or more"""
    import physics as P
    w = np.abs(v) * (np.abs(v) > 30) * (P.R < .95)
    (a, n), (b, m) = (ndimage.label((w > 0) & (s * v > 0)) for s in (1, -1))
    lab = np.where(a > 0, a, np.where(b > 0, b + n, 0))
    keep = np.bincount(lab.ravel(), minlength=n + m + 1) >= 4
    keep[0] = False
    new = np.cumsum(keep) * keep
    lab = new[lab]
    i = np.arange(1, lab.max() + 1)
    return lab, w, ndimage.sum(w, lab, i), np.array(ndimage.center_of_mass(w, lab, i)) * P.KM / 1000


def relation(r, lab, w):
    """Mean of the pairs' log odds over all places of the one patch and the other: matrix, patches from 0"""
    n = lab.max() + 1
    A, B = np.zeros(n * n), np.zeros(n * n)
    for k, s in enumerate(OFFSETS):
        q, u = shifted(lab, s), np.minimum(w, shifted(w, s))
        on = (lab > 0) & (q > 0) & (lab != q)
        key = lab[on] * n + q[on]
        A += np.bincount(key, u[on] * r[k][on], n * n)
        B += np.bincount(key, u[on], n * n)
    A, B = (x.reshape(n, n)[1:, 1:] for x in (A, B))
    A, B = A + A.T, B + B.T
    return np.where(B > 0, A / np.maximum(B, 1e-9), np.nan)


def one(q):
    """Of one day, per version: histograms of the pairs' log odds, for alike pairs in each distance group (each adding up to 1) and for opposite ones (both groups together 1)"""
    V = scoring()
    import score as S
    import truth as T
    day, names = q
    v = T.field(day)
    if S.areas(v, v)["area"] <= .002:
        return None
    lab, w, flux, at = patches(v)
    sign = np.sign(ndimage.sum(v, lab, np.arange(1, len(flux) + 1)))
    mean = lambda o: ndimage.sum(w * o, lab, np.arange(1, len(flux) + 1)) / flux  # noqa: E731
    one_, week = (np.load(V.OUT / f"{n}_{day}.npy")[0].astype(np.float32) for n in ("one", "model"))
    unsure = np.abs(mean(week)) < np.log(4)
    R = {"today, one image": alike(*np.meshgrid(mean(one_), mean(one_))), "today, week": alike(*np.meshgrid(mean(week), mean(week)))}
    R["today, place by place"] = relation([alike(one_, shifted(one_, s)) for s in OFFSETS], lab, w)  # averaged as the pairs' answers are
    for n in names:
        o = np.load(OUT / n / f"{day}.npy").astype(np.float32) / 20
        R[n], R[f"{n}, its signs"] = relation(o[2:], lab, w), alike(*np.meshgrid(mean(o[0]), mean(o[0])))
        R[f"{n}, distance alone"] = relation([np.full_like(x, x[w > 0].mean()) for x in o[2:]], lab, w)  # what the lie of the patches gives away by itself
    far = np.linalg.norm(at[:, None] - at[None], axis=2)
    ok = np.triu(unsure[:, None] & unsure[None], 1) & (far < 50) & np.all([np.isfinite(r) for r in R.values()], 0)
    weight, same = np.minimum(flux[:, None], flux[None]) * ok, sign[:, None] == sign[None]
    out = {}
    for n, r in R.items():
        H = []
        for lo, hi in BINS:
            for m in (same, ~same):
                k = (far >= lo) & (far < hi) & m & ok
                H.append(np.histogram(np.clip(r[k], -7.99, 7.99), EDGES, weights=weight[k])[0])
        both = max(H[1].sum() + H[3].sum(), 1e-9)
        out[n] = np.stack([H[0] / max(H[0].sum(), 1e-9), H[1] / both, H[2] / max(H[2].sum(), 1e-9), H[3] / both])
    return T.stretch(day)[0], out, dict(pairs=int(ok.sum()), reached=float(ok.sum() / max(np.triu(unsure[:, None] & unsure[None] & (far < 50), 1).sum(), 1)), alike=float((weight * same).sum() / weight.sum()))


def right_opposite(H, level):
    """H: 4 histograms; level: how many of the alike pairs must be right in each group -> share of the opposite pairs right"""
    out = 0
    for g in (0, 1):
        s, o = H[2 * g], H[2 * g + 1]
        below = np.cumsum(s) / max(s.sum(), 1e-9)  # share of the alike pairs under each edge: they would be called opposite
        out += np.interp(1 - level[g], np.concatenate([[0], below]) + np.arange(len(s) + 1) * 1e-12, np.concatenate([[0], np.cumsum(o)]))
    return out / (H[1].sum() + H[3].sum())


def area(H):
    out = []
    for g in (0, 1):
        s, o = (h / h.sum() for h in H[2 * g:2 * g + 2])
        out.append(float((s * (np.cumsum(o) - o / 2)).sum()))
    return out


def test(*names, cpus=4):
    which, names = "test" if "--test" in names else "choose", [n for n in names if n != "--test"]
    with ProcessPoolExecutor(int(cpus)) as p:
        R = [r for r in p.map(one, [(d, names) for d in chosen(which)]) if r]
    s = np.array([r[0] for r in R])
    u = np.unique(s)
    print(len(R), "days,", len(u), "stretches;", {k: round(float(np.mean([r[2][k] for r in R])), 3) for k in R[0][2]})
    H = {n: np.stack([np.mean([r[1][n] for r in R if r[0] == t], 0) for t in u]) for n in R[0][1]}
    zero = len(EDGES) // 2

    def level(h):
        return [h[2 * g, zero:].sum() / h[2 * g].sum() for g in (0, 1)]
    now, rng = "today, one image", np.random.default_rng(0)
    draws = rng.integers(len(u), size=(2000, len(u)))
    for n in H:
        m, m0 = H[n].mean(0), H[now].mean(0)
        a = right_opposite(m, level(m0))
        b = [right_opposite(H[n][d].mean(0), q := level(H[now][d].mean(0))) - right_opposite(H[now][d].mean(0), q) for d in draws]
        print(f"{n:28} opposite pairs right {a:.3f}, gain {a - right_opposite(m0, level(m0)):+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]; alike right {level(m0)[0]:.3f} {level(m0)[1]:.3f}; area under curve", *(f"{x:.3f}" for x in area(m)))



def solve(o, r, strength, gain=2., lean=0., rounds=30):
    """The whole Sun at once: every place weighs its own log odds for plus (o) against what its 64 neighbours say through the pairs (r), again and again until all agree (loopy belief propagation, damped).
    gain: how much all neighbours together count; lean: added to the pairs' log odds, since they were taught with as many opposite pairs as alike ones; places count by the strength seen there."""
    o, e = o.astype(np.float32), (strength / (strength + 50)).astype(np.float32)
    t = np.tanh(np.clip(r + lean, -4, 4) / 2).astype(np.float32)
    back = [(-dy, -dx) for dy, dx in OFFSETS]
    T_ = [shifted(t[k], back[k]) for k in range(len(OFFSETS))]
    total = sum(shifted(e, s) + shifted(e, q) for s, q in zip(OFFSETS, back))
    b = o.copy()
    for _ in range(rounds):
        m = np.tanh(b / 2)
        said = sum(shifted(e, s) * np.arctanh(t[k] * shifted(m, s)) + shifted(e, q) * np.arctanh(T_[k] * shifted(m, q)) for k, (s, q) in enumerate(zip(OFFSETS, back)))
        b = .5 * b + .5 * (o + gain * 2 * said / np.maximum(total, 1e-3))
    return b


def solved(q):
    import score as S
    import truth as T
    day, name, own, ways = q
    v = T.field(day)
    if S.areas(v, v)["area"] <= .002:
        return None
    a = np.load(OUT / name / f"{day}.npy").astype(np.float32) / 20
    u, s = np.load(scoring().OUT / f"one_{day}.npy").astype(np.float32)
    o = {"one": u, "week": np.load(scoring().OUT / f"model_{day}.npy")[0].astype(np.float32), "new": a[0]}[own]
    out = {"as it is": S.scores(o, s, v)}
    for g, c in ways:
        out[f"gain {g}, lean {c}"] = S.scores(solve(o, a[2:], s, g, c), s, v)
    return T.stretch(day)[0], {k: (x["right"], x["regions"], x["outside"]) for k, x in out.items()}


def whole(name, own="one", which="choose", gains="1 3 6", leans="0 .7", every=1, cpus=4):
    """Share of the field right when the whole Sun is solved with the pairs of a network, starting from the signs of one image (one), of the week (week) or the network's own (new)"""
    ways = [(float(g), float(c)) for g in gains.split() for c in leans.split()]
    with ProcessPoolExecutor(int(cpus)) as p:
        R = [r for r in p.map(solved, [(d, name, own, ways) for d in chosen(which)[::int(every)]]) if r]
    s = np.array([r[0] for r in R])
    H = {k: np.stack([np.mean([r[1][k] for r in R if r[0] == t], 0) for t in np.unique(s)]) for k in R[0][1]}
    d0, i = H["as it is"][:, 0], np.random.default_rng(0).integers(len(np.unique(s)), size=(10000, len(np.unique(s))))
    print(name, own, which, len(R), "days")
    for k, h in H.items():
        d = h[:, 0] - d0
        print(f"{k:22} right %.3f, in regions %.3f, outside %.3f; gain {d.mean():+.4f} [%+.4f, %+.4f]" % (*h.mean(0), *np.percentile(d[i].mean(1), [2.5, 97.5])))



def grouped(q):
    """Unsure patches of a day held together by clear relations: right inside a group, and which way round the whole group is"""
    import score as S
    import truth as T
    from scipy.sparse.csgraph import connected_components
    day, name, clear = q
    v = T.field(day)
    if S.areas(v, v)["area"] <= .002:
        return None
    lab, w, flux, _ = patches(v)
    i = np.arange(1, len(flux) + 1)
    true, own = np.sign(ndimage.sum(v, lab, i)), ndimage.sum(w * np.load(scoring().OUT / f"model_{day}.npy")[0].astype(np.float32), lab, i) / flux
    r = np.nan_to_num(relation(np.load(OUT / name / f"{day}.npy")[2:].astype(np.float32) / 20, lab, w))
    unsure = np.abs(own) < np.log(4)
    J = np.where((np.abs(r) > clear) & unsure[:, None] & unsure[None], r, 0)
    n, c = connected_components(J != 0)
    all_, grown, inside, way, before, turned = flux[unsure].sum(), 0, 0, 0, 0, 0
    for g in range(n):
        k = np.flatnonzero(c == g)
        if len(k) < 2:
            continue
        f, j, s = flux[k], J[np.ix_(k, k)], np.zeros(len(k))
        s[np.argmax(f)] = 1
        for _ in range(60):  # signs inside the group from the relations alone, from its strongest patch on
            s = np.tanh(.5 * s + j @ s / 2)
        s = np.where(s >= 0, 1, -1)
        ok = (f * (s == true[k])).sum()
        mine = (f * (np.sign(own[k]) == true[k])).sum()
        t, o = 1 if 2 * ok >= f.sum() else -1, 1 if (f * s * own[k]).sum() >= 0 else -1
        grown, inside, way = grown + f.sum(), inside + max(ok, f.sum() - ok), way + f.sum() * (t == o)
        before, turned = before + mine, turned + max(mine, f.sum() - mine)
    return T.stretch(day)[0], np.array([grown / all_, *(np.array([inside, way, before, turned]) / max(grown, 1e-9))])


def groups(name, which="choose", clear=.7, cpus=4):
    with ProcessPoolExecutor(int(cpus)) as p:
        R = [r for r in p.map(grouped, [(d, name, float(clear)) for d in chosen(which)]) if r]
    s = np.array([r[0] for r in R])
    m = np.mean([np.mean([r[1] for r in R if r[0] == t], 0) for t in np.unique(s)], 0)
    for n, x in zip(("share of the unsure field in groups", "right inside a group, were its way round known", "groups the right way round by the net's own signs", "today inside these groups: right", "today, were each group turned the better way"), m):
        print(f"{n:50} {x:.3f}")


if __name__ == "__main__":
    dict(gather=gather, teach=teach, maps=maps, week=week, mean=mean, test=test, whole=whole, groups=groups)[sys.argv[1]](*sys.argv[2:])
