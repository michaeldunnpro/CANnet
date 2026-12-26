"""Leading or following side from a calcium picture alone, for years without magnetograms; and the question of lead_follow.py asked with it.

Calcium K shows where the field is strong, and hardly takes part in the effect that lead_follow.py found in H-alpha. So it can be the ruler for the strength. For the sides, a small network learns from the shape of a region
in calcium which part leads. It never sees H-alpha, so what it says of the sides owes nothing to H-alpha's brightness.

    python beyond_afm/solar_history/calcium_side.py gather           teaching set: Kanzelhoehe's calcium against SDO since 2010, and Kitt Peak's and SDO's field dressed up as calcium -> /dev/shm/calcium_side
    python beyond_afm/solar_history/calcium_side.py teach a          (and b) 2500 steps, some 25 minutes each -> data/calcium_side
    python beyond_afm/solar_history/calcium_side.py check            recent years: the effect with the network's sides beside the effect with the measured ones

Network a is taught on 28-day stretches whose number leaves 1 or 2 when divided by 5, network b on 3 or 4; those that leave 0 are kept aside, as everywhere in this project. In `check` a day is judged only by networks not
taught on its stretch.
Fit. H-alpha brightness of plage (within .75 radii, 4 to 40 degrees from the equator, away from spots), as one function a year of the calcium at the place and around it and of the angle of view. From what is left a slip between
the two pictures is taken out day by day (shift, stretch, turn), and a difference in contrast. Then, within each region: left over = side x (middle + slope x sine of the region's longitude) + the same for the place's distance west of the region's middle,
which takes up anything that goes with east and west within a region and not with the sides. The networks may lean on east and west too. So they are also shown the mirror picture, where the shapes are the same and east and
west are not; the mean of both answers rests on shape alone. `side` is what the network expects, between -1 (surely following) and +1 (surely leading); if its odds are honest, the slope comes
out unweakened. Per cent of the mean excess of plage in H-alpha; 95 % intervals by drawing stretches.
"""
import datetime as dt
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch import nn

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("solar_evolution", "solar_magnetograms")]
import full_disk_map as M  # noqa: E402
import full_disk_strength as W  # noqa: E402
import lead_follow as L  # noqa: E402
import physics as P  # noqa: E402

G, STORE, SET = ndimage.gaussian_filter, Path(__file__).resolve().parents[1] / "data" / "calcium_side", Path("/dev/shm/calcium_side")
Y, X = (np.mgrid[:205, :205] - 102) / 100.
R = np.hypot(X, Y)
MU = np.sqrt(np.maximum(1 - R**2, 0))
SWAPPED = {"19740726", "19750428", "19800730", "19830701", "19830702", "19880722", "19881220", "19890815"}  # archive_audit.py


def half(a):
    return a.reshape(205, 2, 205, 2).mean((1, 3))


def number(day):
    return dt.datetime.strptime(day, "%Y%m%d").toordinal() // 28


# Teaching set

def calcium(day):
    import full_disk_today as K
    f = K.STORE / f"c_{day}.npz"
    c = np.load(f)["a"][0].astype(np.float32) if f.exists() else np.zeros(1)
    return np.where(c > 0, L.flat(c / np.median(c[c > 0])), 0) if c.max() > 0 else None


def of_today(day):
    import full_disk_today as K
    import truth as T
    c = calcium(day)
    return day, str(K.time(day)), half(np.nan_to_num(T.field(day)).astype(np.float32)), None if c is None else half(c)


def of_kitt_peak(q):
    import full_disk_two_films as F
    return *q, half(np.nan_to_num(F.field(q[0])).astype(np.float32)), None


def gather():
    import full_disk_two_films as F
    import truth as T
    A = [d for d in T.measured() if number(d) % 5]
    B = [(d, t) for d, t in sorted(F.times().items()) if (F.T.STORE / "field" / f"{d}.npy").exists() and number(d) % 5 and d not in SWAPPED]
    with ProcessPoolExecutor(3) as p:
        Q = list(p.map(of_today, A, chunksize=8)) + list(p.map(of_kitt_peak, B, chunksize=8))
    SET.mkdir(exist_ok=True)
    (SET / "days.json").write_text(json.dumps([(d, t, c is not None) for d, t, _, c in Q]))
    np.savez(SET / "maps.npz", v=np.array([np.clip(q[2], -3000, 3000) for q in Q]).astype(np.int16), c=np.array([(np.zeros((205, 205)) if q[3] is None else q[3]) * 1000 for q in Q]).clip(-2000, 4000).astype(np.int16))
    print(len(A), "days of SDO,", len(B), "of Kitt Peak,", sum(q[3] is not None for q in Q), "with calcium")


# Network

def globe(b0):
    b = np.radians(b0)
    return np.degrees(np.arcsin(np.clip(Y * np.cos(b) + MU * np.sin(b), -1, 1))), np.arctan2(X, MU * np.cos(b) - Y * np.sin(b))


def even(c):
    """Films and filters differ in contrast: in units of the brightness at which the brightest 2 % of the disk begin"""
    return c / max(np.percentile(G(c, .5)[R < .8], 98), 1e-3)


def inputs(c, b0, south):
    """Calcium, the same blurred, latitude, sine of longitude, angle of view, disk; for the southern half turned upside down, so that the equator always lies the same way"""
    (lat, lon), on = globe(b0), R < .93
    s = np.clip(c, -1, 4) * on
    x = np.stack([s, G(s, 4) * 3, lat / 30 * on, np.sin(lon) * on, MU * on, on * 1.]).astype(np.float32)
    if south:
        x = x[:, ::-1].copy()
        x[2] *= -1
    return x


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class Net(nn.Module):
    def __init__(s, w=16):
        super().__init__()
        c = [w, 2 * w, 4 * w, 6 * w]
        s.d = nn.ModuleList([block(a, b) for a, b in zip([6] + c[:-1], c)])
        s.u = nn.ModuleList([block(a + b, b) for a, b in ((c[3], c[2]), (c[2], c[1]), (c[1], c[0]))])
        s.o, s.p = nn.Conv2d(w, 1, 1), nn.MaxPool2d(2)

    def forward(s, x):
        h, z = [], x
        for i, d in enumerate(s.d):
            z = d(s.p(z) if i else z)
            h.append(z)
        for u, k in zip(s.u, h[-2::-1]):
            z = u(torch.cat([nn.functional.interpolate(z, size=k.shape[-2:], mode="nearest"), k], 1))
        return s.o(z)[:, 0]


class Days:
    def __init__(s, fold):
        z = np.load(SET / "maps.npz")
        s.v, s.c = z["v"], z["c"]
        Q = [(i, dt.datetime.fromisoformat(t), c) for i, (d, t, c) in enumerate(json.loads((SET / "days.json").read_text()))
             if number(d) % 5 in fold and np.abs(s.v[i].astype(np.float32)[R < .8]).clip(max=500).mean() > 9]
        s.n, s.Q = len(Q), [q for q in Q if q[2]] * 3 + Q  # real calcium oftener

    def draw(s, rng):
        i, t, real = s.Q[rng.integers(len(s.Q))]
        v, b0 = s.v[i].astype(np.float32), M.tilt(t)
        if real and rng.random() < .8:
            c = s.c[i] / 1000.
        else:  # the field's strength dressed up as calcium, spots dark
            a = np.abs(v)
            c = np.minimum(a, 400) ** rng.uniform(.45, .9)
            c = G(c / (np.percentile(c[R < .8], 98) + 1e-6), rng.uniform(.3, .8))
            c -= ndimage.zoom(ndimage.median_filter(c[::5, ::5], 9), 5, order=1)
            c = c - (G(a, .6) > rng.uniform(600, 900)) * rng.uniform(0, 1.2) * c.max() * .4
        south, (lat, _) = rng.random() < .5, globe(b0)
        y = v * W.leading(t, lat) * ((lat < 0) if south else (lat > 0)) * (R < .85)
        c = even(c)
        c = np.sign(c) * np.abs(c) ** rng.uniform(.7, 1.3)
        if rng.random() < .7:
            c = G(c, rng.uniform(0, 1))
        c = c * rng.uniform(.7, 1.4) + G(rng.normal(size=c.shape), rng.uniform(.4, 1)) * rng.uniform(0, .12) + rng.uniform(-.15, .15) * X + rng.uniform(-.1, .1) * Y
        x, y = inputs(c, b0, south), (y[::-1].copy() if south else y).astype(np.float32)
        if rng.random() < .8:
            a, z = rng.uniform(-.09, .09), rng.uniform(.93, 1.07, 2)
            m = np.array([[np.cos(a) * z[0], -np.sin(a)], [np.sin(a), np.cos(a) * z[1]]])
            o = np.array([102, 102]) - m @ np.array([102, 102]) + rng.uniform(-2, 2, 2)
            x[:2], y = [ndimage.affine_transform(q, m, o, order=1) for q in x[:2]], ndimage.affine_transform(y, m, o, order=0)
        return x, y


def teach(name, steps=2500):
    fold, steps = dict(a=(1, 2), b=(3, 4))[name], int(steps)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rng, T, net, H, t0 = np.random.default_rng(fold[0]), Days(fold), Net(), [], time.time()
    print(name, T.n, "days", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.03)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    for b in range(steps):
        x, y = (torch.from_numpy(np.stack(q)) for q in zip(*[T.draw(rng) for _ in range(6)]))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            p = net(x)
        p, w = p.float(), y.abs().clamp(max=300) * (y.abs() > 30)
        loss = (w * nn.functional.binary_cross_entropy_with_logits(p, (y > 0).float(), reduction="none")).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        sch.step()
        H.append((loss.item(), float((w * ((p > 0) == (y > 0))).sum() / w.sum())))
        if (b + 1) % 100 == 0:
            print(name, b + 1, "loss %.3f right %.3f" % tuple(np.mean(H[-100:], 0)), f"{time.time() - t0:.0f} s", flush=True)
    STORE.mkdir(exist_ok=True)
    torch.save(net.state_dict(), STORE / f"{name}.pt")


def nets(names="ab"):
    out = []
    for n in names:
        q = Net()
        q.load_state_dict(torch.load(STORE / f"{n}.pt"))
        out.append(q.eval())
    return out


def sides(c, t, N):
    """What networks N expect at each place of a calcium map (205 x 205): -1 surely following, +1 surely leading"""
    b0, c = M.tilt(t), even(c)
    with torch.no_grad():
        p = np.mean([n(torch.from_numpy(np.stack([inputs(c, b0, False), inputs(c, b0, True)]))).numpy() for n in N], 0)
    return np.tanh(np.where(globe(b0)[0] > 0, p[0], p[1][::-1]) / 2)


# The question

TERMS, SLIP, (REGION, SINE, WEST, SIDE, SHAPE, TRUE, FIELD) = slice(1, 14), slice(14, 20), range(20, 27)


def places(h, c, t, N, v=None, least=.25, near=.12):
    """One row a place of plage: H-alpha h, 13 terms of calcium c and the view, 6 slopes for slips, region, sine of its longitude, distance west of its middle (10 degrees), side by the networks, the part of it that rests on shape alone, side as measured, field"""
    lat, lon, mu = P.places(M.tilt(t))
    lat, lon, c = np.degrees(lat), np.degrees(lon), np.nan_to_num(c)
    c = c / max(np.percentile(G(half(c), .5)[R < .8], 98), 1e-3)
    c1, lab, side = G(c, 1), ndimage.label(G(c, 8) > near)[0], sides(half(c), t, N)
    shape = (side + sides(half(c)[:, ::-1], t, N)[:, ::-1]) / 2  # in the mirror picture the shapes are the same, east and west are not
    side, shape = (np.kron(q, np.ones((2, 2))) for q in (side, shape))
    k = (P.R < .75) & (c1 > least) & (np.abs(lat) > 4) & (np.abs(lat) < 40) & (lab > 0) & (ndimage.distance_transform_edt(c1 > -.2) > 5) & np.isfinite(h)
    if k.sum() < 100:
        return None
    w, n = (np.clip(c1, 0, 3) * k).ravel(), lab.max() + 1
    mid = (np.bincount(lab.ravel(), w * lon.ravel(), n) / np.maximum(np.bincount(lab.ravel(), w, n), 1e-6))[lab]
    gy, gx = np.gradient(c1)
    c2, c4, c8, c16 = (G(c, q) for q in (2, 4, 8, 16))
    vs = np.zeros_like(c1) if v is None else G(v, 1)
    one = np.ones_like(c1)
    return np.stack([h, one, c1, c1**2, c1**3, c2, c4, c8, c16, mu, mu**2, c1 * mu, c4 * mu, ndimage.laplace(c1), gx, gy, gx * P.X, gy * P.Y, gx * P.Y, gy * P.X,
                     lab, np.sin(np.radians(mid)), (lon - mid) / 10, side, shape, np.sign(vs) * W.leading(t, lat), vs], -1)[k].astype(np.float32)


def left(D):
    """D: (day, stretch, rows). What calcium does not foretell, in units of the year's mean excess of plage"""
    years, out = {}, []
    for q in D:
        years.setdefault(q[0][:4], []).append(q)
    for Q in years.values():
        A = np.concatenate([a for _, _, a in Q]).astype(float)
        b, m = np.linalg.lstsq(A[:, TERMS].T @ A[:, TERMS], A[:, TERMS].T @ A[:, 0], rcond=None)[0], A[:, 0].mean()
        for _, s, a in Q:
            e, S = a[:, 0] - a[:, TERMS] @ b, a[:, SLIP].astype(float)
            S = np.c_[S - S.mean(0), (f := a[:, TERMS] @ b) - f.mean()]  # and the day's own contrast
            S = S / (S.std(0) + 1e-9)
            out.append((s, a, (e - S @ np.linalg.solve(S.T @ S + 1e-3 * len(S) * np.eye(7), S.T @ (e - e.mean()))) / m))
    return out


def effect(O, side, least=100, most=1500, draws=4000):
    """Middle, slope, and the same two for the distance west; each with its interval"""
    T = {}
    for s, a, e in O:
        for g in np.unique(a[:, REGION]):
            k = a[:, REGION] == g
            q, z, u = (a[k, c].astype(float) for c in (side, SINE, WEST))
            if k.sum() < least or q.std() < .05:
                continue
            A = np.stack([q, q * z, u, u * z], -1)
            A, y, w = A - A.mean(0), e[k] - e[k].mean(), min(k.sum(), most) / k.sum()
            p, r, n = T.get(s, (0, 0, 0))
            T[s] = p + w * A.T @ A, r + w * A.T @ y, n + 1
    p, r = (np.stack([q[i] for q in T.values()]) for i in (0, 1))
    i = np.random.default_rng(0).integers(len(T), size=(draws, len(T)))
    B = np.linalg.solve(p[i].sum(1), r[i].sum(1)[..., None])[..., 0]
    a, (lo, hi) = np.linalg.solve(p.sum(0), r.sum(0)), np.percentile(B, [2.5, 97.5], 0)
    return {n: [round(100 * float(x), 1) for x in q] for n, q in zip(("middle", "slope", "west", "west x sine"), zip(a, lo, hi))} | dict(regions=sum(q[2] for q in T.values()), stretches=len(T))


def across(O, side, edges=np.sin(np.radians([-50, -35, -22, -8, 8, 22, 35, 50])), least=100, most=1500, draws=2000):
    """For figures: leading less following side in bands of longitude, half the difference between surely leading and surely following: (mean longitude, value, low, high) in % of the mean excess"""
    T = {}
    for s, a, e in O:
        for g in np.unique(a[:, REGION]):
            k = a[:, REGION] == g
            q, u, z = a[k, side].astype(float), a[k, WEST].astype(float), a[k, SINE][0]
            b = int(np.digitize(z, edges)) - 1
            if k.sum() < least or q.std() < .05 or not 0 <= b < len(edges) - 1:
                continue
            A = np.stack([q, u], -1)
            A, y, w = A - A.mean(0), e[k] - e[k].mean(), min(k.sum(), most) / k.sum()
            p, r, n, m = T.setdefault(b, {}).get(s, (0, 0, 0, 0))
            T[b][s] = p + w * A.T @ A, r + w * A.T @ y, n + 1, m + np.degrees(np.arcsin(z))
    out = []
    for b in sorted(T):
        p, r, n, m = (np.stack([q[i] for q in T[b].values()]) for i in range(4))
        i = np.random.default_rng(0).integers(len(p), size=(draws, len(p)))
        B = np.linalg.solve(p[i].sum(1), r[i].sum(1)[..., None])[:, 0, 0]
        out.append([round(float(x), 1) for x in (m.sum() / n.sum(), *(100 * np.r_[np.linalg.solve(p.sum(0), r.sum(0))[0], np.percentile(B, [2.5, 97.5])]))])
    return out


def recent():
    """Days since 2010 with calcium and a magnetogram, as rows"""
    import full_disk_today as K
    import truth as T
    S = set(T.measured())
    with ProcessPoolExecutor(3) as p:
        return [q for q in p.map(look, [d for d in sorted(f.stem[2:] for f in K.STORE.glob("c_*.npz")) if d in S and (K.STORE / f"h_{d}.npy").exists()], chunksize=4) if q]


def tell(name, m):
    print(f"{name:34}" + "  ".join(f"{n} {m[n][0]:+.1f} [{m[n][1]:+.1f}, {m[n][2]:+.1f}]" for n in ("middle", "slope", "west", "west x sine")), f" {m['regions']} regions, {m['stretches']} stretches", flush=True)


def look(day):
    import full_disk_today as K
    import truth as T
    torch.set_num_threads(1)
    c, f = calcium(day), number(day) % 5
    if c is None:
        return None
    h = np.where(P.R < .95, L.flat(K.read(day).reshape(410, 2, 410, 2).mean((1, 3))), np.nan)
    a = places(h, c, K.time(day), nets("ab" if f == 0 else "b" if f < 3 else "a"), np.nan_to_num(T.field(day)).astype(np.float32))
    return None if a is None else (day, number(day), a)


def check():
    D = recent()
    a, O = np.concatenate([q[2] for q in D]), left(D)
    k, right, out = np.abs(a[:, FIELD]) > 30, (a[:, SIDE] > 0) == (a[:, TRUE] > 0), {}
    out["days"], out["right"] = len(D), round(float(right[k].mean()), 3)
    out["says, is right, share"] = [[round(float(x), 3) for x in ((1 + np.abs(a[q, SIDE]).mean()) / 2, right[q].mean(), q.sum() / k.sum())] for lo in np.arange(0, 1, .2) for q in [k & (np.abs(a[:, SIDE]) >= lo) & (np.abs(a[:, SIDE]) < lo + .2)] if q.any()]
    print(out)
    for n, c in {"sides as measured": TRUE, "sides by the network": SIDE, "the part that rests on shape": SHAPE}.items():
        out[n] = effect(O, c)
        tell(n, out[n])
    Path(__file__).with_name("calcium_side_check.json").write_text(json.dumps(out, indent=0))


if __name__ == "__main__":
    dict(gather=gather, teach=teach, check=check)[sys.argv[1]](*sys.argv[2:])
