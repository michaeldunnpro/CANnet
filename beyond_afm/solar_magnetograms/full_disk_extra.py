"""Which commonly available data, added to H-alpha, makes the network of full_disk_net.py better at plus and minus? Days and pictures of full_disk_tokyo.py.

    python beyond_afm/solar_magnetograms/full_disk_extra.py white                  which grey is plus in the magnetic pictures (teaching days only)
    python beyond_afm/solar_magnetograms/full_disk_extra.py train ARM SEED         the current network taught on with the extra pictures -> data/full_disk_extra/
    python beyond_afm/solar_magnetograms/full_disk_extra.py maps ARM [PART PARTS]  its maps of the held-out days -> STORE/maps/ARM
    python beyond_afm/solar_magnetograms/full_disk_extra.py score                  -> data/full_disk_extra.csv
    python beyond_afm/solar_magnetograms/full_disk_extra.py between ARM [PART PARTS] and reach ARM       the mean over 0 to 7 days, with every day that has H-alpha

Fixed before any score was seen:
- Days: those of full_disk_tokyo.py with at least half of the disk scanned and with bright H-alpha patches lying within 2 degrees of the unsigned field. The split is that of
  full_disk_net.days, so neither the first teaching (1996 to 2026) nor this one has seen a held-out stretch or the week on either side of it.
- Arms, all from the same two networks, with the same days, the same tiles and the same STEPS: "ha" (H-alpha alone, the ruler), "calcium", "white" (white light), "wing" (H-alpha
  +0.5 angstrom), "all" (the three together) and "signs". New inputs start with weights of zero. "before" is the current network, never taught on Tokyo's pictures.
- "signs": the polarity of every sunspot is given, as in the Mount Wilson tables of 1917 to 2016, a sign per spot and nothing on its strength or on the field around. Here it is read
  from the magnetic map at the dark spots of the white-light picture, without mistakes, so this arm shows the most that such tables could add. It is scored, like "ha" next to it,
  on the field further than NEAR solar radii from every spot.
- "+ days": the mean of the maps of all days at hand within DAYS days, turned with the Sun to the day of the magnetic map. Nothing is taught for it.
- Score: share of the field with the right plus or minus, per stretch of 28 days over all its days, then the mean of the stretches. Field counts where |field| > 30 and the place is
  inside .9 solar radii; edges of the scan are left out. Differences to "ha" with a bootstrap over stretches; an extra helps if the whole 95 % interval is above zero.
- Second looks: the days since 2021 alone (a new calcium filter came on 9 December 2020), and the field where the network is more than 90 % sure.
- No choice is made on the held-out days. All arms are reported.
"""
import csv
import datetime as dt
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

import full_disk as D
import full_disk_film as F
import full_disk_map as M
import full_disk_net as N
import full_disk_tokyo as T

ARMS = dict(before=(), ha=(), calcium=(2,), white=(3,), wing=(1,), all=(2, 3, 1), signs=("signs",))
OUT, STEPS, DAYS, NEAR, EDGE, LEAST = D.X.DATA / "full_disk_extra", 1500, 3, .04, .9, 30
GAIN = {0: 5, 1: 5, 2: 5, 3: 8}
PLUS = 1  # white is plus in the magnetic pictures: on 40 teaching days it falls where the current network says plus for .75 of the field (white())
R = np.hypot(*D.GRID)


def days(use):
    out = []
    for q in json.loads((T.STORE / "log.json").read_text()).values():
        d = dt.datetime.strptime(q["day"], "%Y%m%d").date()
        if "drop" not in q and q["covered"] >= .5 and abs(q["fit"][0][1]) <= 2 and T.use(d) == use:
            out.append((q["day"], d, M.tilt(dt.datetime.fromisoformat(q["time"]))))
    return sorted(out)


def field(a):
    """Magnetic map, zero where nothing was scanned, at the edges of the scan and near the limb"""
    v = a[4].astype(np.float32) - 128
    empty = D.ndimage.binary_opening(np.abs(v) < 2, np.ones((9, 9)))
    return np.where(D.ndimage.binary_dilation(empty, iterations=6) | (R > .93), 0, v) * PLUS


def spots(a, v):
    """Sign of the field at each dark spot of the white-light picture, painted a little wider than the spot; zero elsewhere"""
    dark, n = D.ndimage.label((D.ndimage.gaussian_filter(a[3].astype(np.float32), 1) < 88) & (R < .93))
    k = np.arange(1, n + 1)
    m, size = D.ndimage.mean(v, dark, k), D.ndimage.sum(dark > 0, dark, k)
    s = np.r_[0, np.where((size >= 6) & (np.abs(m) > LEAST), np.sign(m), 0)][dark].astype(np.int8)
    return D.ndimage.maximum_filter(s, 7) + D.ndimage.minimum_filter(s, 7)


def pictures(a, v, arm):
    return {0: (a[0] / 100).astype(np.float16)} | {k: spots(a, v) if k == "signs" else a[k].copy() for k in arm}


class Tiles(N.Tiles):
    """As in full_disk_net, with more pictures: H-alpha, field and extra pictures of each day"""
    def __init__(self, days, arm):
        self.Q, self.E, self.arm = [], [], ARMS[arm]
        y, x = D.GRID
        for day, when, b0 in days:
            a = np.load(T.STORE / f"{day}.npy")
            v = field(a)
            w = np.minimum(np.abs(v), 127) * (R < .85) * (np.abs(v) > 40) * (np.abs(N.latitude(y, x, b0)) < 45)
            w = D.ndimage.uniform_filter(w, 41)[::8, ::8].ravel()
            if w.max() > 2:
                E = pictures(a, v, self.arm)
                self.Q.append((E[0], v.astype(np.int16), b0, when, np.cumsum(w ** .5 * (w > 1)).astype(np.float32), v.shape[0] // 8 + (v.shape[0] % 8 > 0)))
                self.E.append(E)

    def draw(self, k, rng, jitter=True):
        _, v, b0, when, _, _ = self.Q[k]
        i, j, south = self.place(k, rng)
        x = tile(self.E[k], self.arm, i, j, south, b0, when)
        n = 0
        for c in (0, *self.arm):
            if c != "signs":
                x[n:n + 4] = x[n:n + 4] * rng.uniform(.7, 1.4) + rng.uniform(-.2, .2) * x[6]
            n += 4 if n else 7
        return x, N.truth(v, i, j, south, when, b0)


def tile(E, arm, i, j, south, b0, when):
    """The channels of full_disk_net.tile, then four for every extra picture (signs: against the usual leading one)"""
    x = [N.tile(E[0], i, j, south, b0)]
    on = x[0][6]
    for c in arm:
        a = N.cut(E[c], i, j, N.SIZE)
        if c == "signs":
            a = a * 2 * float(N.cycle(when, N.latitude((i - D.HALF + .5) * D.STEP, (j - D.HALF + .5) * D.STEP, b0)))
        else:
            a = np.where(a > 0, np.clip((a / 100 - 1) * GAIN[c], -3, 3), 0)
        a = a[::-1] if south else a
        x.append(np.stack([a[p::2, q::2] for p in (0, 1) for q in (0, 1)]) * on)
    return np.concatenate(x).astype(np.float32)


def start(arm, seed):
    """One of the current networks, its first layer widened by inputs with weights of zero"""
    q = {k: v.float() for k, v in torch.load(N.KEEP / f"s{seed}.pt").items()}
    net, a = N.Net(q["down.0.0.weight"].shape[0]), q["down.0.0.weight"]
    n = 7 + 4 * len(ARMS[arm])
    net.down[0][0] = nn.Conv2d(n, a.shape[0], 3, padding=1, bias=False)
    q["down.0.0.weight"] = torch.cat([a, torch.zeros(a.shape[0], n - 7, 3, 3)], 1)
    net.load_state_dict(q)
    return net


def train(arm, seed, batch=16):
    seed = int(seed)
    torch.manual_seed(seed)
    rng, H, net = np.random.default_rng(seed), Tiles(days("teach"), arm), start(arm, seed)
    print(arm, seed, len(H.Q), "days", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS)
    order, t0, L = [], time.time(), []
    net.train()
    for b in range(STEPS):
        while len(order) < batch:
            order += rng.permutation(len(H.Q)).tolist()
        q, order = [H.draw(k, rng) for k in order[:batch]], order[batch:]
        x, y = (torch.from_numpy(np.stack([a[i] for a in q])) for i in (0, 1))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            p = net(x)
        l = N.loss(p.float(), y)  # noqa: E741
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        sch.step()
        L.append(l.item())
        if (b + 1) % 100 == 0:
            print(arm, seed, b + 1, f"loss in teaching {np.mean(L[-100:]):.3f} {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(exist_ok=True)
    torch.save({k: v.half() for k, v in net.state_dict().items()}, OUT / f"{arm}_s{seed}.pt")


def nets(arm):
    out = []
    for s in (0, 1):
        n = start(arm, s)
        if arm != "before":
            n.load_state_dict({k: v.float() for k, v in torch.load(OUT / f"{arm}_s{s}.pt").items()})
        out.append(n.eval())
    return out


def log_odds(E, arm, when, b0, nets):
    """As full_disk_map.log_odds, with extra pictures and tiles half a tile apart: log odds for plus, a value per two pixels"""
    n, h = N.SIZE // 2, N.SIZE // 4
    w = np.outer(*[np.sin(np.pi * (np.arange(n) + .5) / n) ** 2] * 2)
    A, W = np.zeros((2, D.HALF + n, D.HALF + n))
    P = [(i, j) for i in range(26, 2 * D.HALF, n) for j in range(26, 2 * D.HALF, n) if np.hypot(i - D.HALF, j - D.HALF) * D.STEP < 1.1]
    lat = [float(N.latitude((i - D.HALF + .5) * D.STEP, (j - D.HALF + .5) * D.STEP, b0)) for i, j in P]
    lat = [q if np.isfinite(q) else i - D.HALF for q, (i, j) in zip(lat, P)]
    X = torch.from_numpy(np.stack([tile(E, arm, i, j, q < 0, b0, when) for (i, j), q in zip(P, lat)]))
    for (i, j), q, o in zip(P, lat, torch.stack([N.predict(m, X) for m in nets]).mean(0).numpy()):
        s = np.s_[i // 2 - h + h:i // 2 + n, j // 2 - h + h:j // 2 + n]
        A[s] += (o[::-1] if q < 0 else o) * float(N.cycle(when, q)) * w
        W[s] += w
    return (A / np.maximum(W, 1e-9))[h:h + D.HALF, h:h + D.HALF]


def maps(arm, part=0, parts=1):
    out, m = T.STORE / "maps" / arm, nets(arm)
    out.mkdir(exist_ok=True, parents=True)
    for day, when, b0 in days("check")[int(part)::int(parts)]:
        a = np.load(T.STORE / f"{day}.npy")
        np.save(out / f"{day}.npy", log_odds(pictures(a, field(a), ARMS[arm]), ARMS[arm], when, b0, m).astype(np.float16))


def white():
    """The one free sign: on 40 teaching days, how often white falls where the current network, never taught on these pictures, says plus"""
    Q, m = days("teach"), nets("before")
    s = []
    for k in np.random.default_rng(0).permutation(len(Q))[:40]:
        day, when, b0 = Q[k]
        a = np.load(T.STORE / f"{day}.npy")
        v = F.halves(field(a) * PLUS) * (F.halves(R) < EDGE)
        o = log_odds(pictures(a, v, ()), (), when, b0, m)
        w = np.abs(v) * (np.abs(v) > LEAST)
        s.append([(w * ((o > 0) == (v > 0))).sum(), w.sum(), when.year])
    s = np.array(s)
    print(f"white is where the network says plus: {s[:, 0].sum() / s[:, 1].sum():.3f} of the field;", {int(y): round(float(s[s[:, 2] == y, 0].sum() / s[s[:, 2] == y, 1].sum()), 2) for y in np.unique(s[:, 2])})


def measured(day):
    a = np.load(T.STORE / f"{day}.npy")
    v, on = field(a), F.halves(R) < EDGE
    p = spots(a, v)
    far = F.halves((D.ndimage.distance_transform_edt(p == 0) * D.STEP).astype(np.float32)) > NEAR if p.any() else on
    v = F.halves(v) * on
    return v, np.abs(v) * (np.abs(v) > LEAST), far


def hours():
    return {k: dt.datetime.fromisoformat(q["time"]) for f in ("log.json", "between.json") if (T.STORE / f).exists() for k, q in json.loads((T.STORE / f).read_text()).items() if "time" in q}


def mean_map(folder, day, b0, near, hour):
    """Mean log odds of a day and of other days, each turned with the Sun to that day"""
    o, n = np.load(folder / f"{day}.npy").astype(np.float32), 1
    for q in near:
        h = (hour[q] - hour[day]).total_seconds() / 3600
        o, n = o + F.back(np.load(folder / f"{q}.npy").astype(np.float32), b0, h), n + F.back(np.ones((D.HALF, D.HALF), np.float32), b0, h)
    return o / n


def score_day(k):
    Q, hour = days("check"), hours()
    (day, when, b0), K = Q[k], T.STORE / "maps"
    v, w, far = measured(day)
    near, out = [q[0] for q in Q if q[0] != day and abs((q[1] - when).days) <= DAYS], []
    lead = v * N.cycle(when, N.latitude(*(F.halves(g) for g in D.GRID), b0)) > 0
    for arm in ARMS:
        if len(list(K.glob(f"{arm}/*.npy"))) < len(Q):
            continue
        for lab in ("", " + days") if arm != "signs" else ("",):
            o = mean_map(K / arm, day, b0, near if lab else (), hour)
            ok, sure = (o > 0) == (v > 0), np.abs(o) > np.log(9)
            out.append(dict(day=day, stretch=when.toordinal() // 28, arm=arm + lab, days=len(near) if lab else 0, field=w.sum(), right=(w * ok).sum(), field_far=(w * far).sum(),
                            right_far=(w * ok * far).sum(), sure=(w * sure).sum(), right_sure=(w * ok * sure).sum(), leading=(w * lead).sum()))
    return out


def score():
    Q = days("check")
    with ProcessPoolExecutor(4) as p:
        row = [q for r in p.map(score_day, range(len(Q)), chunksize=8) for q in r]
    with open(D.X.DATA / "full_disk_extra.csv", "w", newline="") as f:
        c = csv.DictWriter(f, row[0])
        c.writeheader()
        c.writerows({k: round(float(v), 1) if isinstance(v, (float, np.floating)) else v for k, v in q.items()} for q in row)
    print(len(Q), "days,", len({q["stretch"] for q in row}), "stretches")
    ruler = "ha" if any(q["arm"] == "ha" for q in row) else "before"
    for lab, keep in (("all days", lambda q: True), ("since 2021", lambda q: q["day"] > "20201209")):
        share = {}
        for arm in dict.fromkeys(q["arm"] for q in row):
            for a, b, tag in (("right", "field", ""), ("right_far", "field_far", ", away from spots"), ("right_sure", "sure", ", where sure"), ("sure", "field", ", share sure"), ("leading", "field", ", all leading")):
                L = [q for q in row if q["arm"] == arm and keep(q)]
                S = sorted({q["stretch"] for q in L})
                share[arm + tag] = np.array([sum(q[a] for q in L if q["stretch"] == s) / max(sum(q[b] for q in L if q["stretch"] == s), 1) for s in S])
        print("==", lab, len(S), "stretches")
        rng = np.random.default_rng(0)
        B = rng.integers(0, len(S), (4000, len(S)))
        ci = lambda d: f"[{np.quantile(d[B].mean(1), .025):+.3f}, {np.quantile(d[B].mean(1), .975):+.3f}]"  # noqa: E731, B023
        for n, d in share.items():
            if ", all leading" in n and n != f"{ruler}, all leading" or "share sure" in n and "days" in n:
                continue
            first = ruler + (n[n.index(","):] if "," in n else "")
            e = d - share[first]
            print(f"{n:32s} {d.mean():.3f} {ci(d)}" + ("" if n == first or "leading" in n else f"   minus {first}: {e.mean():+.3f} {ci(e)}, better in {(e > 0).sum()} of {len(e)}"))


def between(arm, part=0, parts=1):
    """Maps of the held-out days' neighbours that have H-alpha only, next to those of maps()"""
    out, m, hour = T.STORE / "maps" / f"{arm}_every_day", nets(arm), hours()
    out.mkdir(exist_ok=True, parents=True)
    for f in sorted((T.STORE / "between").glob("*.npy"))[int(part)::int(parts)]:
        if (out / f.name).exists():
            continue
        t = hour[f.stem]
        np.save(out / f.name, log_odds({0: (np.load(f) / 100).astype(np.float16)}, (), t.date(), M.tilt(t), m).astype(np.float16))
    for day, *_ in days("check"):
        if not (out / f"{day}.npy").exists():
            (out / f"{day}.npy").symlink_to(T.STORE / "maps" / arm / f"{day}.npy")


def reach_day(q):
    arm, k = q
    (day, when, b0), hour, folder = days("check")[k], hours(), T.STORE / "maps" / f"{arm}_every_day"
    v, w, _ = measured(day)
    out = dict(day=day, stretch=when.toordinal() // 28, arm=arm, field=float(w.sum()))
    for n in range(8):
        near = [f.stem for f in folder.glob("*.npy") if f.stem != day and abs((dt.datetime.strptime(f.stem, "%Y%m%d").date() - when).days) <= n]
        o = mean_map(folder, day, b0, near, hour)
        out |= {f"right_{n}": float((w * ((o > 0) == (v > 0))).sum()), f"images_{n}": 1 + len(near)}
    return out


def reach(arm):
    """How far the averaging goes: all days with H-alpha within 0 to 7 days, which no teaching image is (looked at after the first "+ days" score)"""
    with ProcessPoolExecutor(4) as p:
        row = list(p.map(reach_day, [(arm, k) for k in range(len(days("check")))], chunksize=8))
    with open(D.X.DATA / f"full_disk_extra_reach_{arm}.csv", "w", newline="") as f:
        c = csv.DictWriter(f, row[0])
        c.writeheader()
        c.writerows(row)
    S = sorted({q["stretch"] for q in row})
    X = np.array([[sum(q[f"right_{n}"] for q in row if q["stretch"] == s) / sum(q["field"] for q in row if q["stretch"] == s) for s in S] for n in range(8)])
    B = np.random.default_rng(0).integers(0, len(S), (4000, len(S)))
    for n in range(8):
        d = (X[n] - X[0])[B].mean(1)
        print(f"{arm}, within {n} days, {np.mean([q[f'images_{n}'] for q in row]):.1f} images: {X[n].mean():.3f}, minus one image {(X[n] - X[0]).mean():+.3f} [{np.quantile(d, .025):+.3f}, {np.quantile(d, .975):+.3f}]")


if __name__ == "__main__":
    dict(white=white, train=train, maps=maps, score=score, between=between, reach=reach)[sys.argv[1]](*sys.argv[2:])
