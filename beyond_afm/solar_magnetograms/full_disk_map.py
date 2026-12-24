"""Plus and minus on the whole Sun from one H-alpha image, checked against SDO/HMI.

    python beyond_afm/solar_magnetograms/full_disk_map.py pick                 latest day at least 14 days from every day the network was taught on
    python beyond_afm/solar_magnetograms/full_disk_map.py strength             brightness -> usual field, from the days taught (needs full_disk.py's STORE), into data/
    python beyond_afm/solar_magnetograms/full_disk_map.py map YYYYMMDD         the day's image (Kanzelhoehe Observatory, 2010 on) -> data/full_disk_map_DAY.npz, and the check
    python beyond_afm/solar_magnetograms/full_disk_map.py typical              the same check on all unseen days after 2010 (needs STORE)

Plus and minus come from the network of full_disk_net.py, laid over the disk in overlapping tiles. Strength is only the usual field at that H-alpha
brightness: it knows plage, not how strong a sunspot is. The measured field is read after the map is made and only for the check.
"""
import datetime as dt
import json
import sys

import numpy as np
import torch
from scipy import ndimage

import full_disk as D
import full_disk_net as N

STRIDE, EDGE = 48, 0.95
LOOKUP = D.X.DATA / "full_disk_brightness.json"
BINS = np.r_[0, np.arange(.6, 1.5, .02), 1.6, 1.8, 2.2, 9]


def halves(a):
    return a.reshape(a.shape[0] // 2, 2, -1, 2).mean((1, 3))


def tilt(t):
    """Tilt of the Sun's axis towards us, degrees (Meeus, Astronomical Algorithms, chapter 29)"""
    n = (t - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400
    g = np.radians(357.529 + .98560028 * n)
    s = 280.459 + .98564736 * n + 1.915 * np.sin(g) + .02 * np.sin(2 * g)
    k = 73.6667 + 1.3958333 * (n / 36525 + 1.5)
    return float(np.degrees(np.arcsin(np.sin(np.radians(s - k)) * np.sin(np.radians(7.25)))))


def log_odds(ha, when, b0, nets):
    """Log odds for plus on the disk, a value per two pixels; tiles count less towards their edges"""
    n, h = N.SIZE // 2, N.SIZE // 4
    w1 = np.sin(np.pi * (np.arange(n) + .5) / n) ** 2
    A, W = np.zeros((2, D.HALF + n, D.HALF + n))
    P = [(i, j) for i in range(26, 2 * D.HALF, STRIDE) for j in range(26, 2 * D.HALF, STRIDE) if np.hypot(i - D.HALF, j - D.HALF) * D.STEP < 1]
    lat = [float(N.latitude((i - D.HALF + .5) * D.STEP, (j - D.HALF + .5) * D.STEP, b0)) for i, j in P]
    X = torch.from_numpy(np.stack([N.tile(ha, i, j, q < 0, b0) for (i, j), q in zip(P, lat)]))
    for (i, j), q, o in zip(P, lat, torch.stack([N.predict(m, X) for m in nets]).mean(0).numpy()):
        o = (o[::-1] if q < 0 else o) * float(N.cycle(when, q))
        s = np.s_[i // 2 - h + h:i // 2 + n, j // 2 - h + h:j // 2 + n]  # the sums have a margin of h
        A[s] += o * np.outer(w1, w1)
        W[s] += np.outer(w1, w1)
    return (A / np.maximum(W, 1e-9))[h:h + D.HALF, h:h + D.HALF]


def usual_strength(ha):
    T = json.loads(LOOKUP.read_text())
    return np.interp(ndimage.gaussian_filter(halves(ha), 1), T["brightness"], T["field"])


def strength():
    T = [t for t in N.days() if t[3] == "teach" and t[1].year > 2010]
    s, n, b = np.zeros(len(BINS) - 1), np.zeros(len(BINS) - 1), np.zeros(len(BINS) - 1)
    on = np.hypot(*(halves(g) for g in D.GRID)) < .85
    for k in np.random.default_rng(0).permutation(len(T))[:200]:
        ha, v = np.load(T[k][0]).astype(np.float32)
        a, v = ndimage.gaussian_filter(halves(ha), 1)[on], np.abs(halves(v))[on]
        i = np.digitize(a, BINS) - 1
        s, n, b = s + np.bincount(i, v, len(s)), n + np.bincount(i, minlength=len(s)), b + np.bincount(i, a, len(s))
    k = n > 300
    LOOKUP.write_text(json.dumps(dict(brightness=(b[k] / n[k]).round(4).tolist(), field=(s[k] / n[k]).round(1).tolist())))
    print(LOOKUP.read_text())


def pick():
    T = [t[1] for t in N.days() if t[3] == "teach"]
    y = dt.date.today().year
    S = {**D.synoptic(y - 1), **D.synoptic(y)}
    d = max(d for d in S if min(abs((d - t).days) for t in T) >= 14)
    print(d, S[d][0], S[d][1], "nearest day taught:", min(abs((d - t).days) for t in T), "days")


def score(o, v, when, b0):
    """Share of the measured field with the right plus or minus inside EDGE solar radii, all of it and where the network is sure"""
    y, x = (halves(g) for g in D.GRID)
    w = np.abs(v) * (np.abs(v) > 30) * (np.hypot(x, y) < EDGE)
    lead = N.cycle(when, N.latitude(y, x, b0))
    sure, ok = 1 / (1 + np.exp(-np.abs(o))), (o > 0) == (v > 0)
    share = lambda k, c: float((w * k * c).sum() / (w * k).sum())  # noqa: E731
    out = dict(all=share(1, ok), all_leading=share(1, lead == np.sign(v)))
    for q in (.7, .9):
        out[f"sure {q}"] = (float((w * (sure > q)).sum() / w.sum()), share(sure > q, ok))
    for lab, k in (("field over 100 G", np.abs(v) > 100), ("north", y > 0), ("south", y < 0)):
        out[lab] = share(k, ok)
    return out


def make(day):
    d = dt.datetime.strptime(day, "%Y%m%d").date()
    t, u = D.synoptic(d.year)[d]
    ha, _ = D.halpha(D.fetch(u))
    b0 = tilt(t)
    o = log_odds(ha, t, b0, N.nets())
    s = usual_strength(ha)
    m = D.hmi(t)  # from here on only the check
    v = halves(D.field(D.X.download(m["url"]), m))
    print(day, t, u, "tilt %.2f, HMI's header %.2f; bright H-alpha against |field| r %.2f" % (b0, float(m["CRLT_OBS"]), D.agree(ha, np.repeat(np.repeat(v, 2, 0), 2, 1))))
    R = score(o, v, t, b0)
    k = np.hypot(*(halves(g) for g in D.GRID)) < EDGE
    R["strength r (2-pixel, smoothed)"] = float(np.corrcoef(ndimage.gaussian_filter(s, 2)[k], ndimage.gaussian_filter(np.abs(v), 2)[k])[0, 1])
    print(json.dumps(R, indent=1))
    np.savez_compressed(D.X.DATA / f"full_disk_map_{day}.npz", ha=ha.astype(np.float16), odds=o.astype(np.float16), strength=s.astype(np.float16), hmi=v.astype(np.float16), time=str(t), url=u, b0=b0, scores=json.dumps(R))


def typical():
    """The same score on every unseen day after 2010 (full_disk_net.py's held-out stretches), to tell a lucky day from a usual one"""
    nets, R = N.nets(), {}
    for f, when, b0, use in N.days():
        if use == "other years" and when.year >= 2010:
            ha, v = np.load(f).astype(np.float32)
            R[str(when)] = score(log_odds(ha, when, b0, nets), halves(v), when, b0)
    (D.X.DATA / "full_disk_map_days.json").write_text(json.dumps(R, indent=0))
    a = {k: np.array([q[k] if np.ndim(q[k]) == 0 else q[k][1] for q in R.values()]) for k in ("all", "all_leading", "sure 0.7", "sure 0.9")}
    print(len(R), "days", {k: [round(float(q), 3) for q in (v.mean(), *np.percentile(v, [10, 50, 90]))] for k, v in a.items()}, "share sure 0.9", np.mean([q["sure 0.9"][0] for q in R.values()]).round(3))


if __name__ == "__main__":
    dict(pick=pick, strength=strength, map=make, typical=typical)[sys.argv[1]](*sys.argv[2:])
