"""What still goes wrong on today's images, and how much better it could get. On the days for choosing of full_disk_today.py only (its maps are needed: maps choose film).

    python beyond_afm/solar_magnetograms/full_disk_limits.py errors       which field gets the wrong sign: by strength, by place, by size of the patch; how right the net is where it is surest
    python beyond_afm/solar_magnetograms/full_disk_limits.py two          SOHO/MDI against SDO/HMI on the days both measured: how well two magnetographs agree in sign and areas
    python beyond_afm/solar_magnetograms/full_disk_limits.py older        a magnetogram of a few days before, alone and together with the net
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from scipy import ndimage

import dot_mdi_list as DL
import full_disk as D
import full_disk_align as A
import full_disk_film as F
import full_disk_map as M
import full_disk_today as K
import full_disk_two_films as Q

STRONG, FAR = [30, 60, 100, 200, 400, 1e9], [0, .3, .5, .7, .8, .9, .95]
SURE = (.3, .5, .6, .7, .8, .9, 1)


def edge(x):
    return x * (A.R < .97)


def by_stretch(R):
    """Mean over the days of a stretch, then over stretches; R: (stretch, numbers)"""
    s = np.array([r[0] for r in R])
    x = np.array([r[1] for r in R], float)
    return np.mean([x[s == k].mean(0) for k in np.unique(s)], 0).round(3)


def of_day(day):
    v = K.field(day)
    o, s = K.mean(day, "film", K.matches(day))[1]
    return v, o, s


def errors_one(day):
    v, o, s = of_day(day)
    k, a, ok = A.R < M.EDGE, np.abs(v), (o > 0) == (v > 0)
    w = a * (a > 30) * k
    w = w / w.sum()
    inside = lambda b: [(w * b).sum(), (w * b * ok).sum()]  # noqa: E731
    out = dict(right=[(w * ok).sum()], strength=[inside((a >= x) & (a < y)) for x, y in zip(STRONG, STRONG[1:])], place=[inside((A.R >= x) & (A.R < y)) for x, y in zip(FAR, FAR[1:])])
    whole = part = small = 0
    for sign in (1, -1):  # patches of one sign as measured, pixels of 4.8 arcsec
        L, n = ndimage.label((sign * v > 30) & k)
        i = np.arange(1, n + 1)
        f, c = ndimage.sum(w, L, i), ndimage.sum(L > 0, L, i)
        g = ndimage.sum(w * ok, L, i) / f
        bad = f * (1 - g)
        small, whole, part = small + bad[c < 9].sum(), whole + bad[(c >= 9) & (g < .2)].sum(), part + bad[(c >= 9) & (g >= .2)].sum()
    out["wrong"] = [small, whole, part]
    j = np.argsort(-np.abs(o[w > 0]))
    x, y = np.cumsum(w[w > 0][j]), np.cumsum((w * ok)[w > 0][j])
    out["sure"] = [np.interp(q, x, y / x) for q in SURE]
    r, p = ((A.G(edge(q), 4) > 40) & (A.R < .9) for q in (a, s))
    line = ndimage.binary_dilation(r ^ ndimage.binary_erosion(r), iterations=3)
    out["areas"] = [Q.areas(s, v)["overlap"], ((r ^ p) & line).sum() / max((r ^ p).sum(), 1)]
    return Q.number(day) // 28, out


def errors():
    with ProcessPoolExecutor(4) as p:
        R = list(p.map(errors_one, K.ready("choose")))
    T = {k: by_stretch([(s, r[k]) for s, r in R]) for k in R[0][1]}
    print(len(R), "days; field with the right sign", T["right"][0])
    for k, lab in (("strength", STRONG[:-1]), ("place", FAR[:-1])):
        print(f"by {k} from {lab}: share of the field {T[k][:, 0]}, right {(T[k][:, 1] / T[k][:, 0]).round(3)}")
    print("wrong field in patches under 9 pixels, in larger ones wrong as a whole, in parts of larger ones:", T["wrong"])
    print("right on the surest", SURE, "of the field:", T["sure"])
    print("overlap of regions, share of the wrong area within 3 pixels of the measured outline:", T["areas"])


def two_one(day):
    t = K.time(day)
    sec = t.hour * 3600 + t.minute * 60 + t.second
    L = DL.mdi(day)
    if not L:
        return None
    m = min(L, key=lambda m: abs(m["sec"] - sec))
    return F.back(M.halves(D.field(Q.once(m["url"].replace(K.JSOC, K.FILES)), m)), M.tilt(t), (m["sec"] - sec) / 3600)


def two():
    R = []
    with ThreadPoolExecutor(2) as p:
        L = sorted(f.stem[2:] for f in K.STORE.glob("v_201*.npy") if f.stem[2:] < "20110412")
        for day, u in zip(L, p.map(two_one, L)):
            if u is not None:
                q = Q.areas(np.abs(u), K.field(day))
                R.append((Q.right(u, K.field(day)), q["overlap"], q["overlap_equal"], q["area_ratio"]))
                print(day, np.round(R[-1], 3), flush=True)
    print(len(R), "days: sign alike, overlap of regions, with as much area, ratio of areas", np.mean(R, 0).round(3))


def older_one(day):
    v, o, _ = of_day(day)
    t, out = K.time(day), []
    w = np.abs(v) * (np.abs(v) > 30) * (A.R < M.EDGE)
    for e in sorted(f.stem[2:] for f in K.STORE.glob("v_*.npy")):
        n = Q.number(day) - Q.number(e)
        if 2 <= n <= 6:
            h = (K.time(e) - t).total_seconds() / 3600
            see = F.back((A.R < .9).astype(np.float32), M.tilt(t), h) > .99
            u = np.where(see, A.G(F.back(K.field(e), M.tilt(t), h), 1.5), 0)
            j = o + np.clip(u / 15, -3, 3)
            there = lambda x: (w * see * ((x > 0) == (v > 0))).sum() / (w * see).sum()  # noqa: B023, E731
            out.append((n, Q.number(day) // 28, [(w * see).sum() / w.sum(), there(u), there(o), there(j), Q.right(o, v), Q.right(j, v)]))
    return out


def older():
    with ProcessPoolExecutor(4) as p:
        R = [r for q in p.map(older_one, K.ready("choose")) for r in q]
    for a, b in ((2, 3), (4, 6)):
        L = [r[1:] for r in R if a <= r[0] <= b]
        print(f"magnetogram {a} to {b} days before, {len(L)} days: share of the field that it saw; right there by it, by the net, by both; whole disk by the net, by both", by_stretch(L))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    dict(errors=errors, two=two, older=older)[sys.argv[1]]()
