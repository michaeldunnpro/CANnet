"""Does a wider view settle which side of a region is plus? Hinode images of 220 x 110 arcsec against a cut of 85 x 68 (the Dutch telescope's view).

    python beyond_afm/solar_magnetograms/hinode_wide_list.py ...        (the list: beyond_afm/data/hinode_wide.json)
    python beyond_afm/solar_magnetograms/hinode_wide.py maps | signs | score

Written down on 23 Dec 2026 before any score of these films (the maps of 24 to 28 April 2007 had been
looked at, to line up H-alpha):
  films     the kept moments of the list, places as in polarity_fresh.py (12 degrees, 9 days), not a place of the three Hinode checks of
            polarity_data.py; per place the three days closest to the disk centre, per day the moment closest to a magnetogram
  kept      as before: lined up with MDI's unsigned field at r .7 at least, |MDI| above 100 G on 2 % of the area
  method    unchanged: the frozen rule (g 0.5, r 0.2), 6 chains of 250 sweeps, best score, H-alpha turned round as control; plus and minus
            from Hale's law as in polarity_fresh.py. MDI's signs are used for the score only
  cut       the 85 x 68 arcsec window with the most PREDICTED flux, run by itself in the same way
  question  1. share of the flux in the cut with the right plus or minus: signs from the wide view minus signs from the cut alone
            2. in how many places the wide view gets the side right (share above one half), and its share against "all leading"
            3. relative signs in the wide view against one polarity, as before
            films averaged within places, places alike, 95 % interval by resampling places
  caveats   the strengths come from networks some of whose folds were trained on some of these regions, the neighbour rule J on Hinode maps
            that may include them; neither holds a sign of these regions
"""
import io
import json
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy import ndimage

import dot as D
import dot_mdi as X
import polarity_fix as F
import polarity_fresh as PF
import polarity_mc as M

G = M.G
CUT = (212, 265)
REACH = 50  # pixels of 0.16 arcsec by which H-alpha may lie off its header position


def films():
    places, T = [], []
    for t in json.loads((X.DATA / "hinode_wide.json").read_text()):
        q = (t["day"], t["lat"], t["lon"])
        if not t["keep"] or any(PF.near(q, o) for o in PF.USED):
            continue
        k = next((i for i, P in enumerate(places) if any(PF.near(q, p) for p in P)), None)
        if k is None:
            places.append([])
            k = len(places) - 1
        places[k].append(q)
        T.append(dict(t, region=f"wide{k:02d}", name=f"W{t['day']}_{k:02d}", tilt=0.0))
    out = []
    for r in sorted({t["region"] for t in T}):
        days = {}
        for t in sorted((t for t in T if t["region"] == r), key=lambda t: t["gap"]):
            days.setdefault(t["day"], t)
        out += sorted(days.values(), key=lambda t: -t["mu"])[:3]
    return out


def local(z, s=60):
    """Brightness and contrast evened out over 10 arcsec: an air bubble in Hinode's H-alpha filter darkens part of the field."""
    q = np.log(np.clip(np.nan_to_num(z / np.nanmedian(z), nan=1.0), 0.1, 5))
    q = ndimage.gaussian_filter(q, 2)
    q = q - ndimage.gaussian_filter(q, s)
    return np.clip(q / np.sqrt(ndimage.gaussian_filter(q * q, s) + 1e-6), -3, 3)


def predicted(g, ca, ok, mu):
    """|V| in percent, six networks as for the Dutch telescope."""
    import common as C
    import torch
    from nets import inputs
    from region_net import blended
    x = inputs(dict(g=g[None].astype(np.float16).astype(np.float32), meta=dict(mu=mu, nad=0)))
    e = np.zeros((1, 2, *x.shape[2:]), np.float16)
    e[0, 0], e[0, 1] = np.where(ok, 2 * np.log(np.clip(ca, 0.2, 10)), 0), ok
    x = torch.from_numpy(np.concatenate([x, e], 1).astype(np.float32))
    return C.from_y(np.mean([np.maximum(blended(n, x, "calcium")[0], 0) for n in D.networks(6)], 0))


def one(t):
    import torch
    from astropy.io import fits
    import predict as P
    torch.set_num_threads(1)
    o = X.OUT / f"{t['name']}_raw.npz"
    if o.exists():
        return
    t0 = time.time()
    try:
        import extra_hours
        import more_hours as MH
        get = extra_hours.patient(MH)
        load = lambda u: io.BytesIO(get(u))  # noqa: E731
        g, hg, spot, _ = P.g_channels([load(u) for u in t["g"]])
        ca, ok, z, _ = P.ca_channel(load(t["ca"]), g[1], hg, spot)
        with fits.open(load(t["ha"])) as q:
            q = next(h for h in q if h.data is not None)
            h, hh = q.data.astype(np.float32), q.header
        p = predicted(g, ca.astype(np.float32), ok, t["mu"])
        p = np.where(ok, ndimage.gaussian_filter(p, 1.2), np.nan)
        s = float(hg["CDELT1"])
        H, W = (int(n * s / G) for n in g.shape[1:])
        r, c = (q * G for q in np.mgrid[:H, :W])
        at = lambda a, px, k=1: ndimage.map_coordinates(a, [(r / px - .5 * (px > s)) / k, (c / px - .5 * (px > s)) / k], order=1, cval=np.nan).astype(np.float32)  # noqa: E731
        pp, gg = at(p, 2 * s), at(ndimage.gaussian_filter(g[1], 2.4), s)
        # H-alpha: by the headers, moved later, all films alike (offset)
        a, b = (q * G / 2 for q in np.mgrid[:2 * H, :2 * W])
        x, y = (b / s + 1 - hg["CRPIX1"]) * s + hg["CRVAL1"], (a / s + 1 - hg["CRPIX2"]) * s + hg["CRVAL2"]
        h = ndimage.gaussian_filter(h / np.median(h[h > 0]), 0.8 * 0.16 / hh["CDELT1"] * 0.5)
        ro, co = (y - hh["CRVAL2"]) / hh["CDELT2"] + hh["CRPIX2"] - 1, (x - hh["CRVAL1"]) / hh["CDELT1"] + hh["CRPIX1"] - 1
        ha = ndimage.map_coordinates(h, [ro, co], order=1, cval=np.nan).astype(np.float32)
        k = 2 * s
        cc = ndimage.map_coordinates(np.where(ok, ca, 1), [(a / k), (b / k)], order=1, mode="nearest").astype(np.float32)
        v, fit = X.place(t, pp, X.magnetogram(dict(t, region="-")))
        np.savez_compressed(o, p=pp.astype(np.float16), g=gg.astype(np.float16), ha=ha.astype(np.float16), ca=cc.astype(np.float16), v=v.astype(np.float32), fit=json.dumps(dict(fit, ca_match=z)))
        print(t["name"], f"{time.time() - t0:.0f} s", "Ca %.0f" % z, {k: round(q, 2) for k, q in fit.items()}, "field on %.3f" % (np.abs(v) > 100).mean(), flush=True)
    except (ValueError, AssertionError, SystemExit, RuntimeError, StopIteration, KeyError) as e:
        print(t["name"], "DROPPED:", type(e).__name__, e, flush=True)


def cross(t):
    """Correlation of Ca II H and H-alpha against the offset, in units of its own scatter."""
    q = np.load(X.OUT / f"{t['name']}_raw.npz")
    A, B = (local(q[k].astype(np.float32)) for k in ("ca", "ha"))
    w = np.outer(np.hanning(A.shape[0]), np.hanning(A.shape[1]))
    A, B = (A - A.mean()) * w, (B - B.mean()) * w
    x = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(A) * np.conj(np.fft.rfft2(B)), A.shape))
    r, c = (n // 2 for n in A.shape)
    return (x / x.std())[r - REACH:r + REACH + 1, c - REACH:c + REACH + 1]


def offset(T):
    """The two cameras keep one offset: found on all films added up, then put into each film's file."""
    T = [t for t in T if (X.OUT / f"{t['name']}_raw.npz").exists()]
    A = np.array([cross(t) for t in T])
    k = np.array(np.unravel_index(A.mean(0).argmax(), A[0].shape)) - REACH
    print("H-alpha offset, all films:", k, "peak %.1f" % (A.mean(0).max() * np.sqrt(len(A))), flush=True)
    for t, a in zip(T, A):
        q = dict(np.load(X.OUT / f"{t['name']}_raw.npz"))
        print(t["name"], np.array(np.unravel_index(a.argmax(), a.shape)) - REACH, "%.1f; at the common one %.1f" % (a.max(), a[tuple(k + REACH)]))
        q["ha"] = ndimage.shift(q["ha"].astype(np.float32), k, order=0, cval=np.nan).astype(np.float16)
        q.pop("ca")
        np.savez_compressed(X.OUT / f"{t['name']}.npz", **q)


def corner(p):
    """The window with the most predicted flux."""
    a = np.nan_to_num(p.astype(np.float32))
    s = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    h, w = CUT
    f = s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]
    return np.unravel_index(f.argmax(), f.shape)


def cut(t):
    q = np.load(X.OUT / f"{t['name']}.npz")
    i, j = corner(q["p"])
    s, d = np.s_[i:i + CUT[0], j:j + CUT[1]], np.s_[2 * i:2 * (i + CUT[0]), 2 * j:2 * (j + CUT[1])]
    np.savez_compressed(X.OUT / f"{t['name']}_cut.npz", p=q["p"][s], g=q["g"][s], ha=q["ha"][d], v=q["v"][s], fit=q["fit"], corner=[i, j])
    return dict(t, name=t["name"] + "_cut")


def signs_of(c):
    return np.array([1.0 if q == "+" else -1.0 for q in c])


def one_score(j):
    t, sw, sc = j
    k, c = X.problem(t["name"]), X.problem(t["name"] + "_cut")
    a, case = PF.absolute(t, k, signs_of(sw))
    b, case_cut = PF.absolute(t, c, signs_of(sc))
    i, j = np.load(X.OUT / f"{t['name']}_cut.npz")["corner"]
    S = np.concatenate([[0], a])[k.L][i:i + CUT[0], j:j + CUT[1]]
    pc = np.nan_to_num(np.load(X.OUT / f"{t['name']}_cut.npz")["p"].astype(np.float32))
    n = np.arange(1, c.n + 1)
    from_wide = np.sign(ndimage.sum(S * pc, c.L, n))
    from_wide = np.where(from_wide == 0, PF.leading(t), from_wide)
    w, wc = k.net / k.net.sum(), c.net / c.net.sum()
    r = lambda w, s, tr: float((w * (s == tr)).sum())  # noqa: E731
    lead = PF.leading(t)
    A, B = r(w, a, k.true), r(wc, b, c.true)
    return dict(name=t["name"], region=t["region"], lat=t["lat"], mu=t["mu"], case=case, wide=A, wide_found=max(A, 1 - A), wide_one=max(r(w, 1, k.true), r(w, -1, k.true)), wide_leading=r(w, lead, k.true),
                case_cut=case_cut, cut_from_wide=r(wc, from_wide, c.true), cut_alone=B, cut_found=max(B, 1 - B), cut_one=max(r(wc, 1, c.true), r(wc, -1, c.true)), cut_leading=r(wc, lead, c.true))


def main(cmd):
    T = films()
    if cmd == "maps":
        print(len(T), "films,", len({t["region"] for t in T}), "places", flush=True)
        with get_context("spawn").Pool(3) as p:
            p.map(one, T, chunksize=1)
        for late in (False, True):  # the H-alpha camera was read out in another way from 2009 on
            offset([t for t in T if (t["day"] > "2009") == late])
    T = [t for t in T if PF.kept(t)]
    print(len(T), "active films kept,", len({t["region"] for t in T}), "places", flush=True)
    if cmd == "signs":
        J = [(c["name"], c["region"], 0.5, 0.2) for t in T for c in (t, cut(t))]
        with get_context("spawn").Pool(4) as p:
            R = []
            for r in p.imap_unordered(F.final, J, chunksize=1):
                R += r
                print(r[0]["name"], len(R) // 12, "of", len(J), flush=True)
        pd.DataFrame(R).sort_values(["name", "variant", "seed"]).to_csv(X.OUT / "wide_final.csv", index=False)
    if cmd == "score":
        q = pd.read_csv(X.OUT / "wide_final.csv", dtype=dict(signs=str))
        q = q.loc[q.groupby(["name", "variant"]).logp.idxmax()].set_index(["name", "variant"])
        S = q.signs.xs("mended", level=1)
        with get_context("spawn").Pool(4) as p:
            H = pd.DataFrame(p.map(one_score, [(t, S[t["name"]], S[t["name"] + "_cut"]) for t in T], chunksize=1))
        H["turned"] = q.right.xs("image turned round", level=1)[H.name].values
        H.to_csv(X.OUT / "wide.csv", index=False)
        print(H.round(2).to_string())
        P = H.groupby("region")[[c for c in H if H[c].dtype == float]].mean()
        print(P.round(3).to_string(), "\nmean of places\n", P.mean().round(3).to_string())
        F.report(H.cut_from_wide - H.cut_alone, H.region, "1. in the cut, plus/minus from the wide view minus from the cut alone")
        for lab, c, b in (("wide view", "wide", "case"), ("cut from the wide view", "cut_from_wide", "case"), ("cut alone", "cut_alone", "case_cut")):
            print("2.", lab, "side right in", int((P[c] > .5).sum()), "of", len(P), "places; films by case:", {k: f"{int((v > .5).sum())}/{len(v)}" for k, v in H.groupby(b)[c]})
        F.report(H.wide - H.wide_leading, H.region, "2. wide view minus all leading")
        for lab, k in (("mixed", H.wide_one <= .8), ("nearly one polarity", H.wide_one > .8), ("all", H.wide_one > 0)):
            if k.any():
                F.report((H.wide_found - H.wide_one)[k], H.region[k], f"3. {lab}, found minus one polarity")
                F.report((H.wide_found - H.turned)[k], H.region[k], f"3. {lab}, found minus image turned round")


if __name__ == "__main__":
    main(sys.argv[1])
