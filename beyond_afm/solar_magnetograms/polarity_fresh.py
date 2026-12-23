"""The mended polarity method on places that had no part in mending it, and which side is plus from the sunspot cycle.

    python beyond_afm/solar_magnetograms/dot_mdi_list.py beyond_afm/data/dot_mdi_fresh.json fresh 2004 2009     (and ..._fresh10.json, 2010 2010)
    python beyond_afm/solar_magnetograms/polarity_fresh.py maps | signs | score

Written down on 23 Dec 2026 before any map or score of the new films was seen:
  films     all films of the two lists with mu of at least 0.7 (from the position where the header has none) that lie more than 12
            degrees or 9 days (turning with the Sun) from every place used before; films of one place form one region the same way
  kept      films lined up with MDI's unsigned field at r .7 at least, in which |MDI| is above 100 G on 2 % of the area ("active")
  method    polarity_fix.py's rule with g 0.5, r 0.2 for every film, 6 chains of 250 sweeps, best score; H-alpha turned round as control
  question  as before: gain over one polarity on mixed films (at most 80 % in one polarity), regions alike, 95 % interval

Which side is plus, from the images, the date and the hemisphere (Hale's law), for these and for the earlier films. In cycle 23 the
leading (western) polarity is plus in the north and minus in the south, in cycle 24 the reverse; cycle 24 is taken from 2009 on, and
in 2008 for latitudes of 20 degrees or more.
  both polarities found (the lesser with at least 10 % of the predicted flux): the one whose flux lies further west leads
  otherwise: what is seen is taken for the leading polarity, which holds the lasting spots
West comes from the tilt of the Sun's axis on the day. The maps of the EARLIER regions had been seen when this was written; the law
itself has nothing fitted. Score: share of flux with the right sign, no sign given away any more; chance is one half.
"""
import datetime
import json
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

import dot_mdi as X
import polarity_fix as F
import polarity_mc as M

USED = [("20070512", -8.3, 14.5), ("20070827", None, None), ("20081015", None, None)]  # the four Hinode days (two of them by date alone)


def day(t):
    return datetime.date(int(t[:4]), int(t[4:6]), int(t[6:])).toordinal()


def near(a, b):
    """Same place on the Sun? a, b: day, latitude, longitude."""
    if b[1] is None:
        return a[0] == b[0]
    n = day(a[0]) - day(b[0])
    return abs(n) <= 9 and abs(a[1] - b[1]) <= 12 and abs(a[2] - b[2] - 13.2 * n) <= 12


def films():
    old = USED + [(t["day"], t["lat"], t["lon"]) for t in json.loads((X.DATA / "dot_mdi.json").read_text()) if "lat" in t]
    T, places = [], []
    for f in ("dot_mdi_fresh.json", "dot_mdi_fresh10.json"):
        for t in json.loads((X.DATA / f).read_text()) if (X.DATA / f).exists() else []:
            if "drop" in t or not np.isfinite(t["lat"] + t["lon"]):
                continue
            if not t["mu"] > 0:
                b = np.radians(float(t["mdi"]["CRLT_OBS"]))
                a, c = np.radians(t["lat"]), np.radians(t["lon"])
                t["mu"] = float(np.sin(a) * np.sin(b) + np.cos(a) * np.cos(b) * np.cos(c))
            q = (t["day"], t["lat"], t["lon"])
            if t["mu"] < 0.7 or any(near(q, o) for o in old):
                continue
            k = next((i for i, P in enumerate(places) if any(near(q, p) for p in P)), None)
            if k is None:
                places.append([])
                k = len(places) - 1
            places[k].append(q)
            T.append(dict(t, name=f"F{t['day']}_{(t['path'].split('/') + ['film'])[2]}", region=f"place{k:02d}"))
    return T


def kept(t):
    f = X.OUT / f"{t['name']}.npz"
    if not f.exists():
        return False
    q = np.load(f)
    return json.loads(str(q["fit"]))["r"] > 0.7 and (np.abs(q["v"]) > 100).mean() >= 0.02


def leading(t):
    late = int(t["day"][:4]) >= 2009 or (t["day"][:4] == "2008" and abs(t["lat"]) >= 20)
    return (1 if t["lat"] >= 0 else -1) * (-1 if late else 1)


def absolute(t, k, s):
    """Signs s (either overall sign) -> signs by Hale's law; and which of the two cases it was."""
    n = np.arange(1, k.n + 1)
    from scipy import ndimage
    y, x = np.array(ndimage.center_of_mass(k.L > 0, k.L, n)).T * M.G
    th = np.radians(-t.get("tilt", X.tilt(t["day"])))
    west = np.cos(th) * x - np.sin(th) * y
    f = np.array([k.flux[s == g].sum() for g in (1, -1)]) / k.flux.sum()
    if f.min() < 0.1:
        return s * leading(t) * (1 if f[0] > f[1] else -1), "one"
    w = [np.average(west[s == g], weights=k.flux[s == g]) for g in (1, -1)]
    return s * leading(t) * (1 if w[0] > w[1] else -1), "both"


def one_old(j):
    t, signs = j
    k = X.problem(t["name"])
    s, case = absolute(t, k, np.array([1.0 if c == "+" else -1.0 for c in signs]))
    w = k.net / k.net.sum()
    a = (w * (s == k.true)).sum()
    allone = (w * (k.true == leading(t))).sum()
    return dict(name=t["name"], region=t["region"], lat=t["lat"], case=case, absolute=a, all_leading=allone, found=max(a, 1 - a), one=max(w[k.true > 0].sum(), w[k.true < 0].sum()))


def main(cmd):
    T = films()
    if cmd == "maps":
        print(len(T), "films,", len({t["region"] for t in T}), "places")
        with get_context("spawn").Pool(4) as p:
            p.map(X.one, T, chunksize=1)
    T = [t for t in T if kept(t)]
    if cmd in ("maps", "signs"):
        print(len(T), "active films kept,", len({t["region"] for t in T}), "places:", [(t["name"], t["region"]) for t in T], flush=True)
    if cmd == "signs":
        with get_context("spawn").Pool(4) as p:
            pd.DataFrame(sum(p.map(F.final, [(t["name"], t["region"], 0.5, 0.2) for t in T], chunksize=1), [])).to_csv(X.OUT / "fresh_final.csv", index=False)
    if cmd == "score":
        def best(f):
            q = pd.read_csv(X.OUT / f, dtype=dict(signs=str))
            return q.loc[q.groupby(["name", "variant"]).logp.idxmax()].set_index(["name", "variant"])
        N, O = best("fresh_final.csv"), best("fix_final.csv")
        a, t = N.xs("mended", level=1), N.xs("image turned round", level=1)
        print(pd.DataFrame(dict(region=a.region, right=a.right, balanced=a.balanced, turned=t.right, one=a.one)).round(2).sort_values("one").to_string())
        for lab, k in (("mixed", a.one <= 0.8), ("nearly one polarity", a.one > 0.8)):
            print(lab, "right %.3f, one polarity %.3f, turned round %.3f" % tuple(q[k].groupby(a.region[k]).mean().mean() for q in (a.right, a.one, t.right)))
            F.report((a.right - a.one)[k], a.region[k], lab + ", against one polarity")
            F.report((a.right - t.right)[k], a.region[k], lab + ", against the image turned round")
        J = [(q, a.signs[q["name"]]) for q in T] + [(q, O.signs[q["name"], "mended"]) for q in X.films(True) if (q["name"], "mended") in O.index]
        with get_context("spawn").Pool(4) as p:
            H = pd.DataFrame(p.map(one_old, J, chunksize=1))
        H.to_csv(X.OUT / "hale.csv", index=False)
        print(H.round(2).to_string())
        for lab, k in (("new", H.name.str.startswith("F")), ("earlier", ~H.name.str.startswith("F")), ("all", H.lat < 99)):
            for c in ("both", "one", "either"):
                h = H[k & ((H.case == c) | (c == "either"))]
                if len(h):
                    m = h.groupby("region")[["absolute", "found", "all_leading"]].mean()
                    print(f"{lab}, {c} polarity found: {len(h)} films, {len(m)} regions; right sign everywhere counted {m.absolute.mean():.3f}, best possible {m.found.mean():.3f}, everything called leading {m.all_leading.mean():.3f}; side right in {(m.absolute > .5).sum()} regions")


if __name__ == "__main__":
    main(sys.argv[1])
