"""Films of the Dutch Open Telescope before Hinode with G band, Ca II H and H-alpha, and the SOHO/MDI magnetogram nearest in time.

    python beyond_afm/solar_magnetograms/dot_mdi_list.py out.json

Every folder of 1999 to 2006 named after an active region (AR...) that has all three channels. For each: the G band frame
nearest to a full-disk MDI magnetogram (96 minute series, quality without missing data), at most 50 minutes away. Position on
the Sun and mu from the frame's header. Nothing is chosen by looking at the images or at any prediction.
"""
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import dot as D
import dot_regions as R

JSOC = "http://jsoc.stanford.edu"


def ls(p):
    return [h for h in re.findall(r'href="([^"?/][^"]*)"', D.get(f"{R.BASE}/{p}").decode("latin1"))]


def mdi(day):
    """Second of the day, field integration (s) and file of the day's magnetograms."""
    u = f"{JSOC}/cgi-bin/ajax/jsoc_info?op=rs_list&ds=mdi.fd_M_96m_lev182%5B{day[:4]}.{day[4:6]}.{day[6:]}_00:00_TAI/1d%5D&key=DATE__OBS,QUALITY,CRPIX1,CRPIX2,CDELT1,CROTA2,CRLT_OBS,RSUN_OBS,INTERVAL&seg=data"
    j = json.loads(urllib.request.urlopen(u, timeout=60).read())
    if not j.get("count"):
        return []
    K = {k["name"]: k["values"] for k in j["keywords"]}
    out = []
    for i, f in enumerate(j["segments"][0]["values"]):
        o = K["DATE__OBS"][i]
        if o[:10].replace("-", "") == day and f.endswith(".fits"):
            out.append(dict(sec=R.sec(o[11:19].replace(":", "")), url=JSOC + f, **{k: K[k][i] for k in K if k != "DATE__OBS"}))
    return out


def one(p):
    ch = {c: [h for h in ls(f"{p}/FITS/{c}/") if h.endswith(".fits")] for c in ("GBand", "CaIIH", "Halpha")}
    day = re.search(r"-(\d{8})-\d{6}\.fits", ch["GBand"][0]).group(1)
    M = mdi(day)
    if not M:
        return dict(path=p, day=day, drop="no magnetogram that day")
    S = {c: sorted((R.sec(h[-11:-5]), h) for h in v) for c, v in ch.items()}
    gap, t, i = min((abs(m["sec"] - s), s, i) for i, m in enumerate(M) for s, _ in S["GBand"])
    if gap > 3000:
        return dict(path=p, day=day, drop=f"nearest magnetogram {gap / 60:.0f} min away")
    near = lambda c, u: min((abs(s - u), h) for s, h in S[c])  # noqa: E731
    G = [near("GBand", t + d) for d in (-60, 0, 60)]
    ca, ha = near("CaIIH", t), near("Halpha", t)
    H = D.get(f"{R.BASE}/{p}/FITS/GBand/{G[1][1]}")[:5760].decode("latin1")
    f = lambda k: (re.search(k + r" *= *'?([-\d.]+)", H) or [0, "nan"])[1]  # noqa: E731
    return dict(path=p, day=day, sec=t, gap=gap, g=[g[1] for g in G], ca=ca[1], ha=ha[1], ca_gap=ca[0], ha_gap=ha[0], lat=float(f("HEL_LAT")), lon=float(f("HEL_LON")), mu=float(f("SOL_MU")), scale=float(f("ARCS_PP")), mdi=M[i])


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as x:
        days = [f"{y}/{d}" for y in range(1999, 2007) for d in ls(f"{y}/")]
        P = [d + a.strip("/") for d, a in ((d, a) for d, A in zip(days, x.map(ls, days)) for a in A) if a.startswith("AR")]
        has = lambda p: {h.strip("/") for h in ls(p + "/FITS/")} if "FITS/" in ls(p + "/") else set()  # noqa: E731
        P = [p for p, h in zip(P, x.map(has, P)) if {"GBand", "CaIIH", "Halpha"} <= h]
        T = list(x.map(one, P))
    json.dump(T, open(sys.argv[1], "w"), indent=1)
    for t in T:
        print(t["path"], t.get("drop") or f"{t['sec'] // 3600:02d}:{t['sec'] % 3600 // 60:02d} gap {t['gap'] / 60:.0f} min lat {t['lat']} lon {t['lon']} mu {t['mu']} scale {t['scale']} quality {t['mdi']['QUALITY']} {t['ha'][:18]} ha gap {t['ha_gap']} ca gap {t['ca_gap']}")
