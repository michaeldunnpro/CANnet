"""Films of the Dutch Open Telescope before Hinode with G band, Ca II H and H-alpha, and the SOHO/MDI magnetogram nearest in time.

    python beyond_afm/solar_magnetograms/dot_mdi_list.py out.json [fresh 2004 2009 | 2010]

With "fresh": the films that had no part in polarity_fix.py, i.e. folders not named after a region, and all of 2007 on.

Every folder of 1999 to 2006 named after an active region (AR...) that has all three channels. For each: the G band frame
nearest to a full-disk MDI magnetogram (96 minute series, quality without missing data), at most 50 minutes away. Position on
the Sun and mu from the frame's header. Nothing is chosen by looking at the images or at any prediction.
"""
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import closed_sites
import dot as D
import dot_regions as R

JSOC = "http://jsoc.stanford.edu"


def ls(p):
    if not p.count("/FITS/"):  # a folder that is missing or forbidden is no folder; asked once
        import subprocess
        b = subprocess.run(["curl", "-sS", "-f", "-m", "40", f"{R.BASE}/{p}"], capture_output=True).stdout
        return re.findall(r'href="([^"?/][^"]*)"', b.decode("latin1"))
    return [h for h in re.findall(r'href="([^"?/][^"]*)"', D.get(f"{R.BASE}/{p}").decode("latin1"))]


def mdi(day, days=1):
    """Second of the day, field integration (s) and file of the day's magnetograms; of several days from this one on, if asked: then each has its day."""
    u = f"{JSOC}/cgi-bin/ajax/jsoc_info?op=rs_list&ds=mdi.fd_M_96m_lev182%5B{day[:4]}.{day[4:6]}.{day[6:]}_00:00_TAI/{days}d%5D&key=DATE__OBS,QUALITY,CRPIX1,CRPIX2,CDELT1,CROTA2,CRLT_OBS,RSUN_OBS,INTERVAL&seg=data"
    closed_sites.check(u)
    for k in range(6):
        try:
            j = json.loads(urllib.request.urlopen(u, timeout=60).read())
            break
        except (OSError, ValueError):  # "service unavailable" now and then
            if k == 5:
                raise
            time.sleep(10 * k + 5)
    if not j.get("count"):
        return []
    K = {k["name"]: k["values"] for k in j["keywords"]}
    out = []
    for i, f in enumerate(j["segments"][0]["values"]):
        o = K["DATE__OBS"][i]
        d = o[:10].replace("-", "")
        if (d == day or days > 1 and o[11:19].replace(":", "").isdigit()) and f.endswith(".fits"):
            out.append(dict({"day": d} if days > 1 else {}, sec=R.sec(o[11:19].replace(":", "")), url=JSOC + f, **{k: K[k][i] for k in K if k != "DATE__OBS"}))
    return out


FLAT = ["2010/2010-09-13", "2010/2010-09-20", "2010/2010-09-27", "2010/2010-11-24"]  # the days of 2010 with Ca II H: all files in one folder


def one(p):
    flat = p in FLAT
    if flat:
        A = ls(p + "/FITS/")
        ch = {c: [h for h in A if k in h] for c, k in (("GBand", "-gb-"), ("CaIIH", "-ca-"), ("Halpha", "-ha-"))}
    else:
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
    H = D.get(f"{R.BASE}/{p}/FITS/{'' if flat else 'GBand/'}{G[1][1]}")[:5760].decode("latin1")
    f = lambda k: (re.search(k + r" *= *'?([-\d.]+)", H) or [0, "nan"])[1]  # noqa: E731
    return dict(path=p, flat=flat, day=day, sec=t, gap=gap, g=[g[1] for g in G], ca=ca[1], ha=ha[1], ca_gap=ca[0], ha_gap=ha[0], lat=float(f("HEL_LAT")), lon=float(f("HEL_LON")), mu=float(f("SOL_MU")), scale=float(f("ARCS_PP")), mdi=M[i])


def main(out, years, ar):
    """ar=True: folders named AR...; False: 2004 to 2006 the other folders, from 2007 on every folder."""
    with ThreadPoolExecutor(4) as x:
        days = [f"{y}/{d}" for y in years for d in ls(f"{y}/")]
        P = [d + a.strip("/") for d, A in zip(days, x.map(ls, days)) for a in A if a.startswith("AR") == ar or (not ar and d >= "2007")]
        P = [p for p, h in zip(P, x.map(lambda p: ls(p + "/"), P)) if "FITS/" in h]
        print(len(days), "days,", len(P), "films", flush=True)
        P = [p for p, h in zip(P, x.map(lambda p: {k.strip("/") for k in ls(p + "/FITS/")}, P)) if {"GBand", "CaIIH", "Halpha"} <= h]
        T = list(x.map(safe, P))
    json.dump(T, open(out, "w"), indent=1)
    for t in T:
        print(t["path"], t.get("drop") or f"{t['sec'] // 3600:02d}:{t['sec'] % 3600 // 60:02d} gap {t['gap'] / 60:.0f} min lat {t['lat']} lon {t['lon']} mu {t['mu']} scale {t['scale']} {t['ha'][:24]} ha gap {t['ha_gap']} ca gap {t['ca_gap']}")


def safe(p):
    try:
        return one(p)
    except (AttributeError, IndexError, RuntimeError, OSError, ValueError, KeyError) as e:
        return dict(path=p, drop=f"files not as expected ({type(e).__name__}: {e})")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "2010":
        json.dump([safe(p) for p in FLAT], open(sys.argv[1], "w"), indent=1)
    elif len(sys.argv) > 2 and sys.argv[2] == "fresh":
        main(sys.argv[1], range(int(sys.argv[3]), int(sys.argv[4]) + 1), False)
    else:
        main(sys.argv[1], range(1999, 2007), True)
