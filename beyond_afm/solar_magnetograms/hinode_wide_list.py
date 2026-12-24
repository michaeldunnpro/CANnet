"""Hinode moments with a wide view in G band, Ca II H and H-alpha at once, near a full-disk SOHO/MDI magnetogram.

    python beyond_afm/solar_magnetograms/hinode_wide_list.py catalogue catalogue.pkl     which days have H-alpha (Virtual Solar Observatory)
    python beyond_afm/solar_magnetograms/hinode_wide_list.py pick catalogue.pkl out.json

Per day: the G band frames with one of Ca II H and H-alpha each within 5 minutes and a magnetogram within 50; the G band frames before and
after go along if they are at most 5.5 minutes away (else the network gets the one frame alone; from 2009 on that is usual). The two
moments closest to a magnetogram are looked up. Kept (header only, no image looked at): all three channels at least 200 arcsec wide,
H-alpha at most 0.36 A from the line centre, the middle of the field at mu 0.7 or more.
"""
import bisect
import datetime as dt
import json
import pickle
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import closed_sites
import extra_hours
import more_hours as MH
from dot_mdi_list import mdi
from round9 import rsun_arcsec

LEAST = 200  # arcsec; 100 with "narrow", the views left out here (polarity_refine.py)
VSO = "https://sdac.virtualsolar.org/cgi/vsoi"
WAVES = dict(ha=(6562, 6564), ca=(3960, 3970), g=(4300, 4310))
BODY = ('<?xml version="1.0"?><soap:Envelope xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/" xmlns:v="http://virtualsolar.org/VSO/VSOi">'
        "<soap:Body><v:Query><body><version>1.0</version><block><time><start>{}000000</start><end>{}000000</end></time><instrument>SOT</instrument>"
        "<wave><wavemin>{}</wavemin><wavemax>{}</wavemax><waveunit>Angstrom</waveunit></wave></block></body></v:Query></soap:Body></soap:Envelope>")


def frames(day, wave):
    closed_sites.check(VSO)
    b = BODY.format(f"{day:%Y%m%d}", f"{day + dt.timedelta(1):%Y%m%d}", *WAVES[wave]).encode()
    for _ in range(3):
        r = subprocess.run(["curl", "-s", "-m", "80", "-H", "Content-Type: text/xml", "-H", 'SOAPAction: "http://virtualsolar.org/VSO/VSOi#Query"', "--data-binary", "@-", VSO],
                           input=b, capture_output=True).stdout.decode()
        if "QueryResponse" in r:
            return sorted(set(re.findall(r"<fileid[^>]*>([^<]*/FG/[^<]*)", r)))
    return []


def of_day(day):
    out = dict(ha=frames(day, "ha"))
    if out["ha"]:
        out.update(ca=frames(day, "ca"), g=frames(day, "g"))
    return day.isoformat(), out


def catalogue(out):
    days = [dt.date(2006, 10, 25) + dt.timedelta(i) for i in range(1650)]
    days = [d for d in days if not dt.date(2008, 7, 1) < d < dt.date(2009, 5, 1)]  # hardly a sunspot then
    with ThreadPoolExecutor(4) as p:
        pickle.dump({d: o for d, o in p.map(of_day, days) if o["ha"]}, open(out, "wb"))


def second(f):
    t = re.search(r"_(\d\d)(\d\d)(\d\d)", f)
    return int(t[1]) * 3600 + int(t[2]) * 60 + int(t[3])


def pick(day, o):
    T = {k: sorted((second(f), f) for f in v) for k, v in o.items()}
    if min(map(len, T.values())) < 1:
        return []
    S = {k: [s for s, _ in v] for k, v in T.items()}

    def near(k, s):
        i = bisect.bisect(S[k], s)
        return min((abs(S[k][j] - s), T[k][j][1]) for j in (i - 1, i) if 0 <= j < len(S[k]))
    C = []
    M = mdi(day.replace("-", ""))
    G = T["g"]
    for i in range(len(G)):
        s = G[i][0]
        if not M:
            continue
        ca, ha = near("ca", s), near("ha", s)
        if max(ca[0], ha[0]) > 300:
            continue
        m = min(M, key=lambda q: abs(q["sec"] - s))
        gap = abs(m["sec"] - s)
        if gap <= 3000:
            C.append((round(gap / 300), ca[0] + ha[0], gap, i, ca[1], ha[1], m))
    out, used = [], []
    for _, _, gap, i, ca, ha, m in sorted(C, key=lambda c: c[:4]):
        s = G[i][0]
        if any(abs(s - u) < 5400 for u in used):
            continue
        if len(used) >= 2:
            break
        used.append(s)
        u = lambda f: MH.BASE + f.split("level0")[1]  # noqa: E731
        try:
            wide = lambda h: h["NAXIS1"] * h["CDELT1"]  # noqa: E731
            hg = MH._hdr(u(G[i][1]))
            if wide(hg) < LEAST:
                continue
            hc, hh = (MH._hdr(u(f)) for f in (ca, ha))
            x, y = (hg["CRVAL" + k] + (hg["NAXIS" + k] / 2 + .5 - hg["CRPIX" + k]) * hg["CDELT" + k] for k in "12")
            r = rsun_arcsec(dt.date.fromisoformat(day))
            mu = float(np.sqrt(max(0, 1 - (x * x + y * y) / r / r)))
            b = np.radians(float(m["CRLT_OBS"]))
            lat = np.arcsin(np.clip(y / r * np.cos(b) + mu * np.sin(b), -1, 1))
            lon = np.arctan2(x / r, mu * np.cos(b) - y / r * np.sin(b))
            off = float(hh.get("WAVEOFF", 0))
            t = dict(day=day.replace("-", ""), sec=s, gap=gap, g=[u(G[j][1]) for j in ((i - 1, i, i + 1) if 0 < i < len(G) - 1 and max(s - G[i - 1][0], G[i + 1][0] - s) <= 330 else (i,))], ca=u(ca), ha=u(ha), lat=float(np.degrees(lat)), lon=float(np.degrees(lon)), mu=mu, mdi=m,
                     g_wide=wide(hg), ca_wide=wide(hc), ha_wide=wide(hh), ha_high=hh["NAXIS2"] * hh["CDELT2"], ha_wave=str(hh.get("WAVE")), ha_off=off, x=float(x), y=float(y))
        except (KeyError, TypeError, RuntimeError, OSError, ValueError) as e:
            print(day, "header:", type(e).__name__, e, flush=True)
            continue
        t["keep"] = bool(min(t["g_wide"], t["ca_wide"], t["ha_wide"]) >= LEAST and mu >= 0.7 and abs(off) <= 360)
        print(day, f"{s // 3600:02d}:{s % 3600 // 60:02d}", "keep" if t["keep"] else "-", {k: round(t[k]) for k in ("x", "y", "lat", "g_wide", "ca_wide", "ha_wide", "ha_high", "ha_off", "gap")}, round(mu, 2), flush=True)
        out.append(t)
    return out


def main():
    if sys.argv[1] == "catalogue":
        return catalogue(sys.argv[2])
    global LEAST
    LEAST = 100 if "narrow" in sys.argv else LEAST
    extra_hours.patient(MH)
    R = pickle.load(open(sys.argv[2], "rb"))
    out = []
    for d in sorted(R):
        out += pick(d, R[d])
        json.dump(out, open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()
