"""Do the maps from H-alpha hold on photographic film of 1974 to 1993? Checked with Kitt Peak's daily magnetograms.

    python beyond_afm/solar_magnetograms/full_disk_old_film.py days             days with both, one list -> STORE/days.json
    python beyond_afm/solar_magnetograms/full_disk_old_film.py maps             one day per 28-day stretch: film, map and measured field -> STORE/DAY.npz
    python beyond_afm/solar_magnetograms/full_disk_old_film.py bridge           the held-out film days of 1996 to 1999, scored before with SOHO, now with Kitt Peak as well
    python beyond_afm/solar_magnetograms/full_disk_old_film.py score            share of the field with the right plus or minus -> data/full_disk_old_film.csv

Fixed before any score was seen:
- Network, tiles and score are those of full_disk_map.py. Nothing is taught here; the network knows 1996 to 2026 only.
- Of each stretch the day nearest its middle that has a film image and a magnetogram. If H-alpha and the UNSIGNED field do not match (full_disk.agree, as for every other
  day), if the field mirrored left to right or upside down matches nearly as well (within .1), or if there is no active region, the next nearest, four at most.
- Kitt Peak observes 4 to 12 hours after Kanzelhoehe; its field is turned back with the Sun to the time of the film. Centre and radius come from its header.
- The film's own angle is often 2 degrees off, at times 10, and some start times are hours off. So the measured field is laid on the film by turning it (up to 15 degrees) and
  shifting its time (-6 to +9 hours) until H-alpha and the UNSIGNED field agree best, which cannot favour either sign. The network gets the film as it is.
- Which sign leads (Hale's law): the rule of full_disk_net.cycle, with the change .6 years before the minimum at high latitudes and .4 years after it near the equator,
  as in 1996, for the minima of March 1976 and September 1986.
- Weights: |field| over 30 G inside .95 solar radii; mean over stretches, intervals by drawing stretches.

H-alpha: Kanzelhoehe Observatory, University of Graz, Austria. Field: NSO/Kitt Peak, produced cooperatively by NSF/NOAO, NASA/GSFC and NOAA/SEL.
"""
import csv
import datetime as dt
import io
import json
import re
import subprocess
import sys
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import full_disk as D
import full_disk_film as F

STORE, KP = Path("/dev/shm/old_film"), "https://nispdata.nso.edu/ftp/"
OUT = D.X.DATA / "full_disk_old_film.csv"
NSO = threading.Semaphore(3)


def ask(u):
    with NSO if u.startswith(KP) else D.KSO:
        return D.fetch(u)


def days():
    with ThreadPoolExecutor(3) as p:
        L = list(p.map(lambda k: (k, ask(f"{KP}512_cdrom/512_{k}/").decode("latin1")), range(1, 45)))
        film = {}
        for S in p.map(D.synoptic, range(1974, 1994)):
            film.update(S)
    mag = {}
    for k, s in L:
        for f, d in re.findall(r'href="((\d{6})MA\.Z)"', s):
            mag[dt.datetime.strptime("19" + d, "%Y%m%d").date()] = f"{KP}512_cdrom/512_{k}/{f}"
    both = sorted(set(mag) & set(film))
    STORE.mkdir(exist_ok=True)
    (STORE / "days.json").write_text(json.dumps([dict(day=f"{d:%Y%m%d}", film=film[d][1], time=str(film[d][0]), mag=mag[d]) for d in both], indent=0))
    print(len(film), "days of film,", len(mag), "of field,", len(both), "of both, in", len({d.toordinal() // 28 for d in both}), "stretches")


def measured(b, day):
    """Kitt Peak's file -> field on the grid, a value per two pixels, and its time"""
    b = subprocess.run(["gzip", "-dc"], input=b, capture_output=True).stdout
    n = next(k for k in range(0, len(b), 80) if b[k:k + 8] == b"END     ")
    h = {b[k:k + 8].decode().strip(): b[k + 10:k + 80].decode("latin1").split("/")[0].strip(" '") for k in range(0, n, 80)}  # astropy stops at the unquoted words
    a = np.frombuffer(b, ">i2", 2048 * 2048, (n // 2880 + 1) * 2880).reshape(2048, 2048).astype(np.float32) * float(h["BSCALE"]) + float(h["BZERO"])
    a[np.abs(a) >= 2047] = 0  # no measurement
    t = re.match(r"(\d+):(\d+)", h["UTSTART"])
    a = D.ndimage.gaussian_filter(a, 1.5)
    y, x = D.GRID[0] * float(h["E_YSMD"]) + float(h["E_YCEN"]) - 1, D.GRID[1] * float(h["E_XSMD"]) + float(h["E_XCEN"]) - 1
    v = D.ndimage.map_coordinates(a, [y, x], order=1)
    return F.halves(np.where(np.hypot(*D.GRID) < .98, v, 0)), dt.datetime.strptime(day, "%Y%m%d") + dt.timedelta(hours=int(t[1]), minutes=int(t[2]) + 20)


def spin(a, deg):
    c, s, n = np.cos(np.radians(deg)), np.sin(np.radians(deg)), a.shape[0] / 2 - .5
    y, x = np.mgrid[:a.shape[0], :a.shape[1]] - n
    return D.ndimage.map_coordinates(a, [c * y + s * x + n, -s * y + c * x + n], order=1)


def lay(ha, v, b0, hours):
    """Field laid on the film by its strength alone: field, turn in degrees, shift in hours, and how much better it matches than any mirror image"""
    k = np.hypot(F.Y, F.X) < .8
    a, u = (D.ndimage.gaussian_filter(q, 2) for q in (F.halves(ha), np.minimum(np.abs(v), 300)))
    films, fields = {}, {}

    def match(g, h, m=(1, 1)):
        if g not in films:
            films[g] = spin(a, g)[k]
        if (h, m) not in fields:
            fields[h, m] = F.back(u, b0, hours + h)[::m[0], ::m[1]][k]
        return np.corrcoef(films[g], fields[h, m])[0, 1]
    P = [(g, h) for g in range(-14, 15, 2) for h in range(-6, 10, 3)]
    g, h = max(P, key=lambda p: match(*p))
    rival = max(match(*p, m) for p in P for m in ((1, -1), (-1, 1), (-1, -1)))
    g, h = max(((g + i, h + j) for i in (-1, 0, 1) for j in (-1.5, 0, 1.5)), key=lambda p: match(*p))
    return spin(F.back(v, b0, hours + h), -g), g, h, float(match(g, h) - rival)


def work(q, film, mag, read=measured):
    """One day: None and the reason, or the map saved"""
    import full_disk_map as M
    t = dt.datetime.fromisoformat(q["time"])
    try:
        ha = D.halpha(film)[0]
        v, when = read(mag, q["day"])
    except (KeyError, ValueError, OSError, TypeError, IndexError, EOFError) as e:
        return dict(day=q["day"], drop=repr(e)[:80])
    b0, hours = M.tilt(t), (when - t).total_seconds() / 3600
    v, turn, shift, clear = lay(ha, v, b0, hours)
    big = np.repeat(np.repeat(v, 2, 0), 2, 1)
    r = D.agree(ha, big)
    if not r > D.GOOD or not clear > .1 or not D.active(big):
        return dict(day=q["day"], r=round(r, 3), hours=round(hours, 2), turn=turn, shift=shift, drop="no match" if not r > D.GOOD else "no clear match" if not clear > .1 else "no active region")
    o = M.log_odds(ha, t, b0, F.NETS)
    np.savez_compressed(STORE / f"{q['day']}.npz", ha=F.halves(ha).astype(np.float16), odds=o.astype(np.float16), field=v.astype(np.float16), b0=b0, time=str(t), hours=hours, r=r, turn=turn, shift=shift)
    return dict(day=q["day"], r=round(r, 3), hours=round(hours, 2), turn=turn, shift=shift)


def maps(only=None):
    S = {}
    for q in json.loads((STORE / "days.json").read_text()):
        n = dt.datetime.strptime(q["day"], "%Y%m%d").toordinal()
        S.setdefault(n // 28, []).append((abs(n % 28 - 14), q))
    S = {s: [q for _, q in sorted(Q, key=lambda p: (p[0], p[1]["day"]))[:4]] for s, Q in S.items()}
    log = {}

    def stretch(s):
        for q in S[s]:
            if not (STORE / f"{q['day']}.npz").exists():
                a = cpu.submit(work, q, ask(q["film"]), ask(q["mag"])).result()
                log.setdefault(s, []).append(a)
                if "drop" in a:
                    continue
            return
    todo = sorted(S)[::-(-len(S) // int(only))] if only else sorted(S)
    with ThreadPoolExecutor(6) as p, ProcessPoolExecutor(4, get_context("spawn"), F.start) as cpu:
        for i, _ in enumerate(p.map(stretch, todo)):
            if i % 10 == 0:
                print(i, len(todo), log.get(todo[i]), flush=True)
    f = STORE / "log.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **{str(s): v for s, v in log.items()}}, indent=0))
    print("done", len(list(STORE.glob("19*.npz"))), "days")


def later(b, day):
    """The same for Kitt Peak's next instrument (1992 to 2003), pixels of 2.3 arcsec; the file is turned against the frame its header speaks of"""
    b = subprocess.run(["gzip", "-dc"], input=b, capture_output=True).stdout
    from astropy.io import fits
    with fits.open(io.BytesIO(b)) as z:
        a, h = z[0].data.astype(np.float32), z[0].header
    a = D.ndimage.gaussian_filter((a[0] if a.ndim == 3 else a) * (np.abs(a[0] if a.ndim == 3 else a) < 30000), .6)
    yx = [g * abs(h["LTM1_2"]) * h[f"E_{c}SMD"] + h["LTM1_2"] * h[f"E_{c}CEN"] + h[f"LTV{n}"] - 1 for g, c, n in ((D.GRID[0], "X", 2), (D.GRID[1], "Y", 1))]
    v = D.ndimage.map_coordinates(a, yx, order=1)
    t = [int(q) for q in h["UTSTART"].split(":")]
    return F.halves(np.where(np.hypot(*D.GRID) < .98, v, 0)), dt.datetime.strptime(day, "%Y%m%d") + dt.timedelta(hours=t[0], minutes=t[1] + 25)


def ruler(t):
    """A held-out film day of 1996 to 1999: scores with SOHO as before, with SOHO laid on the film, and with Kitt Peak laid on it"""
    import full_disk_map as M
    day, sec = t["day"], int(t["ha"].rsplit("_", 1)[1][:6])
    when = dt.datetime.strptime(day, "%Y%m%d") + dt.timedelta(hours=sec // 10000, minutes=sec // 100 % 100)
    ha, b0 = D.halpha(ask(t["ha"]))[0], M.tilt(when)
    o, out = M.log_odds(ha, when, b0, F.NETS), dict(day=day)
    soho = F.halves(D.field(D.X.download(t["mdi"]["url"]), t["mdi"]))
    out["SOHO as before"] = M.score(o, soho, when, b0)["all"]
    out["SOHO laid"] = M.score(o, lay(ha, soho, b0, 0)[0], when, b0)["all"]
    folder = f"{KP}kpvt/daily/medres/{day[2:4]}.{day[4:6]}/"
    f = re.findall(rf'href="({day[2:]}mag\.Z)"', ask(folder).decode("latin1"))
    if f:
        v, at = later(ask(folder + f[0]), day)
        v, turn, shift, clear = lay(ha, v / np.sqrt(np.mean(v**2)) * np.sqrt(np.mean(soho**2)), b0, (at - when).total_seconds() / 3600)  # its files are not in gauss
        out |= {"Kitt Peak laid": M.score(o, v, when, b0)["all"], "turn": turn, "shift": shift, "clear": round(clear, 2), "share of plus and minus alike": float(np.mean((v * soho > 0)[(np.abs(soho) > 60) & (np.abs(v) > 60)]))}
    return out


def bridge():
    T = [t for t in json.loads(D.LIST.read_text()) if t.get("r", 0) > D.GOOD and t["day"] < "2000" and F.held_out(t["day"])]
    with ProcessPoolExecutor(4, get_context("spawn"), F.start) as cpu:
        R = list(cpu.map(ruler, T))
    (STORE / "bridge.json").write_text(json.dumps(R, indent=0))
    for q in R:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in q.items()})
    B = [q for q in R if q.get("clear", 0) > .1 and np.isfinite(q["Kitt Peak laid"])]
    print(len(R), "days,", len(B), "with Kitt Peak:", {k: round(float(np.mean([q[k] for q in B])), 3) for k in ("SOHO as before", "SOHO laid", "Kitt Peak laid")})


def score():
    import full_disk_map as M
    T = []
    for f in sorted(STORE.glob("19*.npz")):
        z = np.load(f)
        t = dt.datetime.fromisoformat(str(z["time"]))
        q = M.score(z["odds"].astype(np.float32), z["field"].astype(np.float32), t, float(z["b0"]))
        T.append(dict(day=f.stem, stretch=t.toordinal() // 28, hours=round(float(z["hours"]), 2), match=round(float(z["r"]), 3), turn=int(z["turn"]), shift=float(z["shift"]), right=q["all"], all_leading=q["all_leading"],
                      sure_share=q["sure 0.9"][0], right_where_sure=q["sure 0.9"][1]))
    with OUT.open("w") as f:
        w = csv.DictWriter(f, T[0], lineterminator="\n")
        w.writeheader()
        w.writerows(T)
    g = np.random.default_rng(0)
    for a, b in ((1974, 1993), (1974, 1976), (1977, 1986), (1987, 1993)):
        R = np.array([(q["right"], q["all_leading"], q["right_where_sure"]) for q in T if a <= int(q["day"][:4]) <= b])
        ci = np.percentile(R[g.integers(0, len(R), (4000, len(R))), 0].mean(1), [2.5, 97.5])
        print(a, b, len(R), "days: right %.3f [%.3f, %.3f], all leading %.3f, where 90 %% sure %.3f" % (R[:, 0].mean(), *ci, R[:, 1].mean(), np.nanmean(R[:, 2])))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    dict(days=days, maps=maps, bridge=bridge, score=score)[sys.argv[1]](*sys.argv[2:])
