"""Which regions grew fastest in 1974 to 1992, days without a magnetogram included, and did any grow faster than the record holder of September 2017?

    python beyond_afm/solar_history/births.py flux        flux within 60,000 km of every place, for every map of the film and every magnetogram -> /dev/shm/births.npz
    python beyond_afm/solar_history/births.py check       growth on film against growth in Kitt Peak's magnetograms, same places, same days
    python beyond_afm/solar_history/births.py yardstick   the same sums for the two fastest regions of SDO's time
    python beyond_afm/solar_history/births.py run         the list of fastest growths -> births.csv

Kitt Peak measured the field once on seven days of ten; film from Austria (about 8 h UT) and Tokyo (about 1 h UT) fills days between and shows a region at up to three times a day.

RULES, written on 26 December 2026 before it was run.
- Flux: strength (network's for the film, measured for magnetograms, zero of the magnetograph taken out) above 50 G, divided by mu squared (field taken as upright, areas seen aslant), summed within 60,000 km;
  only where mu is above .77 (within 40 degrees of the middle): nearer the limb the yardstick region of 2014, long full grown, still "grew" by 1.5e21 Mx per hour, which is the slant of its field.
- Growth: flux of a place less the flux of the same place, carried by the Sun's rotation, in another image of the same observatory 15 to 36 hours before, per hour. Magnetograms the same among themselves.
- One birth or growth is counted once: the largest growth within 3 days and 100,000 km. It is listed only if the next image within 36 hours, of either observatory or Kitt Peak, still has 60 % of the flux after it,
  and files flagged by archive_audit.py are left out.
- The film's growth counts as a measurement only if `check` shows r of .6 or more with Kitt Peak's growth on the same days at places with 5e20 Mx of growth in either; the film's numbers are then scaled by the
  ratio found there.
- Yardstick: AR 12673 of September 2017, "one of the fastest magnetic flux emergence ever observed" (Sun and Norton 2017, arXiv 1711.08383): both signs together 4.93 x 10^20 Mx per hour on average from
  3 September on, up to 1.12 x 10^21 over six hours; and AR 12192 of October 2014, there 8.04 x 10^20 on average. They measured much finer data in another way, so the same sum of the same kind, a day apart, is taken
  from SDO's magnetograms of both, brought to this grid (`yardstick`), and only that is compared.
"""
import csv
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import archive_audit as A  # noqa: E402

B, F, FILE = A.B, A.F, Path("/dev/shm/births.npz")
MM = 696 * (B.X[0, 1] - B.X[0, 0])  # a point of the 410 grid, thousand km
DISC = np.hypot(*np.mgrid[-18:19, -18:19]) * MM <= 60
MU = np.sqrt(np.maximum(1 - B.X**2 - B.Y**2, 1e-4))


def summed(a):
    """Flux in 10^20 Mx within 60,000 km of every fourth place"""
    q = np.where((MU > .7) & (a > 50), a / MU**2, 0) * (MM * 1e8) ** 2 / 1e20
    return np.where(MU > .77, signal.fftconvolve(q, DISC, "same"), np.nan)[1::4, 1::4].astype(np.float32)


def one(q):
    kind, n = q
    if kind == "kitt peak":
        v, t = np.nan_to_num(F.field(n)), dt.datetime.fromisoformat(F.times()[n])
        a = np.abs(v - np.median(v[np.hypot(B.X, B.Y) < .9]))
    else:
        a, t = 100 * np.exp(np.clip(np.load(F.MAPS / "more" / f"{n}.npy").astype(np.float32)[1], -6, 4)), F.image_time(n)
    return kind, n, t.toordinal() + (t.hour + t.minute / 60) / 24, A.M.tilt(t), summed(a)


def flux():
    L = [("kitt peak", d) for d in sorted(F.times()) if (F.T.STORE / "field" / f"{d}.npy").exists()]
    L += [("mitaka" if p.stem.startswith("hm") else "kanzelhoehe", p.stem) for p in sorted((F.MAPS / "more").glob("*.npy"))]
    with ProcessPoolExecutor(4) as p:
        R = list(p.map(one, L, chunksize=16))
    np.savez(FILE, kind=[r[0] for r in R], name=[r[1] for r in R], t=[r[2] for r in R], b0=[r[3] for r in R], a=np.stack([r[4] for r in R]))


def load():
    global D
    D = {k: v for k, v in np.load(FILE).items()}
    f = Path(__file__).with_name("archive_audit.csv")
    bad = {r["file"] for r in csv.DictReader(f.open()) if r["mirrored"] != "plus and minus swapped"} if f.exists() else set()
    D["ok"] = np.array([n not in bad for n in D["name"]])


def carried(j, i):
    """Flux map of file j as its places stand at the time of file i"""
    return A.moved(D["a"][j], D["b0"][i], D["t"][j] - D["t"][i])


def growth(i):
    """Growth per hour up to file i since the file of the same archive 15 to 36 hours before (nearest to a day): map, hours, that file"""
    d = (D["t"][i] - D["t"]) * 24
    J = np.flatnonzero((d >= 15) & (d <= 36) & (D["kind"] == D["kind"][i]) & D["ok"])
    if not len(J) or not D["ok"][i]:
        return None
    j = J[np.abs(d[J] - 24).argmin()]
    return (D["a"][i] - carried(j, i)) / d[j], float(d[j]), int(j)


def pair(i):
    """A magnetogram's growth map beside that of the film taken nearest to it, both a day apart, at places that changed by 5e20 Mx or more in either; one value per 60,000 km"""
    g = growth(i)
    if g is None:
        return []
    out = []
    for kind in ("kanzelhoehe", "mitaka"):
        J = np.flatnonzero((np.abs(D["t"] - D["t"][i]) < .5) & (D["kind"] == kind))
        if len(J):
            j = J[np.abs(D["t"][J] - D["t"][i]).argmin()]
            h = growth(j)
            if h is not None and abs(h[1] - g[1]) < 8:
                f = A.moved(np.nan_to_num(h[0], nan=np.nan), D["b0"][i], D["t"][j] - D["t"][i])
                a, b = g[0][::4, ::4] * 24, f[::4, ::4] * 24
                k = np.isfinite(a) & np.isfinite(b) & (np.maximum(np.abs(a), np.abs(b)) > 5)
                out += [(kind, int(D["t"][i]) // 28, float(x), float(y)) for x, y in zip(a[k], b[k])]
    return out


def check():
    load()
    with ProcessPoolExecutor(4, initializer=load) as p:
        R = [r for q in p.map(pair, np.flatnonzero(D["kind"] == "kitt peak"), chunksize=16) for r in q]
    for kind in ("kanzelhoehe", "mitaka"):
        a = np.array([r[1:] for r in R if r[0] == kind])
        big = a[:, 1] > 20
        print(kind, len(a), "places on", len(np.unique(a[:, 0])), "stretches: r", round(np.corrcoef(a[:, 1], a[:, 2])[0, 1], 2), "; where Kitt Peak grew by over 2e21 a day the film shows", round(float(np.median(a[big, 2] / a[big, 1])), 2),
              "of it (n", big.sum(), "), grows too in", round(float((a[big, 2] > 0).mean()), 2))


def place(i, k):
    x, y = A.X[k], A.Y[k]
    b, z = np.radians(D["b0"][i]), np.sqrt(1 - x**2 - y**2)
    la = np.arcsin(y * np.cos(b) + z * np.sin(b))
    return np.degrees(la), np.degrees(np.arctan2(x, z * np.cos(b) - y * np.sin(b)))


def peaks(i):
    g = growth(i)
    if g is None:
        return []
    m, h, j = np.nan_to_num(g[0], nan=-9), g[1], g[2]
    out = []
    for _ in range(3):
        k = np.unravel_index(m.argmax(), m.shape)
        if m[k] < .8:  # 8e19 Mx per hour, 2e21 a day
            break
        la, lo = place(i, k)
        d = (D["t"] - D["t"][i]) * 24
        after = [(float(d[n]), str(D["kind"][n]), float(carried(n, i)[k])) for n in np.flatnonzero((d > 3) & (d <= 36) & D["ok"])]
        out.append(dict(file=i, before=j, rate=float(m[k]), hours=h, flux=float(D["a"][i][k]), was=float(D["a"][i][k] - m[k] * h), lat=float(la), lon=float(lo), after=after))
        m[np.hypot(A.X - A.X[k], A.Y - A.Y[k]) < 100 / 696] = -9
    return out


def run():
    load()
    with ProcessPoolExecutor(4, initializer=load) as p:
        R = [r for q in p.map(peaks, range(len(D["t"])), chunksize=16) for r in q]
    n0, rows, used = len(R), [], []
    R = [r for r in R if any(np.isfinite(a[2]) and a[2] >= .6 * r["flux"] for a in r["after"][:3])]
    print(n0, "growths above 2e21 Mx a day,", len(R), "still there in the next image")
    for r in sorted(R, key=lambda r: -r["rate"]):
        t = D["t"][r["file"]]
        spin = (r["lon"] - 13.2 * t) % 360
        if any(abs(t - u) < 3 and abs((spin - s + 180) % 360 - 180) < 9 and abs(r["lat"] - q) < 9 for u, s, q in used):
            continue
        used.append((t, spin, r["lat"]))
        rows.append(dict(archive=D["kind"][r["file"]], file=D["name"][r["file"]], time=str(dt.datetime.fromordinal(int(t)) + dt.timedelta(days=t % 1))[:16], latitude=round(r["lat"]), longitude=round(r["lon"]), rate=round(r["rate"], 2), hours=round(r["hours"], 1),
                         flux_before=round(r["was"], 1), flux_after=round(r["flux"], 1), later="; ".join(f"{h:.0f} h {k} {x:.0f}" for h, k, x in r["after"][:4])))
    with Path(__file__).with_name("births.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "different ones")
    for k in ("kitt peak", "kanzelhoehe", "mitaka"):
        for r in [r for r in rows if r["archive"] == k][:12]:
            print(*r.values())


def yardstick():
    """SDO's magnetograms at noon of the days round both regions, kept apart from the teaching data"""
    import json
    import full_disk as H
    import full_disk_today as K
    here, global_ = Path("/dev/shm/yardstick"), {}
    here.mkdir(exist_ok=True)
    for name, first, n in (("AR 12673", dt.datetime(2017, 9, 1, 12), 6), ("AR 12192", dt.datetime(2014, 10, 20, 12), 8)):
        for k in range(n):
            t = first + dt.timedelta(k)
            f = here / f"{t:%Y%m%d}.npy"
            if not f.exists():
                j = json.loads(K.Q.once(f"{K.JSOC}/cgi-bin/ajax/jsoc_info?op=rs_list&ds=hmi.M_720s%5B{t:%Y.%m.%d_%H:%M:%S}_TAI/12m%5D&key=QUALITY,CRPIX1,CRPIX2,CDELT1,CROTA2,CRLT_OBS,RSUN_OBS&seg=magnetogram"))
                m = {q["name"]: q["values"][0] for q in j["keywords"]}
                np.save(f, F.F.halves(H.field(K.Q.once(K.FILES + j["segments"][0]["values"][0]), m)).astype(np.float32))
            global_.setdefault(name, []).append((t.toordinal() + .5, A.M.tilt(t), summed(np.abs(np.load(f)))))
        for (t0, _, a), (t1, b1, b) in zip(global_[name], global_[name][1:]):
            g = (b - A.moved(a, b1, t0 - t1)) / 24
            k = np.unravel_index(np.nan_to_num(g, nan=-9).argmax(), g.shape)
            print(name, dt.date.fromordinal(int(t1)), "fastest growth in a day", round(float(g[k]), 2), "x 1e20 Mx per hour at latitude", round(float(np.degrees(np.arcsin(A.Y[k])) + b1)), "x", round(float(A.X[k]), 2), "to", round(float(b[k])))


if __name__ == "__main__":
    dict(flux=flux, check=check, yardstick=yardstick, run=run)[sys.argv[1]]()
