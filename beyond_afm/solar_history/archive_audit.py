"""Three archives of 1974 to 1992 held against each other: which files are dated wrongly, lie mirrored or turned, or have plus and minus the wrong way round?

    python beyond_afm/solar_history/archive_audit.py patterns     each file as a coarse picture of where the field is strong -> /dev/shm/audit.npz
    python beyond_afm/solar_history/archive_audit.py run          every file against its neighbours in time -> archive_audit.csv
    python beyond_afm/solar_history/archive_audit.py trial        the same with 400 files that were spoilt on purpose: how many are found

The files: Kitt Peak's magnetograms, H-alpha film of Kanzelhoehe (Austria) and of Mitaka (Tokyo). For the film the network gives the strength of the field (maps of full_disk_two_films.py, "more", each by the
network that was not taught on that stretch), so that all three show the same thing and an image can be held against a magnetogram.

RULES, written on 26 December 2026 before it was run.
- Picture: strength, capped at 300 G, blurred over 4 pixels, on 103 x 103 points, within .85 radii. A file is compared with the mean of all other files within 3 days, each carried to its time by the Sun's
  rotation; at least two others.
- Every file is tried as it is, mirrored either way and upside down, turned by any angle in steps of 6 degrees, and as if it had been taken up to 4 days earlier or later, in steps of 3 hours.
  "In order": the best match within 14 degrees and 9 hours of what the archive says, not mirrored. A file is FLAGGED if another way matches with r of .6 or more and beats the match in order by .2 or more.
- Then once more with all flagged files left out of the others' means, so that a wrong file does not put its neighbours in a bad light. Flags of the second pass count.
- A flag is CONFIRMED if the same way (mirroring alike, turn within 15 degrees, time within 12 hours) also wins against the other files of each single archive, for at least two archives, or against two single files.
- Plus and minus, magnetograms only: SWAPPED if the signed picture goes against the neighbours' magnetograms (median r below -.4, one is enough) and against the film's own signs (r below 0), which know no magnetogram.
- Files that match nothing in any way (best r below .3) while their neighbours match each other (median r above .7): listed apart, and compared with every other day of the archives.
"""
import csv
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solar_magnetograms"))
import full_disk_film as B  # noqa: E402
import full_disk_map as M  # noqa: E402
import full_disk_two_films as F  # noqa: E402

FILE, G, NEAR, REACH = Path("/dev/shm/audit.npz"), ndimage.gaussian_filter, 3.2, 4.2
X, Y = B.X[1::4, 1::4], B.Y[1::4, 1::4]
STEP, HALF, IN = X[0, 1] - X[0, 0], X.shape[0] / 2 - .5, np.hypot(X, Y) < .85
HERE = X[IN], Y[IN]
MIRRORS = {"": (1, 1), "east-west": (1, -1)}  # upside down is a turn by 180 degrees, north-south mirrored is both together


def moved(a, b0, days, turn=0, mirror=(1, 1), points=None):
    """The picture as seen `-days` later: what is at a place now came from where the Sun's rotation says; then turned and mirrored. NaN where it was behind the limb. points: only there, as a row"""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    x, y = (X, Y) if points is None else points
    x, y = mirror[1] * (c * x - s * y), mirror[0] * (s * x + c * y)
    b, z = np.radians(b0), np.sqrt(np.maximum(1 - x**2 - y**2, 0))
    q = np.clip(y * np.cos(b) + z * np.sin(b), -1, 1)
    la, lo = np.arcsin(q), np.arctan2(x, z * np.cos(b) - y * np.sin(b)) + np.radians(14.713 - 2.396 * q**2 - 1.787 * q**4 - .9856) * days
    v, u = np.sin(la) * np.cos(b) - np.cos(la) * np.cos(lo) * np.sin(b), np.cos(la) * np.sin(lo)
    see = np.sin(la) * np.sin(b) + np.cos(la) * np.cos(lo) * np.cos(b) > .3
    return np.where(see, ndimage.map_coordinates(a, [v / STEP + HALF, u / STEP + HALF], order=1), np.nan).astype(np.float32)


def picture(q):
    kind, n = q
    if kind == "kitt peak":
        v, t = np.nan_to_num(F.field(n)), dt.datetime.fromisoformat(F.times()[n])
        v = v - np.median(v[np.hypot(B.X, B.Y) < .9])  # zero of the magnetograph
        a, s = np.minimum(np.abs(v), 300), np.clip(v, -300, 300)
    else:
        p, t = np.load(F.MAPS / "more" / f"{n}.npy").astype(np.float32), F.image_time(n)
        a = np.minimum(100 * np.exp(np.clip(p[1], -6, 4)), 300)
        s = a * np.tanh(p[0] / 2)
    k = np.hypot(B.X, B.Y) < .97
    return kind, n, t.toordinal() + (t.hour + t.minute / 60) / 24, M.tilt(t), *(G(np.where(k, x, 0), 4)[1::4, 1::4].astype(np.float32) for x in (a, s))


def patterns():
    L = [("kitt peak", d) for d in sorted(F.times()) if (F.T.STORE / "field" / f"{d}.npy").exists()]
    L += [("mitaka" if p.stem.startswith("hm") else "kanzelhoehe", p.stem) for p in sorted((F.MAPS / "more").glob("*.npy"))]
    with ProcessPoolExecutor(4) as p:
        R = list(p.map(picture, L, chunksize=16))
    np.savez(FILE, kind=[r[0] for r in R], name=[r[1] for r in R], t=[r[2] for r in R], b0=[r[3] for r in R])
    for k, x in ((4, "a"), (5, "s")):  # apart, so that all processes share them
        np.save(FILE.with_name(f"audit_{x}.npy"), np.stack([r[k] for r in R]))
    print({k: sum(r[0] == k for r in R) for k in ("kitt peak", "kanzelhoehe", "mitaka")})


def load():
    global D
    D = dict(np.load(FILE)) | {x: np.load(FILE.with_name(f"audit_{x}.npy"), mmap_mode="r") for x in "as"}


def fit(P, R):
    """r of every picture of P with every one of R (rows of points) over the points both show, at least a third of the disk"""
    p, r = np.nan_to_num(P), np.nan_to_num(R)
    a, b = (np.isfinite(q).astype(np.float32) for q in (P, R))
    n = a @ b.T
    m, o, pp, rr = p @ b.T / n, a @ r.T / n, p**2 @ b.T / n, a @ (r**2).T / n
    return np.where(n > IN.sum() / 3, (p @ r.T / n - m * o) / np.sqrt(np.maximum((pp - m**2) * (rr - o**2), 1e-9)), np.nan)


ANGLES, SLIPS = np.arange(-180, 180, 6), np.arange(-32, 33) / 8


def others(i, out=(), t=None):
    """The others within reach, leaving `out` aside"""
    t = D["t"][i] if t is None else t
    j = np.flatnonzero(np.abs(D["t"] - t) < NEAR)
    return [k for k in j if k != i and k not in out]


def reference(i, J, slips, t=None):
    """Mean picture of the files J as they stand `slips` days from the time of file i"""
    t, out = D["t"][i] if t is None else t, []
    for s in slips:
        U = np.stack([moved(D["a"][j], D["b0"][i], D["t"][j] - t - s, points=HERE) for j in J])  # days from the wanted moment to the file's
        w = np.exp(-np.abs(np.array([D["t"][j] - t - s for j in J])) / 2)[:, None] * np.isfinite(U)
        out.append(np.where(w.sum(0) > 0, np.nansum(np.nan_to_num(U) * w, 0) / np.maximum(w.sum(0), 1e-6), np.nan))
    return np.stack(out)


def judge(a, i, J, t=None, full=False):
    """Best way in order and best way of all of picture a (file i) against the files J: r, r, mirror, turn, days"""
    near = [("", g) for g in ANGLES if abs(g) <= 14]
    if full is False:
        r = float(np.nan_to_num(fit(np.stack([moved(a, 0, 0, g, points=HERE) for _, g in near]), reference(i, J, SLIPS[np.abs(SLIPS) <= .376], t)), nan=-1).max())
        if r > .8:  # no other way can beat it by .2
            return r, r, "", 0, 0.
    ways = [(m, g) for m in MIRRORS for g in ANGLES]
    r = fit(np.stack([moved(a, 0, 0, g, MIRRORS[m], HERE) for m, g in ways]), reference(i, J, SLIPS, t))
    r = np.nan_to_num(r, nan=-1)
    plain = np.array([m == "" and abs(g) <= 14 for m, g in ways])[:, None] & (np.abs(SLIPS) <= .376)[None]
    w, s = np.unravel_index(r.argmax(), r.shape)
    return float(r[plain].max()), float(r[w, s]), ways[w][0], int(ways[w][1]), float(SLIPS[s])


def odd(q):
    return q[1] >= .6 and q[1] - q[0] >= .2


def like(q, p):
    return odd(q) and q[2] == p[2] and abs((q[3] - p[3] + 180) % 360 - 180) <= 15 and abs(q[4] - p[4]) <= .51


def one(q):
    i, out = q
    J = others(i, out)
    if len(J) < 2:
        return i, None
    return i, judge(D["a"][i], i, J)


def closer(q):
    """The flagged file against each archive by itself and against single files"""
    i, out, best = q
    J = others(i, out)
    kinds = {k: [j for j in J if D["kind"][j] == k] for k in np.unique(D["kind"][J])}
    A_ = [k for k, L in kinds.items() if like(judge(D["a"][i], i, L), best)]
    S = [j for j in J if like(judge(D["a"][i], i, [j]), best)]
    return i, A_, [str(D["name"][j]) for j in S], len(J)


def signs(i):
    """Signed magnetogram against its neighbours' (median r) and against the film's own signs, mean of the images within reach"""
    J = others(i)

    def r(j):
        u, k = moved(D["s"][j], D["b0"][i], D["t"][j] - D["t"][i]), IN
        k = k & np.isfinite(u)
        return np.corrcoef(u[k], D["s"][i][k])[0, 1]
    m = [r(j) for j in J if D["kind"][j] == "kitt peak"]
    f = [r(j) for j in J if D["kind"][j] != "kitt peak"]
    return i, float(np.median(m)) if m else np.nan, len(m), float(np.mean(f)) if f else np.nan, len(f)


def run():
    load()
    n = len(D["t"])
    with ProcessPoolExecutor(4, initializer=load) as p:
        first = dict(p.map(one, [(i, ()) for i in range(n)], chunksize=16))
        out = frozenset(i for i, q in first.items() if q and odd(q))
        near = {i for o in out for i in others(o)} | out
        second = first | dict(p.map(one, [(i, out) for i in sorted(near)], chunksize=4))
        flagged = {i: q for i, q in second.items() if q and odd(q)}
        sure = {i: (a, s, m) for i, a, s, m in p.map(closer, [(i, out, q) for i, q in flagged.items()])}
        sign = {i: q for i, *q in p.map(signs, [i for i in range(n) if D["kind"][i] == "kitt peak"], chunksize=16)}
    k = [q for q in second.values() if q]
    print(n, "files,", len(k), "with two others near; match in order, median r", {str(a): round(float(np.median([second[i][0] for i in range(n) if D["kind"][i] == a and second[i]])), 3) for a in np.unique(D["kind"])}, "; flagged first", len(out), "then", len(flagged))
    rows = []
    for i, q in sorted(flagged.items(), key=lambda x: D["t"][x[0]]):
        a, s, m = sure[i]
        rows.append(dict(archive=D["kind"][i], file=D["name"][i], time=str(dt.datetime.fromordinal(int(D["t"][i])) + dt.timedelta(days=D["t"][i] % 1))[:16], in_order=round(q[0], 2), best=round(q[1], 2), mirrored=q[2], turn=q[3], days=round(q[4], 2), confirmed=len(a) > 1 or len(s) > 1, archives=" ".join(a), files=" ".join(s), others=m))
    lost = []
    for i, q in second.items():
        if q and q[1] < .3:
            J = others(i, out)
            peers = [second[j][0] for j in J if second[j]]
            if len(peers) > 1 and np.median(peers) > .7:
                lost.append(i)
                rows.append(dict(archive=D["kind"][i], file=D["name"][i], time=str(dt.datetime.fromordinal(int(D["t"][i])) + dt.timedelta(days=D["t"][i] % 1))[:16], in_order=round(q[0], 2), best=round(q[1], 2), mirrored="matches nothing", others=len(J)))
    for i, (m, nm, f, nf) in sign.items():
        if nm and nf and m < -.4 and f < 0:
            rows.append(dict(archive="kitt peak", file=D["name"][i], time=str(dt.datetime.fromordinal(int(D["t"][i])) + dt.timedelta(days=D["t"][i] % 1))[:16], mirrored="plus and minus swapped", in_order=round(m, 2), best=round(f, 2), others=nm + nf, confirmed=nm > 1))
    with Path(__file__).with_name("archive_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["archive", "file", "time", "in_order", "best", "mirrored", "turn", "days", "confirmed", "archives", "files", "others"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    np.savez("/dev/shm/audit_out.npz", i=[i for i, q in second.items() if q], r=[(q[0], q[1], q[3], q[4]) for q in k], sign=[(i, *q) for i, q in sign.items()])
    for r in rows:
        print(*r.values())


def spoil(q):
    i, way = q
    J, a = others(i), D["a"][i]
    if way == "days":  # as if its date were a day or two off
        s = (1, -1, 2, -2)[i % 4]
        J = others(i, t=D["t"][i] + s)
        return way, len(J) > 1 and judge(a, i, J, D["t"][i] + s), 0
    m, g = {"mirror": ("east-west", 0), "upside": ("", -180), "quarter": ("", 90)}[way]
    return way, len(J) > 1 and judge(moved(a, 0, 0, g, MIRRORS[m]), i, J), 0


def trial():
    load()
    L = np.random.default_rng(0).permutation(len(D["t"]))[:400]
    with ProcessPoolExecutor(4, initializer=load) as p:
        R = list(p.map(spoil, [(int(i), ("days", "mirror", "upside", "quarter")[k % 4]) for k, i in enumerate(L)], chunksize=4))
    for w in ("days", "mirror", "upside", "quarter"):
        q = [r[1] for r in R if r[0] == w and r[1]]
        print(w, len(q), "spoilt, flagged", round(np.mean([odd(x) for x in q]), 2), "; of those whose best match is .6 or more", round(np.mean([odd(x) for x in q if x[1] >= .6]), 2))


if __name__ == "__main__":
    dict(patterns=patterns, run=run, trial=trial)[sys.argv[1]]()
