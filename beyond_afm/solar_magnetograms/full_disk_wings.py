"""Do images a little off the centre of the H-alpha line help to tell plus from minus? Kanzelhoehe's own wing images, 2003 to 2005, with SOHO's magnetograms.

The observatory's camera of those years took, every quarter of an hour or so, images on both sides of the line within some seconds of one in its centre (FILTER in the header, in steps of the filter: 0 centre,
140 one side, -160 or later -350 the other). Seen there: threads and filaments that move, and the ground below them.

    python beyond_afm/solar_magnetograms/full_disk_wings.py get          centre, both sides and magnetogram of each day -> /dev/shm/wings, three files at a time from each site

    python beyond_afm/solar_magnetograms/full_disk_wings.py gather       teaching set
    python beyond_afm/solar_magnetograms/full_disk_wings.py teach ARM FOLD        ARM centre or wings, FOLD 0, 1, 2
    python beyond_afm/solar_magnetograms/full_disk_wings.py maps ARM              every scored day by the network that was not taught near it
    python beyond_afm/solar_magnetograms/full_disk_wings.py tell

PROTOCOL, written on 25 December 2026 before any network was taught.
- Three folds by stretches of 28 days: the middle fortnight of every third stretch is scored by a network that saw nothing of that stretch nor of the week on either side of it. So every stretch is scored.
- Arms: "centre" (one image, as the network used now) and "wings" (the same image and those on both sides, 8 more inputs that do nothing at the start). Same start (network taught on film of 1974 to 1992, which
  never saw these years), same days, same steps, same seed.
- Score: share of the measured field above 30 G within .95 radii with the right plus or minus, mean over a stretch's days, then over stretches; paired difference, 95 % interval from drawing stretches anew.
  Wings help if the interval lies above 0. Beside it: inside and outside active regions, unsure places (centre less than 80 % sure), and overlap of active regions.
- RESULT, 206 days in 27 stretches: centre .811, wings .822, +.0110 [+.0067, +.0161], better in 24 of 27; where the centre is unsure .615 -> .645; overlap of regions .791 -> .787 (-.004 [-.009, +.002]).
- Whether a second image in the centre of the line would do the same is not told apart here.

H-alpha: Kanzelhoehe Observatory, University of Graz, Austria. Field: SOHO/MDI (SOHO is a project of ESA and NASA).
"""
import datetime as dt
import gzip
import io
import json
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import dot_mdi as X
import dot_mdi_list as DL

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solar_evolution"))
import full_disk as D  # noqa: E402
import full_disk_map as M  # noqa: E402
import full_disk_strength as W  # noqa: E402
import full_disk_two_films as Q  # noqa: E402

STORE = Path("/dev/shm/wings")


def days():
    return [t for t in json.loads(D.LIST.read_text()) if t.get("r", 0) > D.GOOD and "20030501" < t["day"] < "20050901" and "/halpha1a" in t["ha"]]


def step(b):
    """Where in the line: steps of the filter, None if the file does not say"""
    from astropy.io import fits
    with fits.open(io.BytesIO(gzip.decompress(b))) as z:
        return z[0].header.get("FILTER")


def picture(b):
    warnings.filterwarnings("ignore")
    return np.clip(np.round(D.halpha(b)[0] * 100), 0, 255).astype(np.uint8)


def bursts(names):
    """Groups of images within 40 s of each other: (time of day in seconds, names, with the one before and after)"""
    s = [int(n[9:11]) * 3600 + int(n[11:13]) * 60 + int(n[13:15]) for n in names]
    out, k = [], 1
    while k < len(s) - 1:
        if s[k + 1] - s[k - 1] < 40:
            e = k + 1
            while e + 1 < len(s) and s[e + 1] - s[e] < 20 and e - k < 5:
                e += 1
            out.append((s[k], names[max(k - 2, 0):e + 2]))
            k = e
        k += 1
    return out


def one(t, cpu):
    f = STORE / f"{t['day']}.npz"
    if f.exists():
        return "there"
    try:
        d = t["ha"].rsplit("/", 1)[0] + "/"
        with D.KSO:
            L = sorted(set(re.findall(r'href="(\d{8}_\d{6}[^"?/]*fts[^"]*)"', D.fetch(d).decode())))
        got = None
        for s, names in sorted(bursts(L), key=lambda q: abs(q[0] - t["mdi"]["sec"]))[:2]:
            if abs(s - t["mdi"]["sec"]) > 5400:
                break
            B = {}
            for n in names:
                with D.KSO:
                    b = D.fetch(d + n)
                w = step(b)
                if w is None:
                    return "header silent"
                w = "centre" if w == 0 else "red" if 100 <= w <= 200 else "blue" if w < -100 else None
                if w and w not in B:
                    B[w] = b, n
                if len(B) == 3:
                    break
            if len(B) == 3:
                got = B, s
                break
        if not got:
            return "no burst"
        B, s = got
        m = t["mdi"]
        if abs(s - m["sec"]) > 3000:  # another magnetogram of the day is nearer
            m = min((q for q in DL.mdi(t["day"])), key=lambda q: abs(q["sec"] - s))
        with D.SOHO:
            b = X.download(m["url"])
        P = {k: cpu.submit(picture, q[0]) for k, q in B.items()}
        v = np.round(M.halves(cpu.submit(D.field, b, m).result())).astype(np.int16)
        P = {k: p.result() for k, p in P.items()}
        r = D.agree(P["centre"].astype(np.float32) / 100, np.repeat(np.repeat(v, 2, 0), 2, 1).astype(np.float32))
        n = B["centre"][1]
        np.savez(f, **P, field=v, time=f"{dt.datetime.strptime(n[:15], '%Y%m%d_%H%M%S')}", gap=s - m["sec"], r=r, blue_step=step(B["blue"][0]))
        return f"{r:.2f}"
    except (RuntimeError, OSError, ValueError, KeyError, EOFError, TypeError) as e:
        return repr(e)[:80]


def get():
    STORE.mkdir(exist_ok=True)
    T, t0 = days(), dt.datetime.now()
    T = [T[k] for k in np.random.default_rng(0).permutation(len(T))]
    print(len(T), "days", flush=True)
    why = {}
    with ThreadPoolExecutor(5) as p, ProcessPoolExecutor(1, get_context("spawn")) as cpu:
        for k, r in enumerate(p.map(lambda t: one(t, cpu), T)):
            why[r if not r[:1].isdigit() else "fine"] = why.get(r if not r[:1].isdigit() else "fine", 0) + 1
            if k % 20 == 0:
                print(k, T[k]["day"], r, why, (dt.datetime.now() - t0).seconds, "s", flush=True)
    print("done", why)



NETS, OUT = X.DATA / "full_disk_wings_net", STORE / "maps"


def stretch(day):
    return divmod(Q.number(day), 28)


def scored(day, fold):
    s, k = stretch(day)
    return s % 3 == fold and 7 <= k < 21


def taught(day, fold):
    s, k = stretch(day)
    return not (s % 3 == fold or s % 3 == (fold + 1) % 3 and k < 7 or s % 3 == (fold - 1) % 3 and k >= 21)


def usable():
    return [p for p in sorted(STORE.glob("2*.npz")) if float(np.load(p)["r"]) > D.GOOD]


def folded(a):
    """820 x 820 of steps of .01 -> 4 maps of 410 x 410, as full_disk_net.tile scales the image itself"""
    a = np.asarray(a, np.float32) / 100
    a = np.where(a > 0, np.clip((a - 1) * 5, -3, 3), 0)
    return [a[p::2, q::2] for p in (0, 1) for q in (0, 1)]


def gather():
    P = usable()
    Path(W.SET).mkdir(exist_ok=True)
    Z = [np.load(p) for p in P]
    np.save(f"{W.SET}/ha_wings.npy", np.stack([z["centre"] for z in Z]))
    np.save(f"{W.SET}/side_wings.npy", np.stack([np.stack([z["red"], z["blue"]]) for z in Z]))
    np.save(f"{W.SET}/field_wings.npy", np.stack([z["field"] for z in Z]))
    T = [dt.datetime.fromisoformat(str(z["time"])) for z in Z]
    Path(f"{W.SET}/list_wings.json").write_text(json.dumps([dict(day=p.stem, time=str(t), b0=M.tilt(t), kind="mdi") for p, t in zip(P, T)]))
    print(len(P), "days,", len({stretch(p.stem)[0] for p in P}), "stretches; scored, taught by fold:", [(sum(scored(p.stem, f) for p in P), sum(taught(p.stem, f) for p in P)) for f in range(3)])


class Tiles(W.Tiles):
    def extra(self, k, cut, lead, rng):
        if not hasattr(self, "side"):
            self.side = np.load(f"{W.SET}/side_wings.npy", mmap_mode="r")
        return np.stack([cut(a) * c for b in self.side[k] for c in [np.float32(rng.uniform(.7, 1.4))] for a in folded(b)])


def teach(arm, fold, steps=1200):
    NETS.mkdir(exist_ok=True)
    f, keep = int(fold), lambda d: taught(d, int(fold))
    W.train(f"{arm} {fold}", f, int(steps), keep, NETS / f"{arm}_{fold}.pt", start=Q.NETS / f"fold{f % 2 + 1}_more_s0.pt", more="_wings", tiles=Tiles(keep, more="_wings") if arm == "wings" else None,
            wide=8 if arm == "wings" else 0)


def map_one(q):
    import torch
    torch.set_num_threads(1)
    arm, fold, L = q
    net = [W.load(NETS / f"{arm}_{fold}.pt")]
    for d in L:
        z = np.load(STORE / f"{d}.npz")
        t = dt.datetime.fromisoformat(str(z["time"]))
        e = [a for n in ("red", "blue") for a in folded(z[n])] if arm == "wings" else None
        np.save(OUT / f"{arm}_{d}.npy", W.maps(z["centre"].astype(np.float32) / 100, t, M.tilt(t), net, extra=e).astype(np.float16))


def maps(*arms):
    OUT.mkdir(exist_ok=True)
    J = [(a, f, L[k:k + 6]) for a in arms for f in range(3) for L in [[p.stem for p in usable() if scored(p.stem, f)]] for k in range(0, len(L), 6)]
    with ProcessPoolExecutor(4, get_context("spawn")) as p:
        list(p.map(map_one, J))


def score_one(d):
    import score as S
    v, r = np.load(STORE / f"{d}.npz")["field"].astype(np.float32), {}
    if S.areas(v, v)["area"] <= .002:
        return None
    first = np.load(OUT / f"centre_{d}.npy").astype(np.float32)
    unsure = np.abs(first[0]) < np.log(4)
    for a in ("centre", "wings"):
        o, s = np.load(OUT / f"{a}_{d}.npy").astype(np.float32)
        q = S.scores(o, 100 * np.exp(np.clip(s, -6, 4)), v)
        r[a] = [q["right"], q["regions"], q["outside"], S.right(o, v, unsure), q["overlap"]]
    return stretch(d)[0], r


def tell():
    with ProcessPoolExecutor(4) as p:
        R = [r for r in p.map(score_one, [p.stem for p in usable() if any(scored(p.stem, f) for f in range(3))]) if r]
    s = np.array([r[0] for r in R])
    u = np.unique(s)
    H = {a: np.stack([np.mean([r[1][a] for r in R if r[0] == t], 0) for t in u]) for a in ("centre", "wings")}
    i = np.random.default_rng(0).integers(len(u), size=(10000, len(u)))
    print(len(R), "days,", len(u), "stretches")
    for k, n in enumerate(("right", "inside active regions", "outside", "where the centre is unsure", "overlap of regions")):
        d = H["wings"][:, k] - H["centre"][:, k]
        lo, hi = np.percentile(d[i].mean(1), [2.5, 97.5])
        print(f"{n:28} centre {H['centre'][:, k].mean():.3f} wings {H['wings'][:, k].mean():.3f} gain {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], better in {(d > 0).sum()} of {len(u)}")


if __name__ == "__main__":
    dict(get=get, gather=gather, teach=teach, maps=maps, tell=tell)[sys.argv[1]](*sys.argv[2:])
