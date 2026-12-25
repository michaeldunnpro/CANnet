"""The network of full_disk_net.py taught on with photographic film: H-alpha of Mitaka, Tokyo, 1974 to 1992, against Kitt Peak's daily magnetograms.

    python beyond_afm/solar_magnetograms/full_disk_teach_film.py get MAG [USE]      film round the days of kitt_peak_downloads.md; MAG: folder with their .Z files -> STORE
    python beyond_afm/solar_magnetograms/full_disk_teach_film.py more [USE]         more days from Kitt Peak, two files at a time, and their film
    python beyond_afm/solar_magnetograms/full_disk_teach_film.py lay                film upright and field at the same time -> STORE/pairs
    python beyond_afm/solar_magnetograms/full_disk_teach_film.py train WAY SEED [FOLD]   the current network taught on -> data/full_disk_film/ (with FOLD: STORE/folds/)
    python beyond_afm/solar_magnetograms/full_disk_teach_film.py pick               which WAY is best on teaching days it was not taught on
    python beyond_afm/solar_magnetograms/full_disk_teach_film.py maps ARM           maps of the days kept aside; ARM: before, film
    python beyond_afm/solar_magnetograms/full_disk_teach_film.py score              -> data/full_disk_film.csv
    python beyond_afm/solar_magnetograms/full_disk_teach_film.py spots              -> data/full_disk_film_1957_1973.csv

Fixed before any day kept aside was scored:
- Days: the 164 of kitt_peak_downloads.md. The 38 "check" days lie in the middle of every fifth stretch of 28 days (s % 5 == 0); nothing is taught on that stretch.
- More days (added after the first look at the folds, "plain" +.014 [+.005, +.023] on teaching days not taught on, and before any day kept aside was scored): in each stretch
  for teaching up to three more days with a magnetogram and film, nearest to a week before, a week after and two weeks after the listed one, in each check stretch up to two more
  in its middle 14 days, all at least MORE days apart. As in full_disk_net.days a week on either side of a check stretch's middle is never taught on. With more than one check day
  in a stretch the score is the mean of the stretch's days, then of the stretches; intervals by drawing stretches.
- Film: for every day of Japan the image nearest to the magnetogram. Teaching days use all such images within NEAR hours (up to three), check days the nearest one that can be
  laid, and for the mean over days those within DAYS days of it.
- Laying: the film is brought to the grid as in full_disk_before_1974.py; its turn (TURN degrees at most) is the one where bright H-alpha lies best on the UNSIGNED field, turned
  with the Sun to the time of the film. An image counts if full_disk.agree is over LEAST, if no mirror image of the field matches within .1, and if there is an active region.
  LEAST is below full_disk.GOOD because this film is paler: on the teaching days 96 % of the images that count then lie within 4 degrees of upright, as with GOOD (98 %),
  and 105 days are left in place of 91. Neither sign of the field enters. The network gets the film upright.
- Ways to teach, all from the current two networks, learning rate as in full_disk_extra.py: "plain" (1500 steps on the listed days), "bend" (the same, tiles also turned and
  stretched), "more" and "more_bend" (2500 steps on all days). The way is chosen on the teaching days alone: four folds by stretch (s % 5 = 1 to 4), each scored on its listed days
  by a network (seed 0) that was not taught on that fold nor, for "more", within two weeks of its listed days, so that no region is seen in both. Of the last two only the one that follows the better of the first two is run,
  and on folds 1 and 2 alone, to save an hour (settled while it was being taught, before any of its scores); it is taken if it does better there than the better of the first two. (A "short" way was planned first and
  dropped for "more", without having been run.)
- Score: full_disk_map.score, share of the field over 30 G inside its edge with the right plus or minus, a day per stretch; mean over days, intervals by drawing days.
  Main comparison: "film" minus "before" (the current network) on single images. Teaching helps if the whole 95 % interval is above zero. Second: the same with the mean over days.
- Third: the 541 sunspots of 1957 to 1973 of full_disk_before_1974.py, film without any magnetogram, with the same networks. Those spots were scored three times before.

H-alpha: credit NAOJ. NSO/Kitt Peak data used here are produced cooperatively by NSF/NOAO, NASA/GSFC, and NOAA/SEL.
"""
import csv
import datetime as dt
import json
import re
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image

import closed_sites
import dot_mdi
import full_disk as D
import full_disk_before_1974 as B
import full_disk_days as Y
import full_disk_film as F
import full_disk_old_film as O

STORE, OUT, TABLE = D.X.DATA / "kitt_peak", D.X.DATA / "full_disk_film", D.X.DATA / "full_disk_film.csv"
NEAR, DAYS, TURN, LEAST, MORE = 36, 3, 30, .2, 4
WAYS = dict(plain=(1500, False, False), bend=(1500, True, False), more=(2500, False, True), more_bend=(2500, True, True))  # steps, bent tiles, all days


def listed():
    """The days of the list, and what each is for"""
    names = re.findall(r"`(\d{6})MA\.Z`", (Path(__file__).parent / "kitt_peak_downloads.md").read_text())
    out = {}
    for n in sorted(set(names)):
        s, k = divmod(dt.datetime.strptime("19" + n, "%Y%m%d").toordinal(), 28)
        out["19" + n] = "teach" if s % 5 else "check"
        assert s % 5 or 7 <= k < 21
    return out


def film_of(L):
    """Names of the film images of each day, and the images themselves"""
    with ThreadPoolExecutor(3) as p:
        S = film_list(p)
        for q in L.values():
            when, near = dt.datetime.fromisoformat(q["when"]), []
            for k in range(-DAYS - 1, DAYS + 3):
                f = S.get(f"{when + dt.timedelta(days=k):%y%m%d}")
                if f:
                    n = min(f, key=lambda n: abs(Y.seen(n) - when))
                    if q["use"] == "check" or abs((Y.seen(n) - when).total_seconds()) <= NEAR * 3600:
                        near.append(n)
            q["film"] = near
        want = sorted({n for q in L.values() for n in q["film"] if not (STORE / "film" / f"{n}.jpg").exists()})
        for n, b in zip(want, p.map(lambda n: Y.read(f"{Y.URL}/19{n[2:4]}/{n}.jpg"), want)):
            if b:
                (STORE / "film" / f"{n}.jpg").write_bytes(b)
    (STORE / "days.json").write_text(json.dumps(L, indent=0))
    print(len(L), "days,", len(list((STORE / "film").glob("*.jpg"))), "images; hours of the magnetograms", sorted({q["when"][11:13] for q in L.values()}))


def film_list(p):
    """Japan's date, YYMMDD -> names of its images"""
    f, S = STORE / "film.json", {}
    if not f.exists():
        for t in p.map(lambda y: Y.read(f"{Y.URL}/{y}/"), range(1974, 1993)):
            for n in set(re.findall(r'href="(hm\d{6}(?:[01]\d|2[0-3])[0-5]\d)\.jpg"', t.decode("latin1"))):  # a few names hold no valid time
                S.setdefault(n[2:8], []).append(n)
        f.write_text(json.dumps(S))
    return json.loads(f.read_text())


def get(mag, only=""):
    """only: "check" or "teach", the days of one use alone"""
    (STORE / "film").mkdir(exist_ok=True, parents=True)
    (STORE / "field").mkdir(exist_ok=True)
    L = {d: use for d, use in listed().items() if only in use}
    with ProcessPoolExecutor(4) as p:
        for day, (v, when) in zip(L, p.map(O.measured, [(Path(mag) / f"{d[2:]}MA.Z").read_bytes() for d in L], L)):
            np.save(STORE / "field" / f"{day}.npy", v.astype(np.float32))
            L[day] = dict(use=L[day], when=str(when))
    f = STORE / "days.json"
    film_of((json.loads(f.read_text()) if f.exists() else {}) | L)


def kitt_peak(u):
    """One file or page, no second try; a pause after each"""
    closed_sites.check(u)
    r = subprocess.run(["curl", "-sS", "-f", "-m", "300", "-A", "Python script fetching a list of files, two at a time", u], capture_output=True)
    time.sleep(1)
    if r.returncode:
        raise RuntimeError(f"{u}: {r.stderr.decode()[:120]}")
    return r.stdout


def choose():
    """More days: day -> use and file. Kitt Peak's list pages are read once, for the names of its magnetograms only"""
    f = STORE / "kitt_peak.json"
    if not f.exists():
        with ThreadPoolExecutor(2) as p:
            L = {n: k for k, t in zip(range(1, 45), p.map(lambda k: kitt_peak(f"{O.KP}512_cdrom/512_{k}/").decode("latin1"), range(1, 45))) for n in re.findall(r'href="(\d{6}MA\.Z)"', t)}
        f.write_text(json.dumps(L))
    has, have, out = json.loads(f.read_text()), listed(), {}
    with ThreadPoolExecutor(3) as p:
        S = film_list(p)
    days, first = {}, {dt.datetime.strptime(d, "%Y%m%d").toordinal() // 28: dt.datetime.strptime(d, "%Y%m%d").toordinal() % 28 for d in have}
    for n in has:
        d = dt.datetime.strptime("19" + n[:6], "%Y%m%d")
        if f"{d:%y%m%d}" in S or f"{d + dt.timedelta(1):%y%m%d}" in S:
            s, k = divmod(d.toordinal(), 28)
            if (7 <= k < 21) if s % 5 == 0 else not (s % 5 == 1 and k < 7 or s % 5 == 4 and k >= 21):
                days.setdefault(s, {})[k] = n
    for s, K in days.items():
        c = first.get(s, 14)
        got = [c] if s in first else []
        for want in ((7, 20, 14) if s % 5 == 0 else (c - 7, c + 7, c + 14 if c < 14 else c - 14, c)):
            if len(got) - (s in first) < (2 if s % 5 == 0 else 3):
                free = [k for k in K if all(abs(k - g) >= MORE for g in got)]
                if free:
                    k = min(free, key=lambda k: abs(k - want))
                    got.append(k)
                    out["19" + K[k][:6]] = ("check" if s % 5 == 0 else "teach", has[K[k]], K[k])
    return out


def more(only=""):
    L, C = json.loads((STORE / "days.json").read_text()), {d: q for d, q in choose().items() if only in q[0]}
    when = STORE / "when.json"
    W = json.loads(when.read_text()) if when.exists() else {}
    todo = sorted(set(C) - set(W))
    print(len(C), "more days:", {u: sum(q[0] == u for q in C.values()) for u in ("teach", "check")}, "to fetch", len(todo), flush=True)

    def one(d):
        return O.measured(kitt_peak(f"{O.KP}512_cdrom/512_{C[d][1]}/{C[d][2]}"), d)
    with ThreadPoolExecutor(2) as p:
        for i, (d, q) in enumerate(zip(todo, [p.submit(one, d) for d in todo])):
            try:
                v, t = q.result()
            except (ValueError, KeyError, TypeError, StopIteration) as e:
                print(d, repr(e)[:100], flush=True)  # some headers of 1986 give no time
                W[d] = ""
                continue
            except RuntimeError:
                p.shutdown(wait=False, cancel_futures=True)
                raise
            np.save(STORE / "field" / f"{d}.npy", v.astype(np.float32))
            W[d] = str(t)
            when.write_text(json.dumps(W))
            if i % 50 == 0:
                print(i, len(todo), d, flush=True)
    for d in C:
        if W.get(d):
            L[d] = dict(use=C[d][0], when=W[d])
    film_of(L)


def lay_one(q):
    """One film image and the field of its day: turn, match and whether it counts; the pair saved"""
    import full_disk_map as M
    warnings.filterwarnings("ignore")
    day, n, when = q
    f = STORE / "film" / f"{n}.jpg"
    out = dict(day=day, film=n)
    if not f.exists():
        return out | dict(drop="no image")
    a = np.asarray(Image.open(f).convert("L"), np.float32)
    G = [d for d in B.disks(a) if 40 <= d["grey"] <= 235]
    if not G:
        return out | dict(drop="no disk")
    t = Y.seen(n)
    P, b0, hours = dot_mdi.tilt(f"{t:%Y%m%d}"), M.tilt(t), (dt.datetime.fromisoformat(when) - t).total_seconds() / 3600
    v = F.back(np.load(STORE / "field" / f"{day}.npy"), b0, hours)
    k = np.hypot(F.Y, F.X) < .8
    ha, u = (D.ndimage.gaussian_filter(x, 2) for x in (F.halves(np.mean([B.grid(a, d, P) for d in G], 0)), np.minimum(np.abs(v), 300)))
    spun = {}

    def match(g, m=(1, 1)):
        if g not in spun:
            spun[g] = O.spin(ha, g)[k]
        return np.corrcoef(spun[g], u[::m[0], ::m[1]][k])[0, 1]
    T = np.arange(-TURN, TURN + 1, 2)
    turn = max(T, key=match)
    turn = float(max(turn + np.arange(-1.5, 1.6, .5), key=match))
    clear = match(turn) - max(match(g, m) for g in T for m in ((1, -1), (-1, 1), (-1, -1)))
    ha = np.mean([B.grid(a, d, P + turn) for d in G], 0).astype(np.float32)
    big = np.repeat(np.repeat(v, 2, 0), 2, 1)
    r = D.agree(ha, big)
    out |= dict(time=str(t), b0=b0, hours=round(hours, 2), turn=turn, r=round(r, 3), clear=round(float(clear), 3), grey=[round(d["grey"]) for d in G])
    why = "no match" if not r > LEAST else "no clear match" if not clear > .1 else "no active region" if not D.active(big) else ""
    if why:
        return out | dict(drop=why)
    np.save(STORE / "pairs" / f"{day}_{n}.npy", np.stack([ha, big]).astype(np.float16))
    return out


def lay():
    (STORE / "pairs").mkdir(exist_ok=True)
    L, f = json.loads((STORE / "days.json").read_text()), STORE / "pairs.json"
    R = json.loads(f.read_text()) if f.exists() else []
    there = {(q["day"], q["film"]) for q in R}
    with ProcessPoolExecutor(4) as p:
        R += list(p.map(lay_one, [(d, n, q["when"]) for d, q in L.items() for n in q["film"] if (d, n) not in there], chunksize=4))
    for q in R:
        q["use"] = L[q["day"]]["use"]
    f.write_text(json.dumps(R, indent=0))
    tell()


def tell():
    R = json.loads((STORE / "pairs.json").read_text())
    for use in ("teach", "check"):
        Q = [q for q in R if q["use"] == use]
        ok = [q for q in Q if "drop" not in q and abs(q["hours"]) <= NEAR]
        if not ok:
            continue
        print(use, len({q["day"] for q in Q}), "days; laid within", NEAR, "hours:", len(ok), "images of", len({q["day"] for q in ok}), "days; dropped",
              {w: sum(q.get("drop") == w for q in Q) for w in {q["drop"] for q in Q if "drop" in q}}, "turn, percentiles", np.percentile([q["turn"] for q in ok], [2, 10, 50, 90, 98]), "match", np.median([q["r"] for q in ok]))


def pairs(use, folds=(0, 1, 2, 3, 4), every=True):
    """Usable pairs of each day, the nearest in time first; every: with the days added later"""
    out, first = {}, listed()
    for q in json.loads((STORE / "pairs.json").read_text()):
        if q["use"] == use and (every or q["day"] in first) and "drop" not in q and abs(q["hours"]) <= NEAR and dt.datetime.strptime(q["day"], "%Y%m%d").toordinal() // 28 % 5 in folds:
            out.setdefault(q["day"], []).append(q)
    return {d: sorted(Q, key=lambda q: abs(q["hours"])) for d, Q in out.items()}


def file(q):
    return STORE / "pairs" / f"{q['day']}_{q['film']}.npy"


def train(way, seed, fold=None, batch=16):
    import torch
    from torch import nn

    import full_disk_net as N
    torch.set_num_threads(1)
    seed, steps = int(seed), WAYS[way][0]
    N.BEND = WAYS[way][1]
    torch.manual_seed(seed)
    folds = [k for k in (1, 2, 3, 4) if fold is None or k != int(fold)]
    number = lambda d: dt.datetime.strptime(d, "%Y%m%d").toordinal()  # noqa: E731
    left = [number(d) for d, use in listed().items() if fold is not None and use == "teach" and number(d) // 28 % 5 == int(fold)]
    H = N.Tiles([(file(q), dt.datetime.fromisoformat(q["time"]).date(), q["b0"], "") for d, Q in pairs("teach", folds, WAYS[way][2]).items() if all(abs(number(d) - k) >= 14 for k in left) for q in Q])
    rng, net = np.random.default_rng(seed), N.nets()[seed]
    name = f"{way}_s{seed}" + ("" if fold is None else f"_without{fold}")
    print(name, len(H.Q), "images", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    order, t0, L = [], time.time(), []
    net.train()
    for b in range(steps):
        while len(order) < batch:
            order += rng.permutation(len(H.Q)).tolist()
        q, order = [H.draw(k, rng) for k in order[:batch]], order[batch:]
        x, y = (torch.from_numpy(np.stack([a[i] for a in q])) for i in (0, 1))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            p = net(x)
        l = N.loss(p.float(), y)  # noqa: E741
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        sch.step()
        L.append(l.item())
        if (b + 1) % 100 == 0:
            print(name, b + 1, f"loss in teaching {np.mean(L[-100:]):.3f} {time.time() - t0:.0f} s", flush=True)
    out = OUT if fold is None else STORE / "folds"
    out.mkdir(exist_ok=True)
    torch.save({k: v.half() for k, v in net.state_dict().items()}, out / f"{name}.pt")


def load(files):
    import torch

    import full_disk_net as N
    out = []
    for f in files:
        q = torch.load(f)
        n = N.Net(q["down.0.0.weight"].shape[0])
        n.load_state_dict({k: v.float() for k, v in q.items()})
        out.append(n.eval())
    return out


def rate(q, nets, keep=None):
    """Score of one pair"""
    import full_disk_map as M
    t = dt.datetime.fromisoformat(q["time"])
    ha, v = np.load(file(q)).astype(np.float32)
    o = M.log_odds(ha, t, q["b0"], nets)
    if keep:
        np.save(keep / f"{q['day']}_{q['film']}.npy", o.astype(np.float16))
    return M.score(o, F.halves(v), t, q["b0"])


def fold_score(q):
    import torch

    import full_disk_net as N
    torch.set_num_threads(1)
    way, k = q
    nets = N.nets()[:1] if way == "before" else load([STORE / "folds" / f"{way}_s0_without{k}.pt"])
    return way, {d: rate(Q[0], nets)["all"] for d, Q in pairs("teach", (k,), False).items()}


def pick():
    """Folds scored before are kept; every way is set against the others on the days it was scored on"""
    f = STORE / "folds.json"
    S = json.loads(f.read_text()) if f.exists() else {}
    with ProcessPoolExecutor(4, get_context("spawn")) as p:
        todo = [(w, k) for w in ("before", *WAYS) for k in (1, 2, 3, 4) if w not in S and (w == "before" or (STORE / "folds" / f"{w}_s0_without{k}.pt").exists())]
        for w, r in p.map(fold_score, todo):
            S.setdefault(w, {}).update(r)
    f.write_text(json.dumps(S, indent=0))
    rng = np.random.default_rng(0)
    for w, r in S.items():
        d = sorted(r)
        J = rng.integers(0, len(d), (4000, len(d)))
        print(f"{w}: {len(d)} teaching days, not taught on them: {np.mean(list(r.values())):.3f}")
        for v in list(S)[:list(S).index(w)]:
            e = np.array([r[k] - S[v][k] for k in d if k in S[v]])
            print(f"   minus {v}: {e.mean():+.3f} [{np.quantile(e[J].mean(1), .025):+.3f}, {np.quantile(e[J].mean(1), .975):+.3f}], better on {(e > 0).sum()} of {len(e)}")


def nets(arm):
    import full_disk_net as N
    return N.nets() if arm == "before" else load(sorted(OUT.glob("*_s?.pt")))


def aside():
    """Usable images of the days kept aside: day -> main image, others within DAYS days of it"""
    R = json.loads((STORE / "pairs.json").read_text())
    out = {}
    for d, Q in pairs("check").items():
        t = dt.datetime.fromisoformat(Q[0]["time"])
        out[d] = Q[0], [q for q in R if q["day"] == d and "drop" not in q and q["film"] != Q[0]["film"] and abs(dt.datetime.fromisoformat(q["time"]) - t) <= dt.timedelta(days=DAYS, hours=6)]
    return out


def maps_day(q):
    import torch
    torch.set_num_threads(1)
    arm, (main, other) = q
    n = nets(arm)
    for p in (main, *other):
        rate(p, n, STORE / "maps" / arm)


def maps(arm):
    (STORE / "maps" / arm).mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(4, get_context("spawn")) as p:
        list(p.map(maps_day, [(arm, q) for q in aside().values()]))


def score():
    import full_disk_map as M
    T = []
    for d, (main, other) in aside().items():
        t, v = dt.datetime.fromisoformat(main["time"]), F.halves(np.load(file(main))[1].astype(np.float32))
        for arm in ("before", "film"):
            if not (STORE / "maps" / arm).exists():
                continue
            get_map = lambda q: np.load(STORE / "maps" / arm / f"{q['day']}_{q['film']}.npy").astype(np.float32)  # noqa: B023, E731
            o = get_map(main)
            s, w = o.copy(), np.ones_like(o)
            for q in other:
                h = (dt.datetime.fromisoformat(q["time"]) - t).total_seconds() / 3600
                s, w = s + F.back(get_map(q), main["b0"], h), w + F.back(np.ones_like(o), main["b0"], h)
            for lab, m, n in (("", o, 1), (" + days", s / w, 1 + len(other))):
                r = M.score(m, v, t, main["b0"])
                T.append(dict(day=d, stretch=dt.datetime.strptime(d, "%Y%m%d").toordinal() // 28, film=main["film"], hours=main["hours"], turn=main["turn"], match=main["r"], arm=arm + lab, images=n, right=round(r["all"], 4), all_leading=round(r["all_leading"], 4),
                              sure_share=round(r["sure 0.9"][0], 4), right_where_sure=round(r["sure 0.9"][1], 4)))
    with TABLE.open("w", newline="") as f:
        w = csv.DictWriter(f, T[0], lineterminator="\n")
        w.writeheader()
        w.writerows(T)
    S = sorted({q["stretch"] for q in T})
    J = np.random.default_rng(0).integers(0, len(S), (4000, len(S)))
    A = {a: np.array([np.mean([q["right"] for q in T if q["stretch"] == s and q["arm"] == a]) for s in S]) for a in dict.fromkeys(q["arm"] for q in T)}
    ci = lambda e: "[%+.3f, %+.3f]" % tuple(np.quantile(e[J].mean(1), (.025, .975)))  # noqa: E731
    print(len({q["day"] for q in T}), "days kept aside in", len(S), "stretches; all leading %.3f; images a day %.1f" % (np.mean([q["all_leading"] for q in T if q["arm"] == "before"]), np.mean([q["images"] for q in T if q["arm"].endswith("days")])))
    for a, r in A.items():
        Q = [q for q in T if q["arm"] == a]
        print(f"{a:15s} {r.mean():.3f} {ci(r)}  more than 90 % sure: {np.mean([q['sure_share'] for q in Q]):.2f} of the field, {np.nanmean([q['right_where_sure'] for q in Q]):.3f} right")
    for a, b in (("film", "before"), ("before + days", "before"), ("film + days", "before + days"), ("film + days", "before")):
        if a in A:
            e = A[a] - A[b]
            print(f"{a} minus {b}: {e.mean():+.3f} {ci(e)}, better in {(e > 0).sum()} of {len(e)}")


def spots_start(arm):
    B.start()
    B.NETS = nets(arm)


def spots():
    """The sunspots of 1957 to 1973, one image and the mean over days (full_disk_days.py get and lay first)"""
    S = {"before": [{k: v if k == "day" else float(v) for k, v in t.items()} for t in csv.DictReader(Y.OUT.open())]}  # as in full_disk_days.py
    with ProcessPoolExecutor(4, get_context("spawn"), spots_start, ("film",)) as p:
        S["film"] = [t for r in p.map(Y.network, [q["day"] for q in B.days()]) for t in r]
    assert [(t["day"], t["measured"], t["images"]) for t in S["before"]] == [(t["day"], t["measured"], t["images"]) for t in S["film"]]
    m, day = (np.array([t[k] for t in S["before"]]) for k in ("measured", "day"))
    ok = {arm + lab: np.sign([t[k] for t in S[arm]]) == m for arm in S for k, lab in (("one", ""), ("mean", " + days"))} | {k: np.array([t[k] for t in S["before"]]) == m for k in ("leading", "cut")}
    with TABLE.with_stem("full_disk_film_1957_1973").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["day", "images", "measured", "strength", "leading", "cut", *(f"{a}_{k}" for a in S for k in ("one", "mean"))])
        w.writerows([a["day"], a["images"], a["measured"], a["strength"], a["leading"], a["cut"], a["one"], a["mean"], b["one"], b["mean"]] for a, b in zip(S["before"], S["film"]))
    names = np.unique(day)
    n, R = np.array([(day == d).sum() for d in names]), {k: np.array([v[day == d].sum() for d in names]) for k, v in ok.items()}
    J = np.random.default_rng(0).integers(0, len(names), (4000, len(names)))
    ci = lambda a: "[%+.3f, %+.3f]" % tuple(np.quantile(a[J].sum(1) / n[J].sum(1), (.025, .975)))  # noqa: E731
    print(len(m), "spots,", len(names), "days")
    for k in R:
        print(f"{k:15s} {R[k].sum() / n.sum():.3f} {ci(R[k])}")
    for a, b in (("film", "before"), ("film + days", "before + days"), ("film + days", "before"), ("film", "cut"), ("film + days", "cut")):
        print(f"{a} minus {b}: {(R[a] - R[b]).sum() / n.sum():+.3f} {ci(R[a] - R[b])}, days better {(R[a] > R[b]).sum()}, worse {(R[a] < R[b]).sum()}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    dict(get=get, more=more, lay=lay, tell=tell, train=train, pick=pick, maps=maps, score=score, spots=spots)[sys.argv[1]](*sys.argv[2:])
