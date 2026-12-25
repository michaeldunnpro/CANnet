"""Does following the Sun through a week beat looking at one image? Scores against SDO's magnetograms.

    python beyond_afm/solar_evolution/evaluate.py choose [WHAT...]     87 days in 12 stretches: for every choice
    python beyond_afm/solar_evolution/evaluate.py test                 days never scored before, in the stretches for testing: once

The rules, written down on 25 December 2026 before the taught model existed and before any score on a test day:

- Days: every fifth stretch of 28 days was kept from the identification network. Its middle fortnights are for scoring, one stretch in three for choosing, the others for the test. All days whose
  magnetograms had been fetched before today were used up by earlier questions; for this one those of the remaining days were fetched. The test is asked on these first ("fresh"); then, for
  comparison only, on all test days.
- The taught model learns only on stretches on which no scoring is done, from maps by identification networks that were not taught on that stretch (estimates.py).
- What is compared, always for the same days:
  one        the identification network's map of the day, one image
  simple     mean of the maps within 3 days, as used until now
  physics    evolve.add: signs remembered for days, strengths for a day
  model      physics corrected by learn.py's network (two of them, averaged)
  each for a week AROUND the day (3 days before to 3 after), for the week BEFORE it (6 days before to the day: what can be known on the day itself), and AHEAD: only maps that are 1, 2 or 3 days old or
  older, against the newest of them simply turned to the day (turned). GAP: as around, but without the day's own map, as on the quarter of all days on which the observatory has no image.
- Scores: share of the field above 30 G within .95 radii with the right plus or minus; overlap (Dice) of active regions within .9 radii. Days with regions (area above .2 % of the disk). Means over
  the days of a stretch, then over stretches; differences paired, 95 % intervals from drawing stretches anew.
- The questions, in this order: 1. model against simple, around. 2. model against one, before. 3. model against turned, 1 day ahead. The rest is description: gap, 2 and 3 days
  ahead, places called 80 % sure or more (sure: their share of the field; sure_right: how much of it is right), growth of regions (growth.py).
- CHOSEN on 127 days in 12 stretches, before any test day was scored: memories of 4 days for the sign and 1 day for the strength; rotation (physics.py); no spreading, no line through the last
  strengths; strength counted as much as the sign when learn.py teaches (share 1, seeds 0 and 1; share .25 learnt less). There, around the day: share right one .802, simple .822, physics .822, model .823;
  overlap .794, .793, .811, .813. So little is expected of the taught part.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import evolve as V
import maps as E
import score as S
import truth as T

WINDOWS = {"around": (3, 3, 0), "before": (6, 0, 0), "ahead 1": (6, 0, 1), "ahead 2": (6, 0, 2), "ahead 3": (6, 0, 3), "gap": (3, 3, 1)}


OUT, KEPT = Path("/dev/shm/evolution_out"), ("one", "simple", "physics", "model")


def kind(day):
    s, k = T.stretch(day)
    return None if s % 5 or not 7 <= k < 21 else "choose" if s % 15 == 0 or day == "20261101" else "test"


def one(q):
    day, windows, nets = q
    import learn as L
    v, out, nets = T.field(day), [], [L.load(f) for f in nets]
    t = T.time(day)
    for name in windows:
        before, after, lead = WINDOWS[name]
        skip = [n for n, x in E.around(t, before + lead, after).items() if (abs(x) < lead - .5 if after else x > -lead + .5)] if lead else ()
        w = V.week(t, before + lead, after, skip)
        if not lead and not w[3][0].any() or len(w[0]) < 2:
            continue
        first = [a[:2] if lead else a[:1] for a in w]  # with no map of its own the day comes first, empty, then the nearest map
        R = {"turned" if lead else "one": V.add(*first), "simple": V.simple(*w), "physics": V.add(*w)}
        if nets:
            R["model"] = L.answer(nets, *w)
        for n, (o, s) in R.items():
            if name == "around" and n in KEPT:
                np.save(OUT / f"{n}_{day}.npy", np.stack([o, s]).astype(np.float16))  # for growth.py
            out.append(dict(day=day, stretch=T.stretch(day)[0], window=name, what=n, maps=len(w[0]) - bool(lead), **{k: round(x, 4) for k, x in S.scores(o, s, v).items()}))
    return out


def scored(which, windows=WINDOWS, nets=(), cpus=4, fresh=None):
    L = [d for d in T.measured() if kind(d) == which and d in E.days() and (fresh is None or d in fresh)]
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(cpus)) as p:
        return [r for q in p.map(one, [(d, tuple(windows), tuple(map(str, nets))) for d in L]) for r in q if r["area"] > .002]


def table(R, window, key):
    """what -> mean of every stretch, for the days that have all of them"""
    q = [r for r in R if r["window"] == window]
    u = sorted({r["stretch"] for r in q})
    return {n: np.array([np.mean([r[key] for r in q if r["what"] == n and r["stretch"] == s]) for s in u]) for n in dict.fromkeys(r["what"] for r in q)}


def gain(a, b):
    d = a - b
    i = np.random.default_rng(0).integers(len(d), size=(10000, len(d)))
    lo, hi = np.percentile(d[i].mean(1), [2.5, 97.5])
    return f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], better in {(d > 0).sum()} of {len(d)}"


def tell(R):
    for w in dict.fromkeys(r["window"] for r in R):
        q = [r for r in R if r["window"] == w]
        K = {k: table(R, w, k) for k in ("right", "regions", "outside", "sure", "sure_right", "overlap", "ratio", "strength", "field")}
        print(f"\n{w}: {len({r['day'] for r in q})} days, {len({r['stretch'] for r in q})} stretches, {np.mean([r['maps'] for r in q]):.1f} maps each")
        for n in K["right"]:
            print(f"  {n:15}", "  ".join(f"{k} {K[k][n].mean():.3f}" for k in K))
        last = "model" if "model" in K["right"] else "physics"
        for n in ("one", "turned", "simple", "physics"):
            if n in K["right"] and n != last:
                print(f"  {last} over {n:8} right {gain(K['right'][last], K['right'][n])} | overlap {gain(K['overlap'][last], K['overlap'][n])}")


def main(which, *what):
    import learn as L
    nets = sorted(L.NETS.glob("s*.pt")) if "physics" not in what else []
    fresh = json.loads(Path(__file__).with_name("fresh.json").read_text())  # days whose magnetogram had never been looked at before 25 December 2026, 17 h
    if which == "test":
        import csv
        days = {r for r in fresh if kind(r) == "test"}
        F = scored("test", nets=nets, fresh=days)
        print("FRESH DAYS"), tell(F)
        U = scored("test", ("around", "before"), nets, fresh={d for d in T.measured() if d not in days})
        print("\n\nTEST DAYS USED BEFORE FOR OTHER QUESTIONS"), tell(U)
        with open(Path(__file__).with_name("scores.csv"), "w", newline="") as f:
            c = csv.DictWriter(f, ["fresh", *F[0]])
            c.writeheader(), c.writerows(dict(fresh=int(r["day"] in days), **r) for r in F + U)
    else:
        tell(scored("choose", {k: WINDOWS[k] for k in WINDOWS if k in what} or WINDOWS, nets))


if __name__ == "__main__":
    main(*sys.argv[1:])
