"""The Sun's field at any moment, inferred from the estimated maps of the days around it.

    python beyond_afm/solar_evolution/estimates.py draw DAYS...     first: the identification network's map of every day of the week (one H-alpha image each)
    python beyond_afm/solar_evolution/follow.py MOMENT [HOW]        MOMENT: YYYYMMDD (at the time of that day's image, else 12 UT) or YYYY-MM-DDTHH:MM
        HOW: around (3 days before to 3 after; the default), before (6 days before to the moment: what can be known then); a moment later than the last map is a forecast, good for a day or two

    -> data/solar_evolution/fields/MOMENT_HOW.npz: field (gauss along the line of sight, plus and minus), odds (log odds for plus), sure (chance that plus or minus is right), strength;
       410 x 410, north up, west right, 1/200 solar radius per pixel
"""
import datetime as dt
import sys

import numpy as np

import evolve as V
import learn as L
import maps as E

HOW = {"around": (3, 3), "before": (6, 0)}


def moment(a):
    if len(a) == 8 and a.isdigit():
        return E.days().get(a) or dt.datetime.strptime(a + "12", "%Y%m%d%H")
    return dt.datetime.fromisoformat(a)


def field(t, how="around", nets=None):
    """Log odds for plus and strength at a moment, and how many maps it rests on"""
    w = V.week(t, *HOW[how])
    n = int((w[3].max((1, 2)) > 0).sum())
    if not n:
        raise SystemExit(f"no maps {how} {t}: python beyond_afm/solar_evolution/estimates.py draw DAYS...")
    return *L.answer(nets or [L.load(f) for f in sorted(L.NETS.glob("s*.pt"))], *w), n


def main(when, how="around"):
    t = moment(when)
    o, s, n = field(t, how)
    f = E.HERE / "fields" / f"{t:%Y%m%d_%H%M}_{how}.npz"
    f.parent.mkdir(exist_ok=True)
    np.savez_compressed(f, field=(np.sign(o) * s).astype(np.float32), odds=o.astype(np.float32), sure=(1 / (1 + np.exp(-np.minimum(np.abs(o), E.SURE)))).astype(np.float32), strength=s.astype(np.float32))
    print(f"{t} from {n} maps -> {f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
