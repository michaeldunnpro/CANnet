"""The estimated maps, one file per day, as estimates.py wrote them (or anybody else: any net that gives log odds for plus and a strength on this grid would do)."""
import datetime as dt
import json
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "data" / "solar_evolution"
MAPS = HERE / "estimates"
PAST = HERE / "past"  # further days, only for history.py
SURE = np.log(.975 / .025)  # what the network says above this promises too much


def write(day, o, where=MAPS):
    """Log odds in steps of 1/20 up to 6.35, log strength (100 G) in steps of 1/25 from -6"""
    np.savez_compressed(where / f"{day}.npz", odds=np.clip(np.round(o[0] * 20), -127, 127).astype(np.int8), strength=np.clip(np.round((o[1] + 6) * 25), 0, 255).astype(np.uint8))


def read(day, where=MAPS):
    """Log odds for plus, strength along the line of sight in gauss"""
    z = np.load(where / f"{day}.npz")
    return np.clip(z["odds"] / np.float32(20), -SURE, SURE), 100 * np.exp(z["strength"] / np.float32(25) - 6)


@cache
def days():
    """Day -> time of every map there is"""
    return {d: dt.datetime.fromisoformat(t) for d, t in json.loads((HERE / "days.json").read_text()).items()}


def around(t, before, after):
    """Days with a map from `before` days before the moment t to `after` days after it -> how many days later (with fractions)"""
    out = {}
    for k in range(-before - 1, after + 2):
        n = f"{t + dt.timedelta(k):%Y%m%d}"
        if n in days() and -before - .6 < (x := (days()[n] - t).total_seconds() / 86400) < after + .6:
            out[n] = x
    return out
