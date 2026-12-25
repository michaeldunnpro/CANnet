"""Measured magnetograms (SDO/HMI, on the identification network's grid) for teaching and scoring the evolution model. Not needed to use it.

Which days may be used for what follows from the identification network: it was never taught on every fifth stretch of 28 days (nor within a week of it). See evolve.py.
"""
import datetime as dt
import json
from functools import cache
from pathlib import Path

import numpy as np

import physics as P

STORE = Path(__file__).resolve().parents[1] / "data" / "full_disk_today"  # as fetched by solar_magnetograms/full_disk_today.py


@cache
def images():
    return json.loads((STORE / "images.json").read_text())


@cache
def listed():
    return json.loads((STORE.parent / "full_disk_days.json").read_text())


def time(day):
    return dt.datetime.fromisoformat(images()[day][0])


def number(day):
    return dt.datetime.strptime(day, "%Y%m%d").toordinal()


def tilt(day):
    return P.tilt(time(day))


def measured():
    return sorted(p.stem[2:] for p in STORE.glob("v_*.npy"))


def field(day):
    return np.load(STORE / f"v_{day}.npy").astype(np.float32)


def stretch(day):
    return divmod(number(day), 28)


def taught(day):
    """In a stretch on which the identification network was taught"""
    s, k = stretch(day)
    return not (s % 5 == 0 or s % 5 == 1 and k < 7 or s % 5 == 4 and k >= 21)


def next_taught(day):
    n = dt.datetime.strptime(day, "%Y%m%d") + dt.timedelta(2)
    return f"{n:%Y%m%d}"
