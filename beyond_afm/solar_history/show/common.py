"""Shared by the pictures of the 1948 to 1966 film: the predicted maps, and where each of their points lies on the Sun

Maps: field_from_film_YEAR.npz of old_maps.py, 205 x 205 points, first row south, first column east, 100 points a solar radius.
Greenwich: YEAR.grp of NOAA's copy of the Greenwich sunspot reports (solar-features/sunspot-regions/Greenwich/)."""
import datetime as dt
from pathlib import Path

import numpy as np

ROT, Y, X = 27.2753, *((np.mgrid[:205, :205] - 102) / 100.)
R = np.hypot(X, Y)
Z = np.sqrt(np.maximum(1 - R**2, 0))


def sun(t):
    """Tilt towards us and Carrington longitude of the middle, degrees (Meeus, chapter 29)"""
    n = (t - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400
    g = np.radians(357.529 + .98560028 * n)
    s, k = np.radians(280.459 + .98564736 * n + 1.915 * np.sin(g) + .02 * np.sin(2 * g)), np.radians(73.6667 + 1.3958333 * (n / 36525 + 1.5))
    i, th = np.radians(7.25), (n + 2451545 - 2398220) * 360 / 25.38
    eta = np.degrees(np.arctan2(-np.sin(s - k) * np.cos(i), -np.cos(s - k)))
    return float(np.degrees(np.arcsin(np.sin(s - k) * np.sin(i)))), float((eta - th) % 360)


def places(b0):
    """Latitude and longitude from the middle (west positive), degrees"""
    b = np.radians(b0)
    lat = np.arcsin(np.clip(Y * np.cos(b) + Z * np.sin(b), -1, 1))
    return np.degrees(lat), np.degrees(np.arctan2(X, Z * np.cos(b) - Y * np.sin(b)))


def year_fraction(t):
    a = dt.datetime(t.year, 1, 1)
    return t.year + (t - a) / (dt.datetime(t.year + 1, 1, 1) - a)


def maps(folder):
    """day, time, signed strength (gauss), chance of plus (0 to 1), one after another"""
    for f in sorted(Path(folder).glob("field_from_film_*.npz")):
        z = np.load(f)
        F, P = z["field"], z["plus"]
        for i, (d, t) in enumerate(zip(z["day"], z["time"])):
            yield str(d), dt.datetime.fromisoformat(str(t)), F[i].astype(np.float32), P[i].astype(np.float32) / 100


def greenwich(folder):
    """Rows of time, corrected area (millionths of the hemisphere), Carrington longitude, latitude, longitude from the middle"""
    out = []
    for f in sorted(Path(folder).glob("*.grp")):
        for s in f.read_text().splitlines():
            try:
                t = dt.datetime(int(s[:4]), int(s[4:6]), int(s[6:8])) + dt.timedelta(days=float(s[8:12]))
                out.append((t, float(s[39:44]), float(s[57:62]), float(s[63:68]), float(s[69:74])))
            except ValueError:
                pass
    return out
