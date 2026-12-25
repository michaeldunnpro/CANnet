"""What is known about how magnetic field moves over the Sun, and nothing else: no images, no network, no file.

Maps are 410 x 410, solar north up, west right, a value per 1/200 solar radius (3,480 km), centre of the disk between the four middle pixels. b0 is the tilt of the Sun's north pole towards
us in degrees. Field strength is what a magnetograph sees, the part along the line of sight, in gauss.

- Rotation: each latitude turns at its own rate, 14.42 - 2.00 sin2 - 2.09 sin4 degrees a day, less the .9856 of the Earth's own way. That is close to what small magnetic features do (Lamb 2017, arXiv
  1701.02723: 14.30 - 1.85 sin2 - 2.62 sin4), a shade faster, as regions are. On SDO's magnetograms it leaves less than a pixel after 6 days (measure.py); of four sets tried on the days for choosing
  it was the best by a hair.
- Flow to the poles: 11 m/s at 45 degrees, nothing at the equator and the poles (Lamb: 16.7).
- Spreading: convection cells push field about at random, as if it diffused (D, km2/s; 250 is the standard value of flux transport models, Yeates and others 2023): after some days a map says less about where exactly field is.
- Viewing angle: field stands nearly upright, so of the same field less points at us near the edge of the disk. Strengths are compared as upright field.
- Sign: plus stays plus. A place changes its sign only when other field moves in or comes up: a chance per day (FLIP), measured on pairs of real magnetograms (measure.py).
"""
import datetime as dt

import numpy as np
from scipy import ndimage

SIZE, STEP, KM = 410, 1 / 200, 696_000 / 200
Y, X = (np.mgrid[:SIZE, :SIZE] - SIZE / 2 + .5) * STEP
R = np.hypot(X, Y)
ROTATION, FLOW = (14.42, -2.00, -2.09), 11.
LEAST = .3  # nearer to the edge than this cosine, strengths are not blown up further


def tilt(t):
    """Tilt of the Sun's north pole towards the Earth (degrees), good to .02 (Meeus, chapter 29)"""
    d = (t - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400
    k, i = np.radians(73.6667 + 1.3958333 * (d + 54822) / 36525), np.radians(7.25)
    g = np.radians(357.528 + .9856003 * d)
    s = np.radians(280.460 + .9856474 * d + 1.915 * np.sin(g) + .020 * np.sin(2 * g))
    return float(np.degrees(np.arcsin(np.sin(s - k) * np.sin(i))))


def places(b0):
    """Latitude and longitude from the middle of the disk (radians), cosine of the viewing angle"""
    b, z = np.radians(b0), np.sqrt(np.maximum(1 - R**2, 0))
    lat = np.arcsin(np.clip(Y * np.cos(b) + z * np.sin(b), -1, 1))
    return lat, np.arctan2(X, z * np.cos(b) - Y * np.sin(b)), z


def rate(lat):
    """Degrees of longitude a day, seen from the Earth"""
    s = np.sin(lat) ** 2
    return ROTATION[0] + ROTATION[1] * s + ROTATION[2] * s**2 - .9856


def to_pole(lat):
    """Degrees of latitude a day"""
    return np.degrees(FLOW * 1e-3 * 86400 / 696_000) * np.sin(2 * lat)


def spread(days, D):
    """Width (sigma, pixels) over which field has wandered after so many days"""
    return np.sqrt(2 * D * abs(days) * 86400) / KM


def where(b0, days, then):
    """Where the field that stands at each place of the map now was (or will be) `days` later, when the tilt is `then`: row, column, cosine there"""
    lat, lon, _ = places(b0)
    lo = lon + np.radians(rate(lat)) * days
    la = lat + np.radians(to_pole(lat)) * days
    b = np.radians(then)
    y, x = np.sin(la) * np.cos(b) - np.cos(la) * np.cos(lo) * np.sin(b), np.cos(la) * np.sin(lo)
    return y / STEP + SIZE / 2 - .5, x / STEP + SIZE / 2 - .5, np.sin(la) * np.sin(b) + np.cos(la) * np.cos(lo) * np.cos(b)


def carry(maps, b0, days, then, edge=.95):
    """Maps (..., 410, 410) of a time `days` later (negative: earlier) brought to now; also the cosine at which each place was seen then, 0 where it was not (beyond `edge` radii)"""
    i, j, mu = where(b0, days, then)
    seen = mu > np.sqrt(1 - edge**2)
    maps = np.asarray(maps, np.float32)
    out = np.stack([np.where(seen, ndimage.map_coordinates(a, [i, j], order=1), 0) for a in maps.reshape(-1, SIZE, SIZE)])
    return out.reshape(maps.shape).astype(np.float32), np.where(seen, mu, 0).astype(np.float32)


def upright(mu):
    """Seen strength over upright strength"""
    return np.maximum(mu, LEAST)


def later(p, days, flip):
    """Chance that a place is plus, `days` away from the time at which it was plus with chance p, if it changes sign with chance `flip` a day either way"""
    return .5 + (p - .5) * np.exp(-2 * flip * abs(days))
