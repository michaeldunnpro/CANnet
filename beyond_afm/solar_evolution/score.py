"""Scores against SDO's magnetograms, the same as for the identification network (solar_magnetograms/full_disk_two_films.py: right, areas), written out here so that this folder stands alone."""
import numpy as np
from scipy import ndimage

import physics as P


def right(o, v, k=1):
    """Share of the measured field above 30 G, within .95 radii, that gets the right plus or minus"""
    w = np.abs(v) * (np.abs(v) > 30) * (P.R < .95) * k
    return float((w * ((o > 0) == (v > 0))).sum() / max(w.sum(), 1))


def blur(a):
    return ndimage.gaussian_filter(np.abs(a) * (P.R < .97), 4)


def areas(s, v):
    """Active regions within .9 radii (mean strength over about 40 arcsec above 40 G): drawn over measured area, overlap (Dice)"""
    k = P.R < .9
    r, q = (blur(v) > 40) & k, (blur(s) > 40) & k
    return dict(area=float(r[k].mean()), ratio=float(q.sum() / max(r.sum(), 1)), overlap=float(2 * (r & q).sum() / max(r.sum() + q.sum(), 1)))


def scores(o, s, v):
    a, k = areas(s, v), P.R < .9
    f = lambda x: ndimage.gaussian_filter(np.clip(x, -500, 500), 1.5)[k]  # noqa: E731
    reg = ndimage.maximum_filter(blur(v) > 40, 9)
    w = np.abs(v) * (np.abs(v) > 30) * (P.R < .95)
    sure = np.abs(o) > np.log(4)
    return dict(right=right(o, v), sure=float((w * sure).sum() / max(w.sum(), 1)), sure_right=right(o, v, sure), regions=right(o, v, reg), outside=right(o, v, ~reg), overlap=a["overlap"], ratio=a["ratio"], area=a["area"],
                strength=float(np.corrcoef(f(np.abs(v)), f(s))[0, 1]), field=float(np.corrcoef(f(v), f(np.sign(o) * s))[0, 1]))
