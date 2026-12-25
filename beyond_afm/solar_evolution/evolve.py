"""The second model: a week of estimated maps, one per day, in; the field at one moment out. Knows the maps (maps.py) and the physics (physics.py), no image and no network that reads images.

1. `week`: every map of the week is carried to the moment asked for: rotation, flow to the poles, tilt of the axis; strengths as upright field.
2. `add`, the physics alone: what lasts and what does not. Plus stays plus, so the sign is the mean over the whole week (memory 4 days), places in better view counting more. Regions grow and decay
   within days, so the strength is that of the last day or two (memory 1 day).
3. learn.py: a small network that starts from 2 and corrects it.

The moment need not have a map of its own: with days before and after it a gap is filled, with days before it only it is a forecast.

Spreading by convection is real (measure.py finds the textbook's 260 km2/s) but is left out here: the estimated maps are blurred already, more than field wanders in a week, and spreading them
further made nothing better on the days for choosing (nor did a line through the last days' strengths, or remembering patterns longer than strengths).
"""
import numpy as np
from scipy import ndimage

import maps as E
import physics as P

SIGN, STRENGTH, VIEW = 4., 1., 2.  # days, days, power of the cosine
LEAST = .15  # a map that goes less well than this with the nearest one shows another Sun: a spoilt image
ALL = np.s_[:, :]


def agree(a, b, k):
    """How far two maps show the same Sun: correlation of signed field, blurred"""
    f, g = (ndimage.gaussian_filter(np.tanh(x[0] / 2) * np.minimum(x[1], 500), 3)[k] for x in (a, b))
    return float((f * g).sum() / np.sqrt((f**2).sum() * (g**2).sum() + 1e-9))


def week(t, before=3, after=3, skip=()):
    """t: the moment (datetime). Days later, log odds for plus, upright strength (gauss), cosine at which it was seen (0: not seen), each map by map, nearest first; the first is always that of
    the moment itself, empty if there is none. skip: days (YYYYMMDD) that are to be left out"""
    b0, N, empty = P.tilt(t), {n: d for n, d in E.around(t, before, after).items() if n not in skip}, np.zeros((410, 410), np.float32)
    d, O, S, U = [0.], [empty], [empty], [empty]
    up = P.upright(np.sqrt(np.maximum(1 - P.R**2, 0)))
    first = None
    for n in sorted(N, key=lambda n: abs(N[n])):
        o, s = E.read(n)
        a, m = P.carry(np.stack([o, s / up]), b0, N[n], P.tilt(E.days()[n]))
        if first is None:
            first = a, m
        elif agree(first[0], a, (m > .3) & (first[1] > .3) & (P.R < .9)) < LEAST:
            continue
        if abs(N[n]) < .1:
            d[0], O[0], S[0], U[0] = N[n], a[0], a[1], m
        else:
            d.append(N[n]), O.append(a[0]), S.append(a[1]), U.append(m)
    return np.array(d, np.float32), np.stack(O), np.stack(S), np.stack(U)


def add(d, O, S, U, t=ALL):
    """The physics alone: log odds for plus and strength along the line of sight (gauss) at the moment; t: only a part of the map"""
    far = np.abs(d)[:, None, None]
    near = np.where(U > 0, far, 99).min(0)  # the nearest day on which the place was in view
    w, k = (np.exp(-np.maximum(far - near, 0) / m) * U**p for m, p in ((SIGN, VIEW), (STRENGTH, 1)))
    return (w * O).sum(0) / (w.sum(0) + 1e-9), (k * S).sum(0) / (k.sum(0) + 1e-9) * P.upright(np.sqrt(np.maximum(1 - P.R[t] ** 2, 0)))


def simple(d, O, S, U, fade=4.):
    """For comparison, what was done before (full_disk_today.mean): one mean for sign and strength, no change of the viewing angle"""
    w = np.exp(-np.abs(d)[:, None, None] / fade) * U
    return (w * O).sum(0) / (w.sum(0) + 1e-9), (w * S * P.upright(U)).sum(0) / (w.sum(0) + 1e-9)
