"""Film and magnetogram brought together region by region, by brightness against field strength alone. The sign of the field is never used.

full_disk_teach_film.lay_one turns the film as a whole. What is left differs from region to region, by about 10 arcsec on most days: film and grid are bent a little, and
hours lie between the two pictures. Here each region of the measured field gets the shift, up to REACH, at which its strength lies best on the bright H-alpha; a shift,
turn and stretch common to the whole disk is fitted to these (outliers count less), and what single regions still want is added where it is well determined.
"""
import numpy as np
from scipy import ndimage

import full_disk_film as F

REACH, SURE, SOLO = 6, .35, 40  # pixels of 4.8 arcsec; least correlation for a region to count; how far a region's own shift is felt, pixels
G, R = ndimage.gaussian_filter, np.hypot(F.Y, F.X)


def flat(h):
    """Brightness (410 x 410) against its surroundings, in units of its usual scatter"""
    s = ndimage.zoom(np.where(R < .97, h, 1), .25, order=1)
    s = ndimage.zoom(ndimage.median_filter(s, 25), 410 / 102.5 + .05, order=1)[:410, :410]
    x = (h - s) * (R < .95)
    return x / (1.48 * np.median(np.abs(x[R < .9])) + 1e-6)


def shifts(h, v, flat=flat):
    """Region by region: row, column, shift in rows and columns, correlation there and without a shift, size"""
    x, u = G(flat(h), 1.5), G(np.minimum(np.abs(v), 300), 1.5)
    L, _ = ndimage.label(ndimage.binary_dilation((G(np.abs(v) * (R < .97), 4) > 40) & (R < .92), iterations=6))
    out = []
    for i, s in enumerate(ndimage.find_objects(L), 1):
        m = L[s] == i
        if m.sum() < 250:
            continue
        a, b, (p, q) = s[0].start, s[1].start, m.shape
        w = u[s][m] - u[s][m].mean()
        w /= np.sqrt((w**2).sum()) + 1e-9
        C = np.full((2 * REACH + 1, 2 * REACH + 1), -1.)
        for dy in range(max(-REACH, -a), min(REACH, 410 - a - p) + 1):
            for dx in range(max(-REACH, -b), min(REACH, 410 - b - q) + 1):
                z = x[a + dy:a + dy + p, b + dx:b + dx + q][m]
                z = z - z.mean()
                C[dy + REACH, dx + REACH] = (w * z).sum() / (np.sqrt((z**2).sum()) + 1e-9)
        k = np.unravel_index(np.argmax(C), C.shape)
        y0, x0 = (np.mgrid[:p, :q][n][m] @ u[s][m] / u[s][m].sum() for n in (0, 1))
        out.append((a + y0, b + x0, k[0] - REACH, k[1] - REACH, C[k], C[REACH, REACH], m.sum()))
    return np.array(out).reshape(-1, 7)


def model(S, way="all"):
    """Shift of every place, rows and columns, from the regions' shifts"""
    y, x = np.mgrid[:410, :410].astype(np.float32)
    S = S[(S[:, 4] > SURE) & (np.abs(S[:, 2:4]).max(1) < REACH)]
    if not len(S):
        return np.zeros((2, 410, 410), np.float32)
    w = np.sqrt(S[:, 6]) * (S[:, 4] - SURE / 2)
    if way == "shift":
        return np.stack([np.full((410, 410), (w * S[:, k]).sum() / (w.sum() + 10)) for k in (2, 3)]).astype(np.float32)
    # shift, turn and stretch, held near zero: a turn or stretch of 1 % costs as much as a large region wrong by a pixel or so
    c = 204.5
    A = lambda y, x: np.stack([np.ones_like(y), (y - c) / 100, (x - c) / 100], -1)  # noqa: E731
    B, out = A(S[:, 0], S[:, 1]), []
    for k in (2, 3):
        r = np.ones(len(S))
        for _ in range(8):
            W = w * r
            p = np.linalg.solve(B.T @ (W[:, None] * B) + np.diag([5, 30, 30]), B.T @ (W * S[:, k]))
            e = S[:, k] - B @ p
            r = 1 / np.maximum(1, np.abs(e) / 1.5)
        f = A(y, x) @ p
        if way == "all":  # what single regions still want, damped
            K = np.exp(-((y[..., None] - S[:, 0])**2 + (x[..., None] - S[:, 1])**2) / 2 / (SOLO / 2)**2) * w
            f = f + (K @ e) / (K.sum(-1) + 5)
        out.append(f)
    return np.stack(out).astype(np.float32)


def lay(h, v, way="all"):
    """The measured field v moved onto the film h (both 410 x 410)"""
    d = model(shifts(h, v), way)
    y, x = np.mgrid[:410, :410].astype(np.float32)
    return ndimage.map_coordinates(v, [y - d[0], x - d[1]], order=1)


def common(s, v, reach=7):
    """The shift, rows and columns, that lays the measured field best on a predicted strength (gauss), one for the whole disk"""
    a, b = (G(np.sqrt(np.minimum(np.abs(x), 600)), 1) * (R < .93) for x in (s, v))
    a, b = ((x - x[R < .9].mean()) * (R < .9) for x in (a, b))
    c = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), a.shape)
    i = np.unravel_index(np.argmax(np.roll(c, (reach, reach), (0, 1))[:2 * reach + 1, :2 * reach + 1]), (2 * reach + 1,) * 2)
    return i[0] - reach, i[1] - reach


def lay_by_strength(s, v, way="common"):
    """The measured field on the strength that a network sees: one shift for the disk ("common"), then region by region as in lay ("all", for teaching only). The sign of the field is never used"""
    v = ndimage.shift(v, common(s, v), order=0)
    if way == "common":
        return v
    d = model(shifts(s, v, lambda s: np.sqrt(np.minimum(s, 600))), way)
    y, x = np.mgrid[:410, :410].astype(np.float32)
    return ndimage.map_coordinates(v, [y - d[0], x - d[1]], order=1)
