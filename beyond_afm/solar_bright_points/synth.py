"""Synthetic G-band images of the quiet solar photosphere (as from Hinode/SOT or a 1 m class
ground telescope): bright convective granules (~1-1.5 arcsec) separated by dark intergranular
lanes, with magnetic bright points (MBPs, ~0.15-0.4 arcsec) sitting in the lanes.

Native px 0.05 arcsec; a frame every ~20 s, so granules barely change between frames while MBPs
drift along lanes. Real spots: MBPs. Distractors (the classic confusion): small bright granule
fragments and "mini-granules" in the lanes (larger, softer), bright granule rims. Images are in
units of the mean intensity x 1000, blurred by the telescope/seeing PSF, with photon noise.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from prototype.proto import add_spot

NAME, TILE, UP, SIGMA = "solar_bright_points", 64, 2, 1.3


def granulation(bright, seeds, yy, xx, lane_w):
    """Voronoi granules: bright, dome-shaped interiors, dark lanes at the cell borders."""
    tree = cKDTree(seeds)
    d, i = tree.query(np.c_[yy.ravel(), xx.ravel()], k=2)
    edge = (d[:, 1] - d[:, 0]).reshape(yy.shape) / 2  # distance to the nearest border
    d0 = d[:, 0].reshape(yy.shape)
    b = bright[i[:, 0]].reshape(yy.shape)
    gran = b * (1.12 - 0.25 * np.clip(d0 / 14.0, 0, 1) ** 2)
    lane = np.exp(-0.5 * (edge / lane_w) ** 2)
    return gran * (1 - 0.35 * lane), edge


def on_lane(rng, seeds, n):
    """Points on cell borders: midpoints between neighbouring seeds, jittered along the border."""
    tree = cKDTree(seeds)
    pts = []
    for _ in range(50 * n):
        if len(pts) >= n:
            break
        p = rng.uniform(-3, TILE + 3, 2)
        d, i = tree.query(p, k=2)
        a, b = seeds[i[0]], seeds[i[1]]
        m = (a + b) / 2
        t = np.array([-(b - a)[1], (b - a)[0]])
        t /= np.hypot(*t) + 1e-9
        q = m + t * rng.normal(0, 4)
        dq, iq = tree.query(q, k=2)
        if abs(dq[1] - dq[0]) < 1.5:
            pts.append(q)
    return np.array(pts).reshape(-1, 2)


def make_one(rng):
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32)
    spacing = rng.uniform(18, 28)
    nseed = int((TILE + 40) ** 2 / spacing ** 2 * 1.1)
    seeds = rng.uniform(-20, TILE + 20, (nseed, 2))
    bright = rng.uniform(0.85, 1.15, nseed)  # per-granule brightness, fixed over the 3 frames
    lane_w = rng.uniform(1.0, 2.0)
    psf = rng.uniform(0.8, 1.6)
    nbp = rng.poisson(rng.uniform(1, 6))
    bps = on_lane(rng, seeds, nbp)
    bp_amp = rng.uniform(0.2, 0.8, len(bps))  # above the local lane, in mean-intensity units
    bp_sig = rng.uniform(0.9, 1.6, len(bps))
    frag = on_lane(rng, seeds, rng.poisson(3))
    frag_amp = rng.uniform(0.1, 0.4, len(frag))
    frag_sig = rng.uniform(2.2, 3.5, len(frag))
    noise = rng.uniform(0.008, 0.03)
    frames = []
    for t in (-1, 0, 1):
        s = seeds + (rng.normal(0, 0.25, seeds.shape) if t else 0)
        img, _ = granulation(bright, s, yy, xx, lane_w)
        for (y, x), a, sg in zip(frag, frag_amp, frag_sig):
            add_spot(img, a, y, x, sg, sg)
        for (y, x), a, sg in zip(bps, bp_amp, bp_sig):
            dy, dx = rng.normal(0, 0.6, 2) if t else (0.0, 0.0)
            add_spot(img, a * (rng.uniform(0.85, 1.15) if t else 1), y + dy, x + dx, sg, sg)
        img = ndimage.gaussian_filter(img, psf)
        img = img + rng.normal(0, noise, img.shape)
        frames.append((img * 1000).astype(np.float32))
    # amplitude after the PSF blur (peak of a Gaussian of sigma s blurred by psf)
    spots = [dict(y=y, x=x, sy=float(np.hypot(sg, psf)), sx=float(np.hypot(sg, psf)), th=0.0,
                  amp=float(1000 * a * sg ** 2 / (sg ** 2 + psf ** 2)))
             for (y, x), a, sg in zip(bps, bp_amp, bp_sig)]
    return dict(frames=frames, spots=spots, noise=1000 * noise, baselines=dict(raw=frames[1]))
