"""Synthetic dusty (complex) plasma frames: micron-sized particles levitated in a plasma, lit by a
thin laser sheet and filmed side-on. Particles form a 2D crystal or liquid; those that sit off
the sheet's centre plane are dimmer, and the ones well out of it are not "in the layer".

Native px: a camera pixel, particle spacing 6-12 px. Real spots: particles within one sheet
half-width of the plane (brightness >= 0.6 of an in-plane particle). Unlabelled distractors:
out-of-layer particles, hot pixels, a bright electrode-reflection band, fast particles that
streak across the frame. Noise: photon (Poisson) + read noise; 8-bit saturation.
"""
import numpy as np
from scipy import ndimage

from prototype.proto import add_spot

NAME, TILE, UP, SIGMA = "dusty_plasma", 64, 2, 1.2


def lattice(rng, a):
    """Points of a jittered triangular lattice (crystal) or a random liquid, spacing ~a."""
    th = rng.uniform(0, np.pi / 3)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    i, j = np.mgrid[-12:13, -12:13]
    p = np.c_[i.ravel() + 0.5 * j.ravel(), j.ravel() * np.sqrt(3) / 2] * a
    p = p @ R.T + rng.uniform(0, TILE, 2)
    # crystal (small jitter) or liquid (large jitter, ~30 % of the spacing)
    p += rng.normal(0, (rng.uniform(0.03, 0.12) if rng.random() < 0.6 else rng.uniform(0.2, 0.35)) * a, p.shape)
    return p[(p[:, 0] > -4) & (p[:, 0] < TILE + 4) & (p[:, 1] > -4) & (p[:, 1] < TILE + 4)]


def make_one(rng):
    a = rng.uniform(6, 12)
    P = lattice(rng, a)
    A0 = rng.uniform(40, 220)  # in-plane peak, counts
    z = rng.uniform(-2.5, 2.5, len(P))  # offset from the sheet's plane, in sheet half-widths
    amp = A0 * np.exp(-0.5 * (z / 1.0) ** 2 * 1.0)
    sig = rng.uniform(0.8, 1.6)
    drift = rng.normal(0, 0.8, 2)
    jit = rng.uniform(0.2, 1.2)
    read = rng.uniform(2, 6)
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32)
    glow = rng.uniform(0, 25) * np.exp(-((yy - rng.uniform(-40, 100)) / rng.uniform(20, 60)) ** 2)
    hot = np.zeros((TILE, TILE), np.float32)
    for _ in range(rng.poisson(2)):
        hot[rng.integers(0, TILE), rng.integers(0, TILE)] = rng.uniform(40, 200)
    band = 0
    if rng.random() < 0.2:  # reflection off the lower electrode
        band = rng.uniform(30, 120) * np.exp(-0.5 * ((yy - rng.uniform(50, 70)) / rng.uniform(1.5, 4)) ** 2)
    frames = []
    for t in (-1, 0, 1):
        img = (5 + glow + band + hot).astype(np.float32)
        for (y, x), am, zz in zip(P, amp, z):
            dy, dx = (drift * t + rng.normal(0, jit, 2)) if t else (0.0, 0.0)
            add_spot(img, am * (rng.uniform(0.9, 1.1) if t else 1), y + dy, x + dx, sig, sig)
        if rng.random() < 0.15:  # a fast particle: a short streak in one frame only
            y0, x0 = rng.uniform(0, TILE, 2)
            th = rng.uniform(0, np.pi)
            L = rng.uniform(6, 20)
            for s in np.linspace(-L / 2, L / 2, 15):
                add_spot(img, rng.uniform(15, 60) / 4, y0 + s * np.sin(th), x0 + s * np.cos(th), sig, sig)
        img = rng.poisson(np.clip(img, 0, None)).astype(np.float32) + rng.normal(0, read, img.shape)
        frames.append(np.clip(img, 0, 255))
    noise = float(np.sqrt(5 + read ** 2 + glow.mean()))
    spots = [dict(y=y, x=x, sy=sig, sx=sig, th=0.0, amp=float(am))
             for (y, x), am, zz in zip(P, amp, z) if abs(zz) <= 1.0]
    return dict(frames=frames, spots=spots, noise=noise, baselines=dict(raw=frames[1]))
