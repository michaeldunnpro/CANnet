"""Synthetic 2D confocal frames of a cardiomyocyte loaded with a Ca2+ dye (e.g. Fluo-4).

A Ca2+ spark is a local release that rises in ~10 ms and decays over 20-40 ms, about 2 um across
(FWHM). Frames are 10 ms apart, 0.25 um pixels, so a spark is ~8 px wide and lives a few frames.
Real spots: sparks whose rise-or-peak falls in the centre frame with dF/F0 >= 0.3 there.
Background F0: the cell (sometimes with its edge in view), sarcomere striations (1.8 um period),
static bright mitochondria / nucleus. Distractors: slow broad Ca2+ waves, long-lived low "embers",
decaying sparks from earlier frames (too faint to count). Noise: photon shot noise at low counts.

The classical baselines see (a) the raw frame and (b) dF/F0 with the TRUE F0, as SparkMaster
would after estimating F0 over a long recording (an advantage the U-Net does not get).
"""
import numpy as np
from scipy import ndimage

from prototype.proto import add_spot

NAME, TILE, UP, SIGMA = "calcium_sparks", 128, 1, 3.4
DT = 10.0  # ms between frames


def time_course(t, t0, rise=10.0, tau=30.0):
    """dF/F0 shape of a spark that starts at t0 (ms): linear rise, exponential decay; peak 1."""
    t = t - t0
    return np.where(t < 0, 0.0, np.where(t < rise, t / rise, np.exp(-(t - rise) / tau)))


def make_one(rng):
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32)
    F = rng.uniform(15, 70)  # resting photons per pixel
    th = rng.uniform(0, np.pi)
    stri = 1 + rng.uniform(0.04, 0.12) * np.sin(2 * np.pi * (xx * np.cos(th) + yy * np.sin(th)) / 7.2)
    cell = np.ones((TILE, TILE), np.float32)
    if rng.random() < 0.4:  # cell edge in view
        n = rng.normal(size=2)
        n /= np.hypot(*n)
        d = (yy - TILE / 2) * n[0] + (xx - TILE / 2) * n[1] - rng.uniform(-40, 40)
        cell = 0.08 + 0.92 / (1 + np.exp(d / 2.0))
    F0 = F * cell * stri * (1 + 0.15 * ndimage.gaussian_filter(rng.normal(size=(TILE, TILE)), 12) * 12)
    for _ in range(rng.poisson(6)):  # static bright mitochondria / puncta
        add_spot(F0, F * rng.uniform(0.3, 1.0), *rng.uniform(0, TILE, 2), *rng.uniform(1.2, 2.5, 2))
    if rng.random() < 0.15:  # nucleus
        add_spot(F0, F * 0.4, *rng.uniform(0, TILE, 2), 18, 10, rng.uniform(0, np.pi))
    F0 = F0 * cell
    sparks = []
    inside = np.argwhere(cell > 0.5)
    for _ in range(rng.poisson(rng.uniform(2, 8)) if len(inside) else 0):  # sparks only inside the cell
        y, x = inside[rng.integers(len(inside))] + rng.uniform(-0.5, 0.5, 2)
        sparks.append(dict(y=y, x=x, t0=rng.uniform(-45, 8),
                           amp=np.exp(rng.uniform(np.log(0.25), np.log(2.0))), s=rng.uniform(2.6, 4.2),
                           tau=rng.uniform(20, 40)))
    embers = [dict(y=rng.uniform(0, TILE), x=rng.uniform(0, TILE), a=rng.uniform(0.1, 0.3), s=rng.uniform(2, 4))
              for _ in range(rng.poisson(0.7))]
    wave = None
    if rng.random() < 0.15:
        wn = rng.normal(size=2)
        wave = dict(n=wn / np.hypot(*wn), p0=rng.uniform(-60, 60), v=rng.uniform(5, 10), w=rng.uniform(10, 25),
                    a=rng.uniform(0.3, 1.0))
    frames, dff = [], None
    for t in (-DT, 0.0, DT):
        R = np.zeros((TILE, TILE), np.float32)  # dF/F0
        for s in sparks:
            a = s["amp"] * time_course(t, s["t0"], tau=s["tau"])
            if a > 0:
                add_spot(R, a, s["y"], s["x"], s["s"], s["s"])
        for e in embers:
            add_spot(R, e["a"], e["y"], e["x"], e["s"], e["s"])
        if wave:
            d = (yy - TILE / 2) * wave["n"][0] + (xx - TILE / 2) * wave["n"][1] - (wave["p0"] + wave["v"] * t / DT)
            R += wave["a"] * np.exp(-0.5 * (d / wave["w"]) ** 2)
        img = rng.poisson(F0 * (1 + R)).astype(np.float32)
        frames.append(img)
        if t == 0:
            dff = img / np.maximum(F0, 1) - 1
    noise = float(np.sqrt(np.median(F0[cell > 0.5]))) if (cell > 0.5).any() else float(np.sqrt(F))
    spots = []
    for s in sparks:
        a0 = s["amp"] * time_course(0.0, s["t0"], tau=s["tau"])
        fresh = s["t0"] > -DT - 10  # started within ~a rise time of the previous frame
        if a0 >= 0.3 and fresh:
            loc = float(F0[int(np.clip(s["y"], 0, TILE - 1)), int(np.clip(s["x"], 0, TILE - 1))])
            # amp in photons above F0, so depth = amp / noise is the spark's photon SNR
            spots.append(dict(y=s["y"], x=s["x"], sy=s["s"], sx=s["s"], th=0.0, amp=float(a0 * max(loc, 1.0))))
    return dict(frames=frames, spots=spots, noise=noise, baselines=dict(raw=frames[1], dff_trueF0=dff))
