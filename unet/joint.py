#!/usr/bin/env python3
"""Decide all images of a bias sweep together (python afm.py run ... --joint).

A defect stays at its place while the bias changes, so a faint mark deserves more trust when the images at the
neighbouring biases show a mark at the same place, and less when they do not. predict.py decides each image on its
own; with --joint this module looks at the whole sweep once more:

1. Marks. In every image the up to TOP strongest blob-like marks (maxima of the scale-normalised Laplacian of Gaussian,
   bright or dark) of the binned, noise-scaled current.
2. Own score. A logistic regression turns a few numbers per mark (U-Net probability there, strength, contrast,
   surrounding noise, streakiness) into the probability that it is a defect, from this image alone.
3. Joint score. Every pair of marks closer than 12 binned px, in the same image or at most 0.2 V apart, pulls the two decisions
   towards the combination that such pairs showed in the training sweeps (table `psi`: by bias step and distance).
   Gibbs sampling (a Monte Carlo; fixed seed, so runs repeat exactly) gives each mark its probability with all others weighed in.
4. Marks from a joint probability of 99 % that have no spot yet become spots (add_spots).

The settings are in weights/joint_sweep.json; beyond_afm/crossover/program.py learns and tests them. They were learned from
Datasets 1 and 2 (two defects, scans of about the same pixel size), so usable() turns the option down for other pixel sizes.
NumPy and SciPy only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

SETTINGS = Path(__file__).resolve().parent / "weights" / "joint_sweep.json"
SIGMAS = (2.5, 3.5, 5.0, 7.0, 10.0)  # binned px
TOP = 40
REACH = 12.0  # binned px
RINGS = (2, 4, 7)  # distance classes: up to 2, 4, 7, REACH binned px
STEPS = 2  # bias steps of 0.1 V
CUT = float(np.log(0.99 / 0.01))  # a mark counts from a joint probability of 99 %
FEATURES = ("unet", "strength", "rel", "contrast", "ring_sd", "streak")


def find_marks(x, prob):
    """x: binned, noise-scaled image (data.prepare); prob: U-Net probability on the same grid.
    -> (N, 2) y, x and (N, len(FEATURES)) numbers, strongest mark first."""
    R = np.stack([-ndimage.gaussian_laplace(x.astype(np.float32), s) * s ** 2 for s in SIGMAS])
    A = np.abs(R)
    best, arg = A.max(0), A.argmax(0)
    y, xx = np.nonzero((best == ndimage.maximum_filter(best, 5)) & (best > 0))
    o = np.argsort(-best[y, xx], kind="stable")
    y, xx = y[o], xx[o]
    sg = np.array(SIGMAS)[arg[y, xx]]
    keep = []
    for i in range(len(y)):  # drop a mark within 1.5 sigma of a stronger one
        if all((y[i] - y[j]) ** 2 + (xx[i] - xx[j]) ** 2 > (1.5 * min(sg[i], sg[j])) ** 2 for j in keep):
            keep.append(i)
            if len(keep) == TOP:
                break
    y, xx = y[keep], xx[keep]
    noise = 1.4826 * np.median(np.abs(R - np.median(R, (1, 2), keepdims=True)), (1, 2)) + 1e-9
    strength = (A[:, y, xx] / noise[:, None]).max(0)
    disc = np.hypot(*np.mgrid[-4:5, -4:5]) <= 4
    p = np.clip(ndimage.maximum_filter(prob, footprint=disc)[y, xx], 1e-6, 1 - 1e-6)
    P = np.pad(x, 12, mode="reflect")
    crop = np.stack([P[a:a + 24, b:b + 24] for a, b in zip(y, xx)])
    r = np.hypot(*np.mgrid[-12:12, -12:12])
    core, ring = r < 4, (r >= 8) & (r < 12)
    con = np.abs(crop[:, core].mean(1) - crop[:, ring].mean(1))
    sd = crop[:, ring].std(1) + 1e-9
    s = ndimage.gaussian_filter(crop, (0, 1, 1))
    gy, gx = np.gradient(s, axis=(1, 2))
    streak = np.log(((gy ** 2).mean((1, 2)) + 1e-12) / ((gx ** 2).mean((1, 2)) + 1e-12))
    f = np.c_[np.log(p / (1 - p)), np.log(strength), best[y, xx] / best[y[0], xx[0]], np.log(con + 0.05), np.log(sd), streak]
    return np.c_[y, xx].astype(float), f


class Pairs:
    """Which marks pull on each other: yx binned px, bias V, image index, strength of each mark."""

    def __init__(self, yx, bias, image, strength):
        self.n = len(yx)
        b = np.round(np.asarray(bias) * 10).astype(int)
        gap = REACH / STEPS * 0.98
        pr = cKDTree(np.c_[yx, b * gap]).query_pairs(np.hypot(REACH, STEPS * gap) + 1e-6, output_type="ndarray")
        i, j = pr[:, 0], pr[:, 1]
        db = np.abs(b[i] - b[j])
        d = np.hypot(*(yx[i] - yx[j]).T)
        k = (db <= STEPS) & (d < REACH)
        i, j, db, d = i[k], j[k], db[k], d[k]
        step = np.where(image[i] == image[j], 0, db + 1)
        kind = step * (len(RINGS) + 1) + np.digitize(d, RINGS)
        self.a, self.b, self.kind = np.r_[i, j], np.r_[j, i], np.r_[kind, kind]
        self.w = np.maximum(strength[self.a] * strength[self.b], 1e-9)

    n_kinds = (STEPS + 2) * (len(RINGS) + 1)

    def table(self, y):
        """psi[kind, own class, other's class] from known labels (-1: unknown), smoothed by two pairs per cell."""
        k = (y[self.a] >= 0) & (y[self.b] >= 0)
        N = np.zeros((self.n_kinds, 2, 2))
        np.add.at(N, (self.kind[k], y[self.a[k]], y[self.b[k]]), 0.5)
        E = N.sum(2, keepdims=True) * N.sum(1, keepdims=True) / np.maximum(N.sum((1, 2), keepdims=True), 1)
        return np.log((N + 2) / (E + 2))

    def colours(self):
        """Groups of marks without a pair inside a group: each group can be redrawn at once."""
        nb = [[] for _ in range(self.n)]
        for i, j in zip(self.a, self.b):
            nb[i].append(j)
        c = np.full(self.n, -1)
        for i in range(self.n):
            used = {c[j] for j in nb[i]}
            c[i] = next(q for q in range(self.n + 1) if q not in used)
        return [np.flatnonzero(c == q) for q in range(c.max() + 1)]

    def sample(self, logit, psi, r, g, burn=30, keep=100, chains=32, seed=1):
        """Log-odds of every mark with all others weighed in (r: strength of the pull, g: how much strong marks pull more)."""
        logit = np.asarray(logit, float)
        if r == 0 or not len(self.a):
            return logit.copy()
        w = self.w ** g
        w = r * w / w.mean()
        d = w[:, None] * (psi[self.kind, 1] - psi[self.kind, 0])  # change of the log-odds if the other mark is 0 | 1
        base = logit + np.bincount(self.a, d[:, 0], self.n)
        S = sparse.csr_matrix((d[:, 1] - d[:, 0], (self.a, self.b)), (self.n, self.n))
        groups = [(k, S[k]) for k in self.colours()]
        rng = np.random.default_rng(seed)
        sig = lambda v: 1 / (1 + np.exp(-np.clip(v, -50, 50)))  # noqa: E731
        Z = (rng.random((self.n, chains)) < sig(logit)[:, None]).astype(float)
        out = np.zeros(self.n)
        for it in range(burn + keep):
            for k, Sk in groups:
                p = sig(base[k][:, None] + Sk @ Z)
                Z[k] = rng.random(p.shape) < p
                if it >= burn:
                    out[k] += p.mean(1)
        p = np.clip(out / keep, 1e-12, 1 - 1e-12)
        return np.log(p / (1 - p))


def load(path=SETTINGS):
    q = json.loads(Path(path).read_text())
    q["psi"] = np.array(q["psi"], float)
    return q


def own_logit(F, q):
    return (F - np.array(q["mean"])) / np.array(q["sd"]) @ np.array(q["coef"]) + q["intercept"]


def usable(images, q):
    """None, or why the settings do not fit these images."""
    lo, hi = min(q["px_nm"]) / 1.5, max(q["px_nm"]) * 1.5
    if not all(lo <= im.dx <= hi for im in images):
        return f"learned at {min(q['px_nm']):.3g} to {max(q['px_nm']):.3g} nm per pixel, these images have {images[0].dx:.3g}"
    if len({round(im.bias, 2) for im in images}) < 3:
        return "needs a sweep of at least three biases"
    return None


def decide(items, q):
    """items: (bias, binned noise-scaled image, U-Net probability on the same grid) of one sweep.
    -> per image the marks that count as defects: rows of y, x (binned px), joint log-odds; strongest first."""
    M = [find_marks(x, p) for _, x, p in items]
    F = np.concatenate([f for _, f in M])
    yx = np.concatenate([m for m, _ in M])
    im = np.repeat(np.arange(len(M)), [len(m) for m, _ in M])
    bias = np.array([b for b, _, _ in items])[im]
    s = Pairs(yx, bias, im, np.exp(F[:, FEATURES.index("strength")])).sample(own_logit(F, q), q["psi"], q["r"], q["g"])
    out = []
    for k in range(len(M)):
        j = np.flatnonzero((im == k) & (s > CUT))
        out.append(np.c_[yx[j], s[j]][np.argsort(-s[j], kind="stable")])
    return out


def add_spots(lab, prob, marks, b, min_area, near=10.0):
    """Give every mark that has no spot yet a region: the connected pixels around it where the U-Net probability is over half of its local peak,
    at most `near` binned px from the mark (for a clear spot this is about the usual region). near: also how close an existing
    spot must be to stand for the mark. Returns (labels, n added); the added spots have the highest labels."""
    lab, n0 = lab.copy(), int(lab.max())
    Y, X = np.mgrid[:lab.shape[0], :lab.shape[1]]
    n = n0
    for y, x, _ in marks:
        yf, xf = (y + 0.5) * b - 0.5, (x + 0.5) * b - 0.5
        r = np.hypot(Y - yf, X - xf)
        if (lab[r <= near * b] > 0).any():
            continue
        close = r <= 4 * b
        py, px = np.unravel_index(np.argmax(np.where(close, prob, -1)), prob.shape)
        reg = ndimage.label((prob >= 0.5 * prob[py, px]) & (r <= near * b))[0]
        reg = reg == reg[py, px]
        if reg.sum() < min_area:  # too small to measure: a disc of the smallest allowed area
            reg = r <= np.sqrt(min_area / np.pi) + 0.5
        n += 1
        lab[reg] = n
    return lab, n - n0
