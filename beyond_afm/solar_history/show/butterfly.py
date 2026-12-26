"""Nineteen years of the Sun in one picture: the predicted field by latitude and time, held against the sunspots Greenwich drew

    python beyond_afm/solar_history/show/butterfly.py MAPS GREENWICH [OUT.png]

Strength: mean over the disk's middle (within 50 degrees of the central meridian and .9 radii) for each degree of latitude and solar rotation, less the year's level of the quiet Sun (its 20th percentile at 45 to 60 degrees),
since the network never answers zero. Greenwich's spots are not used by the network. The Pearson r it prints compares both on the same cells of latitude and rotation, 50 south to 50 north."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import R, greenwich, maps, np, places, sun, year_fraction
from scipy import ndimage

BINS, START = np.arange(-60, 61), 1948


def grid(folder):
    S, N = {}, {}
    for _, t, F, _ in maps(folder):
        a, l = places(sun(t)[0])
        k = (R < .9) & (np.abs(l) < 50) & (np.abs(a) < 60)
        j, c = np.floor(a[k]).astype(int) + 60, int((year_fraction(t) - START) * 365.2422 / 27.2753)
        S[c] = S.get(c, 0) + np.bincount(j, np.abs(F[k]), 120)
        N[c] = N.get(c, 0) + np.bincount(j, minlength=120)
    A = np.full((120, max(S) + 1), np.nan)
    for c in S:
        A[:, c] = np.where(N[c] > 200, S[c] / np.maximum(N[c], 1), np.nan)
    lat, n = BINS[:-1] + .5, A.shape[1]
    q = [np.nanpercentile(A[np.abs(lat) > 45][:, max(0, c - 7):c + 7], 20) if np.isfinite(A[:, max(0, c - 7):c + 7]).any() else np.nan for c in range(n)]
    return A - np.array(q)


def spots(rows, n):
    H = np.zeros((120, n))
    for t, area, _, lat, cmd in rows:
        c = int((year_fraction(t) - START) * 365.2422 / 27.2753)
        if c < n and abs(lat) < 60 and abs(cmd) < 50:
            H[int(np.floor(lat)) + 60, c] += area
    return H


def agree(A, H):
    """r of strength with the square root of spot area, and how many rotations have maps"""
    ok = np.isfinite(A).any(0)
    a, h = (ndimage.gaussian_filter(np.nan_to_num(q), (1.5, 0))[10:110][:, ok] for q in (A, H))
    return float(np.corrcoef(a.ravel(), np.sqrt(h).ravel())[0, 1]), int(ok.sum())


def draw(A, H, r, out):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12, "axes.titlelocation": "left", "xtick.labelsize": 10, "ytick.labelsize": 10})
    n = A.shape[1]
    e = 1948 + np.arange(n + 1) * 27.2753 / 365.2422
    fig, (p, q) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
    cm = plt.get_cmap("inferno").with_extremes(bad="#d9d9d9")
    m = p.pcolormesh(e, BINS, np.ma.masked_invalid(np.where(np.isfinite(A).any(0), ndimage.gaussian_filter(np.nan_to_num(A), (1, 0)), np.nan)), cmap=cm, vmin=0, vmax=14, rasterized=True)
    fig.colorbar(m, ax=p, pad=.01, extend="both").set_label("Field strength above\nquiet Sun (gauss)")
    p.set_title("Predicted by the network from H-alpha film (grey: no usable pictures)")
    k = ndimage.gaussian_filter(H, (1, 0))
    m = q.pcolormesh(e, BINS, np.sqrt(k), cmap=cm, vmin=0, vmax=np.sqrt(np.percentile(k[k > 0], 97)), rasterized=True)
    v = [0, 100, 500, 1000, 2000]
    b = fig.colorbar(m, ax=q, pad=.01, extend="max", ticks=[np.sqrt(x) for x in v if np.sqrt(x) <= m.norm.vmax])
    b.ax.set_yticklabels([f"{x}" for x in v if np.sqrt(x) <= m.norm.vmax])
    b.set_label("Sunspot area per rotation\n(millionths of a hemisphere,\nadded up over days)")
    q.set_title("Sunspots recorded at Greenwich in the same years, which the network never saw")
    for a in (p, q):
        a.set(ylim=(-50, 50), xlim=(1948, 1966.6), yticks=[-40, -20, 0, 20, 40])
        a.set_yticklabels(["40° S", "20° S", "equator", "20° N", "40° N"])
        a.axhline(0, color="w", lw=.6, alpha=.6)
    for x, y, s in ((1950.5, 42, "cycle 18"), (1960.4, 42, "cycle 19"), (1965.6, 42, "cycle 20")):
        q.text(x, y, s, color="w", ha="center", va="center", fontsize=11)
    q.set_xticks(range(1948, 1967, 2))
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    START = min(int(f.stem[-4:]) for f in Path(sys.argv[1]).glob("field_from_film_*.npz"))
    A, rows = grid(sys.argv[1]), [r for r in greenwich(sys.argv[2]) if r[0].year >= START]
    n = A.shape[1]
    H = spots(rows, n)
    r, k = agree(A, H)
    print("rotations with maps", k, "of", n, "; r with the square root of spot area", round(r, 3))
    if len(sys.argv) > 3:                      # drawn for 1948 to 1966 only
        draw(A, H, r, sys.argv[3])
