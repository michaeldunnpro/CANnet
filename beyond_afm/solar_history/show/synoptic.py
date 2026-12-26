"""The Sun unrolled: the predicted field of a whole rotation as one flat map, from many days' maps

    python beyond_afm/solar_history/show/synoptic.py MAPS OUT.png     rotations with the best coverage, one for every stage of the cycle
    python beyond_afm/solar_history/show/synoptic.py MAPS             how many days each rotation has

Each point is the mean of the days within 60 degrees of the middle of the disk, weighted by cos(longitude from the middle) to the 4th. The value is what the network expects, strength x (2 x chance of plus - 1), so places where it
cannot decide fade to white. Which sign leads is told to the network by the sunspot cycle; which side of a region leads is its own answer."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import maps, np, places, sun
from scipy import ndimage

LAT, LON = np.arange(-59.5, 60), np.arange(.5, 360)


def rotations(folder, want=None):
    """Carrington rotation -> sum, weight, days"""
    out = {}
    for d, t, F, P in maps(folder):
        b, L = sun(t)
        jd = (t - __import__("datetime").datetime(2000, 1, 1, 12)).total_seconds() / 86400 + 2451545
        c = round((jd - 2398140.227) / 27.2752316 - (360 - L) / 360)  # rotation that holds the middle of the disk
        if want is not None and not {c - 1, c, c + 1} & set(want):
            continue
        l = (LON[None] - L + 180) % 360 - 180
        a, l = np.radians(np.broadcast_to(LAT[:, None], (120, 360))), np.radians(np.broadcast_to(l, (120, 360)))
        br = np.radians(b)
        x, y, z = np.cos(a) * np.sin(l), np.sin(a) * np.cos(br) - np.cos(a) * np.cos(l) * np.sin(br), np.sin(a) * np.sin(br) + np.cos(a) * np.cos(l) * np.cos(br)
        w = np.where((np.abs(l) < np.radians(60)) & (np.hypot(x, y) < .92) & (z > 0), np.cos(l) ** 4, 0)
        v = ndimage.map_coordinates(F * np.abs(2 * P - 1), [y * 100 + 102, x * 100 + 102], order=1)
        turn = c - np.round((L - LON) / 360).astype(int)  # longitudes seen past the zero meridian belong to the neighbouring rotation
        for k in np.unique(turn[w.any(0)]):
            q, m = out.setdefault(int(k), [np.zeros((120, 360)), np.zeros((120, 360)), []]), turn == k
            q[0][:, m] += (w * v)[:, m]
            q[1][:, m] += w[:, m]
            if k == c:
                q[2].append(d)
    return out


def flat(q):
    return np.where(q[1] > .02, q[0] / np.maximum(q[1], 1e-9), np.nan)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        for c, q in rotations(sys.argv[1]).items():
            f = np.isfinite(flat(q))[10:110].mean()
            if f > .97:
                print(c, q[2][0], q[2][-1], len(q[2]), round(f, 2), "mean |B|", round(float(np.nanmean(np.abs(flat(q)))), 2))
        sys.exit()
    show = [("1948-04", "cycle 18, just past its maximum"), ("1953-06", "cycle 18 fading"), ("1955-09", "cycle 19 begins far from the equator"), ("1957-10", "the strongest maximum on record"),
            ("1960-07", "spots drift towards the equator"), ("1963-05", "cycle 19 fading"), ("1964-05", "minimum"), ("1966-06", "cycle 20, signs turned over")]
    Q = rotations(sys.argv[1])
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.titlelocation": "left", "xtick.labelsize": 10, "ytick.labelsize": 10})
    fig, ax = plt.subplots(4, 2, figsize=(12, 9.4), sharex=True, sharey=True, layout="constrained")
    for a, (month, what) in zip(ax.T.ravel(), show):
        c, q = max(((c, q) for c, q in Q.items() if q[2] and q[2][len(q[2]) // 2][:6] == month.replace("-", "")), key=lambda r: len(r[1][2]))
        cm = plt.get_cmap("RdBu_r").with_extremes(bad="#d9d9d9")
        m = a.imshow(flat(q), origin="lower", extent=(0, 360, -60, 60), cmap=cm, vmin=-40, vmax=40, aspect="equal")
        f = lambda d: f"{int(d[6:])} {'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()[int(d[4:6]) - 1]}"  # noqa: E731
        a.set_title(f"{f(q[2][0])} to {f(q[2][-1])} {q[2][-1][:4]}: {what}")
        a.axhline(0, color="#888", lw=.5)
        a.set(xticks=range(0, 361, 90), yticks=[-40, 0, 40])
        a.set_yticklabels(["40° S", "0", "40° N"])
        print(c, q[2][0], q[2][-1], len(q[2]))
    for a in ax[-1]:
        a.set_xlabel("Carrington longitude (degrees)")
    b = fig.colorbar(m, ax=ax, orientation="horizontal", shrink=.5, aspect=45, pad=.02, extend="both")
    b.set_label("Predicted field, faded where the network is unsure of the sign (gauss; red plus, blue minus)")
    fig.savefig(sys.argv[2], dpi=170)
