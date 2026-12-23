"""Common grid for the polarity experiment (polarity_mc.py): Hinode's signed map, the Dutch H-alpha image and the predicted |V|.

    python beyond_afm/solar_magnetograms/polarity_data.py <folder with H-alpha frames <day>_<HHMMSS>.npy> <output folder>

One pixel is 0.32 arcsec (H-alpha twice as fine), axes along the Hinode map. H-alpha was placed on the G band or Ca II H by
its spots and plage; scale 1 or 0.109 / 0.071 arcsec, shifts below in DOT pixels of the G band frame.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.io import readsav

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solar_bright_points")]
import dot as D  # noqa: E402
import dot_regions as R  # noqa: E402

G = 0.32
HA = {  # day: line-core plane, scale, shift (rows, columns), measured against
    "20070512": (1, 1.0, (44, 8), "gb"), "20070513": (1, 1.0, (40, 0), "gb"),
    "20070827": (0, 0.109 / 0.071, (-204, -92), "ca"), "20081015": (0, 0.109 / 0.071, (-168, -132), "ca"),
}


def main(src, out):
    for day, (plane, sc, sh, ref) in HA.items():
        m = R.DAYS[day][2]
        q = readsav(D.DATA / "sp" / f"{m}.save")
        pv, c = np.asarray(q["pv"], float) * 57.6 / 0.5, np.asarray(q["conti"], float)
        S = R.sp(m)
        ny, nx = c.shape
        NY, NX = int(ny * S["dy"] / G), int(nx * S["dx"] / G)
        y, x = np.mgrid[:NY, :NX] * G  # arcsec from the map's lower left corner
        at = lambda a: ndimage.map_coordinates(a, [y / S["dy"], x / S["dx"]], order=1, mode="nearest").astype(np.float32)  # noqa: E731
        film = R.Film(day)
        f = sorted(glob.glob(f"{src}/{day}_*.npy"))[0]
        i = int(np.abs(film.s - R.sec(f[-10:-4])).argmin())
        r0, c0, th, sx, sy = json.loads((film.dir / "fit.json").read_text())["p"]
        co, si = np.cos(np.radians(th)), np.sin(np.radians(th))

        def dot(Y, X):  # arcsec in the map -> G band pixel of frame i
            Y, X = (Y - ny * S["dy"] / 2) * sy, (X - nx * S["dx"] / 2) * sx
            return r0 + (co * Y + si * X) / D.PIXEL - film.shift[i][0], c0 + (-si * Y + co * X) / D.PIXEL - film.shift[i][1]
        h = np.load(f)[plane][4:-4, 4:-4].astype(np.float32)
        h /= np.median(h)
        Yf, Xf = np.mgrid[:2 * NY, :2 * NX] * G / 2
        A, B = dot(Yf, Xf)
        o = np.array(sh) + (film.ca if ref == "ca" else 0)
        ha = ndimage.map_coordinates(ndimage.gaussian_filter(h, 0.8), [(A - o[0]) / sc, (B - o[1]) / sc], order=1, cval=np.nan).astype(np.float32)
        A, B = dot(y, x)
        t = film.T["gb"][i]
        z = np.load(film.dir / "predicted" / f"{t}.npz") if (film.dir / "predicted" / f"{t}.npz").exists() else np.load(sorted((film.dir / "predicted").glob("*.npz"))[0])
        p = z["p"].astype(np.float32)
        ok = np.isfinite(p)
        p = np.where(ok, ndimage.gaussian_filter(np.where(ok, p, 0), 1.2), np.nan)
        AB = [(A * D.PIXEL / D.FINE - .5) / 2, (B * D.PIXEL / D.FINE - .5) / 2]
        P = ndimage.map_coordinates(p, AB, order=1, cval=np.nan)
        ca = ndimage.map_coordinates(z["ca"].astype(np.float32), AB, order=1, cval=np.nan)
        g = film.raw("gb", t)
        g = ndimage.map_coordinates(ndimage.gaussian_filter(g / np.median(g), 1.8), [A, B], order=1, cval=np.nan)
        np.savez(f"{out}/pol_{day}.npz", v=at(pv), c=at(c / np.median(c)), ha=ha, p=P, ca=ca, g=g, mu=R.DAYS[day][3])
        k = np.isfinite(P)
        print(day, (NY, NX), "film covers %.2f, H-alpha %.2f; signed / unsigned flux in the film %.2f" % (k.mean(), np.isfinite(ha).mean(), at(pv)[k].sum() / np.abs(at(pv)[k]).sum()))


if __name__ == "__main__":
    main(*sys.argv[1:])
