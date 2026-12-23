"""Predicted magnetograms from a telescope that never measured magnetic field: the Dutch Open Telescope (DOT, La Palma).

The DOT (45 cm, 1999 to 2010) filmed the Sun in G band, Ca II H and blue continuum at once every 20 to 30 s and had no
polarimeter. Its public archive: https://dotdb.strw.leidenuniv.nl/ftp/DOT/<year>/<day>/

    python beyond_afm/solar_magnetograms/dot.py fetch                    # the film of 15 Oct 2007 -> data/dot/20071015/
    python beyond_afm/solar_magnetograms/dot.py predict [--every 1]      # -> data/dot/predicted/<time>.npz

The networks are Hinode's, unchanged. Two things are made alike first, without any magnetic measurement:
  pixels     0.071 -> 0.0537 arcsec
  sharpness  the DOT images are speckle reconstructed, with up to 3 times Hinode's contrast at fine scales. Each image is
             filtered so that its power at every scale is that of Hinode's quiet Sun at the disk centre (Ca II H likewise).
The film has one Hinode map to check against (level1hao SP3D 20071015_090509 and _091539).
"""
import argparse
import io
import re
import subprocess
import sys
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solar_bright_points")]
import common as C  # noqa: E402

URL = "https://dotdb.strw.leidenuniv.nl/ftp/DOT/2007/2007-10-15/QuietSun/FITS"
DATA = HERE.parent / "data" / "dot"
FILM = DATA / "20071015"
PIXEL, FINE = 0.071, 0.0536748776
LIKE = ("quiet_jan02", "sp_b0105a2", "sp_b0201b2")  # Hinode's quiet Sun at the disk centre
EDGES = np.array([0.5, 0.8, 1.1, 1.4, 1.8, 2.2, 2.7, 3.2, 3.8, 4.5, 5.5])  # cycles per arcsec


def get(u):
    for k in range(5):
        b = subprocess.run(["curl", "-sS", "-f", "-m", "200", u], capture_output=True).stdout
        if b:
            return b
        time.sleep(3 * k + 2)
    raise RuntimeError(f"no answer from {u}")


def fetch_one(j):
    from astropy.io import fits
    d, s, n = j
    o = FILM / f"{s}_{n[-11:-5]}.npy"
    if not o.exists():
        b = get(f"{URL}/{d}/{n}")
        with fits.open(io.BytesIO(b + b"\0" * (-len(b) % 2880)), do_not_scale_image_data=True) as z:
            a = np.array(z[0].data[0]).astype(np.int16)  # plane 0: the speckle reconstruction
        t = o.with_suffix(".tmp")
        with open(t, "wb") as f:
            np.save(f, a)
        t.replace(o)


def cmd_fetch(a):
    FILM.mkdir(parents=True, exist_ok=True)
    J = [(d, s, n) for d, s in (("GBand", "gb"), ("CaIIH", "ca"), ("BlueCont", "bc"))
         for n in sorted(set(re.findall(r"QuietSun-\w\w-\d{4}-\d{8}-\d{6}\.fits", get(f"{URL}/{d}/").decode())))]
    ThreadPool(3).map(fetch_one, J)
    print(f"{len(J)} images")


def spectrum(a, p):
    """Amplitude per frequency band, whatever the size of the image."""
    n = min(a.shape) // 2 * 2
    w = np.outer(np.hanning(n), np.hanning(n))
    q = a[:n, :n]
    F = np.abs(np.fft.rfft2((q - q.mean()) * w)) ** 2 / n ** 2 / (w ** 2).mean() * p ** 2  # power per unit frequency area
    f = np.hypot(np.fft.fftfreq(n, p)[:, None], np.fft.rfftfreq(n, p)[None])
    return np.sqrt([F[(f >= lo) & (f < hi)].mean() if hi < 0.5 / p else np.nan for lo, hi in zip(EDGES[:-1], EDGES[1:])])


def match(a, p, want):
    """a filtered to the wanted spectrum; scales beyond the first band get that band's factor, nothing is amplified at fine scales."""
    T = want / spectrum(a, p)
    ok = np.isfinite(T)
    fc = ((EDGES[:-1] + EDGES[1:]) / 2)[ok]
    T = np.minimum(T[ok], np.r_[T[ok][:2], np.ones(ok.sum() - 2)])
    H, W = a.shape
    pad = 32
    q = np.pad(a, pad, mode="reflect")
    f = np.hypot(np.fft.fftfreq(H + 2 * pad, p)[:, None], np.fft.rfftfreq(W + 2 * pad, p)[None])
    m = q.mean()
    q = m + np.fft.irfft2(np.fft.rfft2(q - m) * np.interp(f, fc, T), q.shape)
    return q[pad:-pad, pad:-pad].astype(np.float32), T


def targets():
    """Hinode's quiet-Sun spectra: G band on its own pixels, Ca II H (1 = darker third) on the binned ones."""
    G, A = [], []
    for h in LIKE:
        d = C.load(h)
        G += [spectrum(g[1].astype(np.float32), FINE) for g in d["g"][:2]]
        A += [spectrum(c.astype(np.float32), 2 * FINE) for c in np.load(HERE.parent / "data" / "calcium" / f"{h}.npz")["ca"][:2]]
    return np.mean(G, 0), np.mean(A, 0)


def image(ch, t):
    return np.load(FILM / f"{ch}_{t}.npy").astype(np.float32) / 3000


def film():
    """-> times, seconds of the day, shift (rows, columns; DOT pixels) of each image against the first; images that failed left out."""
    f = DATA / "film.npz"
    T = sorted(re.findall(r"gb_(\d{6})", " ".join(q.name for q in FILM.glob("gb_*.npy"))))
    if not f.exists() or "names" not in np.load(f).files:
        def hp(a):
            z = (a / np.median(a))[:930, :1160]
            z = ndimage.gaussian_filter(z, 2) - ndimage.gaussian_filter(z, 15)
            return np.fft.rfft2((z - z.mean()) * w)
        w = np.outer(np.hanning(930), np.hanning(1160))
        names, S, last = [], [], None
        for t in T:
            a = image("gb", t)
            if not np.median(a) > 0:
                continue
            F = hp(a)
            if last is None:
                S.append(np.zeros(2))
            else:
                x = np.fft.irfft2(last * np.conj(F), w.shape)
                k = np.unravel_index(x.argmax(), x.shape)
                S.append(S[-1] + [v if v < n // 2 else v - n for v, n in zip(k, w.shape)])
            last = F
            names.append(t)
        np.savez(f, names=names, shift=np.array(S))
    z = np.load(f)
    names = [str(t) for t in z["names"]]
    return names, np.array([int(t[:2]) * 3600 + int(t[2:4]) * 60 + int(t[4:]) for t in names]), z["shift"]


def ca_offset(F):
    """(n, 2): how far the Ca II H image of each G band frame lies from it (rows, columns). The two cameras drift apart slowly,
    and one pair matches weakly (bright points only), so matches are added up over 10 frames and a straight line put through them."""
    f = DATA / "ca_offset.npy"
    if f.exists():
        return np.load(f)
    names, s, _ = F

    def points(z):
        z = ndimage.gaussian_filter(z, 1.2) - ndimage.gaussian_filter(z, 8)
        q = np.percentile(z, [94, 99.8])
        z = np.clip(z, *q) - q[0]
        return z - z.mean()
    X, at = [], []
    for i in range(0, len(names), 3):
        A, B = (points(image(ch, t)[:925, :1155]) for ch, t in (("gb", names[i]), ("ca", nearest("ca", s[i]))))
        if A.shape == B.shape:
            x = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(A) * np.conj(np.fft.rfft2(B)), A.shape))
            X.append((x / x.std())[462 - 40:462 + 41, 577 - 40:577 + 41])
            at.append(i)
    X, P = np.array(X), []
    for j in range(0, len(X) - 9, 3):
        x = X[j:j + 10].sum(0)
        k = np.unravel_index(x.argmax(), x.shape)
        P.append((np.mean(at[j:j + 10]), k[0] - 40, k[1] - 40, x.max() / np.sqrt(10)))
    P = np.array(P)
    assert np.median(P[:, 3]) > 10, "Ca II H does not match the G band"
    fit = [np.polyfit(P[:, 0], P[:, c], 1, w=P[:, 3]) for c in (1, 2)]
    out = np.stack([np.polyval(q, np.arange(len(names))) for q in fit], 1)
    print("Ca II H offset, first and last frame:", out[0].round(1), out[-1].round(1), "scatter", [float(np.std(P[:, c] - np.polyval(q, P[:, 0])).round(1)) for c, q in zip((1, 2), fit)])
    np.save(f, out)
    return out


def nearest(ch, s):
    T = sorted(re.findall(ch + r"_(\d{6})", " ".join(q.name for q in FILM.glob(ch + "_*.npy"))))
    q = np.array([int(t[:2]) * 3600 + int(t[2:4]) * 60 + int(t[4:]) for t in T])
    return T[int(np.abs(q - s).argmin())]


def channels(i, F, want, plain=False):
    """One film frame as the networks' input: G band a minute before, now, a minute after; Ca II H now.
    -> x (1, 16, H, W), the filters used. All in the frame's own system, FINE * 2 arcsec per pixel."""
    from nets import inputs
    names, s, S = F
    H, W = (int(n * PIXEL / FINE) // 32 * 32 for n in (925, 1155))
    r, c = np.mgrid[0:H, 0:W].astype(np.float32) * (FINE / PIXEL)

    def at(ch, j, t):
        a = image(ch, t)
        a = a / np.median(a)
        d = S[i] - S[j]  # where frame i's scene lies in frame j
        return ndimage.map_coordinates(a, [r + d[0], c + d[1]], order=3, mode="nearest").astype(np.float32)
    G = []
    for dt in (-60, 0, 60):
        j = int(np.abs(s - s[i] - dt).argmin())
        g = at("gb", j, names[j])
        if not plain:
            g, T = match(g, FINE, want[0])
        G.append(g / np.median(g))
    x = inputs(dict(g=np.stack(G)[None].astype(np.float16).astype(np.float32), meta=dict(mu=1.0, nad=0)))
    k = ca_offset(F)[i]
    a = image("ca", nearest("ca", s[i]))
    a = ndimage.map_coordinates(a, [r - k[0], c - k[1]], order=3, mode="nearest").astype(np.float32).reshape(H // 2, 2, W // 2, 2).mean((1, 3))
    a = a / np.percentile(a, 33)
    if not plain:
        a, Tc = match(a, 2 * FINE, want[1])
        a = a / np.percentile(a, 33)
    e = np.stack([2 * np.log(np.clip(a, 0.2, 10)), np.ones_like(a)])[None]
    return np.concatenate([x, e.astype(np.float16)], 1).astype(np.float32), None if plain else (T, Tc)


def networks(n):
    """n networks of the current version, the six folds and five trainings taken in turn."""
    from predict import WEIGHTS
    from predict import networks as every
    N = sorted(every(WEIGHTS))
    runs = sorted({k.split("/")[0] for k, _ in N})
    return [dict(N)[f"{runs[i % len(runs)]}/{i % 6}"] for i in range(n)]


def cmd_predict(a):
    import torch
    from region_net import blended
    torch.set_num_threads(a.threads)
    out = DATA / ("predicted_plain" if a.plain else "predicted")
    out.mkdir(exist_ok=True)
    F = film()
    want, nets = targets(), networks(a.nets)
    for i in list(range(len(F[0])))[a.part::a.parts]:
        t = F[1][i]
        if (out / f"{F[0][i]}.npz").exists() or (a.between and not a.between[0] <= t <= a.between[1]) or i % a.every:
            continue
        t0 = time.time()
        X, T = channels(i, F, want, a.plain)
        X = torch.from_numpy(X)
        p = C.from_y(np.mean([np.maximum(blended(n, X, "calcium")[0], 0) for n in nets], 0))
        np.savez(out / f"{F[0][i]}.npz", p=p.astype(np.float16), ca=X[0, 14].numpy().astype(np.float16), g=X[0, 4:8].mean(0).numpy().astype(np.float16), shift=F[2][i])
        print(F[0][i], "" if T is None else f"filters G {T[0].round(2)} Ca {T[1].round(2)}", f"{time.time() - t0:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["fetch", "predict"])
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--between", type=float, nargs=2, help="seconds of the day")
    p.add_argument("--nets", type=int, default=6)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--plain", action="store_true", help="without the sharpness filter, for comparison")
    a = p.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
