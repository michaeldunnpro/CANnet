"""Predicted magnetogram from Hinode images: one command.

    python beyond_afm/solar_magnetograms/predict.py --g before.fits image.fits after.fits --ca calcium.fits --weights predictor_weights.pt --out field.fits

  --g    Hinode/SOT G band image(s), calibrated (level 1). Best: three, up to about five minutes apart; the field is predicted for the
         middle one. With one image (or two) the missing neighbours are replaced by the image itself: the pattern is nearly as good, but the
         strength is off by about 1.6 times instead of 1.3, mostly too strong.
  --ca   the Ca II H image nearest in time to the middle G band image. Optional, but the strength suffers without it.
  --out  FITS file: |Stokes V| in percent of the continuum intensity on 0.107 arcsec pixels, with solar coordinates in the header;
         extension HAS_CA is 1 where the Ca II H image covers the field. A picture is saved beside it (.png).

Only the STRENGTH is predicted. For the polarity as well see signed.py, which needs an H-alpha image. Expect the strength of a region to be
off by about 1.3 times (24 of 26 test windows within 1.5 times), and do not trust the inside of sunspots, which was never scored.
Images binned 2 x 2 on board are brought back to full pixels first. The weights are the current version's five networks times six folds,
all averaged; `bundle` in this file makes them from the training output.
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "solar_bright_points")]
import common as C  # noqa: E402

RUNS = ("calcium_ar_s0", "calcium_ar_s1", "calcium_ar_s2", "calcium_ar4k_s0", "calcium_ar4k_s1")
WEIGHTS = C.OUT / "predictor_weights.pt"
PIXEL = 0.0537  # arcsec, G band pixels the networks learned from
FAR = 330.0     # s, the largest gap between images in training
NET = {}


def read(f, wave):
    """-> image on unbinned pixels, header"""
    from active_hours import unbin, unbin_header
    from astropy.io import fits
    with fits.open(f) as z:
        h = next((q for q in z if q.data is not None and q.data.ndim == 2), None)
        if h is None:
            sys.exit(f"{f}: no 2-D image in this file")
        a, h = h.data.astype(np.float32), h.header
    missing = [k for k in ("CDELT1", "CDELT2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "DATE_OBS") if k not in h]
    if missing:
        sys.exit(f"{f}: the header has no {', '.join(missing)}")
    if "WAVE" in h and wave not in str(h["WAVE"]):
        sys.exit(f"{f}: this is a \"{h['WAVE']}\" image, not {wave}")
    if not np.isfinite(a).all():
        a = np.where(np.isfinite(a), a, np.nanmedian(a))
    if h["CDELT1"] > 1.5 * PIXEL:
        a, h = unbin(a), unbin_header(h)
    if wave == "G band" and abs(h["CDELT1"] / PIXEL - 1) > 0.05:
        sys.exit(f"{f}: pixels of {h['CDELT1']:.4f} arcsec; the networks need {PIXEL} (or that binned 2 x 2)")
    return a, h


def when(h):
    return dt.datetime.fromisoformat(h["DATE_OBS"][:23])


def g_channels(files):
    """-> three aligned, normalised G band images (3, H, W; quiet Sun = 1), header of the middle one, its spot mask, gaps in s"""
    from pairs import bin2, spot_mask
    from real_hinode import quiet_mask
    from skimage.registration import phase_cross_correlation
    R = sorted((read(f, "G band") for f in files), key=lambda q: when(q[1]))
    if len({a.shape for a, _ in R}) > 1:
        sys.exit("the G band images differ in size")
    m = len(R) // 2
    a0, h0 = R[m]
    H, W = (n // 32 * 32 for n in a0.shape)
    if min(H, W) < 256:
        sys.exit("the G band image is smaller than 256 pixels (14 arcsec)")
    qm = quiet_mask(a0)
    if qm.mean() < 0.02:
        sys.exit("hardly any quiet Sun in the G band image to set its brightness by")
    out = []
    for a, h in R:
        if h is not h0:
            a = ndimage.shift(a, phase_cross_correlation(a0 * qm, a * qm, upsample_factor=10)[0], order=1, mode="nearest")
        out.append((a / np.median(a[qm]))[:H, :W])
    trio = [out[m - 1] if m else out[m], out[m], out[m + 1] if m + 1 < len(out) else out[m]]
    return np.stack(trio), h0, bin2(spot_mask(1000 * out[m]).astype(np.float32)) > 0.5, [(when(h) - when(h0)).total_seconds() for _, h in R]


def ca_channel(f, g, hg, spot):
    """-> Ca II H brightness on the binned G grid, where it exists, how clear the match was, gap in s"""
    from calcium import align, level, on_grid
    a, hc = read(f, "Ca II H")
    A = on_grid(a, hc, hg, g.shape)
    if not np.isfinite(A).mean() > 0.1:
        sys.exit(f"{f}: the Ca II H image does not cover the G band image")
    shift, z = align([(g, A)], np.kron(spot, np.ones((2, 2), bool)))
    ca, ok = level(A, shift, spot)
    return ca, ok, z, (when(hc) - when(hg)).total_seconds()


def networks(path):
    import torch
    from region_net import RegionNet
    if path not in NET:
        z = torch.load(path, weights_only=True)
        NET[path] = []
        for name, s in z["nets"].items():
            net = RegionNet(**z["config"])
            net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in s.items()})
            NET[path].append((name, net.eval()))
    return NET[path]


def field(g, mu, ca=None, ok=None, weights=WEIGHTS, fold=None):
    """|V| in percent of I. g: (3, H, W); ca, ok: (H/2, W/2). fold: only the networks of that fold (for tests)."""
    import torch
    from nets import inputs
    from region_net import blended
    x = inputs(dict(g=g[None].astype(np.float16).astype(np.float32), meta=dict(mu=mu, nad=0)))
    e = np.zeros((1, 2, *x.shape[2:]), np.float16)
    if ca is not None:
        e[0, 0] = np.where(ok, 2 * np.log(np.clip(ca.astype(np.float16).astype(np.float32), 0.2, 10)), 0)
        e[0, 1] = ok
    X = torch.from_numpy(np.concatenate([x, e], 1).astype(np.float32))
    runs = {}
    for name, net in networks(weights):
        run, o = name.split("/")
        if fold is None or int(o) == fold:
            runs.setdefault(run, []).append(np.maximum(blended(net, X, "calcium")[0], 0))
    return C.from_y(np.mean([np.mean(v, 0) for v in runs.values()], 0))


def header(hg, files):
    from astropy.io import fits
    h = fits.Header()
    for k in "12":
        h["CTYPE" + k], h["CUNIT" + k] = ("SOLARX", "SOLARY")[int(k) - 1], "arcsec"
        h["CDELT" + k], h["CRVAL" + k] = 2 * hg["CDELT" + k], hg["CRVAL" + k]
        h["CRPIX" + k] = (hg["CRPIX" + k] + 0.5) / 2
    h["DATE_OBS"], h["BUNIT"] = hg["DATE_OBS"], "percent"
    h["GAUSS"] = (round(C.gauss(), 1), "Mx/cm2 per percent, weak fields only")
    h["COMMENT"] = "PREDICTED |Stokes V|, percent of the continuum. Not a measurement; strength good to about 1.3 times."
    h["COMMENT"] = "Polarity is not predicted. Made from: " + ", ".join(Path(f).name for f in files)
    return h


def save(out, p, ok, hg, files, gaps, picture=True):
    from astropy.io import fits
    h = header(hg, files)
    fits.HDUList([fits.PrimaryHDU(p.astype(np.float32), h), fits.ImageHDU(ok.astype(np.uint8), name="HAS_CA")]).writeto(out, overwrite=True)
    if picture:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        H, W = p.shape
        s = h["CDELT1"]
        fig, ax = plt.subplots(figsize=(1.2 + 5.5 * min(2, W / H), 5.5), layout="constrained")
        x0, y0 = h["CRVAL1"] + (0.5 - h["CRPIX1"]) * s, h["CRVAL2"] + (0.5 - h["CRPIX2"]) * s
        im = ax.imshow(p, origin="lower", cmap="magma", vmin=0, vmax=max(2, np.percentile(p, 99.5)), extent=[x0, x0 + W * s, y0, y0 + H * s])
        ax.set(xlabel="solar x (arcsec)", ylabel="solar y (arcsec)", title=f"Predicted field strength, {hg['DATE_OBS'][:19]}")
        fig.colorbar(im, label="|Stokes V| (% of intensity)", shrink=0.8, extend="max")
        fig.savefig(Path(out).with_suffix(".png"), dpi=200)
        plt.close(fig)


def predict(g_files, ca_file=None, weights=WEIGHTS, fold=None, keep=None):
    """keep: a dict that gets the prepared images (for signed.py)"""
    from round9 import rsun_arcsec
    g, hg, spot, gaps = g_channels(g_files)
    x, y = (hg["CRVAL" + k] + (hg["NAXIS" + k] / 2 + 0.5 - hg["CRPIX" + k]) * hg["CDELT" + k] for k in "12")
    r = np.hypot(x, y) / rsun_arcsec(when(hg).date())
    mu = float(np.sqrt(max(0.0, 1 - r * r)))
    if len(gaps) < 3:
        print("note: fewer than three G band images; expect the strength to be off by about 1.6 times instead of 1.3, mostly too strong")
    if max(map(abs, gaps)) > FAR:
        print(f"note: G band images {max(map(abs, gaps)):.0f} s apart; tested up to {FAR:.0f} s")
    if mu < 0.45:
        print(f"note: close to the solar limb (mu {mu:.2f}); tested down to 0.45")
    ca, ok = None, np.zeros(spot.shape, bool)
    if ca_file:
        ca, ok, z, gap = ca_channel(ca_file, g[1], hg, spot)
        if abs(gap) > 180:
            print(f"note: the Ca II H image is {abs(gap):.0f} s away from the G band image; tested up to 180 s")
        if z < 10:
            print("note: the Ca II H image could not be lined up clearly with the G band image; check that they show the same place")
    else:
        print("note: no Ca II H image; the strength is less reliable")
    if keep is not None:
        keep.update(g=g, ca=ca, mu=mu)
    return field(g, mu, ca, ok, weights, fold), ok, hg, gaps


def bundle(out):
    """The current version's networks in one file, half precision."""
    import torch
    nets = {}
    for run in RUNS:
        for o in range(C.N_FOLDS):
            ck = torch.load(C.OUT / run / f"fold{o}.pt", weights_only=False)
            nets[f"{run}/{o}"] = {k: v.half() if v.is_floating_point() else v for k, v in ck["state_dict"].items()}
    torch.save(dict(config=ck["config"], nets=nets), out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--g", nargs="+", required=True, help="one to three G band images")
    p.add_argument("--ca", help="Ca II H image")
    p.add_argument("--out", default="predicted_magnetogram.fits")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--no-picture", action="store_true")
    a = p.parse_args()
    if len(a.g) > 3:
        p.error("--g takes at most three images")
    if not a.weights.exists():
        p.error(f"no network weights at {a.weights}; give their place with --weights")
    f, ok, hg, gaps = predict(a.g, a.ca, a.weights)
    save(a.out, f, ok, hg, a.g + ([a.ca] if a.ca else []), gaps, not a.no_picture)
    print(f"{a.out}: {f.shape[1]} x {f.shape[0]} pixels, median {np.median(f):.2f} %, strongest 1 % above {np.percentile(f, 99):.1f} %")


if __name__ == "__main__":
    main()
