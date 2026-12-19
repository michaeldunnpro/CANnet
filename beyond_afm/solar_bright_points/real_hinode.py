"""The bright-point U-Net (trained only on synthetic granulation) on real Hinode/SOT G-band images.

    python beyond_afm/solar_bright_points/real_hinode.py fetch [--day 2007/03/01 --hour 10 --n 30]
    python beyond_afm/solar_bright_points/real_hinode.py run   --core out/beyond_afm/solar_bright_points/unet/weights.pt

Data: Hinode SOT/BFI level-1 FITS from JAXA DARTS (data.darts.isas.jaxa.jp), G band 4305 A at
0.054 arcsec/px, with the Ca II H image taken ~3 s after each one. The default hour is NOAA 10944
near disc centre: a sunspot with quiet Sun around it. Files go to beyond_afm/data/hinode/ (git-ignored).

There is no ground truth, so the checks are independent ones:
- Ca II H: magnetic bright points are bright in the simultaneous Ca II H image too; granule
  fragments are not. Each detection's Ca II H contrast is compared with random quiet-Sun points.
- Size: half-max diameter vs Utz et al. 2009 (Hinode G band, same 0.054 arcsec sampling:
  166 +- 31 km mean diameter).
- Motion: displacement between 1-min frames vs Utz et al. 2010 (mean speeds 1-2 km/s,
  mean lifetime 2.5 min).
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "prototype"), str(HERE.parent)]
from proto import log_detect, to_grid, to_native  # noqa: E402

DATA = REPO / "beyond_afm" / "data" / "hinode"
OUT = REPO / "out" / "beyond_afm" / "solar_bright_points" / "hinode"
BASE = "https://data.darts.isas.jaxa.jp/pub/hinode/sot/level1"
KM_PER_PX = 0.054 * 725.0  # arcsec/px x km/arcsec at 1 AU
UP = 2


def listing(url):
    html = subprocess.run(["curl", "-s", "-m", "60", url + "/"], capture_output=True, text=True, check=True).stdout
    return sorted(set(re.findall(r"FG[0-9_.]+\.fits", html)))


def cmd_fetch(a):
    from astropy.io import fits
    url = f"{BASE}/{a.day}/FG/H{a.hour:02d}00"
    names = listing(url)
    (DATA / "g").mkdir(parents=True, exist_ok=True)
    (DATA / "ca").mkdir(parents=True, exist_ok=True)
    got = 0
    for i, f in enumerate(names):
        if got >= a.n:
            break
        hdr = subprocess.run(["curl", "-s", "-m", "60", "-r", "0-28799", f"{url}/{f}"], capture_output=True).stdout
        wave = fits.Header.fromstring(hdr.decode("latin1")[:28800].split("END" + " " * 77)[0] + "END" + " " * 77).get("WAVE")
        if wave != "G band 4305":
            continue
        for sub, name in (("g", f), ("ca", names[i + 1] if i + 1 < len(names) else None)):
            if name and not (DATA / sub / name).exists():
                subprocess.run(["curl", "-s", "-m", "300", "-o", str(DATA / sub / name), f"{url}/{name}"], check=True)
        got += 1
    print(f"{got} G-band frames (+ Ca II H) in {DATA}")


def load(sub):
    from astropy.io import fits
    files = sorted((DATA / sub).glob("*.fits"))
    keep = []
    for f in files:
        h = fits.getheader(f)
        if (sub == "g") == (h.get("WAVE") == "G band 4305"):
            keep.append((f.name, fits.getdata(f).astype(np.float32)))
    return keep


def quiet_mask(img, margin=25):
    """Quiet Sun: away from the sunspot (smoothed intensity below 85 % of the median), with a margin."""
    sm = ndimage.gaussian_filter(img, 8)
    ref = np.median(sm)
    if ref < 0.85 * np.percentile(sm, 90):  # sunspot + penumbra fill most of the frame: use the granulation level
        ref = np.percentile(sm, 90)
    spot = sm < 0.85 * ref
    spot = ndimage.binary_dilation(spot, iterations=margin)
    m = ~spot
    m[:16], m[-16:], m[:, :16], m[:, -16:] = False, False, False, False
    return m


def coalign(frames, ref_mask):
    from skimage.registration import phase_cross_correlation
    ref = frames[0]
    shifts = [np.zeros(2)]
    for f in frames[1:]:
        s, *_ = phase_cross_correlation(ref * ref_mask, f * ref_mask, upsample_factor=10)
        shifts.append(s)
    return [ndimage.shift(f, s, order=1, mode="nearest") for f, s in zip(frames, shifts)], np.array(shifts)


def tiled_log(img, sigma, tile=64):
    """LoG with the 'relative to the tile's brightest' rule it won with on synthetic tiles."""
    out = []
    for r in range(0, img.shape[0] - tile + 1, tile):
        for c in range(0, img.shape[1] - tile + 1, tile):
            q = log_detect(img[r:r + tile, c:c + tile], sigma)
            if len(q):
                q[:, 2] /= np.percentile(q[:, 2], 90) + 1e-9
                q[:, 0] += r
                q[:, 1] += c
                out.append(q)
    return np.concatenate(out) if out else np.zeros((0, 3))


def contrast_at(img, pts, r_in=1.5, r_bg=(4, 8)):
    """Mean within r_in minus median of a ring, over the quiet-Sun std."""
    yy, xx = np.mgrid[-9:10, -9:10]
    d = np.hypot(yy, xx)
    inn, ring = d <= r_in, (d >= r_bg[0]) & (d <= r_bg[1])
    out = []
    for y, x in pts:
        y, x = int(round(y)), int(round(x))
        if 9 <= y < img.shape[0] - 9 and 9 <= x < img.shape[1] - 9:
            w = img[y - 9:y + 10, x - 9:x + 10]
            out.append(w[inn].mean() - np.median(w[ring]))
        else:
            out.append(np.nan)
    return np.array(out)


def cmd_run(a):
    global OUT
    OUT = Path(a.out)
    import torch
    sys.path[:0] = [str(REPO / "unet"), str(REPO / "reject")]
    from cascade import load_net, low  # noqa: E402
    from data import prepare  # noqa: E402
    from halo_eval import predict  # noqa: E402
    from predict import hysteresis  # noqa: E402
    import config as C  # noqa: E402
    OUT.mkdir(parents=True, exist_ok=True)
    g = load("g")
    ca = load("ca")
    names = [n for n, _ in g]
    G = [im for _, im in g]
    qm = quiet_mask(G[0])
    G, shifts = coalign(G, qm)
    # Ca II H: the image taken right after each G-band frame, same pointing -> same shift
    cmap = {n: im for n, im in ca}
    cnames = sorted(cmap)
    CA = []
    for n, s in zip(names, shifts):
        nxt = [c for c in cnames if c > n]
        CA.append(ndimage.shift(cmap[nxt[0]], s, order=1, mode="nearest") if nxt else None)
    qm = quiet_mask(G[0]) & quiet_mask(G[-1])
    norm = [1000 * f / np.median(f[qm]) for f in G]  # mean quiet-Sun intensity = 1000, as in synth.py
    net, _ = load_net(a.core, 0)
    if a.clf:
        from cascade import load_clf
        clf, _ = load_clf(a.clf)
    rows, logrows = [], []
    T = len(norm)
    for t in range(1, T - 1):
        X = np.stack([prepare(to_grid(norm[k], UP), 1) for k in (t - 1, t, t + 1)])[None].astype(np.float32)
        with torch.no_grad():
            P = predict(net, X, batch=1)[0]
        if a.clf:  # cascade: regions at seed 0.3, classifier score as the ranking
            from evaluate import unet_points
            d = unet_points(X, P[None], UP, 0.3, clf)
            for y, x, pc, pu in zip(d.y, d.x, d.p_clf, d.p_unet):
                if pc >= a.clf_cut and qm[int(round(y)), int(round(x))]:
                    rows.append(dict(frame=t, y=y, x=x, p=pc, p_unet=pu, diam_km=np.nan))
        lab = hysteresis(P, a.thr, low(a.thr), max(1, C.MIN_AREA_PX // 4))
        ids = np.arange(1, lab.max() + 1)
        if len(ids) and not a.clf:
            com = ndimage.center_of_mass(P * (lab > 0), lab, ids)
            area = ndimage.sum(np.ones_like(P), lab, ids)
            pk = ndimage.maximum(P, lab, ids)
            for (r, c), ar, p in zip(com, area, pk):
                y, x = to_native(r, c, UP)
                if qm[int(round(y)), int(round(x))]:
                    rows.append(dict(frame=t, y=y, x=x, p=p, diam_km=2 * np.sqrt(ar / UP ** 2 / np.pi) * KM_PER_PX))
        q = tiled_log(norm[t], a.log_sigma)
        for y, x, s in q:
            if qm[int(y), int(x)]:
                logrows.append(dict(frame=t, y=y, x=x, score=s))
        print(f"  frame {t}: {sum(r['frame'] == t for r in rows)} U-Net, "
              f"{sum(r['frame'] == t for r in logrows)} LoG candidates", flush=True)
    U = pd.DataFrame(rows)
    L = pd.DataFrame(logrows)
    L_cut = L[L.score >= a.log_cut]
    # equal-count LoG: the top-scoring LoG detections, as many as the U-Net makes, frame by frame
    L_eq = pd.concat([L[L.frame == t].nlargest(int((U.frame == t).sum()), "score") for t in sorted(U.frame.unique())])
    rng = np.random.default_rng(0)
    qy, qx = np.nonzero(qm)
    R = []
    for t in sorted(U.frame.unique()):
        k = rng.integers(0, len(qy), (U.frame == t).sum())
        R.append(pd.DataFrame(dict(frame=t, y=qy[k], x=qx[k])))
    R = pd.concat(R)
    sets = {"U-Net": U, "LoG (synthetic 0.25-fp cut)": L_cut, "LoG (same count as U-Net)": L_eq, "random quiet-Sun points": R}
    summ = []
    for name, d in sets.items():
        d = d.sort_values("frame")
        cg, cc = [], []
        for t, dd in d.groupby("frame"):
            pts = dd[["y", "x"]].values
            cg.append(contrast_at(norm[t], pts))
            if CA[t] is not None:
                ca_n = 1000 * CA[t] / np.median(CA[t][qm])
                cc.append(contrast_at(ca_n, pts))
        cg, cc = np.concatenate(cg), np.concatenate(cc)
        sets[name] = d
        summ.append(dict(set=name, per_frame=len(d) / d.frame.nunique(),
                         g_contrast_med=float(np.nanmedian(cg)), ca_contrast_med=float(np.nanmedian(cc)),
                         ca_bright_frac=float(np.nanmean(cc > a.ca_bright))))
    S = pd.DataFrame(summ)
    # motion: nearest U-Net detection in the next frame within 5 px
    from scipy.spatial import cKDTree
    v = []
    for t in sorted(U.frame.unique())[:-1]:
        A, B = U[U.frame == t][["y", "x"]].values, U[U.frame == t + 1][["y", "x"]].values
        if len(A) and len(B):
            dd, _ = cKDTree(B).query(A)
            v += list(dd[dd <= 5])
    v = np.array(v) * KM_PER_PX / 60.0
    stats = dict(diam_km_mean=float(U.diam_km.mean()), diam_km_sd=float(U.diam_km.std()),
                 speed_km_s_mean=float(v.mean()), speed_km_s_median=float(np.median(v)),
                 frac_found_next_frame=float(len(v) / max(1, (U.frame < U.frame.max()).sum())),
                 coalign_shift_px_max=float(np.abs(shifts).max()), frames=T, quiet_frac=float(qm.mean()))
    S.to_csv(OUT / "summary.csv", index=False)
    pd.Series(stats).to_csv(OUT / "stats.csv")
    for name, d in sets.items():
        d.to_csv(OUT / ("dets_" + re.sub(r"\W+", "_", name).strip("_") + ".csv"), index=False)
    np.savez_compressed(OUT / "frames.npz", g=np.stack(norm), ca=np.stack([c if c is not None else np.zeros_like(norm[0]) for c in CA]),
                        quiet=qm)
    pd.set_option("display.width", 200)
    print(S.round(3).to_string(index=False))
    print(pd.Series(stats).round(3).to_string())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fetch")
    f.add_argument("--day", default="2007/03/01")
    f.add_argument("--hour", type=int, default=10)
    f.add_argument("--n", type=int, default=30)
    r = sp.add_parser("run")
    r.add_argument("--core", default=str(REPO / "out" / "beyond_afm" / "solar_bright_points" / "unet" / "weights.pt"))
    r.add_argument("--out", default=str(OUT), help="output folder (one per model)")
    r.add_argument("--clf", default=None, help="accept/reject classifier: rank and cut by its score")
    r.add_argument("--clf-cut", type=float, default=0.5)
    r.add_argument("--thr", type=float, default=0.5, help="U-Net seed threshold (the repo default)")
    r.add_argument("--log-sigma", type=float, default=1.0)
    r.add_argument("--log-cut", type=float, default=1.44, help="LoG/top cut at 0.25 false per synthetic tile")
    r.add_argument("--ca-bright", type=float, default=50.0, help="Ca II H contrast (quiet mean = 1000) counted as bright")
    a = p.parse_args(argv)
    return {"fetch": cmd_fetch, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
