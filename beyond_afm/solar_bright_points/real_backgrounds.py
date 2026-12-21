"""Bright-point training data from REAL Hinode G-band frames: real bright points are removed
from the frames, synthetic ones are pasted into the intergranular lanes, as synthetic/ does
for the AFM spots (real backgrounds, pasted spots).

    python beyond_afm/solar_bright_points/real_backgrounds.py fetch            # all four sets below
    python beyond_afm/solar_bright_points/real_backgrounds.py build            # shards for every role
    python beyond_afm/prototype/run_domain.py solar_real --steps train,clf     # (domain module: solar_real)

Every role uses a different day and region, so no granule, lane or real bright point is shared:

| role | Hinode observation | used for |
|---|---|---|
| train | 2007-09-10 12 UT, disc centre quiet Sun | U-Net training tiles |
| clf | 2007-09-10 13 UT, the next hour (granules live ~10 min, so all new) | classifier candidates (U-Net never saw it) |
| val | 2007-12-05 17 UT, quiet Sun 270 arcsec from centre | U-Net checkpoint choice, classifier report |
| test | 2007-03-01 10 UT, quiet Sun around NOAA 10944 | final scores only (pasted points + Ca II H check) |

Removing real bright points: a pixel group is a bright point if it is compact and bright in G band
(white top-hat, radius 3 px, > G_TOPHAT, at most MAX_AREA px) AND bright in the Ca II H image taken seconds later
(> CA_BRIGHT above its surroundings). Those are replaced by the grey opening of the frame (the lane
level around them). Compact G-band features with an intermediate Ca II H signal are uncertain:
they are kept in the image but marked "ignore" (no loss there). Compact G-band features that are
dark in Ca II H (granule fragments, bright rims) stay as negatives.

Triplets: frames t - k, t, t + k with k chosen so the spacing is ~60 s, the cadence of the test hour.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "prototype"), str(HERE.parent), str(HERE)]
from proto import render_labels, to_grid  # noqa: E402
from real_hinode import BASE, quiet_mask  # noqa: E402

DATA = REPO / "beyond_afm" / "data" / "hinode_sets"
OUT = REPO / "out" / "beyond_afm" / "solar_real" / "synthetic"
SETS = {
    "train": ("2007/09/10", 12, 24),
    "clf": ("2007/09/10", 13, 24),  # an hour after "train": new granules (they live ~10 min)
    "val": ("2007/12/05", 17, 16),
    "test": ("2007/03/01", 10, 30),
    # NOAA 10944 two days before the test hour (same observing program: G band + Fe I 6302 V);
    # used only by magnetic_sets.py / magnetic_rescore.py as an extra training hour
    "plage": ("2007/02/27", 13, 30),
    # second test hour: NOAA 10944 again, one day after "test" (scored only, real_benchmark.py --role test2)
    "test2": ("2007/03/02", 8, 30),
    # third test hour: a DIFFERENT sunspot region (NOAA 10923, ~34 deg west), scored only
    "nov16": ("2006/11/16", 20, 30),
    # more quiet-Sun training hours (round 6): the training day one hour earlier, and another quiet day
    # (2007-01-04, 390 arcsec from disc centre, Fe I 6302 V); G band only (--no-ca)
    "train11": ("2007/09/10", 11, 24),
    "quiet2": ("2007/01/04", 5, 30),
    # round 7: a third quiet region, never used in training (2007-01-01, 480 arcsec west, Fe I 6302 V at 0.079)
    "quiet3": ("2007/01/01", 5, 20),
}
from more_hours import registry as _more  # noqa: E402  (round 8: extra hours, cropped on download)
SETS.update({r: (c["day"], c["hour"], c["n"]) for r, c in _more().items()})
TILE, UP = 64, 2
G_TOPHAT = 60.0     # quiet-Sun mean = 1000
CA_BRIGHT = 100.0   # Ca II H, quiet-Sun mean = 1000, above the median of a 15 px box
CA_UNSURE = 50.0
MAX_AREA = 80       # px; bigger compact-bright groups are uncertain (ignored), not removed
DT_TARGET = 60.0    # s between the three frames


def _ls(url):
    html = subprocess.run(["curl", "-s", "-m", "60", url + "/"], capture_output=True, text=True).stdout
    return sorted(set(re.findall(r"FG[0-9_.]+\.fits", html)))


def _hdr(url):
    from astropy.io import fits
    b = subprocess.run(["curl", "-s", "-m", "60", "-r", "0-28799", url], capture_output=True).stdout.decode("latin1")
    return fits.Header.fromstring(b[:28800].split("END" + " " * 77)[0] + "END" + " " * 77)


def tsec(name):
    m = re.match(r"FG\d{8}_(\d\d)(\d\d)(\d\d\.\d)", name)
    return 3600 * int(m[1]) + 60 * int(m[2]) + float(m[3])


def cmd_fetch(a):
    for role, (day, hour, n) in SETS.items():
        if a.only and role not in a.only:
            continue
        url = f"{BASE}/{day}/FG/H{hour:02d}00"
        d = DATA / role
        (d / "g").mkdir(parents=True, exist_ok=True)
        (d / "ca").mkdir(parents=True, exist_ok=True)
        names = _ls(url)
        info = {}
        for f in names:
            h = _hdr(f"{url}/{f}")
            info[f] = (h.get("WAVE"), h.get("NAXIS1"), round(float(h.get("CDELT1", 0)), 4))
            gs = [k for k, v in info.items() if v[0] == "G band 4305" and v[2] == 0.0537]
            if len(gs) >= n:
                break
        gs = [k for k, v in info.items() if v[0] == "G band 4305" and v[2] == 0.0537][:n]
        cas = [k for k, v in info.items() if v[0] == "Ca II H line" and v[2] == 0.0537]
        if not cas:  # read on until Ca II H frames show up after the last G band frame
            for f in names[len(info):len(info) + 6]:
                h = _hdr(f"{url}/{f}")
                if h.get("WAVE") == "Ca II H line":
                    cas.append(f)
        if a.no_ca:
            cas = []
        for f in gs:
            ca = min(cas, key=lambda c: abs(tsec(c) - tsec(f))) if cas else None
            for sub, name in (("g", f), ("ca", ca)):
                if name and not (d / sub / name).exists():
                    subprocess.run(["curl", "-s", "-m", "300", "-o", str(d / sub / name), f"{url}/{name}"], check=True)
        dts = np.diff([tsec(f) for f in gs])
        print(f"{role}: {len(gs)} G-band frames from {day} {hour:02d} UT, cadence {np.median(dts):.0f} s, "
              f"{len(set(cas))} Ca II H available", flush=True)


def load_set(role, with_shifts=False):
    from astropy.io import fits
    from skimage.registration import phase_cross_correlation
    d = DATA / role
    gs = sorted((d / "g").glob("*.fits"))
    cas = sorted((d / "ca").glob("*.fits"))
    G = [fits.getdata(f).astype(np.float32) for f in gs]
    qm = quiet_mask(G[0])
    sh = [np.zeros(2)] + [phase_cross_correlation(G[0] * qm, g * qm, upsample_factor=10)[0] for g in G[1:]]
    G = [ndimage.shift(g, s, order=1, mode="nearest") for g, s in zip(G, sh)]
    CA = []
    for f, s in zip(gs, sh):
        if not cas:
            CA.append(None)
            continue
        c = min(cas, key=lambda c: abs(tsec(c.name) - tsec(f.name)))
        c_img = fits.getdata(c).astype(np.float32)
        CA.append(ndimage.shift(c_img, s, order=1, mode="nearest") if c_img.shape == G[0].shape else None)
    qm = quiet_mask(G[0]) & quiet_mask(G[-1])
    G = [1000 * g / np.median(g[qm]) for g in G]
    CA = [None if c is None else 1000 * c / np.median(c[qm]) for c in CA]
    times = np.array([tsec(f.name) for f in gs])
    if with_shifts:
        return G, CA, qm, times, np.array(sh)
    return G, CA, qm, times


def clean(g, ca):
    """-> (frame with Ca-confirmed bright points removed, ignore mask, number removed)."""
    fp = ndimage.generate_binary_structure(2, 1)
    disk = np.hypot(*np.mgrid[-3:4, -3:4]) <= 3
    opened = ndimage.grey_opening(g, footprint=disk)
    th = g - opened
    comp, n = ndimage.label(th > G_TOPHAT, structure=fp)
    if n == 0 or ca is None:
        return g, np.zeros(g.shape, bool), 0
    ca_c = ca - ndimage.median_filter(ca, 15)
    ca_peak = ndimage.maximum(ndimage.grey_dilation(ca_c, size=3), comp, np.arange(1, n + 1))
    area = ndimage.sum(np.ones_like(g), comp, np.arange(1, n + 1))
    bp = np.zeros(n + 1, bool)
    bp[1:] = (ca_peak > CA_BRIGHT) & (area <= MAX_AREA)
    unsure = np.zeros(n + 1, bool)
    unsure[1:] = ((ca_peak > CA_UNSURE) | (area > MAX_AREA)) & ~bp[1:]
    m_bp = ndimage.binary_dilation(bp[comp], iterations=2)
    out = np.where(m_bp, np.minimum(g, ndimage.gaussian_filter(opened, 0.7)), g)
    ignore = ndimage.binary_dilation(unsure[comp], iterations=2)
    return out.astype(np.float32), ignore, int(bp.sum())


def noise_of(img):
    r = img - ndimage.gaussian_filter(img, 1.0)
    return float(1.4826 * np.median(np.abs(r - np.median(r))))


def make_tiles(role, n, seed, out, shard=250):
    rng = np.random.default_rng(seed)
    G, CA, qm, times = load_set(role)
    dt = np.median(np.diff(times))
    k = max(1, int(round(DT_TARGET / dt)))
    C = [clean(g, c) for g, c in zip(G, CA)]
    removed = sum(c[2] for c in C)
    lane_src = [ndimage.gaussian_filter(g, 1.0) < ndimage.gaussian_filter(g, 6.0) - 30 for g in G]
    centres = list(range(k, len(G) - k))
    noise = np.median([noise_of(g) for g in G])
    H, W = G[0].shape
    okt = ndimage.minimum_filter(qm.astype(np.uint8), size=TILE + 2) > 0  # tile fully quiet when centred here
    cy, cx = np.nonzero(okt[TILE // 2:H - TILE // 2, TILE // 2:W - TILE // 2])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rep = np.ones((2, 2), np.float32)
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32)
    step = 1.5 * dt * k / (KM := 0.054 * 725.0) / np.sqrt(2)  # px per axis, 1.5 km/s
    meta_f = open(out / "meta.jsonl", "w")
    for s0 in range(0, n, shard):
        imgs, labs, stacks, raws, igns = [], [], [], [], []
        for _ in range(s0, min(n, s0 + shard)):
            t = centres[rng.integers(len(centres))]
            j = rng.integers(len(cy))
            r0, c0 = cy[j], cx[j]
            sl = (slice(r0, r0 + TILE), slice(c0, c0 + TILE))
            fr = [C[q][0][sl].copy() for q in (t - k, t, t + k)]
            ign = C[t][1][sl].copy()
            lane = lane_src[t][sl] & ~ign
            spots = []
            ly, lx = np.nonzero(lane)
            for _ in range(rng.poisson(rng.uniform(1, 6)) if len(ly) else 0):
                q = rng.integers(len(ly))
                y, x = ly[q] + rng.uniform(-0.5, 0.5), lx[q] + rng.uniform(-0.5, 0.5)
                sg = rng.uniform(1.1, 2.0)
                e = rng.uniform(1.0, 1.4)
                th = rng.uniform(0, np.pi)
                amp = rng.uniform(80, 500)  # quiet-Sun mean = 1000
                spots.append(dict(y=y, x=x, sy=sg * e, sx=sg / e, th=th, amp=amp))
                for i, tt in enumerate((-1, 0, 1)):
                    dy, dx = rng.normal(0, step, 2) if tt else (0.0, 0.0)
                    a = amp * (rng.uniform(0.7, 1.2) if tt else 1.0)
                    c, s_ = np.cos(th), np.sin(th)
                    u = (yy - y - dy) * c + (xx - x - dx) * s_
                    v = -(yy - y - dy) * s_ + (xx - x - dx) * c
                    fr[i] += a * np.exp(-0.5 * ((u / (sg * e)) ** 2 + (v / (sg / e)) ** 2))
            fr = [f + rng.normal(0, 0.3 * noise, f.shape).astype(np.float32) for f in fr]  # a little fresh noise
            if rng.random() < 0.5:  # flips / transposes, the same for the three frames, labels and mask
                fr, ign = [f[:, ::-1] for f in fr], ign[:, ::-1]
                spots = [dict(sp, x=TILE - 1 - sp["x"], th=np.pi - sp["th"]) for sp in spots]
            lab, kept = render_labels(spots, TILE, UP)
            st = np.stack([np.kron(to_grid(f, UP), rep) for f in fr]).astype(np.float32)
            stacks.append(st)
            imgs.append(st[1])
            labs.append(np.kron(lab, np.ones((2, 2), np.int16)))
            igns.append(np.kron(to_grid(ign.astype(np.float32), UP) > 0.5, np.ones((2, 2), bool)))
            raws.append(fr[1])
            meta_f.write(json.dumps(dict(noise=noise, spots=[dict(label=int(q), depth=float(sp["amp"] / noise),
                                                                     y=float(sp["y"]), x=float(sp["x"])) for q, sp in kept])) + "\n")
        np.savez_compressed(out / f"shard_{s0 // shard:03d}.npz", images=np.stack(imgs), labels=np.stack(labs),
                            stacks=np.stack(stacks), ignore=np.stack(igns), base_raw=np.stack(raws))
    meta_f.close()
    print(f"{role}: {n} tiles -> {out} (frames {len(G)}, cadence {dt:.0f} s, stride {k}, "
          f"{removed} real bright points removed, noise {noise:.1f})", flush=True)


def cmd_build(a):
    plan = {"train": ("train", 2000, 0), "val": ("val", 200, 1), "clf_train": ("clf", 3000, 2),
            "clf_val": ("val", 300, 3), "test": ("test", 300, 4)}
    for name, (role, n, seed) in plan.items():
        if a.only and name not in a.only:
            continue
        make_tiles(role, n, 500 + seed, OUT / name)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fetch")
    f.add_argument("--only", nargs="*")
    f.add_argument("--no-ca", action="store_true", help="G band only (saves disk; Ca II H is not used by the magnetogram work)")
    b = sp.add_parser("build")
    b.add_argument("--only", nargs="*")
    a = p.parse_args(argv)
    return {"fetch": cmd_fetch, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
