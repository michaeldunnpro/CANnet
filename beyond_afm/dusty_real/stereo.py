"""Real dusty plasma: four-camera stereoscopic images of a 3D dust cloud under weightlessness (Melzer,
Knapek, Maier, Mohr, Schuett; University of Greifswald; DLR parabolic flights; Zenodo records
15294730 = May 2023 flight, Phys. Rev. E 111, 045214 (2025), and 15672864 = September 2024 flight;
CC BY 4.0). 50 frames at 200 fps from 4 synchronised cameras (2056 x 1504 px, 2 x 2 binned), with
each camera's pinhole calibration (intrinsics, distortion, extrinsics).

No particle is labelled, but the cameras are an independent physical check, like the magnetograms
for solar bright points: a real particle seen by camera 1 at (u, v) lies somewhere on that pixel's
line of sight, and at one depth along it the other three cameras must each see a particle where the
point projects. Noise, hot pixels and ghosts do not have such partners. So a detection in camera 1
is "stereo-confirmed" if at some depth all three other cameras have a candidate within eps px.
Chance level = the same test for the detections shifted by a fixed offset in the image.

    python beyond_afm/dusty_real/stereo.py check  --set may2023     # calibration + depth range
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "beyond_afm" / "data" / "dusty_real"  # fetch_data.py
SETS = {"may2023": DATA / "d1" / "zenodo", "sep2024": DATA / "d2" / "zenodo"}
CAMS = (1, 2, 3, 4)
ROWS = {"may2023": (251, 1251), "sep2024": (0, 1000)}  # image rows with data


def frame_ids(s):
    return sorted(int(p.stem.split("_")[1]) for p in (SETS[s] / "cam1").glob("image_*.png"))


def load(s, cam, f):
    from PIL import Image
    return np.asarray(Image.open(SETS[s] / f"cam{cam}" / f"image_{f:05d}.png"), np.float32)


def calib(s):
    """-> {cam: dict(K=(g1, g2, u0, v0), dist=(k1, k2, p1, p2), R, t)} (Bouguet / Zhang pinhole model)."""
    ii = pd.read_excel(SETS[s] / "intrinsics.xls", header=None).dropna().set_index(0)
    ee = pd.read_excel(SETS[s] / "extrinsics.xls", header=None).dropna()
    out = {}
    for c in CAMS:
        col = ii[c].iloc[1:].astype(float)
        if col["gamma1"] > 1e6:  # sep2024 camera 4: 26309157 in the file, a lost decimal point (26309.157)
            col["gamma1"] /= 1000
        H = ee[ee[0] == f"Camera {c}"].iloc[:, 1:].to_numpy(float)
        out[c] = dict(K=(col["gamma1"], col["gamma2"], col["u0"], col["v0"]),
                      dist=(col["k1"], col["k2"], col["p1"], col["p2"]), R=H[:3, :3], t=H[:3, 3])
    return out


def distort(x, y, d):
    k1, k2, p1, p2 = d
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2
    return x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y


def project(cal, X, shift=0.0):
    """World points (..., 3) -> pixel (u = column, v = row), with the pixel-origin shift and the
    camera's self-calibration correction (an affine map of the image, see cmd_selfcal) if it has one."""
    Xc = X @ cal["R"].T + cal["t"]
    x, y = Xc[..., 0] / Xc[..., 2], Xc[..., 1] / Xc[..., 2]
    xd, yd = distort(x, y, cal["dist"])
    g1, g2, u0, v0 = cal["K"]
    u, v = g1 * xd + u0 + shift, g2 * yd + v0 + shift
    if "corr" in cal:  # row and column residual = a + b u/1000 + c v/1000
        cr, cc = np.asarray(cal["corr"]["row"]), np.asarray(cal["corr"]["col"])
        du = cc[0] + cc[1] * u / 1000 + cc[2] * v / 1000
        dv = cr[0] + cr[1] * u / 1000 + cr[2] * v / 1000
        u, v = u + du, v + dv
    return u, v


def rays(cal, u, v, shift=0.0):
    """Pixels -> camera centre (3,) and unit world directions (n, 3) (iterative undistortion)."""
    g1, g2, u0, v0 = cal["K"]
    xd, yd = (u - shift - u0) / g1, (v - shift - v0) / g2
    x, y = xd.copy(), yd.copy()
    for _ in range(20):
        ex, ey = distort(x, y, cal["dist"])
        x, y = x + (xd - ex), y + (yd - ey)
    d = np.c_[x, y, np.ones_like(x)] @ cal["R"]  # R^T applied to row vectors
    C = -cal["R"].T @ cal["t"]
    return C, d / np.linalg.norm(d, axis=1, keepdims=True)


def candidates(img, s=1.0, floor=3.0):
    """Generous native-px marks for the evidence in the other views: maxima (3 x 3) of the
    scale-normalised LoG at sigma s, above floor x its robust noise. -> (n, 3) row, col, response."""
    r = -ndimage.gaussian_laplace(img, s) * s * s
    noise = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
    pk = (r == ndimage.maximum_filter(r, 3)) & (r > floor * noise)
    yy, xx = np.nonzero(pk)
    # sub-pixel: 1D parabola in each axis
    def sub(a, b, c):
        den = a - 2 * b + c
        return np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / den, 0.0)
    H, W = r.shape
    ym, yp = np.clip(yy - 1, 0, H - 1), np.clip(yy + 1, 0, H - 1)
    xm, xp = np.clip(xx - 1, 0, W - 1), np.clip(xx + 1, 0, W - 1)
    dy = np.clip(sub(r[ym, xx], r[yy, xx], r[yp, xx]), -0.5, 0.5)
    dx = np.clip(sub(r[yy, xm], r[yy, xx], r[yy, xp]), -0.5, 0.5)
    return np.c_[yy + dy, xx + dx, r[yy, xx] / noise]


def support(cal, ref, pts, others, depth, eps=1.5, shift=0.0, step=0.02, chunk=2000):
    """For each point (row, col) of camera `ref`: the most views among `others` (dict cam -> KD-tree of
    (row, col)) that have a candidate within eps px at one common depth along its line of sight, and
    that depth. depth = (lo, hi): range of the camera-ref z coordinate (mm) to scan, in `step` mm."""
    zs = np.arange(depth[0], depth[1] + step / 2, step)
    best = np.zeros(len(pts), np.int8)
    bestz = np.full(len(pts), np.nan)
    C, d = rays(cal[ref], pts[:, 1], pts[:, 0], shift)
    # depth along the ray -> camera z: z_cam = (R (C + lam d) + t)_z = lam (R d)_z  (C is the centre)
    dz = d @ cal[ref]["R"][2]
    for i in range(0, len(pts), chunk):
        lam = zs[None, :] / dz[i:i + chunk, None]          # (n, nz)
        X = C + lam[..., None] * d[i:i + chunk, None, :]    # (n, nz, 3)
        cnt = 0
        for c, tree in others.items():
            u, v = project(cal[c], X, shift)
            dist, _ = tree.query(np.c_[v.ravel(), u.ravel()], distance_upper_bound=eps)
            cnt = cnt + np.isfinite(dist).reshape(u.shape)
        j = cnt.argmax(1)
        best[i:i + chunk] = cnt[np.arange(len(j)), j]
        bestz[i:i + chunk] = zs[j]
    return best, bestz


def cmd_check(a):
    """Calibration sanity check: bright marks of camera 1, scanned over a wide depth range; the depth
    histogram of 4-view matches shows where the cloud is, and the pixel-origin shift (0 or -1) with
    the most matches is the right convention. Chance: the same marks moved 23 px right, 17 px down."""
    cal = calib(a.set)
    f = frame_ids(a.set)[a.frame]
    cands = {c: candidates(load(a.set, c, f)) for c in CAMS}
    for c in CAMS:
        print(f"camera {c}: {len(cands[c])} candidates", flush=True)
    p = cands[1]
    bright = p[np.argsort(-p[:, 2])[:a.n]]
    for shift in (0.0, -1.0):
        others = {c: cKDTree(cands[c][:, :2]) for c in CAMS[1:]}
        b, z = support(cal, 1, bright, others, (a.zlo, a.zhi), a.eps, shift, step=0.05)
        rnd = bright.copy()
        rnd[:, 0] += 17
        rnd[:, 1] += 23
        br, _ = support(cal, 1, rnd, others, (a.zlo, a.zhi), a.eps, shift, step=0.05)
        print(f"shift {shift:+.0f}: views confirmed (of 3) for the {len(bright)} brightest camera-1 marks: "
              f"{np.bincount(b, minlength=4).tolist()}; shifted marks (chance): {np.bincount(br, minlength=4).tolist()}")
        zz = z[b == 3]
        if len(zz):
            print(f"   depth (camera-1 z, mm) of 3-view matches: percentiles 1/10/50/90/99 "
                  f"{np.percentile(zz, [1, 10, 50, 90, 99]).round(2).tolist()}")


OUT = REPO / "out" / "beyond_afm" / "dusty_real"


def calib_corrected(s, ref=1):
    """calib() plus the saved self-calibration of the other cameras for reference camera ref."""
    import json
    cal = calib(s)
    f = OUT / f"selfcal_{s}_ref{ref}.json"
    if f.exists():
        for c, corr in json.load(open(f)).items():
            if c == "depth":
                cal["depth"] = tuple(corr)
            else:
                cal[int(c)]["corr"] = corr
    return cal


def match_world(cal, ref, pts, z, trees):
    """3D points of camera-ref marks at their matched depth, and per other camera the nearest
    candidate's residual (row, col) and index."""
    C, d = rays(cal[ref], pts[:, 1], pts[:, 0])
    X = C + (z / (d @ cal[ref]["R"][2]))[:, None] * d
    out = {}
    for c, (tree, P) in trees.items():
        u, v = project(cal[c], X)
        dist, j = tree.query(np.c_[v, u])
        out[c] = (P[j, :2] - np.c_[v, u], dist, np.c_[u, v])
    return X, out


def cmd_selfcal(a):
    """Volume self-calibration (as in tomographic PIV, Wieneke 2008, Exp. Fluids 45:549): the flight
    images disagree with the ground calibration by ~2 px with smooth trends, so fit, per other camera,
    an affine correction of its image (row and column residual = a + b u + c v) on bright particles
    that 3 views confirm, tightening eps 2.5 -> 1.5 -> 1.0 px. Fitted on frame 0 only."""
    import json
    cal = calib(a.set)
    ref, others = a.ref, [c for c in CAMS if c != a.ref]
    f = frame_ids(a.set)[0]
    C = {c: candidates(load(a.set, c, f)) for c in CAMS}
    top = {c: C[c][np.argsort(-C[c][:, 2])[:6000]] for c in CAMS}
    trees = {c: (cKDTree(top[c][:, :2]), top[c]) for c in others}
    br = top[ref][:2000]
    for eps in (2.5, 1.5, 1.0):
        b, z = support(cal, ref, br, {c: t for c, (t, _) in trees.items()}, (a.zlo, a.zhi), eps, step=0.01)
        ok = b == 3
        X, res = match_world(cal, ref, br[ok], z[ok], trees)
        msg = []
        for c in others:
            r, dist, (u, v) = res[c][0], res[c][1], res[c][2].T
            good = dist < eps
            A = np.c_[np.ones(good.sum()), u[good] / 1000, v[good] / 1000]
            old = cal[c].get("corr", dict(row=[0, 0, 0], col=[0, 0, 0]))
            cal[c]["corr"] = {k: (np.asarray(old[k]) + np.linalg.lstsq(A, r[good, i], rcond=None)[0]).tolist()
                              for i, k in enumerate(("row", "col"))}
            msg.append(f"cam {c} median dist {np.median(dist):.2f}")
        print(f"eps {eps}: {ok.sum()} of {len(br)} bright marks 3-view confirmed; " + ", ".join(msg), flush=True)
    b, z = support(cal, ref, br, {c: t for c, (t, _) in trees.items()}, (a.zlo, a.zhi), 1.0, step=0.01)
    X, res = match_world(cal, ref, br[b == 3], z[b == 3], trees)
    print(f"after: {np.sum(b == 3)} of {len(br)} confirmed at eps 1.0; median residual " +
          ", ".join(f"cam {c} {np.median(res[c][1]):.2f} px" for c in others))
    print("depth percentiles 1/5/50/95/99:", np.percentile(z[b == 3], [1, 5, 50, 95, 99]).round(2).tolist())
    OUT.mkdir(parents=True, exist_ok=True)
    zz = z[b == 3]
    out = {c: cal[c]["corr"] for c in others}
    out["depth"] = [float(np.percentile(zz, 1) - 0.5), float(np.percentile(zz, 99) + 0.5)]
    json.dump(out, open(OUT / f"selfcal_{a.set}_ref{ref}.json", "w"), indent=1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["check", "selfcal"])
    p.add_argument("--ref", type=int, default=1)
    p.add_argument("--set", default="may2023", choices=list(SETS))
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--eps", type=float, default=1.5)
    p.add_argument("--zlo", type=float, default=318.0)
    p.add_argument("--zhi", type=float, default=328.0)
    a = p.parse_args(argv)
    {"check": cmd_check, "selfcal": cmd_selfcal}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
