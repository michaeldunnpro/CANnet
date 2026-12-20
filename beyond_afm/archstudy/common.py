"""Shared pieces of the architecture study: one loader, one proposer, one crop builder and one
scorer for every synthetic domain, so that the detectors differ only in their architecture.

Domains (synthetic shards from beyond_afm/prototype and beyond_afm/colloids):
    dusty_plasma, calcium_sparks, colloids, solar_bright_points
Sets: train (2000 tiles, U-Net), clf_train (3000 tiles, the U-Net's accept/reject classifier),
val (200 tiles, picks nothing but reports), clf_val (300 tiles, the test set of every table).

Everything works on the U-Net's input grid (net grid = native x UP): X = prepare()d frames
t-1, t, t+1, each in units of its own pixel noise. Points are reported in native px.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "prototype"), str(HERE.parent), str(REPO / "unet"), str(REPO / "reject")]
from evaluate import curve, match  # noqa: E402
from proto import to_native  # noqa: E402

OUT = REPO / "out" / "beyond_afm" / "archstudy"

# tile (native px), UP (native -> net), SIGMA (spot sigma, native px), matching radius and edge (native px)
DOMAINS = {
    "dusty_plasma": dict(tile=64, up=2, sigma=1.2),
    "calcium_sparks": dict(tile=128, up=1, sigma=3.4),
    "solar_bright_points": dict(tile=64, up=2, sigma=1.3),
    "colloids": dict(tile=64, up=2, sigma=1.0, edge=6, r_match=1.5),
}
for _d in DOMAINS.values():
    _d.setdefault("r_match", max(1.5, _d["sigma"]))
    _d.setdefault("edge", max(4, int(2 * _d["sigma"])))


def shard_dir(domain, split):
    return REPO / "out" / "beyond_afm" / domain / "synthetic" / split


def out_dir(domain):
    d = OUT / domain
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_set(domain, split, limit=None):
    """-> X (n, 3, G, G) float32 net-grid input, meta list (spots in native px)."""
    from data import prepare
    d = shard_dir(domain, split)
    files = sorted(d.glob("shard_*.npz"))
    meta = [json.loads(line) for line in open(d / "meta.jsonl")]
    X = []
    for f in files:
        for st in np.load(f)["stacks"]:
            X.append(np.stack([prepare(q, 2) for q in st]))
            if limit and len(X) >= limit:
                break
        if limit and len(X) >= limit:
            break
    X = np.stack(X).astype(np.float32)
    return X, meta[:len(X)]


def cached_set(domain, split):
    """load_set, cached as one .npy per split (loading 3000 tiles from the shards takes minutes)."""
    c = out_dir(domain) / f"X_{split}.npy"
    m = out_dir(domain) / f"meta_{split}.json"
    if c.exists() and m.exists():
        return np.load(c, mmap_mode="r"), json.load(open(m))
    X, meta = load_set(domain, split)
    np.save(c, X)
    json.dump(meta, open(m, "w"))
    return np.load(c, mmap_mode="r"), meta


# ---------------------------------------------------------------- proposals (classical marking)

def log_response(img, s):
    """Scale-normalised LoG (bright blobs positive)."""
    return -ndimage.gaussian_laplace(np.asarray(img, np.float32), s) * s ** 2


def peaks(r, s, floor=0.0, w=None):
    """Local maxima of r above floor in a w x w window (default ~2 sigma half-width)."""
    w = w or int(2 * s) * 2 + 1
    pk = (r == ndimage.maximum_filter(r, w)) & (r > floor)
    y, x = np.nonzero(pk)
    return np.c_[y, x, r[y, x]]


def subpixel(r, y, x):
    """Quadratic (parabola) refinement of integer maxima of r; -> float y, x."""
    H, W = r.shape
    y0, x0 = np.clip(y, 1, H - 2).astype(int), np.clip(x, 1, W - 2).astype(int)
    c = r[y0, x0]
    dy = (r[y0 + 1, x0] - r[y0 - 1, x0]) / (2 * (2 * c - r[y0 + 1, x0] - r[y0 - 1, x0]) + 1e-9)
    dx = (r[y0, x0 + 1] - r[y0, x0 - 1]) / (2 * (2 * c - r[y0, x0 + 1] - r[y0, x0 - 1]) + 1e-9)
    return y0 + np.clip(dy, -0.5, 0.5), x0 + np.clip(dx, -0.5, 0.5)


def proposal_maps(domain, x):
    """The image(s) a classical detector marks on, net grid. Sparks: also the rise t - (t-1),
    because static bright structures (mitochondria, nucleus) dominate the raw frame."""
    maps = [x[1]]
    if domain == "calcium_sparks":
        maps.append(x[1] - x[0])
    return maps


def propose(domain, x, top=None, scale=1.0, w=None):
    """LoG maxima of the proposal maps at sigma = SIGMA * UP * scale (net px). Union of the maps,
    duplicates within 2 sigma merged (keep the stronger). -> (N, 3) y, x (net px, sub-pixel), score."""
    D = DOMAINS[domain]
    s = D["sigma"] * D["up"] * scale
    out = []
    for m in proposal_maps(domain, x):
        r = log_response(m, s)
        q = peaks(r, s, w=w)
        if len(q):
            yy, xx = subpixel(r, q[:, 0], q[:, 1])
            out.append(np.c_[yy, xx, q[:, 2]])
    if not out:
        return np.zeros((0, 3))
    q = np.concatenate(out)
    q = q[np.argsort(-q[:, 2])]
    if len(out) > 1:  # greedy merge
        keep = []
        for i, (y, xx, _) in enumerate(q):
            if all((y - q[j, 0]) ** 2 + (xx - q[j, 1]) ** 2 > (2 * s) ** 2 for j in keep):
                keep.append(i)
        q = q[keep]
    return q[:top] if top else q


def crops_at(x, pts, half, odd=False):
    """(C, G, G) image, (N, >=2) net-px points -> (N, C, n, n) crops, n = 2*half (+1 with odd: the
    point's pixel is then the exact centre, so rotations and flips keep it there)."""
    n = 2 * half + int(odd)
    if not len(pts):
        return np.zeros((0, x.shape[0], n, n), np.float32)
    xp = np.pad(x, ((0, 0), (half, half + 1), (half, half + 1)), mode="reflect")
    yi, xi = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    yi, xi = np.clip(yi, 0, x.shape[1] - 1), np.clip(xi, 0, x.shape[2] - 1)
    return np.stack([xp[:, y:y + n, c:c + n] for y, c in zip(yi, xi)]).astype(np.float32)


def label_points(domain, pts_native, spots):
    """1 = the nearest proposal of a true spot within r_match, -1 = a further proposal within r_match
    of a true spot (a duplicate: left out of training), 0 = no true spot near.
    Also the offset (true - proposed, native px) of the positives."""
    D = DOMAINS[domain]
    lab = np.zeros(len(pts_native), np.int8)
    off = np.zeros((len(pts_native), 2), np.float32)
    if not len(pts_native) or not spots:
        return lab, off
    g = np.array([(s["y"], s["x"]) for s in spots])
    d = np.hypot(pts_native[:, None, 0] - g[None, :, 0], pts_native[:, None, 1] - g[None, :, 1])
    near = d <= D["r_match"]
    lab[near.any(1)] = -1
    for j in range(len(g)):
        c = np.nonzero(near[:, j])[0]
        if len(c):
            i = c[np.argmin(d[c, j])]
            lab[i] = 1
            off[i] = g[j] - pts_native[i, :2]
    return lab, off


def score_points(domain, det, meta, col, cuts=None):
    """det: DataFrame frame, y, x (native), col. -> curve rows (recall vs false per tile)."""
    D = DOMAINS[domain]
    rows, gts = match(det, meta, col, D["tile"], D["edge"], D["r_match"])
    if cuts is None:
        # 200 even quantiles, plus a log-spaced grid over the top 5%: a detector that reports ~1000
        # peaks per tile has all its real spots in the top 1%, where even steps of 0.5% are too coarse
        q = np.r_[np.linspace(0, 0.999, 200), 1 - np.geomspace(0.05, 0.5 / max(len(det), 1), 150)]
        cuts = np.unique(np.quantile(det[col], np.clip(q, 0, 1))) if len(det) else [0]
    return curve(rows, gts, len(meta), cuts)


def best_at(curves, fps=(1.0, 0.5, 0.25, 0.1)):
    """Best recall (and its faint recall and localisation error) of a curve within each false budget."""
    g = pd.DataFrame(curves)
    row = {}
    for fp in fps:
        ok = g[g.false_per_img <= fp].sort_values("recall")
        row[f"recall@{fp}"] = ok.recall.iloc[-1] if len(ok) else 0.0
        row[f"faint@{fp}"] = ok["recall_depth_4-8"].iloc[-1] if len(ok) else 0.0
        row[f"loc@{fp}"] = ok.loc_err_px.iloc[-1] if len(ok) else np.nan
    return row


def native_pts(domain, q):
    """Net grid -> native px. colloids/ upsampled with ndimage.zoom without grid_mode (corners
    aligned), the prototypes with grid_mode (pixel centres aligned)."""
    D = DOMAINS[domain]
    if domain == "colloids":
        f = (D["tile"] - 1) / (D["tile"] * D["up"] - 1)
        return np.c_[q[:, 0] * f, q[:, 1] * f]
    y, x = to_native(q[:, 0], q[:, 1], D["up"])
    return np.c_[y, x]
