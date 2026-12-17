"""The "true" area of each defect, from the U-Net's regions alone, at any zoom.

Every length here is a multiple of the session's length scale L (session.scale_length:
the median diameter of the confident U-Net detections, 8.5 nm on the 86 nm scans and
4.0 nm on the 10 nm zooms), so the same rules apply at any pixel size. The factors
reproduce the earlier fixed nm values on the 86 nm scans.

For each defect, a square grid of half-width WIN x L is centred on its fitted sample
position, with the frame's own pixel size. Each frame's U-Net probability and current
are sampled onto that grid at the frame's drift (frame position = sample position +
drift). A frame "sees" a defect when one of its U-Net spots lies within GATE x L of the
defect after drift correction (drift.relabel). Then, per dataset and bias:

    visible region at bias V = region where the U-Net probability, averaged over the
    frames at V that see the defect, is >= 0.5 (the net is trained on half-max cores,
    so this is its estimate of the half-max border); of several regions, the one that
    overlaps those frames' own spot regions most.

A region more than OUTLIER times the median size of the defect's regions (e.g. a
28 nm blob the net finds at 0 V, where there is no contrast) is reported but not used.

Each bias shows only part of the defect. Stacking the visible regions gives

    m(x) = fraction of the visible biases whose region contains x, among those whose
           frames imaged x (so a defect cut by the frame edge is not penalised)

and the areas reported:

    core       m >= 0.5
    true area  m >= 0.25  (default overlay)
    union      m > 0
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
if str(HERE.parent / "unet") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "unet"))
import config as C  # noqa: E402  (unet/config.py: thresholds)
import predict as P  # noqa: E402  (unet/predict.py: hysteresis)

# Lengths as multiples of the length scale L (value in nm at L = 8.5 nm, the 86 nm scans)
GATE = 0.7  # a spot belongs to a defect within this distance (6 nm)
SHIFT_SPAN, SHIFT_STEP = 1.75, 0.03  # search for the shift between datasets (+-15 nm, 0.26 nm steps)
CV_HUBER = 0.12  # scale of the drift cross-validation loss (1 nm)
WIN = 1.75  # half-width of the grid around each defect (15 nm)
BG_MARGIN = 0.25  # background excludes U-Net regions, halos and true areas grown by this (2.1 nm)
ROW = 1.2  # defects are lettered top to bottom in rows of this height (10 nm), then left to right
MEMB_TRUE, MEMB_CORE = 0.25, 0.5
MIN_COVER = 0.25  # membership only where at least this fraction of the visible biases imaged x
REGION_P = C.THRESHOLD  # border of a defect's region: averaged U-Net probability >= 0.5
OUTLIER = 2.0  # regions larger than this times the defect's median region diameter are not used


class Grid:
    """Square grid of half-width `half_nm` centred exactly on a defect's sample position."""

    def __init__(self, centre_nm, half_nm, dx):
        self.dx = dx
        self.hw = int(np.ceil(half_nm / dx))
        j = np.arange(-self.hw, self.hw + 1) * dx
        self.off_x, self.off_y = np.meshgrid(j, j)  # nm from the defect centre (rows = y)
        self.rad = np.hypot(self.off_x, self.off_y)
        self.centre = np.asarray(centre_nm, float)

    def sample(self, img, disp, fdx=None, order=1):
        """Values of a frame image (pixel size fdx nm, default the grid's) on this grid, for
        a frame whose sample sits at `disp` (nm). NaN where the grid lies outside the frame."""
        fdx = fdx or self.dx
        cols = (self.centre[0] + self.off_x + disp[0]) / fdx - 0.5
        rows = (self.centre[1] + self.off_y + disp[1]) / fdx - 0.5
        return ndimage.map_coordinates(np.asarray(img, np.float32), [rows, cols], order=order,
                                       mode="constant", cval=np.nan)

    def place(self, mask, disp, shape, fdx=None):
        """A grid mask drawn onto a frame of `shape` (pixel size fdx nm) whose sample sits
        at `disp` (nm)."""
        fdx = fdx or self.dx
        rr, cc = np.mgrid[:shape[0], :shape[1]]
        gx = ((cc + 0.5) * fdx - disp[0] - self.centre[0]) / self.dx + self.hw
        gy = ((rr + 0.5) * fdx - disp[1] - self.centre[1]) / self.dx + self.hw
        v = ndimage.map_coordinates(mask.astype(np.float32), [gy, gx], order=1, mode="constant", cval=0.0)
        return v >= 0.5

    def eqd(self, region):
        return float(2 * np.sqrt(region.sum() * self.dx ** 2 / np.pi))

    def centroid(self, region, w=None):
        w = np.ones(region.sum()) if w is None else w
        return float(np.sum(w * self.off_x[region]) / w.sum()), float(np.sum(w * self.off_y[region]) / w.sum())


def frame_views(grid, frames, maps, labs, spots, k, disp):
    """Each frame's U-Net probability on the grid, and the region of the spot that is
    defect k in that frame (None where the frame does not see k)."""
    probs = np.empty((len(frames),) + grid.off_x.shape, np.float32)
    regions = [None] * len(frames)
    seen = spots[spots.defect == k].set_index("fi")
    for i, f in enumerate(frames):
        fdx = maps[f.name][3]
        probs[i] = grid.sample(maps[f.name][0], disp[i], fdx)
        if i in seen.index:
            lbl = int(seen.loc[i, "label"])
            regions[i] = grid.sample(labs[f.name] == lbl, disp[i], fdx) >= 0.5
    return probs, regions


def visible_region(grid, probs, regions, sel):
    """Region of defect k at one bias: hysteresis region of the probability averaged over
    the frames in `sel` that see k. Returns (region, coverage = pixels imaged, mean prob,
    number of frames that see k), or None if no frame in `sel` sees k."""
    see = [i for i in sel if regions[i] is not None]
    if not see:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels: grid outside every frame
        mp = np.nanmean(probs[see], axis=0)
    cover = np.isfinite(mp)
    own = np.any([regions[i] for i in see], axis=0)
    lab = P.hysteresis(np.nan_to_num(mp), REGION_P, REGION_P, C.MIN_AREA_PX)
    reg = own
    if lab.max():
        ov = np.asarray(ndimage.sum(own, lab, np.arange(1, lab.max() + 1)))
        if ov.max() > 0:
            reg = lab == int(np.argmax(ov)) + 1
    return reg, cover, np.nan_to_num(mp), len(see)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def _membership(regs, covs, with_cover=False):
    """Fraction of the regions containing each pixel, among the regions whose frames
    imaged it; 0 where fewer than MIN_COVER of them did. With with_cover, also the
    mask of pixels where the membership is defined."""
    if not regs:
        return None
    n = len(regs)
    cnt = np.sum(regs, axis=0)
    cov = np.sum(covs, axis=0)
    ok = cov >= max(1.0, MIN_COVER * n)
    m = np.where(ok, cnt / np.maximum(cov, 1), 0.0)
    return (m, ok) if with_cover else m


def iou_common(m1, ok1, m2, ok2, level=MEMB_TRUE):
    """IoU of two membership maps' areas (m >= level) over the pixels both imaged."""
    both = ok1 & ok2
    return iou((m1 >= level) & both, (m2 >= level) & both) if level > 0 else iou((m1 > 0) & both, (m2 > 0) & both)


def true_area(grid, probs, regions, frames, spots_k, datasets):
    """Visible regions per dataset and bias, and the membership maps / areas.

    Returns dict with `visible` (list of rows, each with its `region`), `memb` (pooled),
    `memb_ds` (per dataset), `core`, `true`, `union` masks, `n_ds`; None if never seen.
    """
    rows = []
    pol = spots_k.set_index("fi").polarity
    for ds in datasets:
        idx = [i for i, f in enumerate(frames) if f.dataset == ds]
        for b in sorted({frames[i].bias for i in idx}):
            sel = [i for i in idx if frames[i].bias == b]
            r = visible_region(grid, probs, regions, sel)
            row = dict(dataset=ds, bias=b, visible=r is not None, n_frames=len(sel), n_frames_seen=0)
            if r is not None:
                reg, cov, mp, n_see = r
                ps = [pol[i] for i in sel if i in pol.index]
                cx, cy = grid.centroid(reg, mp[reg] + 1e-6)
                row.update(n_frames_seen=n_see, polarity=max(set(ps), key=ps.count) if ps else "",
                           peak_prob=float(mp[reg].max()), mean_prob=float(mp[reg].mean()),
                           eq_diam_nm=grid.eqd(reg), cx_nm=cx, cy_nm=cy, region=reg, cover=cov)
            rows.append(row)
    vis = [r for r in rows if r["visible"]]
    if not vis:
        return None
    dmed = np.median([r["eq_diam_nm"] for r in vis])
    regs, covs, regs_ds = [], [], {ds: ([], []) for ds in datasets}
    for r in vis:
        r["size_outlier"] = bool(r["eq_diam_nm"] > OUTLIER * dmed)
        if not r["size_outlier"]:
            regs.append(r["region"])
            covs.append(r["cover"])
            regs_ds[r["dataset"]][0].append(r["region"])
            regs_ds[r["dataset"]][1].append(r["cover"])
    for r in vis:
        del r["cover"]
    memb = _membership(regs, covs)
    if memb is None:
        return None
    out = dict(visible=rows, memb=memb, core=memb >= MEMB_CORE, true=memb >= MEMB_TRUE, union=memb > 0,
               memb_ds={}, cover_ds={}, n_ds={ds: len(v[0]) for ds, v in regs_ds.items()})
    for ds, v in regs_ds.items():
        m, ok = _membership(*v, with_cover=True) if v[0] else (np.zeros_like(memb), np.zeros(memb.shape, bool))
        out["memb_ds"][ds], out["cover_ds"][ds] = m, ok
    for row in rows:  # how much of each visible region lies inside the true area
        if row["visible"]:
            reg = row["region"]
            row["frac_in_true_area"] = float((reg & out["true"]).sum() / max(reg.sum(), 1))
    return out


class Canvas:
    """Sample-coordinate grid covering every frame of the session after drift correction."""

    def __init__(self, size_nm, dx, disp):
        """size_nm = (height, width) of the frames in nm; dx = canvas pixel size."""
        self.dx = dx
        x0 = float(np.min(-disp[:, 0])) - dx
        y0 = float(np.min(-disp[:, 1])) - dx
        x1 = float(np.max(size_nm[1] - disp[:, 0])) + dx
        y1 = float(np.max(size_nm[0] - disp[:, 1])) + dx
        self.x0, self.y0 = x0, y0
        self.shape = (int(np.ceil((y1 - y0) / dx)), int(np.ceil((x1 - x0) / dx)))
        self.extent = [x0, x0 + self.shape[1] * dx, y0 + self.shape[0] * dx, y0]

    def sample(self, img, d, fdx=None):
        fdx = fdx or self.dx
        rr, cc = np.mgrid[:self.shape[0], :self.shape[1]]
        cols = (self.x0 + (cc + 0.5) * self.dx + d[0]) / fdx - 0.5
        rows = (self.y0 + (rr + 0.5) * self.dx + d[1]) / fdx - 0.5
        return ndimage.map_coordinates(np.asarray(img, np.float32), [rows, cols], order=1,
                                       mode="constant", cval=np.nan)


def bias_groups(biases, n=4):
    """Split the session's bias levels into n contiguous groups of about equal size."""
    u = np.array(sorted(set(np.round(biases, 3))))
    groups = [g for g in np.array_split(u, min(n, len(u))) if len(g)]
    return [(f"{g[0]:+.1f}…{g[-1]:+.1f} V", float(g[0]), float(g[-1])) for g in groups][::-1]
