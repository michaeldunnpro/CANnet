"""Drift-corrected stacks and the "true" area of each defect.

Every frame is shifted back by its drift into sample coordinates, so one pixel of
the stack is one place on the sample at every bias. For each defect, the frames
are averaged per bias (two frames per bias in each sweep) in a window around the
defect, and at every bias where the defect is clearly visible (SNR >= SNR_MIN)
its half-max region is taken, with the same half-max border as the rest of the
project:

    visible region at bias V = connected region around the extremum near the
    defect centre where the smoothed contrast reaches 50 % of that extremum,
    contrast measured from the median of a ring 11-14 nm from the centre.

Each bias shows only part of the defect (small at -0.5 V, widest at +0.2..+0.9 V,
shifted by 3 nm at -2 V). Stacking these visible regions gives the membership map

    m(x) = fraction of the visible biases whose half-max region contains x

and the defect areas reported:

    core       m >= 0.5   inside the visible region at at least half the biases
    true area  m >= 0.25  (default overlay; D1 and D2 reproduce it with IoU 0.90-0.91)
    union      m > 0      everything seen at any bias (noisier: IoU 0.74-0.77)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

WIN_NM = 15.0  # half-width of the window around each defect
ANNULUS_NM = (11.0, 14.0)  # ring for the local background level
NEAR_NM = 7.0  # the extremum is searched this close to the defect centre
SNR_MIN = 5.0  # a bias counts as "visible" when the half-max peak is >= 5 noise sd
SMOOTH_PX = 1.0  # Gaussian smoothing (px) before the half-max contour
MEMB_TRUE, MEMB_CORE = 0.25, 0.5
MIN_SCAN_NM = 2 * WIN_NM  # smaller scans (the 10 nm zooms) have no background ring around a defect


class Canvas:
    """Sample-coordinate grid: the 256 x 256 frame plus `pad` px on every side."""

    def __init__(self, shape, dx, pad_nm=10.0):
        self.dx = dx
        self.pad = int(np.ceil(pad_nm / dx))
        self.shape = (shape[0] + 2 * self.pad, shape[1] + 2 * self.pad)
        self.frame_shape = shape

    def to_sample(self, img, dxy_nm, order=1):
        """Place a frame on the canvas, undoing its displacement dxy (nm). NaN outside."""
        can = np.zeros(self.shape, np.float32)
        p = self.pad
        can[p:p + img.shape[0], p:p + img.shape[1]] = img
        valid = np.zeros(self.shape, np.float32)
        valid[p:p + img.shape[0], p:p + img.shape[1]] = 1
        sh = (-dxy_nm[1] / self.dx, -dxy_nm[0] / self.dx)
        out = ndimage.shift(can, sh, order=order, mode="constant", cval=0.0)
        v = ndimage.shift(valid, sh, order=1, mode="constant", cval=0.0)
        out[v < 0.999] = np.nan
        return out

    def px(self, x_nm, y_nm):
        """(row, col) on the canvas of a sample position."""
        return y_nm / self.dx - 0.5 + self.pad, x_nm / self.dx - 0.5 + self.pad

    def nm(self, row, col):
        return (col - self.pad + 0.5) * self.dx, (row - self.pad + 0.5) * self.dx


def aligned_stacks(frames, maps, masks, disp, canvas):
    """Drift-corrected stacks: flat (line-flattened nA), raw (nA), prob, mask; frames in order."""
    out = {k: np.empty((len(frames),) + canvas.shape, np.float32) for k in ("flat", "raw", "prob", "mask")}
    for i, f in enumerate(frames):
        prob, flat, raw, _ = maps[f.name]
        out["flat"][i] = canvas.to_sample(flat, disp[i])
        out["raw"][i] = canvas.to_sample(raw, disp[i])
        out["prob"][i] = canvas.to_sample(prob, disp[i])
        out["mask"][i] = canvas.to_sample(masks[f.name].astype(np.float32), disp[i])
    return out


class Window:
    """Square window of half-width WIN_NM around a defect, on canvas pixels."""

    def __init__(self, canvas, centre_nm):
        self.hw = int(round(WIN_NM / canvas.dx))
        r, c = canvas.px(*centre_nm)
        self.r0, self.c0 = int(round(r)), int(round(c))
        self.centre_nm = np.array(canvas.nm(self.r0, self.c0))  # sample nm of the window's centre pixel
        rr, cc = np.mgrid[-self.hw:self.hw + 1, -self.hw:self.hw + 1]
        self.off_x, self.off_y = cc * canvas.dx, rr * canvas.dx  # nm from the window centre
        self.rad = np.hypot(self.off_x, self.off_y)
        self.annulus = (self.rad > ANNULUS_NM[0]) & (self.rad < ANNULUS_NM[1])
        self.near = self.rad <= NEAR_NM
        self.dx = canvas.dx

    def slices(self, shape):
        """Canvas slices of the window clipped to a canvas of `shape`, and the matching window slices."""
        h, n = self.hw, 2 * self.hw + 1
        r0, c0 = self.r0 - h, self.c0 - h
        rs = slice(max(r0, 0), min(r0 + n, shape[0]))
        cs = slice(max(c0, 0), min(c0 + n, shape[1]))
        return (rs, cs), (slice(rs.start - r0, rs.stop - r0), slice(cs.start - c0, cs.stop - c0))

    def cut(self, stack):
        """The window of the last two axes; NaN where it reaches past the canvas (a defect
        near the frame edge)."""
        (rs, cs), (wr, wc) = self.slices(stack.shape[-2:])
        out = np.full(stack.shape[:-2] + (2 * self.hw + 1,) * 2, np.nan, np.float32)
        if rs.stop > rs.start and cs.stop > cs.start:
            out[..., wr, wc] = stack[..., rs, cs]
        return out

    def eqd(self, region):
        return float(2 * np.sqrt(region.sum() * self.dx ** 2 / np.pi))

    def centroid(self, region, w=None):
        w = np.ones(region.sum()) if w is None else w
        return float(np.sum(w * self.off_x[region]) / w.sum()), float(np.sum(w * self.off_y[region]) / w.sum())


def bias_cube(win, flat_stack, frames, dataset):
    """Per-bias mean contrast (window - annulus median) of one dataset, and its noise sd."""
    idx = [i for i, f in enumerate(frames) if f.dataset == dataset]
    biases = sorted({frames[i].bias for i in idx})
    W = win.cut(flat_stack)
    V, Q, noise = [], [], []
    for b in biases:
        sel = [i for i in idx if frames[i].bias == b]
        X = W[sel] - np.nanmedian(W[sel][:, win.annulus], axis=1)[:, None, None]
        q = np.nanmean(X, axis=0)
        sm = ndimage.gaussian_filter(np.nan_to_num(q), SMOOTH_PX)
        a = sm[win.annulus]
        V.append(b)
        Q.append(q)
        noise.append(1.4826 * np.median(np.abs(a - np.median(a))))
    return np.array(V), np.array(Q), np.array(noise)


def visible_region(win, q, noise, snr_min=SNR_MIN, frac=0.5):
    """Half-max region of one bias-mean contrast map, or None if the defect is not visible."""
    sm = ndimage.gaussian_filter(np.nan_to_num(q), SMOOTH_PX)
    mn, mx = sm[win.near].min(), sm[win.near].max()
    sign = -1 if abs(mn) >= abs(mx) else 1
    s = sign * sm
    amp = s[win.near].max()
    if noise <= 0 or amp / noise < snr_min:
        return None
    pk = np.unravel_index(np.argmax(np.where(win.near, s, -np.inf)), s.shape)
    lab, _ = ndimage.label(s >= frac * amp)
    reg = lab == lab[pk]
    cx, cy = win.centroid(reg, s[reg])
    return dict(sign=sign, amp_nA=float(amp * sign), snr=float(amp / noise), region=reg,
                eq_diam_nm=win.eqd(reg), cx_nm=cx, cy_nm=cy)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def true_area(win, flat_stack, frames, datasets):
    """Visible regions per dataset and bias, and the membership maps / areas.

    Returns dict with `visible` (list of rows), `memb` (pooled), `memb_ds` (per dataset),
    `core`, `true`, `union` masks (pooled) and per-dataset masks for the comparison.
    """
    rows, regs_all, regs_ds = [], [], {}
    for ds in datasets:
        V, Q, N = bias_cube(win, flat_stack, frames, ds)
        regs_ds[ds] = []
        for b, q, n in zip(V, Q, N):
            r = visible_region(win, q, n)
            row = dict(dataset=ds, bias=b, visible=r is not None, noise_nA=n)
            if r is not None:
                regs_ds[ds].append(r["region"])
                regs_all.append(r["region"])
                row.update({k: v for k, v in r.items() if k != "region"})
            rows.append(row)
    if not regs_all:
        return None
    memb = np.mean(regs_all, axis=0)
    out = dict(visible=rows, memb=memb, core=memb >= MEMB_CORE, true=memb >= MEMB_TRUE, union=memb > 0,
               memb_ds={ds: (np.mean(r, axis=0) if r else np.zeros_like(memb)) for ds, r in regs_ds.items()},
               n_ds={ds: len(r) for ds, r in regs_ds.items()})
    k = 0
    for row in rows:  # how much of each visible region lies inside the true area
        if row["visible"]:
            reg = regs_all[k]
            k += 1
            row["frac_in_true_area"] = float((reg & out["true"]).sum() / reg.sum())
    return out
