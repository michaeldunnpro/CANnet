"""Decide events, not marks: split the movie into candidate events first, then classify each candidate
from its whole footprint (duration, extent, peak, rise and decay, spread), as classical spark analysis
does, optionally with the per-mark CNN scores of the marks inside it.

Candidates: a watershed of the smoothed movie S (common.smooth of Z) inside S >= LO, seeded at every
DoG mark with DoG >= SEED_DOG and S >= HI. Each basin is one candidate; it never overlaps another, so
classes stay disjoint as Dotti et al.'s scorer needs. Puff and wave basins of one class that touch
are merged into one event (as their connected components); spark basins stay separate (as their
peak-separated sparks).

Footprint features per candidate (no learning): peak S, Z and DoG; basin duration, height, width,
volume, area, mean and summed S, share at half maximum; at the peak pixel the time course of S gives
the duration at half maximum (FDHM) and at 20 %, rise and decay times; at the peak frame the row and
column give FWHM in x and y; the brightest point 10 frames before and after gives drift and how much
is left (spread of a wave, persistence of a puff); and how often marks recur at the same site.
With --cnn: per class, the highest and mean fold-CNN probability of the marks inside, their number,
and the probabilities of the mark closest to the peak.

Labels: Dotti et al.'s match rule (IoMin >= 0.5): the class with most matched labelled events,
0 if none, -1 if mostly on an undefined region.

    python events.py build [--ids ...] [--jobs 3]    # events/<sid>.npz: candidates, features, matches
    python events.py train --model lr|gb --feats foot|foot+cnn --name NAME   # out-of-fold + val/test probabilities
    python events.py cuts --name NAME [--choose 34|val] [--by prob|rank] [--masks]   # cuts, F1, test masks

Scoring is Dotti et al.'s matching (get_matches_summary) re-implemented on precomputed overlaps, so
cuts can be searched on the 30 training movies too; dotti_metric.py on the written masks checks it.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as pl  # noqa: E402
from common import ALL, OUT, TEST, TRAIN, VAL, dog, load, smooth  # noqa: E402

EV = OUT / "events"
EP = OUT / "events_pred"
LO, HI, SEED_DOG = 0.5, 1.0, 0.5
NFOLD = 3
CLASSES = {1: "sparks", 2: "waves", 3: "puffs"}
FOOT = ["log_peak", "log_peakZ", "log_dog", "dur", "ey", "ex", "log_vol", "log_area", "meanS_rel", "log_sumS",
        "half_share", "fdhm", "fd20", "rise50", "decay50", "rise20", "decay20", "fwhm_x", "fwhm_y", "fw20_x",
        "fw20_y", "drift_m10", "drift_p10", "left_m10", "left_p10", "left_m30", "left_p30", "site_all",
        "site_100", "near_dt", "aspect"]


def fold_of(sid):
    return TRAIN.index(sid) % NFOLD if sid in TRAIN else -1


# ---------------------------------------------------------------- candidates and features

def basins(S, pts):
    from skimage.segmentation import watershed
    seeds = pts[pts[:, 3] >= SEED_DOG]
    t, y, x = seeds[:, :3].astype(int).T
    keep = S[t, y, x] >= HI
    t, y, x = t[keep], y[keep], x[keep]
    mk = np.zeros(S.shape, np.int32)
    mk[t, y, x] = np.arange(1, len(t) + 1)
    L = watershed(-S, mk, mask=S >= LO).astype(np.int32)
    return L, np.c_[t, y, x]


def run_around(prof, i, thr):
    """Contiguous run of prof >= thr through index i -> (start, stop inclusive)."""
    below = np.nonzero(prof < thr)[0]
    j = np.searchsorted(below, i)
    a = below[j - 1] + 1 if j > 0 else 0
    b = below[j] - 1 if j < len(below) else len(prof) - 1
    return a, max(a, b)


def footprint(S, Z, D, L, seeds):
    T, H, W = S.shape
    objs = ndimage.find_objects(L)
    n = len(objs)
    F = np.zeros((n, len(FOOT)), np.float32)
    peaks = np.zeros((n, 3), np.int32)
    sy, sx, st = seeds[:, 1], seeds[:, 2], seeds[:, 0]
    for i, sl in enumerate(objs):
        if sl is None:
            continue
        sub = L[sl] == i + 1
        Ss = S[sl]
        k = np.argmax(np.where(sub, Ss, -np.inf))
        dt, dy, dx = np.unravel_index(k, sub.shape)
        t, y, x = sl[0].start + dt, sl[1].start + dy, sl[2].start + dx
        pk = float(S[t, y, x])
        peaks[i] = (t, y, x)
        vol = int(sub.sum())
        vals = Ss[sub]
        prof = S[:, y, x]
        a5, b5 = run_around(prof, t, 0.5 * pk)
        a2, b2 = run_around(prof, t, 0.2 * pk)
        row, col = S[t, y, :], S[t, :, x]
        rx5 = run_around(row, x, 0.5 * pk)
        ry5 = run_around(col, y, 0.5 * pk)
        rx2 = run_around(row, x, 0.2 * pk)
        ry2 = run_around(col, y, 0.2 * pk)
        mov = []
        for d in (-10, 10, -30, 30):
            tt = min(max(t + d, 0), T - 1)
            lo_, hi_ = max(0, x - 80), min(W, x + 81)
            ylo, yhi = max(0, y - 8), min(H, y + 9)
            r = S[tt, ylo:yhi, lo_:hi_]
            j = np.unravel_index(np.argmax(r), r.shape)
            mov.append((abs(lo_ + j[1] - x), float(r.max()) / pk))
        same = (np.abs(sy - y) <= 3) & (np.abs(sx - x) <= 3)
        near = same & (np.abs(st - t) <= 100)
        others = np.abs(st[same] - t)
        others = others[others > 2]
        ey, ex = sl[1].stop - sl[1].start, sl[2].stop - sl[2].start
        F[i] = [np.log(pk), np.log(max(Z[t, y, x], 0.1)), np.log(max(D[t, y, x], 0.05)), sl[0].stop - sl[0].start,
                ey, ex, np.log(vol), np.log(sub.any(0).sum()), vals.mean() / pk, np.log(vals.sum()),
                np.mean(vals >= 0.5 * pk), b5 - a5 + 1, b2 - a2 + 1, t - a5, b5 - t, t - a2, b2 - t,
                rx5[1] - rx5[0] + 1, ry5[1] - ry5[0] + 1, rx2[1] - rx2[0] + 1, ry2[1] - ry2[0] + 1,
                mov[0][0], mov[1][0], mov[0][1], mov[1][1], mov[2][1], mov[3][1], same.sum(), near.sum(),
                np.log1p(others.min()) if len(others) else np.log1p(T), np.log((rx5[1] - rx5[0] + 1) / (ry5[1] - ry5[0] + 1))]
    return F, peaks


def cnn_aggregates(L, peaks, sid):
    """Per fold-CNN score set j: (n_sets, n, 13): per class max and mean probability over the marks in
    the basin, the number of marks, and the 4 probabilities of the mark nearest the peak."""
    m = np.load(OUT / "allmarks" / f"{sid}.npz")["pts"]
    lg = np.load(OUT / "fold_logits" / f"{sid}.npz")["logp"]
    t, y, x = m[:, :3].astype(int).T
    b = L[t, y, x]
    n = len(peaks)
    out = np.zeros((len(lg), n, 13), np.float32)
    inb = b > 0
    bi = b[inb] - 1
    cnt = np.bincount(bi, minlength=n)
    d = np.full(len(m), np.inf)
    d[inb] = np.abs(m[inb, :3] - peaks[bi]).sum(1)
    order = np.lexsort((d[inb], bi))
    first = np.zeros(n, int) - 1
    _, idx = np.unique(bi[order], return_index=True)
    first[np.unique(bi[order])] = np.nonzero(inb)[0][order][idx]
    for j in range(len(lg)):
        P = np.exp(lg[j])
        for c in (1, 2, 3):
            mx = np.zeros(n)
            np.maximum.at(mx, bi, P[inb, c])
            out[j, :, c - 1] = mx
            out[j, :, 2 + c] = np.bincount(bi, P[inb, c], minlength=n) / np.maximum(cnt, 1)
        out[j, :, 6] = np.log1p(cnt)
        ok = first >= 0
        out[j, ok, 7:11] = P[first[ok]]
        out[j, :, 11] = 1 - out[j, :, 7]  # nearest mark: any event class
        out[j, :, 12] = np.argmax(out[j, :, 8:11], 1)
    return out


CNN_FEATS = ["cnn_max_sp", "cnn_max_wv", "cnn_max_pf", "cnn_mean_sp", "cnn_mean_wv", "cnn_mean_pf", "log_marks",
             "cnn_pk_no", "cnn_pk_sp", "cnn_pk_wv", "cnn_pk_pf", "cnn_pk_any", "cnn_pk_arg"]


def matches(L, cls, ev):
    """Overlaps for Dotti et al.'s matching: basin sizes, basin voxels on undefined regions, (basin, gt,
    intersection) triples, gt sizes and classes, basin adjacency pairs."""
    n = int(L.max())
    G = np.where((cls >= 1) & (cls <= 3), ev, 0).astype(np.int64)
    ng = int(G.max())
    size = np.bincount(L.ravel(), minlength=n + 1)
    ign = np.bincount(L[cls == 4], minlength=n + 1)
    m = (L > 0) & (G > 0)
    key = L[m].astype(np.int64) * (ng + 1) + G[m]
    u, cnt = np.unique(key, return_counts=True)
    gsize = np.bincount(G.ravel(), minlength=ng + 1)
    gcls = np.zeros(ng + 1, np.int8)
    for c in (1, 2, 3):
        gcls[np.unique(G[cls == c])] = c
    gcls[0] = 0
    adj = set()
    T, H, W = L.shape
    for d in [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 1, 1), (0, 1, -1), (1, 0, 1), (1, 0, -1), (1, 1, 0), (1, -1, 0),
              (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]:
        s1 = tuple(slice(max(0, -k), n_ - max(0, k)) for k, n_ in zip(d, (T, H, W)))
        s2 = tuple(slice(max(0, k), n_ - max(0, -k)) for k, n_ in zip(d, (T, H, W)))
        a, b = L[s1], L[s2]
        mm = (a > 0) & (b > 0) & (a != b)
        if mm.any():
            pr = np.unique(np.c_[np.minimum(a[mm], b[mm]), np.maximum(a[mm], b[mm])], axis=0)
            adj.update(map(tuple, pr))
    adj = np.array(sorted(adj), np.int32).reshape(-1, 2)
    return dict(size=size, ign=ign, pb=(u // (ng + 1)).astype(np.int32), pg=(u % (ng + 1)).astype(np.int32),
                pn=cnt.astype(np.int32), gsize=gsize, gcls=gcls, adj=adj)


def oracle_labels(mt, n):
    io = mt["pn"] / np.minimum(mt["size"][mt["pb"]], mt["gsize"][mt["pg"]])
    ok = io >= 0.5
    votes = np.zeros((n + 1, 4))
    np.add.at(votes, (mt["pb"][ok], mt["gcls"][mt["pg"][ok]]), 1 + 0.01 * io[ok])
    lab = np.argmax(votes, 1).astype(np.int8)
    lab[votes.sum(1) == 0] = 0
    lab[(votes.sum(1) == 0) & (mt["ign"] >= 0.5 * np.maximum(mt["size"], 1))] = -1
    return lab[1:]


def build_one(sid):
    f = EV / f"{sid}.npz"
    if f.exists():
        return sid, "cached"
    t0 = time.time()
    Z = np.asarray(pl.Zof(sid), np.float32)
    _, cls, ev = load(sid)
    S = smooth(Z)
    D = dog(Z)
    pts = np.load(OUT / "allmarks" / f"{sid}.npz")["pts"]
    L, seeds = basins(S, pts)
    F, peaks = footprint(S, Z, D, L, seeds)
    mt = matches(L, cls, ev)
    lab = oracle_labels(mt, int(L.max()))
    agg = cnn_aggregates(L, peaks, sid)
    np.savez(f, foot=F, peaks=peaks, label=lab, cnn=agg, **mt)
    if sid in TEST or sid in VAL:
        np.savez_compressed(EV / f"{sid}_basins.npz", L=L)
    return sid, f"{len(F)} candidates, labels {np.bincount(lab + 1, minlength=5).tolist()} (-1..3) ({time.time() - t0:.0f} s)"


CORE = 0.5  # compact event mask: the part of a basin at or above this share of its peak


def core_one(sid):
    """Adds compact footprints to events/<sid>.npz: c_* = the matches of each basin's core (voxels with
    S >= CORE x its peak) instead of the whole basin, and near = pairs of basins whose bounding boxes
    come within NEAR (frames, px, px) of each other (to merge a wave or puff split by another basin)."""
    f = EV / f"{sid}.npz"
    e = load_ev(sid, raw=True)
    if "c_size" in e:
        return sid, "cached"
    t0 = time.time()
    Z = np.asarray(pl.Zof(sid), np.float32)
    _, cls, ev = load(sid)
    S = smooth(Z)
    pts = np.load(OUT / "allmarks" / f"{sid}.npz")["pts"]
    L, _ = basins(S, pts)
    pk = S[tuple(e["peaks"].T)]
    thr = np.r_[np.inf, CORE * pk].astype(np.float32)
    C = np.where(S >= thr[L], L, 0)
    mc = matches(C, cls, ev)
    objs = ndimage.find_objects(L)
    bb = np.array([[s.start for s in o] + [s.stop for s in o] if o is not None else [0, 0, 0, 0, 0, 0] for o in objs])
    lo, hi = bb[:, :3] - np.array(NEAR), bb[:, 3:] + np.array(NEAR)
    near = []
    order = np.argsort(lo[:, 0])
    for ii, i in enumerate(order):  # sweep over time
        for j in order[ii + 1:]:
            if lo[j, 0] >= hi[i, 0]:
                break
            if np.all(lo[i, 1:] < hi[j, 1:]) and np.all(lo[j, 1:] < hi[i, 1:]):
                near.append((min(i, j) + 1, max(i, j) + 1))
    near = np.array(sorted(set(near)), np.int32).reshape(-1, 2)
    e.update({f"c_{k}": v for k, v in mc.items() if k != "adj"})
    e["near"] = near
    e["c_label"] = oracle_labels(mc, int(L.max()))
    np.savez(f, **e)
    if sid in TEST or sid in VAL:
        np.savez_compressed(EV / f"{sid}_cores.npz", L=C)
    return sid, f"cores: median {np.median(mc['size'][1:]):.0f} voxels (basins {np.median(e['size'][1:]):.0f}), " \
                f"{len(near)} near pairs, labels {np.bincount(e['c_label'] + 1, minlength=5).tolist()} ({time.time() - t0:.0f} s)"


NEAR = (3, 3, 3)


def markmap_one(sid):
    """Adds mark_basin (basin id of every DoG mark in allmarks/<sid>.npz, 0 = none) to events/<sid>.npz."""
    e = load_ev(sid, raw=True)
    if "mark_basin" in e:
        return sid, "cached"
    Z = np.asarray(pl.Zof(sid), np.float32)
    S = smooth(Z)
    pts = np.load(OUT / "allmarks" / f"{sid}.npz")["pts"]
    L, _ = basins(S, pts)
    t, y, x = pts[:, :3].astype(int).T
    e["mark_basin"] = L[t, y, x].astype(np.int32)
    np.savez(EV / f"{sid}.npz", **e)
    return sid, f"{np.mean(e['mark_basin'] > 0):.2f} of marks in a basin"


def cmd_markmap(a):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for sid, msg in pool.imap_unordered(markmap_one, a.ids or ALL):
            print(sid, msg, flush=True)


PROP = ["prop_slope", "prop_speed", "prop_r2", "prop_log_area", "prop_dur", "prop_xext", "prop_spread", "prop_log_vol"]


def propagation(S, peaks):
    """Per candidate, how its footprint moves (AQuA-style propagation, Wang et al. 2019): in a window
    of +-20 frames, +-8 px, +-60 px around the peak, take the connected region at >= half the peak,
    the frame each pixel first enters it (arrival time) and a plane fitted to the arrival times:
    slope (frames per px), speed (px per frame), fit R^2, area and duration of the region, its width
    in x, how much it spreads (area over time / area at the peak frame), pixels in the fit."""
    T, H, W = S.shape
    out = np.zeros((len(peaks), len(PROP)), np.float32)
    for i, (t, y, x) in enumerate(peaks):
        sl = (slice(max(0, t - 20), min(T, t + 21)), slice(max(0, y - 8), min(H, y + 9)), slice(max(0, x - 60), min(W, x + 61)))
        w = S[sl]
        pk = S[t, y, x]
        lab, _ = ndimage.label(w >= 0.5 * pk)
        c = lab[t - sl[0].start, y - sl[1].start, x - sl[2].start]
        R = lab == c if c > 0 else np.zeros_like(w, bool)
        proj = R.any(0)
        npix = int(proj.sum())
        if npix == 0:
            continue
        arr = np.argmax(R, 0).astype(float)  # first frame in the region
        yy, xx = np.nonzero(proj)
        ta = arr[yy, xx]
        slope = speed = r2 = 0.0
        if npix >= 6 and np.ptp(xx) + np.ptp(yy) > 2:
            A = np.c_[np.ones(npix), xx - xx.mean(), yy - yy.mean()]
            coef, *_ = np.linalg.lstsq(A, ta, rcond=None)
            res = ta - A @ coef
            r2 = 1 - res.var() / max(ta.var(), 1e-9)
            slope = float(np.hypot(coef[1], coef[2]))
            speed = 1.0 / max(slope, 0.02)
        tt = np.nonzero(R.any((1, 2)))[0]
        at_pk = R[t - sl[0].start].sum()
        out[i] = [slope, speed, r2, np.log(npix), tt.max() - tt.min() + 1, np.ptp(xx) + 1,
                  npix / max(at_pk, 1), np.log(R.sum())]
    return out


def prop_one(sid):
    e = load_ev(sid, raw=True)
    if "prop" in e and "prop_v" in e:
        return sid, "cached"
    t0 = time.time()
    S = smooth(np.asarray(pl.Zof(sid), np.float32))
    e["prop"] = propagation(S, e["peaks"])
    e["prop_v"] = np.int8(2)
    np.savez(EV / f"{sid}.npz", **e)
    return sid, f"propagation features ({time.time() - t0:.0f} s)"


PAIR = ["touch", "in_near", "log_contact", "saddle_rel", "saddle_hi", "gap_t", "gap_y", "gap_x", "d_t", "d_y", "d_x",
        "app_slope", "pk_ratio", "size_ratio", "log_size_min", "log_size_max", "pk_min", "dur_min", "dur_max",
        "ex_min", "ex_max", "slope_min", "slope_max", "slope_fit", "r2_max", "fdhm_min", "fdhm_max"]
PAIR_NEAR = (6, 3, 12)  # candidate pairs for a learned merge: bounding boxes within this (frames, px, px)


def pair_feats(S, L, e):
    """Pairs of basins that touch or come within PAIR_NEAR, and what a merge rule could use: whether they
    touch and over how many voxels, the saddle between them (highest min(S) across their border, over
    the lower peak; a watershed's classic merge test), the gaps between their boxes, peak offsets, the
    apparent speed between peaks against each one's own propagation slope, and size, peak, duration
    and extent ratios. -> pairs (m, 2) 1-based, features (m, len(PAIR))."""
    T, H, W = L.shape
    n = int(L.max())
    cont, sad = {}, {}
    for d in [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 1, 1), (0, 1, -1), (1, 0, 1), (1, 0, -1), (1, 1, 0), (1, -1, 0),
              (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]:
        s1 = tuple(slice(max(0, -k), n_ - max(0, k)) for k, n_ in zip(d, (T, H, W)))
        s2 = tuple(slice(max(0, k), n_ - max(0, -k)) for k, n_ in zip(d, (T, H, W)))
        a, b = L[s1], L[s2]
        mm = (a > 0) & (b > 0) & (a != b)
        if not mm.any():
            continue
        lo, hi = np.minimum(a[mm], b[mm]).astype(np.int64), np.maximum(a[mm], b[mm]).astype(np.int64)
        v = np.minimum(S[s1][mm], S[s2][mm])
        key = lo * (n + 1) + hi
        u, inv = np.unique(key, return_inverse=True)
        c = np.bincount(inv)
        mx = np.full(len(u), -np.inf)
        np.maximum.at(mx, inv, v)
        for kk, cc, m_ in zip(u.tolist(), c.tolist(), mx.tolist()):
            cont[kk] = cont.get(kk, 0) + cc
            sad[kk] = max(sad.get(kk, -np.inf), m_)
    objs = ndimage.find_objects(L)
    bb = np.array([[s.start for s in o] + [s.stop for s in o] if o is not None else [0, 0, 0, 0, 0, 0] for o in objs])
    lo_, hi_ = bb[:, :3] - np.array(PAIR_NEAR), bb[:, 3:] + np.array(PAIR_NEAR)
    pr = set(((k // (n + 1)), (k % (n + 1))) for k in cont)
    order = np.argsort(lo_[:, 0])
    for ii, i in enumerate(order):
        for j in order[ii + 1:]:
            if lo_[j, 0] >= hi_[i, 0]:
                break
            if np.all(lo_[i, 1:] < hi_[j, 1:]) and np.all(lo_[j, 1:] < hi_[i, 1:]):
                pr.add((min(i, j) + 1, max(i, j) + 1))
    pr = np.array(sorted(pr), np.int64).reshape(-1, 2)
    near = set(map(tuple, e["near"].tolist()))
    pk = S[tuple(e["peaks"].T)]
    F = e["foot"]
    fi = {k: i for i, k in enumerate(FOOT)}
    pp = e["prop"]
    X = np.zeros((len(pr), len(PAIR)), np.float32)
    for r, (i, j) in enumerate(pr.tolist()):
        k = i * (n + 1) + j
        a, b = i - 1, j - 1
        gap = np.maximum(0, np.maximum(bb[b, :3] - bb[a, 3:], bb[a, :3] - bb[b, 3:]))
        dd = np.abs(e["peaks"][a] - e["peaks"][b]).astype(float)
        sl = sorted([pp[a, 0], pp[b, 0]])
        app = dd[0] / max(np.hypot(dd[1], dd[2]), 1.0)
        X[r] = [k in cont, (i, j) in near, np.log1p(cont.get(k, 0)),
                sad.get(k, 0.0) / min(pk[a], pk[b]) if k in sad else 0.0, sad.get(k, 0.0) / max(pk[a], pk[b]) if k in sad else 0.0,
                *gap, *dd, app, min(pk[a], pk[b]) / max(pk[a], pk[b]),
                min(e["size"][i], e["size"][j]) / max(e["size"][i], e["size"][j], 1),
                np.log1p(min(e["size"][i], e["size"][j])), np.log1p(max(e["size"][i], e["size"][j])), min(pk[a], pk[b]),
                min(F[a, fi["dur"]], F[b, fi["dur"]]), max(F[a, fi["dur"]], F[b, fi["dur"]]),
                min(F[a, fi["ex"]], F[b, fi["ex"]]), max(F[a, fi["ex"]], F[b, fi["ex"]]), sl[0], sl[1],
                abs(app - sl[0]) if sl[0] > 0 else -1, max(pp[a, 2], pp[b, 2]),
                min(F[a, fi["fdhm"]], F[b, fi["fdhm"]]), max(F[a, fi["fdhm"]], F[b, fi["fdhm"]])]
    return pr.astype(np.int32), X


def pair_labels(e, pairs, cls_of=None, frac=0.3):
    """Merge labels of basin pairs from their cores' best labelled event (most overlap, >= frac of the
    core): 1 = the same event, 0 = different events, -1 = either core on no event. Also the class of
    each pair's events (max of the two)."""
    n = len(e["foot"])
    best = np.zeros(n + 1, np.int64)
    bn = np.zeros(n + 1)
    for b, g, v in zip(e["c_pb"], e["c_pg"], e["c_pn"]):
        if v > bn[b]:
            bn[b], best[b] = v, g
    best[bn < frac * np.maximum(e["c_size"], 1)] = 0
    ga, gb = best[pairs[:, 0]], best[pairs[:, 1]]
    y = np.where((ga > 0) & (gb > 0), (ga == gb).astype(int), -1)
    gc = np.maximum(e["c_gcls"][ga], e["c_gcls"][gb])
    return y, gc


def pairs_one(sid):
    e = load_ev(sid, raw=True)
    if "pairs" in e:
        return sid, "cached"
    t0 = time.time()
    S = smooth(np.asarray(pl.Zof(sid), np.float32))
    pts = np.load(OUT / "allmarks" / f"{sid}.npz")["pts"]
    L, _ = basins(S, pts)
    pr, X = pair_feats(S, L, e)
    e["pairs"], e["pair_x"] = pr, X
    np.savez(EV / f"{sid}.npz", **e)
    y, gc = pair_labels(e, pr)
    return sid, f"{len(pr)} pairs, labels {np.bincount(y + 1, minlength=3).tolist()} (-1/0/1) ({time.time() - t0:.0f} s)"


def cmd_pairs(a):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for sid, msg in pool.imap_unordered(pairs_one, a.ids or ALL):
            print(sid, msg, flush=True)


COARSE_SIGMA = (4.0, 2.0, 4.0)
COARSE_LEVELS = (0.15, 0.25, 0.4)  # above each pixel's own baseline (30th percentile over time)
CFEATS = ["c_t_span", "c_y_span", "c_x_span", "c_log_vol", "c_mean", "c_max", "c_fill", "c_log_area", "c_slope",
          "c_speed", "c_r2", "c_t_at_xmax", "c_nbasins"]


def coarse_feats(S2, lab, ids):
    """Per coarse component (ids, 1-based): spans, volume, mean and max level, how much of its box it
    fills, footprint area, and an arrival-time plane over its footprint (AQuA-style): slope, speed, R^2."""
    objs = ndimage.find_objects(lab)
    out = np.zeros((len(ids), len(CFEATS) - 1), np.float32)
    for r, i in enumerate(ids):
        sl = objs[i - 1]
        m = lab[sl] == i
        v = S2[sl][m]
        proj = m.any(0)
        arr = np.argmax(m, 0).astype(float)
        yy, xx = np.nonzero(proj)
        ta = arr[yy, xx]
        slope = speed = r2 = 0.0
        if len(ta) >= 6 and np.ptp(xx) > 2:
            A = np.c_[np.ones(len(ta)), xx - xx.mean(), yy - yy.mean()]
            coef, *_ = np.linalg.lstsq(A, ta, rcond=None)
            res = ta - A @ coef
            r2 = 1 - res.var() / max(ta.var(), 1e-9)
            slope = float(np.hypot(coef[1], coef[2]))
            speed = 1.0 / max(slope, 0.02)
        dims = [s.stop - s.start for s in sl]
        xext_t = m.any(1).sum(1)  # x extent per frame
        out[r] = [dims[0], dims[1], dims[2], np.log(m.sum()), v.mean(), v.max(), m.sum() / np.prod(dims),
                  np.log(proj.sum()), slope, speed, r2, np.argmax(xext_t) / max(dims[0], 1)]
    return out


def coarse_one(sid):
    """Coarse candidates for waves: components of a heavily smoothed movie, minus each pixel's baseline
    (its 30th percentile over time), above a few low levels.
    Adds coarse<k> (component per basin, by its peak; 0 = none) and coarse<k>_x (features per
    component that holds a basin, row = rank of its id among them) to events/<sid>.npz."""
    e = load_ev(sid, raw=True)
    if "coarse_v" in e:
        return sid, "cached"
    t0 = time.time()
    S = smooth(np.asarray(pl.Zof(sid), np.float32))
    S2 = ndimage.gaussian_filter(S, COARSE_SIGMA)
    S2 -= np.percentile(S2[::4], 30, axis=0)[None]
    e["coarse_v"] = np.int8(2)
    msg = []
    for k, lv in enumerate(COARSE_LEVELS):
        lab, n = ndimage.label(S2 >= lv)
        cb = lab[tuple(e["peaks"].T)]
        ids = np.unique(cb[cb > 0])
        X = coarse_feats(S2, lab, ids)
        nb = np.bincount(np.searchsorted(ids, cb[cb > 0]), minlength=len(ids))
        e[f"coarse{k}"] = np.where(cb > 0, np.searchsorted(ids, cb) + 1, 0).astype(np.int32)
        e[f"coarse{k}_x"] = np.c_[X, nb].astype(np.float32)
        msg.append(f"{lv}: {len(ids)} comps, {int((nb >= 2).sum())} with 2+ basins")
    np.savez(EV / f"{sid}.npz", **e)
    return sid, "; ".join(msg) + f" ({time.time() - t0:.0f} s)"


def cmd_coarse(a):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for sid, msg in pool.imap_unordered(coarse_one, a.ids or ALL):
            print(sid, msg, flush=True)


SITE = ["b_level", "b_rel", "b_log_amp", "b_fdhm", "b_fd20", "b_rise50", "b_decay50", "b_decay20", "b_integral",
        "b_pre", "b_post", "b_post2", "b_fwhm_x", "b_fwhm_y", "b_spatial_sum", "site_50", "site_200", "site_alln",
        "site_maxamp", "site_gap"]


def site_feats(S, peaks):
    """Classical spark analysis measures against each pixel's own resting level (F0). Per candidate,
    against the baseline B (30th percentile over time at that pixel): amplitude, FDHM and duration at
    20 %, rise and decay, area under the time course, how raised the signal is 20-80 frames before and
    after, FWHM at the peak frame; and how often candidates recur at that site (within 4 px) over
    +-50, +-200 frames and the whole movie, the brightest of them and the median gap between them."""
    T, H, W = S.shape
    B = ndimage.uniform_filter(np.percentile(S[::4], 30, axis=0), 3)
    cellB = np.median(B)
    out = np.zeros((len(peaks), len(SITE)), np.float32)
    amp_all = S[tuple(peaks.T)] - B[peaks[:, 1], peaks[:, 2]]
    for i, (t, y, x) in enumerate(peaks):
        b = B[y, x]
        ylo, yhi, xlo, xhi = max(0, y - 1), min(H, y + 2), max(0, x - 1), min(W, x + 2)
        p = S[:, ylo:yhi, xlo:xhi].mean((1, 2)) - b
        amp = max(float(p[t]), 1e-3)
        a5, b5 = run_around(p, t, 0.5 * amp)
        a2, b2 = run_around(p, t, 0.2 * amp)
        w = p[max(0, t - 100):t + 101]
        integ = float(np.clip(w, 0, None).sum()) / amp
        pre = p[max(0, t - 80):max(1, t - 20)].mean() / amp
        post = p[min(T - 1, t + 20):t + 81].mean() / amp if t + 20 < T else 0.0
        post2 = p[min(T - 1, t + 80):t + 201].mean() / amp if t + 80 < T else 0.0
        row = S[t, y, :] - B[y, :]
        col = S[t, :, x] - B[:, x]
        rx = run_around(row, x, 0.5 * amp)
        ry = run_around(col, y, 0.5 * amp)
        sp = (S[t, max(0, y - 4):y + 5, max(0, x - 4):x + 5] - B[max(0, y - 4):y + 5, max(0, x - 4):x + 5]).clip(0).sum() / amp
        same = (np.abs(peaks[:, 1] - y) <= 4) & (np.abs(peaks[:, 2] - x) <= 4)
        same[i] = False
        dt = np.abs(peaks[same, 0] - t)
        ts = np.sort(peaks[same | (np.arange(len(peaks)) == i), 0])
        out[i] = [b, b - cellB, np.log(amp), b5 - a5 + 1, b2 - a2 + 1, t - a5, b5 - t, b2 - t, integ, pre, post, post2,
                  rx[1] - rx[0] + 1, ry[1] - ry[0] + 1, sp, (dt <= 50).sum(), (dt <= 200).sum(), same.sum(),
                  np.log(max(amp_all[same].max(), 1e-3)) - np.log(amp) if same.any() else 0.0,
                  np.log1p(np.median(np.diff(ts))) if len(ts) > 1 else np.log1p(T)]
    return out


def site_one(sid):
    f = EV / f"{sid}_site.npy"  # a file of its own, so it can be built while other jobs read the events
    if f.exists():
        return sid, "cached"
    e = load_ev(sid, raw=True)
    t0 = time.time()
    S = smooth(np.asarray(pl.Zof(sid), np.float32))
    np.save(f, site_feats(S, e["peaks"]))
    return sid, f"site features ({time.time() - t0:.0f} s)"


def cmd_site(a):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for sid, msg in pool.imap_unordered(site_one, a.ids or ALL):
            print(sid, msg, flush=True)


# ---------------------------------------------------------------- MiniRocket features of the site trace
# Time-series classification without learned filters (Dempster, Schmidt and Webb 2021): many fixed
# length-9 kernels with weights -1 and 2 at several dilations; each gives the share of time its output
# beats a bias (PPV). A linear model on these reads shape: plateau, slow rise, second release.
RK_WIN = (48, 144)  # frames before and after the peak
RK_DIL = (1, 2, 4, 7, 12, 20)
RK_Q = (0.25, 0.5, 0.75)
RK_POS = np.array([c for c in __import__("itertools").combinations(range(9), 3)])  # 84 kernels


def rk_profiles(S, peaks):
    """Per candidate: the 3x3 mean at the peak pixel, minus that pixel's resting level, over the window,
    divided by the amplitude (zero outside the movie)."""
    T, H, W = S.shape
    B = ndimage.uniform_filter(np.percentile(S[::4], 30, axis=0), 3)
    Sp = ndimage.uniform_filter(S, (1, 3, 3), mode="nearest")
    a, b = RK_WIN
    out = np.zeros((len(peaks), a + b), np.float32)
    for i, (t, y, x) in enumerate(peaks):
        p = Sp[max(0, t - a):t + b, y, x] - B[y, x]
        amp = max(float(Sp[t, y, x] - B[y, x]), 1e-3)
        out[i, a - (t - max(0, t - a)):a - (t - max(0, t - a)) + len(p)] = p / amp
    return out


def rk_conv(X, d):
    """All 84 kernel outputs at dilation d: (N, 84, L), 'same' length with zero padding."""
    N, L = X.shape
    P = np.pad(X, ((0, 0), (4 * d, 4 * d)))
    sh = np.stack([P[:, j * d:j * d + L] for j in range(9)], 1)  # (N, 9, L)
    A = sh.sum(1, keepdims=True)
    return -A + 3 * sh[:, RK_POS].sum(2)


def rk_feats(X, bias):
    """PPV per kernel, dilation and bias quantile: (N, 84 * len(RK_DIL) * len(RK_Q))."""
    out = []
    for i, d in enumerate(RK_DIL):
        C = rk_conv(X, d)
        out.append((C[:, :, None, :] > bias[i][None, :, :, None]).mean(3).reshape(len(X), -1))
    return np.concatenate(out, 1).astype(np.float16)


def prof_one(sid):
    f = EV / f"{sid}_prof.npy"
    if f.exists():
        return sid, "cached"
    e = load_ev(sid, raw=True)
    t0 = time.time()
    S = smooth(np.asarray(pl.Zof(sid), np.float32))
    np.save(f, rk_profiles(S, e["peaks"]))
    return sid, f"profiles ({time.time() - t0:.0f} s)"


def cmd_rocket(a):
    """Profiles for every movie, biases from 2000 random candidates of all movies (no labels used),
    then the PPV features (events/<sid>_rk.npy)."""
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for sid, msg in pool.imap_unordered(prof_one, a.ids or ALL):
            print(sid, msg, flush=True)
    rng = np.random.default_rng(0)
    Xall = np.concatenate([np.load(EV / f"{s}_prof.npy") for s in ALL])
    Xs = Xall[rng.choice(len(Xall), min(2000, len(Xall)), replace=False)]
    bias = np.stack([np.quantile(rk_conv(Xs, d), RK_Q, axis=(0, 2)).T for d in RK_DIL])  # (dil, 84, q)
    np.save(EV / "rk_bias.npy", bias)
    for s in a.ids or ALL:
        np.save(EV / f"{s}_rk.npy", rk_feats(np.load(EV / f"{s}_prof.npy"), bias))
    print("rocket features", Xall.shape[0], "candidates", flush=True)


def cmd_prop(a):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for sid, msg in pool.imap_unordered(prop_one, a.ids or ALL):
            print(sid, msg, flush=True)


def set_aggregates(e, name):
    """Per basin, from a mark-level score set (set_scores/<name>, e.g. gbm1): per class the max and
    mean probability of the marks inside, and the probabilities of the mark nearest the peak (10)."""
    sid = e["sid"]
    P = np.load(OUT / "set_scores" / name / f"{sid}.npy")
    m = np.load(OUT / "allmarks" / f"{sid}.npz")["pts"]
    b = e["mark_basin"]
    n = len(e["foot"])
    inb = b > 0
    bi = b[inb] - 1
    cnt = np.maximum(np.bincount(bi, minlength=n), 1)
    out = np.zeros((n, 10), np.float32)
    for c in (1, 2, 3):
        mx = np.zeros(n)
        np.maximum.at(mx, bi, P[inb, c])
        out[:, c - 1] = mx
        out[:, 2 + c] = np.bincount(bi, P[inb, c], minlength=n) / cnt
    d = np.abs(m[inb, :3] - e["peaks"][bi]).sum(1)
    order = np.lexsort((d, bi))
    ub, idx = np.unique(bi[order], return_index=True)
    out[ub, 6:10] = P[np.nonzero(inb)[0][order][idx]]
    return out


def cmd_cores(a):
    ids = a.ids or ALL
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for sid, msg in pool.imap_unordered(core_one, ids):
            print(sid, msg, flush=True)


def cmd_build(a):
    EV.mkdir(parents=True, exist_ok=True)
    ids = a.ids or ALL
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.jobs) as pool:
            for sid, msg in pool.imap_unordered(build_one, ids):
                print(sid, msg, flush=True)
    else:
        for sid in ids:
            print(*build_one(sid), flush=True)


# ---------------------------------------------------------------- scoring (Dotti et al.'s matching)

def class_groups(e, pred, c, mem=None):
    """Events of class c: waves and puffs = touching basins of that class merged (connected components
    of the adjacency graph), sparks = single basins. -> number of events, event index per member basin
    (mem = basin ids, 1-based, of class c)."""
    mem = np.nonzero(pred == c)[0] + 1 if mem is None else mem
    adj = e.get("adj_w", e["adj"]) if c == 2 else e.get("adj_p", e["adj"]) if c == 3 else e["adj"]
    if c in (2, 3) and len(adj) and len(mem):
        ok = (pred[adj[:, 0] - 1] == c) & (pred[adj[:, 1] - 1] == c)
        A = adj[ok]
        idx = np.full(len(pred) + 1, -1)
        idx[mem] = np.arange(len(mem))
        g = coo_matrix((np.ones(len(A)), (idx[A[:, 0]], idx[A[:, 1]])), shape=(len(mem), len(mem)))
        return connected_components(g, directed=False)
    return len(mem), np.arange(len(mem))


def max_matching(p, g, k):
    """One-to-one: the most (prediction, labelled event) pairs with IoMin >= 0.5, each used once."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    p, g = p[k], g[k]
    if not len(p):
        return 0
    up, ip = np.unique(p, return_inverse=True)
    ug, ig = np.unique(g, return_inverse=True)
    M = csr_matrix((np.ones(len(ip)), (ip, ig)), shape=(len(up), len(ug)))
    return int((maximum_bipartite_matching(M, perm_type="column") >= 0).sum())


def score_movie(e, pred, classes=(1, 2, 3)):
    """pred: class per basin (0..3). Waves and puffs: touching basins of one class form one event.
    -> dict per class of tot_preds, tp_preds, ignored, tot_ys, tp_ys and a confusion row."""
    n = len(pred)
    out = {}
    io_base = e["pn"]
    for c in classes:
        mem = np.nonzero(pred == c)[0] + 1  # basin ids
        gys = np.nonzero(e["gcls"] == c)[0]
        r = dict(tot_preds=0, tp_preds=0, ignored=0, tot_ys=len(gys), tp_ys=0, tp_one=0)
        if len(mem):
            gid = np.full(n + 1, -1)
            ng, lab = class_groups(e, pred, c, mem)
            gid[mem] = lab
            gsize = np.bincount(lab, e["size"][mem], minlength=ng)
            gign = np.bincount(lab, e["ign"][mem], minlength=ng)
            k = gid[e["pb"]] >= 0
            pg, pgrp, pn = e["pg"][k], gid[e["pb"][k]], io_base[k]
            key = pgrp.astype(np.int64) * (len(e["gsize"]) + 1) + pg
            u, inv = np.unique(key, return_inverse=True)
            inter = np.bincount(inv, pn)
            ug, ugt = u // (len(e["gsize"]) + 1), u % (len(e["gsize"]) + 1)
            io = inter / np.minimum(gsize[ug], e["gsize"][ugt])
            m = io >= 0.5
            ug, ugt = ug[m], ugt[m]
            has = np.zeros(ng, bool)
            has[ug] = True
            right = np.zeros(ng, bool)
            right[ug[e["gcls"][ugt] == c]] = True
            r["tot_preds"] = ng
            r["tp_preds"] = int(right.sum())
            r["ignored"] = int(((~has) & (gign >= 0.5 * gsize)).sum())
            r["tp_ys"] = len(np.unique(ugt[e["gcls"][ugt] == c]))
            r["matched_gt"] = np.unique(ugt)  # labelled events (any class) matched by a class-c prediction
            r["tp_one"] = max_matching(ug, ugt, e["gcls"][ugt] == c)
        out[c] = r
    return out


def f1_table(movies, preds, classes=(1, 2, 3)):
    acc = {c: dict(tot_preds=0, tp_preds=0, ignored=0, tot_ys=0, tp_ys=0, tp_one=0) for c in classes}
    for sid in movies:
        r = score_movie(movies[sid], preds[sid], classes)
        for c in classes:
            for k in acc[c]:
                acc[c][k] += r[c][k]
    res = {}
    for c, v in acc.items():
        p = v["tp_preds"] / max(v["tot_preds"] - v["ignored"], 1)
        rc = v["tp_ys"] / max(v["tot_ys"], 1)
        po, ro = v["tp_one"] / max(v["tot_preds"] - v["ignored"], 1), v["tp_one"] / max(v["tot_ys"], 1)
        res[CLASSES[c]] = dict(precision=p, recall=rc, f1=2 * p * rc / max(p + rc, 1e-9),
                               f1_one=2 * po * ro / max(po + ro, 1e-9), **v)
    return res


# ---------------------------------------------------------------- classifiers

VIEW = dict(mask="basin", merge="touch")  # set from the command line (--mask, --merge)


RK_LOAD = False  # set True to load the MiniRocket features with the events


PHYS_FILES = ("rel", "sim", "phys", "plain")


def load_ev(sid, raw=False):
    """One movie's candidates. mask=core: matches and labels of the compact cores instead of whole
    basins; merge=near: waves and puffs merge basins that come within NEAR of each other, not only
    touching ones."""
    z = np.load(EV / f"{sid}.npz")
    e = {k: z[k] for k in z.files}
    if raw:
        return e
    if (EV / f"{sid}_site.npy").exists():
        e["site"] = np.load(EV / f"{sid}_site.npy")
    for nm in PHYS_FILES:  # beyond_afm/physics: release movie, simulated-event fits, release nets
        if (EV / f"{sid}_{nm}.npy").exists():
            e[nm] = np.load(EV / f"{sid}_{nm}.npy")
    if RK_LOAD and (EV / f"{sid}_rk.npy").exists():
        e["rk"] = np.load(EV / f"{sid}_rk.npy")
    e["sid"] = sid
    if VIEW["mask"] == "core":
        for k in ("size", "ign", "pb", "pg", "pn", "gsize", "gcls", "label"):
            e[k] = e[f"c_{k}"]
    if VIEW["merge"] == "near":
        e["adj"] = e["near"]
    elif VIEW["merge"] == "wnear":  # waves merge near pieces, puffs only touching ones
        e["adj_w"] = e["near"]
    return e


def neighbours(e, V, how="max"):
    """Per basin, the max (or sum) of V over the basins it touches (0 if none)."""
    n = len(V)
    a, b = e["adj"][:, 0] - 1, e["adj"][:, 1] - 1
    out = np.zeros((n,) + V.shape[1:], np.float32) if how == "sum" else np.full((n,) + V.shape[1:], -np.inf, np.float32)
    f = np.add.at if how == "sum" else np.maximum.at
    f(out, a, V[b])
    f(out, b, V[a])
    return np.where(np.isfinite(out), out, 0)


MOV_KEYS = ["b_fdhm", "b_fd20", "b_integral", "b_log_amp", "site_200"]
MOV_FOOT = ["log_peak", "fdhm", "dur"]


def _movie_summary(e, j=0):
    site, F, C = e["site"], e["foot"], e["cnn"][j]
    si = {k: i for i, k in enumerate(SITE)}
    fi = {k: i for i, k in enumerate(FOOT)}
    V = np.concatenate([site[:, [si[k] for k in MOV_KEYS]], F[:, [fi[k] for k in MOV_FOOT]]], 1).astype(np.float64)
    pe = C[:, :3].max(1)
    ref = pe >= 0.5
    if ref.sum() < 5:
        ref = np.zeros(len(pe), bool)
        ref[np.argsort(-pe)[:5]] = True
    R = V[ref]
    med = np.median(R, 0)
    p75 = np.percentile(R, 75, 0)
    summ = np.concatenate([[np.log1p(ref.sum()), np.log1p(len(pe)), C[ref, 2].mean(), C[ref, 0].mean(),
                            np.mean(R[:, 0] > 15)], med, p75])
    return summ, V, R, med


def movie_summary(e, j=0):
    """The movie-level summary of movie_context (21 numbers)."""
    return _movie_summary(e, j)[0]


def movie_context(e, j=0):
    """Movie-level context, the sparks version of the per-frame normalisation that helped on the Sun:
    the summary of the movie's likely events (CNN event probability >= 0.5, at least the top 5), and
    each candidate's place among them (difference from their median, and quantile). Cells differ: the
    share of puffs among local events runs from 0 to 65 % across the 43 movies."""
    summ, V, R, med = _movie_summary(e, j)
    rel = V - med
    q = np.stack([np.searchsorted(np.sort(R[:, i]), V[:, i]) / len(R) for i in range(V.shape[1])], 1)
    return np.concatenate([np.broadcast_to(summ, (len(V), len(summ))), rel, q], 1).astype(np.float32)


def features(e, kind, j=0):
    X = [e["foot"]]
    if "cnn" in kind:
        X.append(e["cnn"][j])
    if "prop" in kind.split("+"):
        X.append(e["prop"])
    if "coarse" in kind.split("+"):  # the coarse component each basin sits in, at three levels
        for k in range(len(COARSE_LEVELS)):
            comp = e[f"coarse{k}"]
            C = np.vstack([np.full((1, len(CFEATS)), -1, np.float32), e[f"coarse{k}_x"]])
            X.append(C[comp])
    if "site" in kind.split("+"):
        X.append(e["site"])
    if "mov" in kind.split("+"):
        X.append(movie_context(e, j))
    for nm in PHYS_FILES:
        if nm in kind.split("+"):
            X.append(e[nm])
    for nm in ("gbm1", "sf1"):
        if nm in kind.split("+"):
            X.append(set_aggregates(e, nm))
    if "ctx" in kind:  # the touching basins: how many, how big, how bright, how long, their CNN scores
        F = e["foot"]
        fi = {k: i for i, k in enumerate(FOOT)}
        one = np.ones((len(F), 1), np.float32)
        X += [np.log1p(neighbours(e, one, "sum")), np.log1p(neighbours(e, np.exp(F[:, [fi["log_vol"]]]), "sum")),
              neighbours(e, F[:, [fi["log_peak"], fi["fdhm"], fi["fwhm_x"], fi["dur"]]]) - F[:, [fi["log_peak"], fi["fdhm"], fi["fwhm_x"], fi["dur"]]]]
        if "cnn" in kind:
            X.append(neighbours(e, e["cnn"][j][:, :3]))
    return np.concatenate(X, 1)


def train_labels(e, mode):
    """Training labels. clean: a 'nothing' basin that overlaps a labelled event by >= 10 % of its own
    volume is left out (an edge basin of a puff or wave: part event, part background)."""
    y = e["label"].astype(np.int64)
    if mode == "clean":
        frac = np.zeros(len(y) + 1)
        np.maximum.at(frac, e["pb"], e["pn"] / np.maximum(e["size"][e["pb"]], 1))
        y = np.where((y == 0) & (frac[1:] >= 0.1), -1, y)
    return y


def make_model(kind, seed=0):
    if kind == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"))
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                          class_weight="balanced", random_state=seed)


def cmd_train(a):
    """3 out-of-fold models score the training movies; a model on all 30 scores validation and test
    (averaged over the 3 fold-CNN score sets when the CNN features are used)."""
    (EP / a.name).mkdir(parents=True, exist_ok=True)
    E = {s: load_ev(s) for s in ALL}
    if a.model == "oracle":  # the labels themselves: the ceiling of these candidates, and a check of the scorer
        for s in ALL:
            np.save(EP / a.name / f"{s}.npy", np.eye(4, dtype=np.float32)[np.maximum(E[s]["label"], 0)])
        return
    for k in [-1, 0, 1, 2]:
        tr = [s for s in TRAIN if fold_of(s) != k]
        X = np.concatenate([features(E[s], a.feats) for s in tr])
        y = np.concatenate([train_labels(E[s], a.labels) for s in tr])
        X, y = X[y >= 0], y[y >= 0]
        t0 = time.time()
        m = make_model(a.model, a.seed).fit(X, y)
        targets = [s for s in TRAIN if fold_of(s) == k] if k >= 0 else list(VAL) + list(TEST)
        for s in targets:
            nj = len(E[s]["cnn"]) if "cnn" in a.feats else 1
            P = np.mean([m.predict_proba(features(E[s], a.feats, j)) for j in range(nj)], 0)
            np.save(EP / a.name / f"{s}.npy", P.astype(np.float32))
        print(f"{a.name} fold {k}: {len(y)} candidates, classes {np.bincount(y, minlength=4).tolist()} "
              f"({time.time() - t0:.0f} s)", flush=True)
    json.dump(dict(model=a.model, feats=a.feats, seed=a.seed, labels=a.labels), open(EP / a.name / "meta.json", "w"))


# ---------------------------------------------------------------- cuts

def assign(P, cuts):
    """Class per candidate: among classes whose probability passes its cut, the most probable; else 0."""
    Q = np.where(P[:, 1:] >= np.asarray(cuts)[None], P[:, 1:], -1)
    c = np.argmax(Q, 1) + 1
    return np.where(Q.max(1) >= 0, c, 0)


def to_rank(P):
    """-log10(share of the pool's candidates at or above), per class (pooled over the given movies)."""
    R = np.zeros_like(P)
    for c in (1, 2, 3):
        s = np.sort(P[:, c])
        R[:, c] = -np.log10((len(s) - np.searchsorted(s, P[:, c], side="left")) / len(s))
    return R


def pool_scores(name, ids, by):
    P = {s: np.load(EP / name / f"{s}.npy") for s in ids}
    if by == "prob":
        return P
    allp = np.concatenate([P[s] for s in ids])
    R = to_rank(allp)
    out, i = {}, 0
    for s in ids:
        out[s] = R[i:i + len(P[s])]
        i += len(P[s])
    return out


OBJ = "f1"  # cut search objective: f1 (Dotti et al.'s rule) or f1_one (one-to-one)


def search_cuts(E, P, grid, passes=3):
    cuts = [grid[len(grid) // 2]] * 3
    for _ in range(passes):
        for ci in range(3):
            best = (-1, cuts[ci])
            for g in grid:
                cc = list(cuts)
                cc[ci] = g
                res = f1_table(E, {s: assign(P[s], cc) for s in E}, (ci + 1,))
                f = res[CLASSES[ci + 1]][OBJ]
                if f > best[0] + 1e-9:
                    best = (f, g)
            cuts[ci] = best[1]
    return cuts


def cmd_cuts(a):
    E = {s: load_ev(s) for s in ALL}
    choose = {"34": list(TRAIN) + list(VAL), "val": list(VAL), "train": list(TRAIN)}[a.choose]
    if a.by == "prob":
        grid = np.round(np.r_[np.arange(0.05, 0.95, 0.05), 0.95, 0.97, 0.98, 0.99], 3)
        Pc = {}
        for pool in ([TRAIN, VAL] if a.choose == "34" else [choose]):
            Pc.update(pool_scores(a.name, pool, "prob"))
        Pt = pool_scores(a.name, TEST, "prob")
    else:  # rank: each pool (30 training, 4 validation, 9 test movies) ranked within itself
        grid = np.round(np.arange(0.2, 4.001, 0.05), 3)
        Pc = {}
        for pool in ([TRAIN, VAL] if a.choose == "34" else [choose]):
            Pc.update(pool_scores(a.name, pool, "rank"))
        Pt = pool_scores(a.name, TEST, "rank")
    Ec = {s: E[s] for s in choose}
    cuts = search_cuts(Ec, {s: Pc[s] for s in choose}, grid)
    rc = f1_table(Ec, {s: assign(Pc[s], cuts) for s in choose})
    rt = f1_table({s: E[s] for s in TEST}, {s: assign(Pt[s], cuts) for s in TEST})
    tag = f"{a.name}_{a.choose}_{a.by}" + ("" if (VIEW["mask"], VIEW["merge"], OBJ) == ("basin", "touch", "f1")
                                         else f"_{VIEW['mask']}_{VIEW['merge']}_{OBJ}")
    rows = []
    for part, r in (("choose", rc), ("test", rt)):
        for cname, v in r.items():
            rows.append(dict(tag=tag, part=part, cls=cname, cut=cuts[list(CLASSES.values()).index(cname)],
                             **{k: v[k] for k in ("precision", "recall", "f1", "f1_one", "tot_preds", "tp_preds", "tot_ys",
                                                  "tp_ys", "tp_one")}))
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False), flush=True)
    for key, nm in (("f1", "paper rule"), ("f1_one", "one-to-one")):
        avg = np.mean([rt[c][key] for c in rt])
        print(f"{tag}: test F1 ({nm}) sparks {rt['sparks'][key]:.3f} waves {rt['waves'][key]:.3f} "
              f"puffs {rt['puffs'][key]:.3f} average {avg:.3f}", flush=True)
    f = OUT / "events_cuts.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    if len(old):
        old = old[old.tag != tag]
    pd.concat([old, df]).to_csv(f, index=False)
    if a.masks:
        write_masks(E, Pt, cuts, OUT / "masks" / f"ev_{tag}")


def write_masks(E, Pt, cuts, out):
    return write_masks_pred(E, {s: assign(Pt[s], cuts) for s in TEST}, out)


# ---------------------------------------------------------------- second stage: decide merged puff events

GROUP_FEATS = ["log_n", "log_vol", "t_span", "y_span", "x_span", "r_max_sp", "r_max_wv", "r_max_pf", "r_mean_pf",
               "r_mean_sp", "max_log_peak", "mean_log_peak", "max_fdhm", "max_fd20", "max_fwhm_x", "max_dur",
               "max_site_all", "max_site_100", "cnn_max_pf", "cnn_mean_pf", "cnn_max_sp", "share_top_pf"]


def group_table(e, R, cuts, c=3):
    """Merged events of class c under a stage-1 assignment (R: rank scores, comparable across pools).
    -> features (ng, k), label (1 = matches a labelled event of class c, 0 = not, -1 = mostly undefined),
    member basin ids, event index per member."""
    pred = assign(R, cuts)
    mem = np.nonzero(pred == c)[0] + 1
    ng, lab = class_groups(e, pred, c, mem)
    if ng == 0:
        return np.zeros((0, len(GROUP_FEATS)), np.float32), np.zeros(0, int), mem, lab
    b = mem - 1
    F = e["foot"]
    fi = {k: i for i, k in enumerate(FOOT)}
    n = np.bincount(lab, minlength=ng)

    def gmax(v):
        o = np.full(ng, -np.inf)
        np.maximum.at(o, lab, v)
        return o

    def gmin(v):
        o = np.full(ng, np.inf)
        np.minimum.at(o, lab, v)
        return o

    def gmean(v):
        return np.bincount(lab, v, minlength=ng) / n

    pk = e["peaks"][b].astype(float)
    t0, t1 = gmin(pk[:, 0] - F[b, fi["rise20"]]), gmax(pk[:, 0] + F[b, fi["decay20"]])
    cnn = e["cnn"][:, b].mean(0)
    X = np.c_[np.log(n), np.log(np.bincount(lab, e["size"][mem], minlength=ng)), t1 - t0,
              gmax(pk[:, 1]) - gmin(pk[:, 1]), gmax(pk[:, 2]) - gmin(pk[:, 2]),
              gmax(R[b, 1]), gmax(R[b, 2]), gmax(R[b, 3]), gmean(R[b, 3]), gmean(R[b, 1]),
              gmax(F[b, fi["log_peak"]]), gmean(F[b, fi["log_peak"]]), gmax(F[b, fi["fdhm"]]), gmax(F[b, fi["fd20"]]),
              gmax(F[b, fi["fwhm_x"]]), gmax(F[b, fi["dur"]]), gmax(F[b, fi["site_all"]]), gmax(F[b, fi["site_100"]]),
              gmax(cnn[:, 2]), gmean(cnn[:, 2]), gmax(cnn[:, 0]), gmean((np.argmax(cnn[:, 7:11], 1) == 3).astype(float))]
    # labels: Dotti et al.'s rule on the merged event
    gid = np.full(len(pred) + 1, -1)
    gid[mem] = lab
    k = gid[e["pb"]] >= 0
    key = gid[e["pb"][k]].astype(np.int64) * (len(e["gsize"]) + 1) + e["pg"][k]
    u, inv = np.unique(key, return_inverse=True)
    inter = np.bincount(inv, e["pn"][k])
    ug, ugt = u // (len(e["gsize"]) + 1), u % (len(e["gsize"]) + 1)
    gsize = np.bincount(lab, e["size"][mem], minlength=ng)
    io = inter / np.minimum(gsize[ug], e["gsize"][ugt])
    m = io >= 0.5
    y = np.zeros(ng, int)
    y[ug[m & (e["gcls"][ugt] == c)]] = 1
    has = np.zeros(ng, bool)
    has[ug[m]] = True
    gign = np.bincount(lab, e["ign"][mem], minlength=ng)
    y[(~has) & (gign >= 0.5 * gsize)] = -1
    return X.astype(np.float32), y, mem, lab


def stage2_assign(R, cuts, mem, lab, q, cut2):
    """Final classes: stage-1 assignment, then each merged puff event whose stage-2 score q is below cut2
    is dropped; its basins become sparks where their spark score passes the spark cut."""
    pred = assign(R, cuts)
    if len(mem):
        bad = q[lab] < cut2
        b = mem[bad] - 1
        pred[b] = np.where(R[b, 1] >= cuts[0], 1, 0)
    return pred


def cmd_groups(a):
    """Stage 2 on top of stage-1 event probabilities (--name): merged puff events under a loose puff cut
    (the stage-1 34-movie rank cut minus --loosen) get their own features and a boosting classifier
    (3 folds out-of-fold on the training movies, all 30 for validation and test); the stage-2 cut is a
    share of events, chosen on the 34 movies for the average F1 of the three classes."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    E = {s: load_ev(s) for s in ALL}
    d = pd.read_csv(OUT / "events_cuts.csv")
    tag = f"{a.name}_34_rank"
    cuts = [float(d[(d.tag == tag) & (d.part == "test") & (d.cls == cn)].cut.iloc[0]) for cn in CLASSES.values()]
    cuts[2] -= a.loosen
    R = {}
    for pool in (TRAIN, VAL, TEST):
        R.update(pool_scores(a.name, pool, "rank"))
    G = {s: group_table(E[s], R[s], cuts) for s in ALL}
    Q = {}
    for k in [-1, 0, 1, 2]:
        tr = [s for s in TRAIN if fold_of(s) != k]
        X = np.concatenate([G[s][0] for s in tr])
        y = np.concatenate([G[s][1] for s in tr])
        X, y = X[y >= 0], y[y >= 0]
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=7, l2_regularization=1.0,
                                           class_weight="balanced", random_state=a.seed).fit(X, y)
        for s in ([s for s in TRAIN if fold_of(s) == k] if k >= 0 else list(VAL) + list(TEST)):
            Q[s] = m.predict_proba(G[s][0])[:, 1] if len(G[s][0]) else np.zeros(0)
        if k < 0:
            print(f"stage 2: {len(y)} merged puff events on the training movies, {y.sum()} on a labelled puff "
                  f"(stage-1 cuts {np.round(cuts, 2).tolist()})", flush=True)
    # rank the stage-2 scores within each pool
    for pool in (TRAIN, VAL, TEST):
        allq = np.concatenate([Q[s] for s in pool])
        srt = np.sort(allq)
        for s in pool:
            Q[s] = -np.log10((len(srt) - np.searchsorted(srt, Q[s], side="left")) / max(len(srt), 1)) if len(Q[s]) else Q[s]
    choose = list(TRAIN) + list(VAL)
    best = None
    for c2 in np.r_[-1.0, np.arange(0.0, 2.51, 0.05)]:
        r = f1_table({s: E[s] for s in choose},
                     {s: stage2_assign(R[s], cuts, G[s][2], G[s][3], Q[s], c2) for s in choose})
        f = np.mean([v["f1"] for v in r.values()])
        if best is None or f > best[0] + 1e-9:
            best = (f, c2, r)
    f, c2, rc = best
    rt = f1_table({s: E[s] for s in TEST}, {s: stage2_assign(R[s], cuts, G[s][2], G[s][3], Q[s], c2) for s in TEST})
    print(f"34 movies: " + " ".join(f"{k} {v['f1']:.3f}" for k, v in rc.items()) + f" (stage-2 cut {c2:.2f})")
    print(f"{a.name}+groups loosen {a.loosen}: test F1 " + " ".join(f"{k} {v['f1']:.3f}" for k, v in rt.items()) +
          f" average {np.mean([v['f1'] for v in rt.values()]):.3f}", flush=True)
    if a.masks:
        Pt = {s: R[s] for s in TEST}
        out = OUT / "masks" / f"ev_{a.name}_groups"
        write_masks_pred(E, {s: stage2_assign(R[s], cuts, G[s][2], G[s][3], Q[s], c2) for s in TEST}, out)


def write_masks_pred(E, preds, out):
    """Instance volumes for dotti_metric.py, built exactly as the scorer sees them: per class, each event
    (a basin, or a merged group of wave / puff basins) is the union of its basins (or cores)."""
    out.mkdir(parents=True, exist_ok=True)
    for s in TEST:
        L = np.load(EV / (f"{s}_cores.npz" if VIEW["mask"] == "core" else f"{s}_basins.npz"))["L"]
        pred = preds[s]
        res = {}
        for c, cname in CLASSES.items():
            mem = np.nonzero(pred == c)[0] + 1
            ng, lab = class_groups(E[s], pred, c, mem)
            lut = np.zeros(len(pred) + 1, np.int32)
            lut[mem] = lab + 1
            res[cname] = lut[L]
        np.savez_compressed(out / f"{s}.npz", **res)
    print("masks ->", out, flush=True)


def feats_kind(k):
    parts = k.split("+")
    if parts[0] != "foot" or not set(parts[1:]) <= {"cnn", "ctx", "prop", "gbm1", "sf1", "coarse", "site", "mov", *PHYS_FILES}:
        raise argparse.ArgumentTypeError(f"bad feature set {k!r}")
    return k


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["build", "cores", "markmap", "prop", "pairs", "coarse", "site", "rocket", "train", "cuts", "groups"])
    p.add_argument("--loosen", type=float, default=0.0, help="groups: stage-1 puff cut lowered by this (rank units)")
    p.add_argument("--ids", nargs="*")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--model", default="gb", choices=["lr", "gb", "oracle"])
    p.add_argument("--feats", default="foot", type=feats_kind,
                   help="foot plus any of cnn, ctx, prop, gbm1, sf1 joined by '+', e.g. foot+cnn+ctx+prop")
    p.add_argument("--labels", default="plain", choices=["plain", "clean"])
    p.add_argument("--name", default="ev_gb")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--choose", default="34", choices=["34", "val", "train"])
    p.add_argument("--by", default="prob", choices=["prob", "rank"])
    p.add_argument("--masks", action="store_true")
    p.add_argument("--mask", default="basin", choices=["basin", "core"], help="event mask: whole basin or its core")
    p.add_argument("--merge", default="touch", choices=["touch", "near", "wnear"],
                   help="waves/puffs: merge touching or near basins (wnear: near for waves, touching for puffs)")
    p.add_argument("--obj", default="f1", choices=["f1", "f1_one"], help="cuts: Dotti et al.'s F1 or one-to-one F1")
    a = p.parse_args(argv)
    global OBJ
    VIEW.update(mask=a.mask, merge=a.merge)
    OBJ = a.obj
    {"build": cmd_build, "cores": cmd_cores, "markmap": cmd_markmap, "prop": cmd_prop, "pairs": cmd_pairs, "coarse": cmd_coarse, "site": cmd_site, "rocket": cmd_rocket, "train": cmd_train, "cuts": cmd_cuts, "groups": cmd_groups}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
