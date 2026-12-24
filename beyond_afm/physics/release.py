"""Look at calcium movies as physics: point releases that diffuse and decay (see README.md).

    python release.py calib                 # D and k from the decay of averaged sparks -> physics.json
    python release.py kappa                 # sparsity of the inversion, by predicting held-out pixels
    python release.py invert [--jobs 4]     # release movies -> release/<sid>.npy
    python release.py feats [--jobs 4]      # per candidate: what its release looks like -> events/<sid>_rel.npy
    python release.py bank [--jobs 4]       # per candidate: simulated events fitted, forwards and backwards
                                            #   -> events/<sid>_sim.npy

Units: pixels (0.2 um) and frames (6.8 ms). Signal: Z of sparks_real/common.py (rise over a slow
baseline in units of each pixel's noise) minus 0.524, which puts the noise at mean 0 (the baseline is a
30th percentile, 0.524 sigma below the mean of Gaussian noise).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sparks_real"))
from common import ALL, OUT, TRAIN, load, smooth  # noqa: E402

EV = OUT / "events"
REL = OUT / "release"
PHYS = OUT / "physics.json"
OFF = 0.524
S0 = 2.0  # width (sigma, px) of a release site as the microscope shows it at the moment of release
REC = 91 / 6.8  # frames: recovery time constant of a release site (Sobie et al. 2005, 91 ms)


def Zc(sid):
    return np.load(OUT / "z" / f"{sid}.npy").astype(np.float32) - OFF


# ---------------------------------------------------------------- D and k

def mean_spark(ids, tw=(12, 30), hw=24):
    """Average movie of the labelled sparks of ids, aligned at their brightest voxel. The model is
    linear, so the average of many sparks obeys the same equation as each one."""
    acc, n = 0, 0
    for sid in ids:
        Z = Zc(sid)
        S = smooth(Z)
        _, cls, ev = load(sid)
        sp = np.where(cls == 1, ev, 0)
        busy = (cls > 0)
        for i, sl in enumerate(ndimage.find_objects(sp)):
            if sl is None:
                continue
            m = sp[sl] == i + 1
            k = np.unravel_index(np.argmax(np.where(m, S[sl], -np.inf)), m.shape)
            t, y, x = (s.start + q for s, q in zip(sl, k))
            if t < tw[0] or t + tw[1] >= len(Z) or y < hw or y + hw >= Z.shape[1] or x < hw or x + hw >= Z.shape[2]:
                continue
            w = (slice(t - tw[0], t + tw[1] + 1), slice(y - hw, y + hw + 1), slice(x - hw, x + hw + 1))
            other = busy[w] & (ev[w] != i + 1)
            if other.mean() > 0.02:
                continue
            acc = acc + Z[w]
            n += 1
    return acc / max(n, 1), n


def gauss_op(X, sy, sx):
    return ndimage.gaussian_filter(X, (0, sy, sx), mode="constant")


def cmd_calib(a):
    from scipy.optimize import minimize
    M, n = mean_spark(TRAIN)
    M = M - M[:6].mean(0, keepdims=True)
    pk = 12
    res = {}
    for t0 in (2, 3, 4):
        def cost(p, full=False):
            Dy, Dx, k = np.exp(p)
            c, tot = 0.0, 0.0
            for lag in (1, 2, 4, 6):
                A = M[pk + t0:pk + 16]
                P = np.exp(-k * lag) * gauss_op(A[:-lag], np.sqrt(2 * Dy * lag), np.sqrt(2 * Dx * lag))
                c += ((A[lag:] - P) ** 2).sum()
                tot += (A[lag:] ** 2).sum()
            return 1 - c / tot if full else c
        r = minimize(cost, np.log([2.0, 2.0, 0.2]), method="Nelder-Mead", options=dict(maxiter=400))
        Dy, Dx, k = np.exp(r.x)
        res[t0] = dict(Dy=Dy, Dx=Dx, k=k, r2=cost(r.x, True))
        print(f"from {t0} frames after the peak ({n} sparks): Dy {Dy:.2f} Dx {Dx:.2f} px2/frame "
              f"= {Dy * .04 / .0068:.1f}, {Dx * .04 / .0068:.1f} um2/s; k {k:.3f}/frame = {k / .0068:.0f}/s; R2 {res[t0]['r2']:.4f}")
    # naive check: no diffusion
    def cost0(p):
        k = np.exp(p[0])
        A = M[pk + 3:pk + 16]
        return sum(((A[l:] - np.exp(-k * l) * A[:-l]) ** 2).sum() for l in (1, 2, 4, 6)) / sum((A[l:] ** 2).sum() for l in (1, 2, 4, 6))
    r0 = minimize(cost0, [np.log(.2)], method="Nelder-Mead")
    print(f"decay without spreading: R2 {1 - r0.fun:.4f}")
    prof = M[:, 24, 24]
    print("time course at the site:", np.round(prof, 2).tolist())
    np.save(OUT / "mean_spark.npy", M.astype(np.float32))
    json.dump(dict(**{k: float(v) for k, v in res[3].items()}, n=n, kappa=None), open(PHYS, "w"))


# ---------------------------------------------------------------- the forward model and its inverse

class Forward:
    """x_t = a G x_{t-1} + h * q_t on a padded frame, by FFT in space and recursion in time; adj is its adjoint."""

    def __init__(self, shape, ph, pad=(16, 32)):
        import torch
        self.torch = torch
        self.T, self.H, self.W = shape
        self.py, self.px = self.H + pad[0], self.W + pad[1]
        fy = torch.fft.fftfreq(self.py)[:, None]
        fx = torch.fft.rfftfreq(self.px)[None]
        w2y, w2x = (2 * np.pi * fy) ** 2, (2 * np.pi * fx) ** 2
        self.a = torch.exp(-ph["k"] - ph["Dy"] * w2y - ph["Dx"] * w2x).float()
        self.h = torch.exp(-0.5 * S0 ** 2 * (w2y + w2x)).float()
        self.L = float((self.h / (1 - self.a)).max() ** 2)
        imp = torch.zeros(1, self.py, self.px)
        imp[0, self.py // 2, self.px // 2] = 1
        f = torch.fft.rfft2(imp) * self.h
        nrm = 0.0
        for _ in range(200):
            nrm += float((torch.fft.irfft2(f, s=(self.py, self.px)) ** 2).sum())
            f = f * self.a
        self.colnorm = nrm ** 0.5  # size of the fluorescence trace of a unit release

    def fwd(self, q):
        t = self.torch
        f = t.fft.rfft2(q, s=(self.py, self.px)) * self.h
        for i in range(1, len(f)):
            f[i] += self.a * f[i - 1]
        return t.fft.irfft2(f, s=(self.py, self.px))[:, :self.H, :self.W]

    def adj(self, r):
        t = self.torch
        f = t.fft.rfft2(r, s=(self.py, self.px))
        for i in range(len(f) - 2, -1, -1):
            f[i] += self.a * f[i + 1]
        return t.fft.irfft2(f * self.h, s=(self.py, self.px))[:, :self.H, :self.W]


def invert(Z, ph, kappa, iters=120, mask=None):
    """argmin_{q >= 0} 1/2 |m (Z - A q)|^2 + kappa |A e| sum q, by FISTA with restart."""
    import torch
    A = Forward(Z.shape, ph)
    z = torch.from_numpy(np.asarray(Z, np.float32))
    m = None if mask is None else torch.from_numpy(mask.astype(np.float32))
    lam = kappa * A.colnorm * (1 if mask is None else float(np.sqrt(mask.mean())))
    step = 1 / A.L
    q = torch.zeros_like(z)
    y, s = q, 1.0
    for i in range(iters):
        r = A.fwd(y) - z
        if m is not None:
            r = r * m
        qn = (y - step * (A.adj(r) + lam)).clamp_(min=0)
        if float(((y - qn) * (qn - q)).sum()) > 0:
            s = 1.0
        sn = (1 + (1 + 4 * s * s) ** 0.5) / 2
        y = qn + (s - 1) / sn * (qn - q)
        q, s = qn, sn
    return q.numpy(), A.fwd(q).numpy()


def cmd_kappa(a):
    """Settings by physics alone: a random half of 3 x 3 px x 2 frame blocks is hidden, the release movie is
    inferred from the rest, and must predict the hidden half."""
    import torch
    torch.set_num_threads(2)
    ph = json.load(open(PHYS))
    out = {}
    for sid in TRAIN[::5]:
        Z = Zc(sid)[100:260, :, 128:384]
        rng = np.random.default_rng(0)
        T, H, W = Z.shape
        m = rng.random((T // 2 + 1, H // 3 + 1, W // 3 + 1)) < 0.5
        m = np.kron(m, np.ones((2, 3, 3), bool))[:T, :H, :W]
        v0 = (Z[~m] ** 2).mean()
        for kap in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            t0 = time.time()
            q, x = invert(Z, ph, kap, 80, m)
            d = v0 - ((Z - x)[~m] ** 2).mean()
            out.setdefault(kap, []).append(d)
            print(f"{sid} kappa {kap}: hidden-pixel variance explained {d:.4f} of {v0:.4f}; share of voxels with release "
                  f"{(q > 1e-3).mean():.4f} ({time.time() - t0:.0f} s)", flush=True)
    s = {k: float(np.mean(v)) for k, v in out.items()}
    rel = {k: float(np.mean([v[i] / max(o[i] for o in out.values()) for i in range(len(v))])) for k, v in out.items()}
    print("mean share of the best", rel)
    ph["kappa"] = max(rel, key=rel.get)
    ph["kappa_table"] = {str(k): v for k, v in s.items()}
    json.dump(ph, open(PHYS, "w"))
    print("kappa", ph["kappa"])


def inv_one(sid):
    import torch
    torch.set_num_threads(1)
    f = REL / f"{sid}.npz"
    if f.exists():
        return sid, "cached"
    ph = json.load(open(PHYS))
    t0 = time.time()
    Z = Zc(sid)
    q, x = invert(Z, ph, ph["kappa"], 120)
    np.savez_compressed(f, q=q.astype(np.float16), x=x.astype(np.float16))
    return sid, f"{Z.shape}: release in {(q > 1e-3).mean():.4f} of voxels, variance {Z.var():.2f} -> {(Z - x).var():.2f} ({time.time() - t0:.0f} s)"


def pool_run(fn, a):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        for sid, msg in pool.imap_unordered(fn, a.ids or ALL):
            print(sid, msg, flush=True)


# ---------------------------------------------------------------- what a candidate's release looks like

RFEATS = ["r_log_total", "r_log_peak", "r_dur_eff", "r_t1090", "r_area_eff", "r_wx", "r_wy", "r_lag", "r_speed", "r_r2",
          "r_foci", "r_explained", "r_log_gain", "r_before", "r_after", "r_ready", "r_ring", "r_ring_early", "r_ring_asym",
          "r_share", "r_first", "r_compact"]


def basins_of(sid, S):
    import events as ev
    pts = np.load(OUT / "allmarks" / f"{sid}.npz")["pts"]
    return ev.basins(S, pts)[0]


def rel_one(sid):
    f = EV / f"{sid}_rel.npy"
    if f.exists():
        return sid, "cached"
    t0 = time.time()
    e = np.load(EV / f"{sid}.npz")
    z = np.load(REL / f"{sid}.npz")
    q, x = z["q"].astype(np.float32), z["x"].astype(np.float32)
    Z = Zc(sid)
    S = smooth(Z + OFF)
    L = basins_of(sid, S)
    assert L.max() == len(e["foot"])
    out = np.zeros((len(e["foot"]), len(RFEATS)), np.float32)
    T, H, W = q.shape
    qs = ndimage.gaussian_filter(q, (0.7, 1.5, 1.5))
    gain = Z ** 2 - (Z - x) ** 2
    for i, sl in enumerate(ndimage.find_objects(L)):
        if sl is None:
            continue
        pt, py, px = e["peaks"][i]
        # the release starts before the fluorescence peaks and may lie just outside the bright region
        g = tuple(slice(max(0, s.start - p), min(n, s.stop + r)) for s, p, r, n in zip(sl, (4, 1, 1), (0, 1, 1), (T, H, W)))
        lab = L[g]
        m = (lab == i + 1)
        m[:-4] |= m[4:] & (lab[:-4] == 0)
        v = q[g] * m
        tot = v.sum()
        o = out[i]
        o[0] = np.log(tot + 0.01)
        o[1] = np.log((qs[g] * m).max() + 0.001)
        if tot > 0:
            rt = v.sum((1, 2))
            tt = np.arange(len(rt))
            c = np.cumsum(rt) / tot
            o[2] = rt.sum() ** 2 / (rt ** 2).sum()
            o[3] = np.searchsorted(c, 0.9) - np.searchsorted(c, 0.1) + 1
            A = v.sum(0)
            o[4] = A.sum() ** 2 / (A ** 2).sum()
            yy, xx = np.mgrid[:A.shape[0], :A.shape[1]]
            my, mx = (A * yy).sum() / tot, (A * xx).sum() / tot
            o[5] = np.sqrt((A * (xx - mx) ** 2).sum() / tot)
            o[6] = np.sqrt((A * (yy - my) ** 2).sum() / tot)
            mt = (rt * tt).sum() / tot
            o[7] = pt - g[0].start - mt
            vt = (rt * (tt - mt) ** 2).sum() / tot
            cx = v.sum(1)  # (t, x)
            X = np.arange(cx.shape[1])
            cov = (cx * (tt[:, None] - mt) * (X[None] - mx)).sum() / tot
            vx = max(o[5] ** 2, 1e-6)
            o[8] = min(abs(cov) / max(vt, 0.1), 20)
            o[9] = cov ** 2 / (max(vt, 0.1) * vx)
            As = ndimage.gaussian_filter(A, 1.0)
            o[10] = ((As == ndimage.maximum_filter(As, 7)) & (As > 0.3 * As.max())).sum()
            o[20] = pt - g[0].start - np.searchsorted(c, 0.1)
            o[21] = v[max(0, int(mt) - 2):int(mt) + 3].sum() / tot
        core = L[sl] == i + 1
        o[11] = np.clip(x[sl][core].sum() / max((Z[sl][core]).sum(), 1e-3), -1, 2)
        o[12] = np.log(max(gain[sl][core].sum(), 0) + 1)
        ys, xs = slice(max(0, py - 3), py + 4), slice(max(0, px - 3), px + 4)
        site = q[:, ys, xs].sum((1, 2))
        o[13] = np.log(site[max(0, pt - 60):max(0, pt - 10)].sum() + 0.1)
        o[14] = np.log(site[pt + 5:pt + 60].sum() + 0.1)
        past = site[max(0, pt - 100):max(0, pt - 6)]
        if len(past):  # how refilled the site should be: 1 = rested
            dt = np.arange(len(past), 0, -1) + 5
            o[15] = np.exp(-(past * np.exp(-dt / REC)).sum() / max(tot, 1.0))
        else:
            o[15] = 1
        ylo, yhi = max(0, py - 8), py + 9
        xl, xr = slice(max(0, px - 24), max(0, px - 7)), slice(px + 8, px + 25)
        now, early = slice(max(0, pt - 5), pt + 3), slice(max(0, pt - 20), max(0, pt - 5))
        l1, r1 = q[now, ylo:yhi, xl].sum(), q[now, ylo:yhi, xr].sum()
        l0, r0 = q[early, ylo:yhi, xl].sum(), q[early, ylo:yhi, xr].sum()
        o[16], o[17] = np.log(l1 + r1 + 0.1), np.log(l0 + r0 + 0.1)
        o[18] = abs(l0 - r0) / (l0 + r0 + 0.5)
        o[19] = tot / (tot + l1 + r1 + 0.1)
    np.save(f, out)
    return sid, f"{len(out)} candidates ({time.time() - t0:.0f} s)"


# ---------------------------------------------------------------- trial by simulation, arrow of time

BT, BY, BX = 40, 10, 20  # window half-sizes (frames, px, px), binned 2 x 2 px
DUR = (1, 2, 3, 5, 8, 13, 21, 34, 55)
DEPTH = (0.0, 4.0, 8.0)  # px out of the focal plane (0, 0.8, 1.6 um)
SZ = 3.0                 # axial blur of the microscope (sigma, px): 1.4 um FWHM (Kong et al. 2013)
SPEED = (0.5, 1.0, 2.0, 4.0)


def grid():
    t = np.arange(-BT, BT + 1)
    y = np.arange(-BY, BY, 2) + 0.5
    x = np.arange(-BX, BX, 2) + 0.5
    return t, y, x


def point_event(dur, z0, onset, ph, shape="box"):
    """Fluorescence of a point source open for dur frames from onset, z0 px out of focus: the sum over past
    release of a spreading 3D Gaussian, seen through the microscope's own axial and lateral blur.
    Pumping is k minus what the spread out of the plane already takes away."""
    t, y, x = grid()
    F = np.zeros((len(t), len(y), len(x)), np.float64)
    D, sub = 0.5 * (ph["Dy"] + ph["Dx"]), 3
    k3 = ph["k3"]
    for j in range(int(dur * sub * (1 if shape == "box" else 4))):
        u = (j + 0.5) / sub
        w = 1.0 if shape == "box" else np.exp(-u / dur)
        age = t - onset - u
        ok = age > 0
        s2 = S0 ** 2 + 2 * D * age[ok]
        z2 = SZ ** 2 + 2 * D * age[ok]
        amp = w * np.exp(-k3 * age[ok]) / s2 / np.sqrt(z2) * np.exp(-z0 ** 2 / 2 / z2)
        F[ok] += amp[:, None, None] * np.exp(-y[None, :, None] ** 2 / 2 / s2[:, None, None]) * np.exp(-x[None, None] ** 2 / 2 / s2[:, None, None])
    return F


def wave_event(v, dur, onset, ph):
    """A front along y that moves in x at v px per frame, each place releasing for dur frames (v = None:
    everywhere at once)."""
    t, y, x = grid()
    F = np.zeros((len(t), len(x)), np.float64)
    D, k = ph["Dx"], ph["k"]
    X = np.arange(-90, 91, 2.0)
    for j in range(int(dur * 2)):
        u = (j + 0.5) / 2
        for xs in X:
            t0 = onset + u + (xs / v if v else 0)
            age = t - t0
            ok = age > 0
            s2 = S0 ** 2 + 2 * D * age[ok]
            F[ok] += (np.exp(-k * age[ok]) / np.sqrt(s2))[:, None] * np.exp(-(x[None] - xs) ** 2 / 2 / s2[:, None])
    return np.repeat(F[:, None], len(y), 1)


def bank(ph):
    """-> templates (n, dims), rows of (family, duration, depth, speed); families 0 short point (up to 5
    frames), 1 long point, 2 travelling or global."""
    # in-plane k already holds the loss out of the plane; the 3D model has that spread itself
    k3 = ph["k"] * 0.5
    ph = dict(ph, k3=k3)
    P, meta = [], []
    for d in DUR:
        shifts = np.unique(np.round(-d + np.array([-3, -2, -1, 0, 1]) if d <= 5 else -d * np.array([1.05, 0.8, 0.55, 0.3, 0.1])))
        for z0 in DEPTH:
            for sh in shifts:
                P.append(point_event(d, z0, sh, ph))
                meta.append((0 if d <= 5 else 1, d, z0, 0))
    for v in SPEED + (None,):
        for sg in ((1, -1) if v else (1,)):
            for d in (4, 12):
                for sh in (-d - 2, -d, -d // 2):
                    P.append(wave_event(sg * v if v else None, d, sh, ph))
                    meta.append((2, d, 0, v or 99))
    P = np.stack(P)
    P /= np.sqrt((P ** 2).sum((1, 2, 3), keepdims=True))
    return P.astype(np.float32), np.array(meta, np.float32)


SFEATS = ["s_short", "s_long", "s_wave", "s_rev_short", "s_rev_long", "s_best_dur", "s_best_depth", "s_long_dur", "s_speed",
          "s_short_long", "s_point_wave", "s_arrow", "s_arrow_rel", "s_amp", "s_explained", "s_arrow_long"]


def windows(Z, peaks):
    T, H, W = Z.shape
    Zp = np.pad(Z, ((BT, BT), (BY, BY), (BX, BX)))
    M = np.pad(np.ones(Z.shape, np.float32), ((BT, BT), (BY, BY), (BX, BX)))
    out, ms = [], []
    for t, y, x in peaks:
        sl = (slice(t, t + 2 * BT + 1), slice(y, y + 2 * BY), slice(x, x + 2 * BX))
        out.append(Zp[sl].reshape(2 * BT + 1, BY, 2, BX, 2).sum((2, 4)) / 2)
        ms.append(M[sl][:, ::2, ::2])
    return np.stack(out), np.stack(ms)


def fit_bank(X, M, P):
    """Log-likelihood gain of each template (amplitude >= 0) over a constant level, in unit noise."""
    n = len(X)
    X, M, P = X.reshape(n, -1) * M.reshape(n, -1), M.reshape(n, -1), P.reshape(len(P), -1)
    s0, s1 = M.sum(1), X.sum(1)
    p1, p2, xp = M @ P.T, M @ (P ** 2).T, X @ P.T
    num = xp - p1 * (s1 / s0)[:, None]
    den = p2 - p1 ** 2 / s0[:, None]
    amp = np.maximum(num, 0) / np.maximum(den, 1e-3)
    return 0.5 * np.maximum(num, 0) ** 2 / np.maximum(den, 1e-3), amp, 0.5 * ((X ** 2).sum(1) - s1 ** 2 / s0)


def sim_scores(Z, peaks, ph, P=None, meta=None):
    if P is None:
        P, meta = bank(ph)
    R = P[:, ::-1]
    fam = meta[:, 0]
    out = np.zeros((len(peaks), len(SFEATS)), np.float32)
    for i in range(0, len(peaks), 400):
        X, M = windows(Z, peaks[i:i + 400])
        G, A, tot = fit_bank(X, M, P)
        Gr, _, _ = fit_bank(X, M, R[fam < 2])
        fr = fam[fam < 2]
        n = np.arange(len(G))
        sh, lo, wv = (np.where(fam == c, G, -1) for c in (0, 1, 2))
        ks, kl, kw = sh.argmax(1), lo.argmax(1), wv.argmax(1)
        gs, gl, gw = G[n, ks], G[n, kl], G[n, kw]
        rs, rl = Gr[:, fr == 0].max(1), Gr[:, fr == 1].max(1)
        kp = np.where(gs >= gl, ks, kl)
        gp = np.maximum(gs, gl)
        out[i:i + 400] = np.c_[np.log1p(gs), np.log1p(gl), np.log1p(gw), np.log1p(rs), np.log1p(rl), meta[kp, 1], meta[kp, 2],
                               meta[kl, 1], meta[kw, 3], gs - gl, gp - gw, gs - rs, (gs - rs) / (gs + rs + 1),
                               np.log(A[n, kp] + 0.1), gp / np.maximum(tot, 1), (gp - np.maximum(rs, rl)) / (gp + np.maximum(rs, rl) + 1)]
    return out


def sim_one(sid):
    f = EV / f"{sid}_sim.npy"
    if f.exists():
        return sid, "cached"
    t0 = time.time()
    ph = json.load(open(PHYS))
    out = sim_scores(Zc(sid), np.load(EV / f"{sid}.npz")["peaks"], ph)
    np.save(f, out)
    return sid, f"{len(out)} candidates ({time.time() - t0:.0f} s)"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["calib", "kappa", "invert", "feats", "bank"])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--ids", nargs="*")
    a = p.parse_args()
    REL.mkdir(parents=True, exist_ok=True)
    if a.cmd == "calib":
        cmd_calib(a)
    elif a.cmd == "kappa":
        cmd_kappa(a)
    else:
        pool_run({"invert": inv_one, "feats": rel_one, "bank": sim_one}[a.cmd], a)


if __name__ == "__main__":
    main()
