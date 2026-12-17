"""Stage C: defect vs. background I-V spectroscopy from tracked coordinates.

Per tracked defect and frame: signed defect-core mean / extremum / Gaussian amplitude vs. pristine
background (annulus for wide fields, farthest 20 % of pixels for narrow fields), scans averaged at each
bias, zero-bias calibration, dI/dV (Savitzky-Golay vs polynomial), blind statistical onset detector
(sigma_bg from the quietest part of the sweep; no hardcoded voltages), mid-gap pockets.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from .io_clean import (RunConfig, load_ibw, frame_meta, current_image, destripe_hp, mad_sigma,
                       nan_gauss)

WIDE_FIELD_NM = 40.0
CORE_FRAC = 0.5          # core radius = CORE_FRAC * characteristic defect radius
MIN_CORE_PX = 30
SG_WIN, SG_ORD = 7, 3
POLY_DEG = 5
N_SIGMA = 3.0            # onset threshold in units of sigma_bg
N_CONSEC = 2             # consecutive bias steps required
SIGMA_FLOOR = 5e-13      # A (0.5 pA) lower bound for sigma_bg
def _scan_nm(dso):
    data, h, note, _ = load_ibw(dso.files[0])
    return float(frame_meta(note, h, data.shape)['size_nm'])


MIN_VOLTAGES = 8         # minimum number of common bias points to analyse a defect
NA = 1e9                 # A -> nA

# =============================================================== per-frame extraction
def gauss2d(p, xx, yy, bg):
    A, x0, y0, s = p
    return bg + A * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * s * s))


def fit_gaussian(img, valid, cx, cy, R, bg, a0):
    """Signed isotropic 2-D Gaussian amplitude on top of the fixed background. Returns (A, err, sigma)
    or (nan, nan, nan) when the fit is not significant / ill-conditioned."""
    N = img.shape[0]
    yy, xx = np.mgrid[0:N, 0:N]
    win = ((xx - cx) ** 2 + (yy - cy) ** 2 <= (3.0 * R) ** 2) & valid
    if win.sum() < 80:
        return np.nan, np.nan, np.nan
    xs, ys, vs = xx[win].astype(float), yy[win].astype(float), img[win]
    st = int(np.ceil(np.sqrt(len(vs) / 4000.0)))
    if st > 1:
        sel = np.arange(len(vs)) % st == 0
        xs, ys, vs = xs[sel], ys[sel], vs[sel]
    lo = [-np.inf, cx - 0.5 * R, cy - 0.5 * R, 0.15 * R]
    hi = [np.inf, cx + 0.5 * R, cy + 0.5 * R, 2.0 * R]
    p0 = [a0, cx, cy, 0.6 * R]
    try:
        sol = least_squares(lambda p: gauss2d(p, xs, ys, bg) - vs, p0, bounds=(lo, hi), loss="soft_l1",
                            f_scale=max(mad_sigma(vs - bg), 1e-13), x_scale=[max(abs(a0), 1e-11), R, R, R])
        J = sol.jac
        s2 = np.sum(sol.fun ** 2) / max(len(vs) - 4, 1)
        cov = np.linalg.inv(J.T @ J) * s2
        err = float(np.sqrt(cov[0, 0]))
    except Exception:
        return np.nan, np.nan, np.nan
    A, _, _, s = sol.x
    at_bound = (s <= lo[3] * 1.02) or (s >= hi[3] * 0.98)
    if at_bound or not np.isfinite(err) or abs(A) < 3 * err:
        return np.nan, err, float(s)
    return float(A), err, float(s)


def measure(img, sat, cx, cy, R, others, wide):
    """All spectroscopic numbers for one defect in one image (units: A)."""
    N = img.shape[0]
    yy, xx = np.mgrid[0:N, 0:N]
    valid = np.isfinite(img) & ~sat
    d = np.hypot(xx - cx, yy - cy)
    rc = max(CORE_FRAC * R, 3.0)
    core = (d <= rc) & valid
    excl = np.zeros_like(valid)
    for ox, oy, orr in others:
        excl |= np.hypot(xx - ox, yy - oy) <= 2.0 * orr
    rest = valid & ~excl
    if wide:
        for outer in (3.2, 4.5, 6.5):
            bgm = rest & (d >= 1.8 * R) & (d <= outer * R)
            if bgm.sum() >= 300:
                break
    else:
        dv = d[rest]
        bgm = rest & (d >= np.percentile(dv, 80)) if dv.size else rest
    out = dict(n_core=int(core.sum()), n_bg=int(bgm.sum()), r_core_px=rc)
    if core.sum() < MIN_CORE_PX or bgm.sum() < 50:
        return out | dict(ok=False)
    bg = float(np.median(img[bgm]))
    out["bg_mad"] = float(mad_sigma(img[bgm]))
    s = nan_gauss(np.where(valid, img, 0.0), valid, 1.5)
    dev = np.where(core, np.abs(s - bg), -1.0)
    iy, ix = np.unravel_index(int(np.argmax(dev)), dev.shape)
    core_mean = float(img[core].mean())
    A, Aerr, sg = fit_gaussian(img, valid, cx, cy, R, bg, core_mean - bg)
    return out | dict(ok=True, I_bg=bg, I_core=core_mean, I_ext=float(s[iy, ix]),
                      dI_core=core_mean - bg, dI_ext=float(s[iy, ix] - bg), A=A, A_err=Aerr, A_sigma_px=sg)


def extract_dataset(dso, cfg: RunConfig):
    ds = dso.id
    tr = pd.read_csv(cfg.tracked_dir / f"D{ds}_defects_per_frame.csv")
    files = dso.files
    rows = []
    dc_checks = []
    for f, p in enumerate(files):
        data, h, note, labs = load_ibw(p)
        m = frame_meta(note, h, data.shape)
        wide = m["size_nm"] > WIDE_FIELD_NM
        t = tr[tr.frame == f]
        for chan in ("trace", "retrace"):
            raw, sat = current_image(data, chan, cfg.sat_limit_A, labs)
            dp, _, _, _ = destripe_hp(raw, sat, baseline="hp")
            rawm = np.nanmedian(np.where(sat, np.nan, raw))
            dc_checks.append(dict(ds=ds, frame=f, chan=chan, raw_median_pA=rawm * 1e12,
                                  destriped_median_pA=np.nanmedian(dp) * 1e12,
                                  shift_pA=(np.nanmedian(dp) - rawm) * 1e12, sat_px=int(sat.sum())))
            for _, r in t.iterrows():
                oth = [(o.x_px, o.y_px, o.radius_px) for _, o in t.iterrows() if o.defect != r.defect]
                res = measure(dp, sat, r.x_px, r.y_px, r.radius_px, oth, wide)
                raw_res = measure(np.where(sat, np.nan, raw), sat, r.x_px, r.y_px, r.radius_px, oth, wide)
                rows.append(dict(
                    dataset=ds, frame=f, file=p.name, bias=m["bias"], chan=chan, defect=int(r.defect),
                    status=r.status, visibility=r.visibility, cx=r.x_px, cy=r.y_px, R=r.radius_px,
                    raw_I_core=raw_res.get("I_core", np.nan), raw_I_bg=raw_res.get("I_bg", np.nan),
                    **{k: v for k, v in res.items()}))
    return pd.DataFrame(rows), pd.DataFrame(dc_checks)


# ================================================================== analysis
def average_scans(df):
    """Average the scans at each bias; returns per (defect, chan, bias) table with repeatability."""
    df = df[df.ok == True].copy()
    df["V"] = df.bias.round(2)
    g = df.groupby(["defect", "chan", "V"])
    agg = g.agg(I_core=("I_core", "mean"), I_bg=("I_bg", "mean"), I_ext=("I_ext", "mean"),
                dI_core=("dI_core", "mean"), dI_ext=("dI_ext", "mean"),
                A=("A", "mean"), A_n=("A", "count"), n_scans=("frame", "nunique"),
                rep_core=("I_core", lambda x: float(np.abs(x.diff().dropna()).mean() / np.sqrt(2)) if len(x) > 1 else np.nan),
                rep_dI=("dI_core", lambda x: float(np.abs(x.diff().dropna()).mean() / np.sqrt(2)) if len(x) > 1 else np.nan),
                raw_core=("raw_I_core", "mean"), raw_bg=("raw_I_bg", "mean")).reset_index()
    return agg


def local_sigma(y):
    """Noise from 2nd differences (insensitive to slow trends) in windows -> quietest quartile."""
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    n = len(d2)
    w = max(5, n // 8)
    if n < w:
        return 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6)
    loc = np.array([1.4826 * np.median(np.abs(d2[i:i + w] - np.median(d2[i:i + w]))) / np.sqrt(6)
                    for i in range(n - w + 1)])
    return float(np.percentile(loc, 25))


def onset_detect(V, dI, rep=None, allow_single_strong=False):
    """Blind onset detection on the signed contrast dI = I_defect - I_bg (A, ascending V)."""
    n = len(V)
    # offset + noise floor from the quietest stretch of the sweep (blind: lowest local scatter)
    w = max(5, n // 8)
    i0 = int(np.argmin([np.median(np.abs(dI[i:i + w] - np.median(dI[i:i + w]))) for i in range(n - w + 1)]))
    mu0 = float(np.median(dI[i0:i0 + w]))
    sig_d2 = local_sigma(dI)                                     # point-to-point noise
    sig_rep = float(np.nanmedian(rep[i0:i0 + w])) if rep is not None else 0.0   # scan-to-scan
    sig = max(sig_d2, sig_rep, SIGMA_FLOOR)
    S = dI - mu0
    act = np.abs(S) > N_SIGMA * sig
    # keep runs of >= N_CONSEC consecutive active steps
    runs, i = [], 0
    while i < n:
        if act[i]:
            j = i
            while j + 1 < n and act[j + 1]:
                j += 1
            if j - i + 1 >= N_CONSEC:
                runs.append((i, j))
            elif allow_single_strong and (i <= 1 or j >= n - 2) and np.abs(S[i:j + 1]).max() > 5 * sig:
                runs.append((i, j))          # isolated strong step at a sweep end (marginal)
            i = j + 1
        else:
            i += 1

    def cross(a, b):                       # voltage where |S| crosses the threshold between a and b
        ya, yb = abs(S[a]), abs(S[b])
        thr = N_SIGMA * sig
        if yb == ya:
            return float(V[b])
        t = (thr - ya) / (yb - ya)
        return float(V[a] + np.clip(t, 0, 1) * (V[b] - V[a]))

    res = dict(sigma_bg=sig, sigma_d2=sig_d2, sigma_rep=sig_rep, mu0=mu0, quiet_V=(float(V[i0]), float(V[i0 + w - 1])), runs=runs,
               onset_pos=np.nan, onset_neg=np.nan, pockets=[], pos_peak_V=np.nan, neg_peak_V=np.nan)
    for (a, b) in runs:
        seg = np.abs(S[a:b + 1])
        pk = a + int(np.argmax(seg))
        info = dict(start=cross(a - 1, a) if a > 0 else float(V[a]),
                    end=cross(b + 1, b) if b < n - 1 else float(V[b]),
                    peak_V=float(V[pk]), peak_dI=float(S[pk]), sign="+" if S[pk] > 0 else "-",
                    n_steps=b - a + 1, touches_pos_end=b >= n - 2, touches_neg_end=a <= 1)
        info["marginal"] = info["n_steps"] < N_CONSEC
        if info["touches_pos_end"] and not info["touches_neg_end"]:
            res["marginal_pos"] = info["marginal"]
            res["onset_pos"], res["pos_peak_V"], res["pos_sign"] = info["start"], info["peak_V"], info["sign"]
            res["pos_peak_dI"] = info["peak_dI"]
        elif info["touches_neg_end"] and not info["touches_pos_end"]:
            res["marginal_neg"] = info["marginal"]
            res["onset_neg"], res["neg_peak_V"], res["neg_sign"] = info["end"], info["peak_V"], info["sign"]
            res["neg_peak_dI"] = info["peak_dI"]
        elif info["touches_neg_end"] and info["touches_pos_end"]:
            res["always_active"] = True
        else:
            res["pockets"].append(info)
    return res


def didv(V, I):
    dV = float(np.median(np.diff(V)))
    win = min(SG_WIN, len(V) - (1 - len(V) % 2))
    sg = savgol_filter(I, win, min(SG_ORD, win - 1), deriv=1, delta=dV) if len(V) >= 5 else np.gradient(I, V)
    c = np.polyfit(V, I, POLY_DEG)
    poly = np.polyval(np.polyder(c), V)
    poly_I = np.polyval(c, V)
    return sg, poly, poly_I


def flag_discontinuities(V, Ic, Ib):
    """Abrupt tip-change steps: a point whose residual from a local Savitzky-Golay smooth is far
    larger than the residual scale of its neighbourhood, in BOTH core and background currents."""
    def resid_z(y):
        n = len(y)
        win = min(SG_WIN, n - (1 - n % 2))
        r = y - savgol_filter(y, win, min(SG_ORD, win - 1))
        z = np.zeros(n)
        for i in range(n):
            nb = [j for j in range(max(0, i - 4), min(n, i + 5)) if abs(j - i) > 1]
            sc = 1.4826 * np.median(np.abs(r[nb] - np.median(r[nb]))) if len(nb) >= 4 else np.inf
            z[i] = abs(r[i]) / max(sc, 0.02 * abs(y[i]), 2e-12)       # >=2 % of local level / 2 pA
        return z
    zc, zb = resid_z(Ic), resid_z(Ib)
    return [float(V[i]) for i in range(1, len(V) - 1)
            if zc[i] > 6 and zb[max(i - 1, 0):i + 2].max() > 6]

# ===================================================================== plotting
def plot_defect(ds, k, cur, nm_info, ons, outpath):
    pr = cur[cur.chan == "avg"].sort_values("V")
    V = pr.V.values
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)
    c_def, c_bg = "#d95f02", "#1b9e77"
    tr = cur[cur.chan == "trace"].sort_values("V"); rt = cur[cur.chan == "retrace"].sort_values("V")
    sig = ons["sigma_bg"] * NA
    lines = []
    if np.isfinite(ons["onset_pos"]): lines.append((ons["onset_pos"], "k", f"onset+ {ons['onset_pos']:+.2f} V"))
    if np.isfinite(ons["onset_neg"]): lines.append((ons["onset_neg"], "tab:purple", f"onset- {ons['onset_neg']:+.2f} V"))

    def decorate(a):
        for v, c, lab in lines:
            a.axvline(v, color=c, ls="--", lw=1)
        for pk in ons["pockets"]:
            a.axvspan(pk["start"], pk["end"], color="gold", alpha=0.25, lw=0)
        a.grid(alpha=0.3); a.set_xlabel("sample bias (V)")

    I0 = ons["I0"]
    for a, off in ((ax[0, 0], 0.0), (ax[0, 1], I0)):
        a.plot(tr.V, (tr.I_core - off) * NA, "o", ms=3, color=c_def, alpha=0.45, label="defect (trace)")
        a.plot(rt.V, (rt.I_core - off) * NA, "x", ms=4, color=c_def, alpha=0.6, label="defect (retrace)")
        a.plot(V, (pr.I_core - off) * NA, "-", color=c_def, lw=1.6, label="defect core (avg)")
        a.plot(V, (pr.I_bg - off) * NA, "-", color=c_bg, lw=1.6, label="pristine background")
        a.set_ylabel("current (nA)" if off == 0 else "I - I_0 (nA)")
        decorate(a)
    ax[0, 0].set_title(f"D{ds} defect {k}: I-V (linear)")
    ax[0, 0].legend(fontsize=8)
    lt = max(3 * sig, 1e-3)
    ax[0, 1].set_yscale("symlog", linthresh=lt, linscale=0.6)
    ax[0, 1].set_title(f"signed-log I - I_0 (calibrated; I_0 = I_bg(0 V) = {I0*1e12:+.1f} pA subtracted; "
                       f"linear below {lt*1e3:.1f} pA)", fontsize=9)
    ax[0, 1].axhline(0, color="k", lw=0.5)

    a = ax[1, 0]
    dI = pr.dI_core.values * NA
    a.plot(V, dI, "o-", color="tab:blue", ms=3, lw=1, label="dI = I_defect - I_bg (core mean)")
    a.plot(V, pr.dI_ext.values * NA, ".-", color="tab:red", ms=3, lw=0.8, alpha=0.7, label="signed extremum")
    if "A" in pr and pr.A.notna().any():
        a.plot(V, pr.A.values * NA, "s", color="k", ms=3, label="Gaussian amplitude A")
    mu0 = ons["mu0"] * NA
    a.axhspan(mu0 - 3 * sig, mu0 + 3 * sig, color="gray", alpha=0.25, label=f"±3σ_bg ({3*sig*1e3:.1f} pA)")
    a.axhline(0, color="k", lw=0.5)
    # zoom: the regime below the positive onset (mid-gap / negative branch)
    lim_v = ons["onset_pos"] if np.isfinite(ons["onset_pos"]) else V.max()
    z = dI[V <= lim_v]
    if z.size > 3:
        lo, hi = np.percentile(z, [0, 100]); pad = 0.15 * (hi - lo + 6 * sig)
        a.set_ylim(min(lo, mu0 - 3 * sig) - pad, max(hi, mu0 + 3 * sig) + pad)
    a.set_ylabel("ΔI (nA)"); a.set_title("contrast ΔI, zoom on mid-gap / negative regime (gold = pocket)")
    a.legend(fontsize=7, loc="best"); decorate(a)

    a = ax[1, 1]
    a.plot(V, pr.G_sg * 1.0, "-", color=c_def, lw=1.6, label="defect  SG (w=7,p=3)")
    a.plot(V, pr.G_poly * 1.0, "--", color="tab:red", lw=1.1, label=f"defect  poly deg {POLY_DEG}")
    a.plot(V, pr.Gbg_sg * 1.0, "-", color=c_bg, lw=1.2, alpha=0.8, label="background SG")
    for fv in ons.get("tip_flags", []):
        a.axvline(fv, color="tab:red", ls=":", lw=1.5)
    a.set_ylabel("dI/dV (nS)"); a.set_title("differential conductance (red dotted: tip-change flag)")
    a.legend(fontsize=7)
    decorate(a)
    for v, c, lab in lines:
        a.text(v, a.get_ylim()[1], lab, rotation=90, va="top", ha="right", fontsize=7, color=c)
    fig.suptitle(f"Dataset {ds} ({nm_info:.0f} nm scan) - defect {k}", fontsize=12)
    fig.savefig(outpath, dpi=130)
    plt.close(fig)


# ======================================================================= main
def run_spectroscopy(datasets, cfg: RunConfig, log=print, verbose=True):
    """Returns the per-defect summary DataFrame (also written to 03_spectroscopy_summary.csv)."""
    TRK, IV, OUT = cfg.tracked_dir, cfg.iv_dir, cfg.out
    IV.mkdir(parents=True, exist_ok=True)
    print = log
    all_rows, dc_all, summ = [], [], []
    for dso in datasets:
        ds = dso.id
        if not (TRK / f"D{ds}_defects_per_frame.csv").exists():
            print(f"[warn] no tracked data for D{ds}"); continue
        fr, dc = extract_dataset(dso, cfg)
        all_rows.append(fr); dc_all.append(dc)
        if fr.empty:
            print(f"D{ds}: no defects tracked"); continue
        size_nm = float(dso.scan_nm) if np.isfinite(dso.scan_nm) else _scan_nm(dso)
        ag = average_scans(fr)
        # amplifier zero-bias offset: background current at the sweep point closest to 0 V (median
        # over defects / channels); subtracted from every current of this dataset
        V0 = float(ag.V.abs().min())
        I0 = float(ag[ag.V.abs() == V0].I_bg.median())
        for k, g in ag.groupby("defect"):
            tr = g[g.chan == "trace"].set_index("V"); rt = g[g.chan == "retrace"].set_index("V")
            common = tr.index.intersection(rt.index)
            if len(common) < MIN_VOLTAGES:
                print(f"D{ds} defect {k}: too few voltages"); continue
            avg = pd.DataFrame({c: 0.5 * (tr.loc[common, c] + rt.loc[common, c]) for c in
                                ["I_core", "I_bg", "I_ext", "dI_core", "dI_ext", "raw_core", "raw_bg"]})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN amplitude is legitimate
                avg["A"] = np.nanmean([tr.loc[common, "A"].values, rt.loc[common, "A"].values], axis=0)
            avg["rep_dI"] = tr.loc[common, "rep_dI"]
            avg = avg.sort_index()
            V = avg.index.values.astype(float)
            avg["I_core_corr"] = avg.I_core - I0
            avg["I_bg_corr"] = avg.I_bg - I0
            avg["I_ext_corr"] = avg.I_ext - I0
            # magnitude contrast: <0 current suppression, >0 current enhancement
            avg["dabs"] = avg.I_core_corr.abs() - avg.I_bg_corr.abs()
            avg["dabs_ext"] = avg.I_ext_corr.abs() - avg.I_bg_corr.abs()
            # trace / retrace agreement of the contrast
            d_tr_rt = (tr.loc[common, "dI_core"] - rt.loc[common, "dI_core"]).values
            rms_tr_rt = float(np.sqrt(np.mean(d_tr_rt ** 2)))
            rcorr = float(np.corrcoef(tr.loc[common, "dI_core"], rt.loc[common, "dI_core"])[0, 1])
            ons = onset_detect(V, avg.dI_core.values, avg.rep_dI.values)
            ons["I0"] = I0
            ons_e = onset_detect(V, avg.dI_ext.values, avg.rep_dI.values, allow_single_strong=True)   # signed extremum (dipole contrast)
            ons_m = onset_detect(V, avg.dabs.values, avg.rep_dI.values)     # calibrated magnitude contrast
            src = {"pos": "core", "neg": "core"}
            for side in ("pos", "neg"):
                if not np.isfinite(ons[f"onset_{side}"]) and np.isfinite(ons_e[f"onset_{side}"]):
                    for kk in (f"onset_{side}", f"{side}_peak_V", f"{side}_sign", f"{side}_peak_dI"):
                        ons[kk] = ons_e[kk]
                    src[side] = "extremum (marginal, single step)" if ons_e.get(f"marginal_{side}") else "extremum"
            # conductance
            sg, poly, poly_I = didv(V, avg.I_core.values)
            sgb, _, _ = didv(V, avg.I_bg.values)
            avg["G_sg"], avg["G_poly"], avg["Gbg_sg"] = sg * NA, poly * NA, sgb * NA
            # conventional onsets: where the conductance of the defect / background current itself
            # leaves its own quiet-region noise floor (same blind 3-sigma, 2-consecutive-step rule)
            og = onset_detect(V, avg.G_sg.values * 1e-9)
            ob = onset_detect(V, avg.Gbg_sg.values * 1e-9)
            ons["tip_flags"] = flag_discontinuities(V, avg.I_core.values, avg.I_bg.values)
            # peak conductance ratio (defect / background at the voltage of peak |G_defect|)
            gfl = max(local_sigma(sgb) * NA, 1e-4)
            Gabs = np.abs(avg.G_sg.values)
            ip_all = int(np.argmax(Gabs))
            ip = 1 + int(np.argmax(Gabs[1:-1]))           # interior only: SG edge fits / first-last
            boundary = "boundary" if ip_all in (0, len(V) - 1) else ""   # tip settling or edge crop
            ratio = float(Gabs[ip] / max(abs(avg.Gbg_sg.values[ip]), gfl))
            vp = ons["onset_pos"] if np.isfinite(ons["onset_pos"]) else V.max() - 0.2 * np.ptp(V)
            vn = ons["onset_neg"] if np.isfinite(ons["onset_neg"]) else V.min() + 0.15 * np.ptp(V)
            interior = np.zeros(len(V), bool); interior[1:-1] = True
            sel = interior & (V >= vp) & (np.abs(avg.Gbg_sg.values) > gfl)
            ratio_med = float(np.median(Gabs[sel] / np.abs(avg.Gbg_sg.values[sel]))) if sel.sum() >= 2 else np.nan
            # three physical regimes after DC calibration (suppression <0 / enhancement >0 of |I|)
            sg3 = N_SIGMA * ons["sigma_bg"]
            def regime(mask, vals):
                if mask.sum() == 0:
                    return np.nan, "n/a"
                v = float(np.median(vals[mask]))
                return v, ("suppression" if v < -sg3 else "enhancement" if v > sg3 else "none")
            m_pos, m_neg = V >= vp, V <= vn
            m_mid = (V > vn) & (V < vp)
            reg = {}
            for name, m in (("pos", m_pos), ("neg", m_neg)):
                vc, sc = regime(m, avg.dabs.values)
                ve, se = regime(m, avg.dabs_ext.values)
                reg[name] = (ve, se) if (np.isfinite(ve) and (not np.isfinite(vc) or abs(ve) > abs(vc))) else (vc, sc)
            if ons["pockets"]:
                big = max(ons["pockets"], key=lambda q: abs(q["peak_dI"]))
                ipk = int(np.argmin(np.abs(V - big["peak_V"])))
                vm = float(avg.dabs.values[ipk])
                reg["mid"] = (vm, "suppression" if vm < -sg3 else "enhancement" if vm > sg3 else "none")
            else:
                reg["mid"] = regime(m_mid, avg.dabs.values)
            # DC-level check (core / bg means, destriped vs raw)
            dc_core = float(np.nanmax(np.abs(avg.I_core - avg.raw_core)) * 1e12)
            dc_bg = float(np.nanmax(np.abs(avg.I_bg - avg.raw_bg)) * 1e12)
            # persist curves
            cur = pd.concat([
                g.assign(G_sg=np.nan, G_poly=np.nan, Gbg_sg=np.nan),
                avg.reset_index().rename(columns={"index": "V"}).assign(chan="avg", defect=k)], ignore_index=True)
            cur.drop(columns=["rep_core"], errors="ignore").to_csv(IV / f"D{ds}_defect{k}_iv.csv", index=False)
            plot_defect(ds, k, cur, size_nm, ons, IV / f"D{ds}_defect{k}_iv.png")
            pk = ons["pockets"]
            summ.append(dict(
                dataset=ds, defect=k, scan_nm=round(size_nm), n_V=len(V),
                sigma_bg_pA=round(ons["sigma_bg"] * 1e12, 2), sigma_d2_pA=round(ons["sigma_d2"] * 1e12, 2),
                sigma_rep_pA=round(ons["sigma_rep"] * 1e12, 2), onset_pos_V=round(ons["onset_pos"], 2),
                onset_neg_V=round(ons["onset_neg"], 2),
                gap_V=round(ons["onset_pos"] - ons["onset_neg"], 2) if np.isfinite(ons["onset_pos"] * ons["onset_neg"]) else np.nan,
                pos_branch_sign=ons.get("pos_sign", ""), neg_branch_sign=ons.get("neg_sign", ""),
                pos_peak_dI_nA=round(ons.get("pos_peak_dI", np.nan) * NA, 3),
                neg_peak_dI_nA=round(ons.get("neg_peak_dI", np.nan) * NA, 3),
                G_onset_pos_defect_V=round(og["onset_pos"], 2), G_onset_neg_defect_V=round(og["onset_neg"], 2),
                G_onset_pos_bg_V=round(ob["onset_pos"], 2), G_onset_neg_bg_V=round(ob["onset_neg"], 2),
                n_pockets=len(pk),
                pockets="; ".join(f"[{p['start']:+.2f},{p['end']:+.2f}] peak {p['peak_V']:+.1f}V "
                                  f"{p['peak_dI']*1e12:+.0f}pA ({'bright' if p['sign']=='+' else 'dark'})" for p in pk),
                I0_pA=round(I0 * 1e12, 2), V_I0=V0,
                onset_pos_source=src["pos"], onset_neg_source=src["neg"],
                onset_pos_mag_V=round(ons_m["onset_pos"], 2), onset_neg_mag_V=round(ons_m["onset_neg"], 2),
                onset_neg_ext_V=round(ons_e["onset_neg"], 2), onset_pos_ext_V=round(ons_e["onset_pos"], 2),
                reg_pos_dabs_pA=round(reg["pos"][0] * 1e12, 1), reg_pos=reg["pos"][1],
                reg_mid_dabs_pA=round(reg["mid"][0] * 1e12, 1), reg_mid=reg["mid"][1],
                reg_neg_dabs_pA=round(reg["neg"][0] * 1e12, 1), reg_neg=reg["neg"][1],
                peak_G_nS=round(float(avg.G_sg.values[ip]), 3), peak_G_V=float(V[ip]),
                G_ratio_defect_over_bg=round(ratio, 2), G_ratio_median_pos=round(ratio_med, 2),
                peak_G_boundary_flag=boundary, peak_G_boundary_nS=round(float(avg.G_sg.values[ip_all]), 3),
                peak_G_boundary_V=float(V[ip_all]),
                trace_retrace_rms_pA=round(rms_tr_rt * 1e12, 2), trace_retrace_corr=round(rcorr, 4),
                tip_change_flags=",".join(f"{v:+.1f}" for v in ons["tip_flags"]),
                dc_check_core_pA=round(dc_core, 1), dc_check_bg_pA=round(dc_bg, 1)))
    frame_df = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    dc_df = pd.concat(dc_all, ignore_index=True) if dc_all else pd.DataFrame()
    frame_df.to_csv(OUT / "03_frame_level.csv", index=False)
    dc_df.to_csv(IV / "dc_level_check.csv", index=False)
    sm = pd.DataFrame(summ)
    sm.to_csv(OUT / "03_spectroscopy_summary.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 90)
    if not verbose or sm.empty:
        return sm
    print("\n=== STAGE C: ONSETS / CONTRAST / CONDUCTANCE ===")
    print(sm[["dataset", "defect", "I0_pA", "sigma_bg_pA", "onset_neg_V", "onset_neg_source", "onset_pos_V",
              "peak_G_nS", "peak_G_V", "G_ratio_defect_over_bg", "peak_G_boundary_flag",
              "peak_G_boundary_V"]].to_string(index=False))
    print("\n=== CALIBRATED MAGNITUDE-CONTRAST REGIMES (median Delta|I|, pA) ===")
    print(sm[["dataset", "defect", "reg_pos_dabs_pA", "reg_pos", "reg_mid_dabs_pA", "reg_mid", "reg_neg_dabs_pA",
              "reg_neg"]].to_string(index=False))
    print("\n=== CONDUCTANCE-BASED ONSETS (defect vs background current) ===")
    print(sm[["dataset", "defect", "G_onset_neg_defect_V", "G_onset_pos_defect_V", "G_onset_neg_bg_V",
              "G_onset_pos_bg_V"]].to_string(index=False))
    print("\n=== MID-GAP CONDUCTING POCKETS (start,end | peak V, peak dI, contrast) ===")
    for _, r in sm.iterrows():
        print(f"D{int(r.dataset)} defect {int(r.defect)}: {r.pockets if r.pockets else 'none'}")
    print("\n=== QUALITY CHECKS ===")
    print(sm[["dataset", "defect", "trace_retrace_rms_pA", "trace_retrace_corr", "tip_change_flags",
              "dc_check_core_pA", "dc_check_bg_pA"]].to_string(index=False))
    if len(dc_df):
        a = dc_df.shift_pA.abs()
        print(f"Destriped-vs-raw frame-median shift: median {a.median():.2f} pA, 90th {a.quantile(.9):.1f} pA, "
              f"99th {a.quantile(.99):.0f} pA, max {a.max():.0f} pA (frames with banding transients); "
              f"saturated pixels total {int(dc_df.sat_px.sum())}")
    print(f"\nSaved: {OUT / '03_spectroscopy_summary.csv'}, {OUT / '03_frame_level.csv'}, plots in {IV}")
    return sm
