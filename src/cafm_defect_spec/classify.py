"""Stage D: electronic feature table, blind clustering, forward/reverse hysteresis, report.

Inputs : <out>/03_spectroscopy_summary.csv, <out>/03_iv_curves/*.csv, <out>/tracked/*.csv
Outputs: <out>/final_defect_catalog.csv, 04_cluster_and_hysteresis.png,
         04_contrast_regimes_summary.png, RESULTS_SUMMARY.md

Everything is derived blindly from the data (no hardcoded coordinates / voltages); the only fixed
numbers are the rectification voltage (+-1.8 V) and statistical thresholds.

Graceful degradation: with a single dataset (or no forward/reverse pair) hysteresis is skipped; with
fewer than ``MIN_DEFECTS_CLUSTER`` defects clustering is skipped; the sweep-invariant clustering needs
>= 2 sweep directions with >= 2 defects each.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .io_clean import RunConfig, sweep_direction

RECT_V = 1.8
FIXED_FRACTION = 0.1          # hysteresis: voltage at which I reaches 10 % of the common maximum
MIN_DEFECTS_CLUSTER = 3
PAL = ["#332288", "#117733", "#AA4499", "#DDCC77", "#88CCEE", "#CC6677", "#44AA99", "#882255"]
SUP, ENH = "#D55E00", "#0072B2"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIR_NAME = {1: "reverse (-V to +V)", -1: "forward (+V to -V)", 0: "unknown"}


# ------------------------------------------------------------------------- helpers
def slog(x, ref):
    return np.sign(x) * np.log10(1 + np.abs(x) / ref)


def nearest(V, v):
    return int(np.argmin(np.abs(V - v)))


def level_cross(V, I, level):
    """First voltage (V >= 0 branch) where I reaches ``level`` (linear interpolation); NaN if never."""
    m = V >= 0
    v, i = V[m], I[m]
    idx = np.flatnonzero(i >= level)
    if idx.size == 0:
        return np.nan
    j = idx[0]
    if j == 0:
        return float(v[0])
    return float(v[j - 1] + (level - i[j - 1]) * (v[j] - v[j - 1]) / (i[j] - i[j - 1]))


def parse_pockets(s):
    out = []
    if isinstance(s, str):
        for m in re.finditer(r"\[([+-]?[\d.]+),([+-]?[\d.]+)\] peak ([+-]?[\d.]+)V ([+-]?\d+)pA", s):
            a, b, pv, pa = (float(x) for x in m.groups())
            out.append(dict(start=a, end=b, peak_V=pv, peak_pA=pa))
    return out


def load_all(cfg: RunConfig):
    sm = pd.read_csv(cfg.out / "03_spectroscopy_summary.csv")
    curves, meta = {}, {}
    for ds in sorted(sm.dataset.unique()):
        ds = int(ds)
        dr = pd.read_csv(cfg.tracked_dir / f"D{ds}_drift.csv")
        sd = sweep_direction(dr.bias.values)
        px = np.abs(dr.dx_nm.values) / np.where(np.abs(dr.dx_px.values) > 0, np.abs(dr.dx_px.values), np.nan)
        meta[ds] = dict(sdir=sd, direction=DIR_NAME[sd], fwd=sd < 0,
                        scan_nm=float(sm[sm.dataset == ds].scan_nm.iloc[0]),
                        nm_px=float(np.nanmedian(px)) if np.isfinite(px).any() else np.nan,
                        cat=pd.read_csv(cfg.tracked_dir / f"D{ds}_defect_catalog.csv"), drift=dr,
                        tracks=pd.read_csv(cfg.tracked_dir / f"D{ds}_defects_per_frame.csv"))
        for k in sm[sm.dataset == ds].defect:
            g = pd.read_csv(cfg.iv_dir / f"D{ds}_defect{int(k)}_iv.csv")
            curves[(ds, int(k))] = g[g.chan == "avg"].sort_values("V").reset_index(drop=True)
    return sm, curves, meta


def match_regions(meta):
    """Pair datasets that scanned the same region: equal scan size (2 %), opposite sweep direction."""
    pairs, used = [], set()
    for a in sorted(meta):
        if a in used or meta[a]["sdir"] == 0:
            continue
        cand = [b for b in sorted(meta) if b not in used and meta[b]["sdir"] == -meta[a]["sdir"]
                and abs(meta[b]["scan_nm"] - meta[a]["scan_nm"]) <= 0.02 * meta[a]["scan_nm"]]
        if cand:
            # forward (descending) dataset first
            fa, fb = (a, cand[0]) if meta[a]["fwd"] else (cand[0], a)
            pairs.append((fa, fb))
            used |= {a, cand[0]}
    return pairs


def match_defects(ca, cb, size_nm):
    """Match defects of two datasets by the best translation of their reference coordinates."""
    A = ca[["x_nm", "y_nm"]].values
    B = cb[["x_nm", "y_nm"]].values
    if len(A) == 0 or len(B) == 0:
        return {}, np.zeros(2)
    if len(A) == 1 and len(B) == 1:
        return {int(ca.id.iloc[0]): int(cb.id.iloc[0])}, np.zeros(2)
    tol = 0.05 * size_nm
    best = (-1, 1e9, None, None)
    for i in range(len(A)):
        for j in range(len(B)):
            t = B[j] - A[i]
            d = np.linalg.norm((A + t)[:, None, :] - B[None, :, :], axis=2)
            m, cost = {}, 0.0
            for ii in np.argsort(d.min(1)):
                jj = int(np.argmin(d[ii]))
                if d[ii, jj] <= tol and jj not in m.values():
                    m[int(ii)] = jj
                    cost += d[ii, jj]
            if (len(m), -cost) > (best[0], -best[1]):
                best = (len(m), cost, m, t)
    m, t = best[2], best[3]
    return {int(ca.id.iloc[i]): int(cb.id.iloc[j]) for i, j in m.items()}, t


def sgl(x):
    return np.sign(x) * np.log10(1 + np.abs(x))


def feature_matrix(F):
    sign = {"suppression": -1, "enhancement": 1, "none": 0, "n/a": 0}
    X = pd.DataFrame({
        "onset_pos_V": F.onset_pos_V, "onset_neg_V": F.onset_neg_V,
        "pocket_peak_V": F.pocket_peak_V, "pocket_width_V": F.pocket_width_V,
        "pocket_peak_dI_pA(slog)": sgl(F.pocket_peak_dI_pA),
        "dabs_pos(slog pA)": sgl(F.dabs_pos_pA), "dabs_mid(slog pA)": sgl(F.dabs_mid_pA),
        "dabs_neg(slog pA)": sgl(F.dabs_neg_pA),
        "sign_pos": F.regime_pos.map(sign), "sign_mid": F.regime_mid.map(sign),
        "sign_neg": F.regime_neg.map(sign),
        "log10_G_ratio": np.log10(F.G_ratio.clip(lower=1e-3)),
        "log10_rectification": np.log10(F.rect_ratio_defect.clip(lower=1e-3))})
    return X.fillna(X.median()).fillna(0.0)


def cluster(X):
    """Ward + PCA + silhouette-chosen k (2..5). Returns dict or None when impossible."""
    X = X.loc[:, X.std() > 0]
    if X.shape[1] < 2 or len(X) < MIN_DEFECTS_CLUSTER:
        return None
    Z = StandardScaler().fit_transform(X.values)
    pca = PCA(n_components=2).fit(Z)
    P = pca.transform(Z)
    Lk = linkage(Z, method="ward")
    best_k, best_s = 2, -1.0
    for kk in range(2, min(5, len(Z) - 1) + 1):
        lab = fcluster(Lk, kk, "maxclust")
        if len(set(lab)) > 1:
            sc = silhouette_score(Z, lab)
            if sc > best_s:
                best_k, best_s = kk, sc
    return dict(X=X, Z=Z, pca=pca, P=P, Lk=Lk, k=best_k, sil=best_s,
                labels=fcluster(Lk, best_k, "maxclust"), labels_k2=fcluster(Lk, 2, "maxclust"),
                load=pd.DataFrame(pca.components_.T, index=X.columns, columns=["PC1", "PC2"]))


def center_by_sweep(X, sweeps):
    """Sweep-invariant features: subtract the within-sweep-direction median (needs >= 2 directions,
    each with >= 2 defects; otherwise returns None)."""
    sweeps = np.asarray(sweeps)
    groups = [g for g in pd.unique(sweeps) if g != "unknown"]
    if len(groups) < 2 or any((sweeps == g).sum() < 2 for g in groups):
        return None
    Xc = X.copy()
    for g in groups:
        m = sweeps == g
        Xc.loc[m] = X.loc[m] - X.loc[m].median()
    return Xc


def electronic_class(r) -> str:
    """Rule-based label from a single defect's own features (works for any number of datasets).

    conductance: G_def/G_bg < 0.8 'suppressed', > 1.25 'enhanced', else 'background-like';
    '+ mid-gap pocket' if a sub-gap conducting pocket was detected; 'contrast-inverting' if the positive-
    and negative-bias regimes have opposite non-zero signs; 'rectifying' if |I(+1.8)/I(-1.8)| > 10."""
    g = r.G_ratio
    if not np.isfinite(g):
        base = "undetermined"
    elif g < 0.8:
        base = "suppressed conduction"
    elif g > 1.25:
        base = "enhanced conduction"
    else:
        base = "background-like conduction"
    parts = [base]
    if np.isfinite(r.pocket_peak_V):
        parts.append("mid-gap pocket")
    sgn = {"suppression": -1, "enhancement": 1}
    sp, sn = sgn.get(r.regime_pos, 0), sgn.get(r.regime_neg, 0)
    if sp * sn < 0:
        parts.append("contrast-inverting")
    if np.isfinite(r.rect_ratio_defect) and r.rect_ratio_defect > 10:
        parts.append("rectifying")
    return " + ".join(parts)


# ---------------------------------------------------------------------------- main
def run_classify(datasets, cfg: RunConfig, log=print, verbose=True):
    """Returns the final catalog DataFrame (or None when no defects were analysed)."""
    sm_path = cfg.out / "03_spectroscopy_summary.csv"
    if not sm_path.exists() or pd.read_csv(sm_path).empty:
        log("[classify] no spectroscopy results - nothing to classify.")
        return None
    sm, curves, meta = load_all(cfg)
    pairs = match_regions(meta)
    notes = []

    # ---------- physical-defect identities (blind matching between opposite sweeps of one region)
    phys = {}
    for r, (a, b) in enumerate(pairs, start=1):
        mp, t = match_defects(meta[a]["cat"], meta[b]["cat"], meta[a]["scan_nm"])
        for n, (ka, kb) in enumerate(sorted(mp.items())):
            phys[(a, ka)] = phys[(b, kb)] = f"R{r}-{LETTERS[n % 26]}"
        meta[a]["shift_to_pair_nm"] = t
    for ds in meta:
        for k in sm[sm.dataset == ds].defect:
            phys.setdefault((ds, int(k)), f"D{ds}-{int(k)}")

    # ---------- feature table
    rows = []
    for _, s in sm.iterrows():
        ds, k = int(s.dataset), int(s.defect)
        c = curves[(ds, k)]
        V = c.V.values
        Icc, Ibc = c.I_core_corr.values, c.I_bg_corr.values
        ip, im = nearest(V, RECT_V), nearest(V, -RECT_V)
        pk = parse_pockets(s.pockets)
        big = max(pk, key=lambda q: abs(q["peak_pA"])) if pk else None
        cat = meta[ds]["cat"].set_index("id").loc[k]
        rows.append(dict(
            physical_id=phys[(ds, k)], dataset=ds, defect=k, sweep=meta[ds]["direction"],
            scan_nm=meta[ds]["scan_nm"],
            x_nm=cat.x_nm, y_nm=cat.y_nm, radius_nm=cat.r_nm, n_detections=int(cat.n_det),
            I0_pA=s.I0_pA, sigma_bg_pA=s.sigma_bg_pA,
            onset_pos_V=s.G_onset_pos_defect_V, onset_neg_V=s.G_onset_neg_defect_V,
            onset_pos_bg_V=s.G_onset_pos_bg_V, onset_neg_bg_V=s.G_onset_neg_bg_V,
            contrast_onset_pos_V=s.onset_pos_V, contrast_onset_neg_V=s.onset_neg_V,
            contrast_onset_neg_source=s.onset_neg_source,
            pocket_start_V=big["start"] if big else np.nan, pocket_end_V=big["end"] if big else np.nan,
            pocket_peak_V=big["peak_V"] if big else np.nan, pocket_peak_dI_pA=big["peak_pA"] if big else np.nan,
            pocket_width_V=(big["end"] - big["start"]) if big else np.nan,
            dabs_pos_pA=s.reg_pos_dabs_pA, regime_pos=s.reg_pos, dabs_mid_pA=s.reg_mid_dabs_pA,
            regime_mid=s.reg_mid, dabs_neg_pA=s.reg_neg_dabs_pA, regime_neg=s.reg_neg,
            G_ratio=s.G_ratio_defect_over_bg, G_ratio_median_pos=s.G_ratio_median_pos,
            peak_G_nS=s.peak_G_nS, peak_G_V=s.peak_G_V, peak_G_boundary_flag=s.peak_G_boundary_flag,
            rect_ratio_defect=abs(Icc[ip] / Icc[im]) if Icc[im] != 0 else np.nan,
            rect_ratio_bg=abs(Ibc[ip] / Ibc[im]) if Ibc[im] != 0 else np.nan,
            trace_retrace_corr=s.trace_retrace_corr, tip_change_flags=s.tip_change_flags))
    F = pd.DataFrame(rows)
    F["electronic_class"] = F.apply(electronic_class, axis=1)

    # ---------- forward vs reverse hysteresis for matched defects
    hyst_cols = ("hyst_dV_fixedI_V", "hyst_d_onset_pos_V", "hyst_d_onset_neg_V", "hyst_d_pocket_V",
                 "hyst_rms_slog")
    for col in hyst_cols:
        F[col] = np.nan
    F["hyst_partner"] = ""
    if not pairs:
        notes.append("hysteresis skipped: no pair of datasets with equal scan size and opposite sweep direction")
    for pid, g in F.groupby("physical_id"):
        f = g[g.sweep.str.startswith("forward")]
        r = g[g.sweep.str.startswith("reverse")]
        if len(f) != 1 or len(r) != 1:
            continue
        f, r = f.iloc[0], r.iloc[0]
        cf, cr = curves[(int(f.dataset), int(f.defect))], curves[(int(r.dataset), int(r.defect))]
        lev = FIXED_FRACTION * min(cf.I_core_corr.max(), cr.I_core_corr.max())
        dv = level_cross(cr.V.values, cr.I_core_corr.values, lev) - level_cross(cf.V.values, cf.I_core_corr.values, lev)
        common = np.intersect1d(np.round(cf.V, 2), np.round(cr.V, 2))
        a = cf.set_index(np.round(cf.V, 2)).loc[common].I_core_corr.values
        b = cr.set_index(np.round(cr.V, 2)).loc[common].I_core_corr.values
        ref = 3e-3 * max(f.sigma_bg_pA, r.sigma_bg_pA)          # nA, 3 sigma
        rms = float(np.sqrt(np.mean((slog(a * 1e9, ref) - slog(b * 1e9, ref)) ** 2)))
        vals = dict(hyst_dV_fixedI_V=dv, hyst_d_onset_pos_V=r.onset_pos_V - f.onset_pos_V,
                    hyst_d_onset_neg_V=r.onset_neg_V - f.onset_neg_V,
                    hyst_d_pocket_V=r.pocket_peak_V - f.pocket_peak_V, hyst_rms_slog=rms)
        for idx, other in ((g.index[g.sweep.str.startswith("forward")][0], r),
                           (g.index[g.sweep.str.startswith("reverse")][0], f)):
            for kk, vv in vals.items():
                F.loc[idx, kk] = vv
            F.loc[idx, "hyst_partner"] = f"D{int(other.dataset)}-{int(other.defect)}"

    # ---------- unsupervised clustering on intrinsic electronic features (no hysteresis, no geometry)
    raw = inv = None
    X = feature_matrix(F)
    if len(F) < MIN_DEFECTS_CLUSTER:
        notes.append(f"clustering skipped: {len(F)} defect(s) found (need >= {MIN_DEFECTS_CLUSTER})")
    else:
        raw = cluster(X)
        if raw is None:
            notes.append("clustering skipped: features are degenerate")
        else:
            Xc = center_by_sweep(X, F.sweep.values)
            if Xc is None:
                if F.sweep.nunique() > 1:
                    notes.append("sweep-invariant clustering skipped: each sweep direction needs >= 2 defects")
            else:
                inv = cluster(Xc)
    F["cluster"] = raw["labels"] if raw else "NA"
    F["cluster_k2"] = raw["labels_k2"] if raw else "NA"
    F["pc1"], F["pc2"] = (raw["P"][:, 0], raw["P"][:, 1]) if raw else (np.nan, np.nan)
    F["cluster_sweep_invariant"] = inv["labels"] if inv else "NA"
    F["pc1_sweep_invariant"], F["pc2_sweep_invariant"] = (
        (inv["P"][:, 0], inv["P"][:, 1]) if inv else (np.nan, np.nan))

    # separation checks (on whichever clustering exists)
    checks = []
    for tag, cl, col in (("raw", raw, "cluster"), ("sweep-invariant", inv, "cluster_sweep_invariant")):
        if cl is None:
            continue
        for ds, g in F.groupby("dataset"):
            if len(g) == 2:
                checks.append(f"[{tag}] D{ds}: defect {g.defect.iloc[0]} vs {g.defect.iloc[1]} -> "
                              f"{'SEPARATE' if g[col].nunique() == 2 else 'same'} cluster (k={cl['k']})")
        for a, b in pairs:
            ga, gb = F[F.dataset == a], F[F.dataset == b]
            if len(ga) == 1 and len(gb) == 1:
                checks.append(f"[{tag}] D{a} vs D{b} (single defect each): "
                              f"{'SAME' if ga[col].iloc[0] == gb[col].iloc[0] else 'different'} cluster")
        for pid, g in F.groupby("physical_id"):
            if len(g) == 2:
                checks.append(f"[{tag}] {pid}: fwd/rev scans {'SAME' if g[col].nunique() == 1 else 'different'} cluster")

    F = F.round(4)
    F.to_csv(cfg.out / "final_defect_catalog.csv", index=False)

    pid_col = {p: PAL[i % len(PAL)] for i, p in enumerate(sorted(F.physical_id.unique()))}
    hy = F.dropna(subset=["hyst_dV_fixedI_V"]).drop_duplicates("physical_id")
    fig1(F, curves, raw, inv, hy, pid_col, cfg)
    thr = fig2(F, curves, pid_col, cfg)
    write_report(F, sm, meta, pairs, checks, raw, inv, hy, notes, cfg)

    if verbose:
        pd.set_option("display.width", 260, "display.max_columns", 60)
        show = F[["physical_id", "dataset", "defect", "sweep", "onset_neg_V", "onset_pos_V", "pocket_start_V",
                  "pocket_end_V", "pocket_peak_dI_pA", "regime_pos", "regime_mid", "regime_neg", "G_ratio",
                  "rect_ratio_defect", "hyst_dV_fixedI_V", "electronic_class", "cluster", "cluster_sweep_invariant"]]
        log("\n=== FINAL DEFECT CATALOG ===")
        log(show.round(2).to_string(index=False))
        for tag, cl, col in (("raw", raw, "cluster"), ("sweep-invariant", inv, "cluster_sweep_invariant")):
            if cl is None:
                continue
            log(f"\n=== CLUSTERS, {tag} (Ward, k={cl['k']}, silhouette={cl['sil']:.2f}) ===")
            for c, g in F.groupby(col):
                log(f"cluster {c}: " + ", ".join(f"{r.physical_id}/D{int(r.dataset)}" for _, r in g.iterrows()))
        for n in notes:
            log(f"[note] {n}")
        log(f"\nSaved: {cfg.out / 'final_defect_catalog.csv'}, 04_cluster_and_hysteresis.png, "
            f"04_contrast_regimes_summary.png, RESULTS_SUMMARY.md")
    return F


# --------------------------------------------------------------------------- figures
def _scatter(ax, F, cl, labels, pc, title):
    """PCA scatter. Labels are placed away from the top edge so they never collide with the title."""
    P = cl["P"] if pc == "raw" else cl["P"]
    cols = {c: PAL[i % len(PAL)] for i, c in enumerate(sorted(set(labels)))}
    ymin, ymax = P[:, 1].min(), P[:, 1].max()
    span = (ymax - ymin) or 1.0
    ax.margins(x=0.22, y=0.25)
    for (i, r), (x, y), lab in zip(F.iterrows(), P[:, :2], labels):
        fwd = r.sweep.startswith("forward")
        ax.scatter(x, y, s=150, color=cols[lab], marker="o" if fwd else "s", edgecolor="k", zorder=3)
        up = (y - ymin) / span < 0.6                  # top points get their label BELOW the marker
        ax.annotate(f"{r.physical_id}\nD{int(r.dataset)}", (x, y), xytext=(7, 6 if up else -22),
                    textcoords="offset points", fontsize=8)
    ev = cl["pca"].explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({100 * ev[0]:.0f} %)")
    ax.set_ylabel(f"PC2 ({100 * ev[1]:.0f} %)")
    ax.axhline(0, color="gray", lw=0.4)
    ax.axvline(0, color="gray", lw=0.4)
    ax.set_title(title, fontsize=9.5, pad=8)
    ax.grid(alpha=0.3)


def fig1(F, curves, raw, inv, hy, pid_col, cfg):
    ncol = 1 + (raw is not None) + (inv is not None)
    ratios = ([1] if raw is not None else []) + ([1] if inv is not None else []) + [1.15]
    fig = plt.figure(figsize=(7.5 * ncol, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(1, ncol, width_ratios=ratios)
    col = 0
    n = len(F)
    for tag, cl, lab_col in (("raw", raw, "cluster"), ("sweep-invariant", inv, "cluster_sweep_invariant")):
        if cl is None:
            continue
        gl = gs[0, col].subgridspec(2, 1, height_ratios=[2.2, 1])
        ax = fig.add_subplot(gl[0])
        _scatter(ax, F, cl, F[lab_col].values, tag,
                 f"{tag.capitalize()} clustering of {n} defects (Ward, k={cl['k']}, silhouette {cl['sil']:.2f})\n"
                 "circle = forward sweep, square = reverse sweep; colour = cluster")
        ins = fig.add_subplot(gl[1])
        dendrogram(cl["Lk"], labels=[f"{p}\nD{int(d)}" for p, d in zip(F.physical_id, F.dataset)], ax=ins,
                   color_threshold=0, above_threshold_color="gray", leaf_font_size=7)
        ins.tick_params(labelsize=7)
        ins.set_title(f"Ward dendrogram ({tag} features)", fontsize=9)
        ins.set_ylabel("distance", fontsize=8)
        for sp in ("top", "right"):
            ins.spines[sp].set_visible(False)
        col += 1
    ax2 = fig.add_subplot(gs[0, col])
    sig_ref = np.median(F.sigma_bg_pA) * 3e-3        # nA
    for i, r in F.iterrows():
        c = curves[(int(r.dataset), int(r.defect))]
        fwd = r.sweep.startswith("forward")
        ax2.plot(c.V, c.I_core_corr * 1e9, "-" if fwd else "--", color=pid_col[r.physical_id], lw=1.6,
                 marker="o" if fwd else "s", ms=2.5,
                 label=f"{r.physical_id} D{int(r.dataset)} ({'fwd' if fwd else 'rev' if r.sweep.startswith('reverse') else '?'})")
    ax2.set_yscale("symlog", linthresh=max(sig_ref, 1e-3), linscale=0.6)
    ax2.axhline(0, color="k", lw=0.4)
    ax2.set_xlabel("sample bias (V)")
    ax2.set_ylabel("I_core - I_0 (nA, symlog)")
    ttl = "Defect I-V curves (forward solid, reverse dashed)"
    if len(hy):
        ttl += "\n" + "; ".join(f"{r.physical_id}: dV(I={FIXED_FRACTION:.0%}max)={r.hyst_dV_fixedI_V:+.2f} V"
                                for _, r in hy.iterrows())
    ax2.set_title(ttl, fontsize=9)
    ax2.legend(fontsize=7, ncol=2)
    ax2.grid(alpha=0.3)
    fig.savefig(cfg.out / "04_cluster_and_hysteresis.png", dpi=140)
    plt.close(fig)


def fig2(F, curves, pid_col, cfg):
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True,
                            gridspec_kw=dict(height_ratios=[1.15, 1]))
    gsub = axs[0, 0].get_gridspec()
    for a in axs[0, :]:
        a.remove()
    axt = fig.add_subplot(gsub[0, :])
    for i, r in F.iterrows():
        c = curves[(int(r.dataset), int(r.defect))]
        fwd = r.sweep.startswith("forward")
        axt.plot(c.V, c.dabs * 1e12, "-" if fwd else "--", color=pid_col[r.physical_id], lw=1.5,
                 marker="o" if fwd else "s", ms=2.5, label=f"{r.physical_id} D{int(r.dataset)}")
    thr = max(np.median(F.sigma_bg_pA) * 3, 1e-3)
    axt.set_yscale("symlog", linthresh=thr, linscale=0.6)
    axt.axhspan(-thr, thr, color="gray", alpha=0.2, label="±3σ_bg")
    axt.axhline(0, color="k", lw=0.5)
    axt.set_xlabel("sample bias (V)")
    axt.set_ylabel("Δ|I| = |I_core−I_0| − |I_bg−I_0| (pA, symlog)")
    axt.set_title("Calibrated magnitude contrast: <0 current suppression, >0 enhancement", fontsize=11)
    axt.legend(fontsize=7, ncol=4, loc="lower left")
    axt.grid(alpha=0.3)
    names = [("pos", "Positive bias (above onset)"), ("mid", "Mid-gap (pocket peak)"),
             ("neg", "High negative bias")]
    lab = [f"{r.physical_id}\nD{int(r.dataset)}" for _, r in F.iterrows()]
    for a, (key, ttl) in zip(axs[1, :], names):
        v = F[f"dabs_{key}_pA"].fillna(0).values
        cols = [SUP if x < 0 else ENH for x in v]
        a.bar(range(len(v)), np.abs(v), color=cols, edgecolor="k", lw=0.5)
        a.set_yscale("log")
        a.axhline(thr, color="gray", ls=":", lw=1)
        a.set_ylim(thr * 0.5, max(np.abs(v).max(), thr) * 3)
        a.set_xticks(range(len(v)))
        a.set_xticklabels(lab, fontsize=7)
        a.set_title(ttl, fontsize=10)
        a.set_ylabel("|median Δ|I||  (pA, log)")
        a.grid(alpha=0.3, axis="y")
        for i, x in enumerate(v):
            a.text(i, max(abs(x), thr * 0.6) * 1.15, f"{x:+.0f}", ha="center", va="bottom", fontsize=8)
    axs[1, 1].text(0.5, -0.32, "orange = current suppression (Δ|I|<0)    blue = current enhancement (Δ|I|>0)    "
                   "dotted = 3σ_bg", transform=axs[1, 1].transAxes, fontsize=9, ha="center")
    fig.savefig(cfg.out / "04_contrast_regimes_summary.png", dpi=140)
    plt.close(fig)
    return thr


# ----------------------------------------------------------------------------- report
def _members(F, col, c):
    return ", ".join(f"{r.physical_id} (D{int(r.dataset)})" for _, r in F[F[col] == c].iterrows())


def write_report(F, sm, meta, pairs, checks, raw, inv, hy, notes, cfg):
    L = []
    A = L.append
    A("# Results summary - C-AFM defect spectroscopy\n")
    A("All steps are **blind and automated**: no defect coordinates, onset voltages or file-specific "
      "settings are hardcoded. Only `.ibw` files are read; other files (e.g. `.png`) are never opened.\n")
    A("## 1. Data and quality control")
    audit_p = cfg.out / "01_file_audit.csv"
    if audit_p.exists():
        au = pd.read_csv(audit_p)
        A(f"- {au.dataset.nunique()} dataset(s), {len(au)} `.ibw` files in total; "
          f"saturated pixels (|I| >= limit): {int(au.sat_px.sum())}; "
          f"max |I| = {max(abs(au.i_min_nA.min()), abs(au.i_max_nA.max())):.1f} nA.")
    A("- Scan sizes / sweeps: " + ", ".join(
        f"D{d} {meta[d]['scan_nm']:.0f} nm ({meta[d]['direction']})" for d in sorted(meta)) + ".")
    A("- Raw layout `[x_fast, y_slow, layer]` -> `data[..., L].T`; bias from `SurfaceVoltage`, size from `ScanSize` in the wave note.")
    A("- Amplifier zero-offset: I_0 = I_bg(~0 V) = " + ", ".join(
        f"D{d} {sm[sm.dataset == d].I0_pA.iloc[0]:+.1f} pA" for d in sorted(meta)) + " (subtracted from all currents).\n")
    A("## 2. Blind methods")
    A("1. **Destriping**: high-pass row destriping (row median minus smooth baseline along y, defects masked first, persistent step "
      "changes removed). Full row-median subtraction is *not* used for narrow fields because it erases wide defects.")
    A("2. **Drift**: |blob| maps -> constrained cross-correlation (drift limit learned from adjacent frames) -> robust global least squares "
      "-> jump rejection -> smoothing spline + PCHIP through all locked frames; silent band-gap frames are interpolated.")
    A("3. **Defects**: both-polarity half-maximum blob detection, DBSCAN in drift-free coordinates, noise-frame verification, stable "
      "characteristic radius, partial-edge handling.")
    A("4. **Spectroscopy**: core = 0.5 R disk; I_bg from annulus (wide fields) or farthest 20 % of pixels (narrow fields); scans at each "
      "bias and trace/retrace averaged; dI/dV by Savitzky-Golay (w=7, p=3) and 5th-degree polynomial.")
    A("5. **Onsets**: sigma_bg from the quietest part of the sweep (max of point-to-point noise, scan-to-scan repeatability, 0.5 pA floor); "
      "active when |dI-mu0| > 3 sigma_bg for >= 2 consecutive bias steps; isolated mid-gap runs = conducting pockets.\n")
    A("## 3. Tracking performance")
    A("| Dataset | defects | informative frames | locked | drift (nm/frame) | trace vs retrace (px) |\n|---|---|---|---|---|---|")
    for d in sorted(meta):
        dr = meta[d]["drift"]
        nm = meta[d]["nm_px"]
        lk = np.flatnonzero(dr.status.values == "locked")
        if len(lk) > 2 and np.isfinite(nm):
            vx = np.polyfit(lk, dr.dx_px.values[lk] * nm, 1)[0]
            vy = np.polyfit(lk, dr.dy_px.values[lk] * nm, 1)[0]
            pos = dr[["dy_px", "dx_px"]].values
            rp = dr[["retrace_dy_px", "retrace_dx_px"]].values
            dd = np.hypot(*((pos[lk] - pos[lk[0]]) - (rp[lk] - rp[lk[0]])).T)
            A(f"| D{d} | {len(meta[d]['cat'])} | {int(dr.informative.sum())} | {len(lk)} | "
              f"{np.hypot(vx, vy):.3f} | {np.nanmedian(dd):.1f} |")
        else:
            A(f"| D{d} | {len(meta[d]['cat'])} | {int(dr.informative.sum())} | {len(lk)} | n/a | n/a |")
    A("\nLarge trace-vs-retrace disagreement flags unreliable tracking for that dataset.\n")
    A("## 4. Electronic fingerprints (DC-offset calibrated)")
    A("| Defect | Dataset (sweep) | onset - / + (V) | mid-gap pocket (V; peak dI) | regimes: pos / mid / neg | G_def/G_bg | rectification |I(+1.8)/I(-1.8)| |\n|---|---|---|---|---|---|---|")
    for _, r in F.sort_values(["physical_id", "dataset"]).iterrows():
        pk = f"[{r.pocket_start_V:+.2f}, {r.pocket_end_V:+.2f}]; {r.pocket_peak_dI_pA:+.0f} pA" if np.isfinite(r.pocket_start_V) else "none"
        A(f"| {r.physical_id} | D{int(r.dataset)} ({'fwd' if r.sweep.startswith('forward') else 'rev' if r.sweep.startswith('reverse') else '?'}) | "
          f"{r.onset_neg_V:+.2f} / {r.onset_pos_V:+.2f} | {pk} | {r.regime_pos} / {r.regime_mid} / {r.regime_neg} | "
          f"{r.G_ratio:.2f}{' (peak at sweep boundary)' if r.peak_G_boundary_flag == 'boundary' else ''} | {r.rect_ratio_defect:.0f} |")
    A("\nRule-based electronic class: " + "; ".join(f"{r.physical_id}/D{int(r.dataset)}: {r.electronic_class}" for _, r in F.iterrows()) + "\n")
    A(f"**Regime summary over {len(F)} defect curve(s):**")
    for key, nm_ in (("pos", "positive bias"), ("mid", "mid-gap"), ("neg", "negative bias")):
        vc = F[f"regime_{key}"].value_counts().to_dict()
        v = F[f"dabs_{key}_pA"]
        A(f"- *{nm_}*: " + ", ".join(f"{n} x {k}" for k, n in vc.items())
          + f"; median delta|I| from {v.min():+.0f} to {v.max():+.0f} pA.")
    A(f"- Interior G_def/G_bg: {F.G_ratio.min():.2f}-{F.G_ratio.max():.2f} (< 1 in {int((F.G_ratio < 1).sum())}/{len(F)}); "
      f"rectification |I(+1.8)/I(-1.8)| (defect): {F.rect_ratio_defect.min():.0f}-{F.rect_ratio_defect.max():.0f}.\n")
    A("## 5. Forward vs reverse sweep (hysteresis)")
    if len(hy):
        A("| Defect | dV at I = 10 % of max (rev - fwd) | d onset+ (V) | d onset- (V) | d pocket peak (V) | rms signed-log diff |\n|---|---|---|---|---|---|")
        for _, r in hy.iterrows():
            A(f"| {r.physical_id} | {r.hyst_dV_fixedI_V:+.2f} | {r.hyst_d_onset_pos_V:+.2f} | {r.hyst_d_onset_neg_V:+.2f} | "
              f"{r.hyst_d_pocket_V:+.2f} | {r.hyst_rms_slog:.2f} |")
        vec = []
        for a_, b_ in pairs:
            ca, cb = meta[a_]["cat"], meta[b_]["cat"]
            if len(ca) >= 2 and len(ca) == len(cb):
                va = ca[["x_nm", "y_nm"]].values[1] - ca[["x_nm", "y_nm"]].values[0]
                vb = cb[["x_nm", "y_nm"]].values[1] - cb[["x_nm", "y_nm"]].values[0]
                vec.append(f"D{a_}/D{b_} inter-defect vector ({va[0]:+.1f},{va[1]:+.1f}) vs ({vb[0]:+.1f},{vb[1]:+.1f}) nm")
        A("\nDefects were matched between forward and reverse scans by the best translation of their drift-free coordinates"
          + (" (" + "; ".join(vec) + ").\n" if vec else ".\n"))
    else:
        A("Skipped: no forward/reverse pair of datasets with matched defects was available.\n")
    A("## 6. Unsupervised classification")
    if raw is None:
        A("Skipped (" + "; ".join(n for n in notes if "clustering" in n) + ").\n")
    else:
        A("Standardised intrinsic features (onsets, pocket, calibrated regime magnitudes/signs, conductance ratio, rectification; "
          "geometry and hysteresis excluded) -> Ward hierarchical clustering with silhouette-selected k and PCA. "
          "Two variants are reported when several sweep directions exist: **raw** and **sweep-invariant** "
          "(features centred within each sweep direction before standardising, so the shared hysteresis offset cannot dominate).\n")
        for tag, cl, col in (("Raw", raw, "cluster"), ("Sweep-invariant", inv, "cluster_sweep_invariant")):
            if cl is None:
                continue
            ev = cl["pca"].explained_variance_ratio_
            A(f"**{tag}** (k={cl['k']}, silhouette {cl['sil']:.2f}; PC1 {100 * ev[0]:.0f} %, PC2 {100 * ev[1]:.0f} %):")
            for c in sorted(F[col].unique()):
                A(f"- cluster {c}: {_members(F, col, c)}")
            A("")
        if inv is None and F.sweep.nunique() > 1:
            A("_Sweep-invariant clustering skipped: each sweep direction needs >= 2 defects._\n")
        if checks:
            A("Separation checks:")
            for c in checks:
                A(f"- {c}")
        by_sweep = bool((F.groupby("cluster").sweep.nunique() == 1).all()) and F.sweep.nunique() > 1
        A(f"\nBecause n = {len(F)}, clusters are descriptive, not statistically validated. "
          + ("The raw partition follows the **sweep direction**, i.e. the dominant electronic difference is hysteresis, "
             "not defect identity; the sweep-invariant clustering shows what remains once that offset is removed."
             if by_sweep else "Raw cluster membership mixes sweep directions and datasets."))
        A("")
    A("## 7. Caveats")
    floor = int((F.sigma_bg_pA <= 0.51).sum())
    A(f"- sigma_bg is at its 0.5 pA floor for {floor}/{len(F)} curves (3 sigma = 1.5 pA); pockets of a few pA are only marginally above threshold.")
    A(f"- Negative-bias contrast flagged *marginal* (single strong end-of-sweep step): "
      f"{int(F.contrast_onset_neg_source.astype(str).str.contains('marginal').sum())}/{len(F)} curves.")
    A(f"- Peak G at the sweep boundary (flag in catalog): {int((F.peak_G_boundary_flag == 'boundary').sum())}/{len(F)} curves.")
    A("- Destriped currents can differ from raw frame medians in frames with banding transients (see `03_iv_curves/dc_level_check.csv`).")
    for n in notes:
        A(f"- {n}")
    A("")
    A("## 8. Deliverables")
    A("`final_defect_catalog.csv`, `04_cluster_and_hysteresis.png`, `04_contrast_regimes_summary.png`, "
      "`03_iv_curves/`, `03_spectroscopy_summary.csv`, `02_tracking_D*.png`, `tracked/`, `01_file_audit.csv`, `01_destripe_check.png`.")
    (cfg.out / "RESULTS_SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
