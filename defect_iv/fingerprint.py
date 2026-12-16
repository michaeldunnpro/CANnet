"""Per-defect fingerprints and a rule-based label (Wave 3, "Classification").

One row per defect and dataset in ``results/fingerprints.csv`` (contract columns first, extra
columns after). No supervised classifier: there are at most three defects. D1 and D2 are
reported side by side (``results/anomaly/fingerprint_d1_vs_d2.csv``) and never averaged.

No model describes -2..+2 V (chi2/n 6-12; physics review wave 4b, Q4), so nothing here is labelled
from the full-branch fit and no full-branch parameter is tabulated. Sources:
- Bright window (-0.7..-0.1 V, fixed in advance): ``results/mechanism/bright_window.csv`` (scope
  "window"; rule radius, same-row surface, all centres, D2 acq 0/1 excluded). The contract columns
  dV_V / dV_lo_V / dV_hi_V hold the window M2 onset displacement of trace rep 0 (a core mean at r_core).
- Branches: ``results/mechanism/dataset{N}_{X}_fits.csv`` rows with branch "neg" (V < 0) and "pos"
  (V > 0), same configuration: the selected model of each of the 4 series and the trace rep 0
  parameters with 95 % intervals (not coverage-calibrated and not rescaled for chi2/n, review Q6.6:
  lower bounds on the uncertainty).
- Radii: ``results/radial/core_radius.csv`` (r_core_nm) and ``half_contrast.csv``
  (r_apparent_nm = median half-contrast radius over status-ok scans at +1.0..+2.0 V; the
  bright-window and -2 V values are extra columns).
- Ring: ``results/radial/rings.csv`` (z >= 5 rule; see RING_RULE).
- Candidate windows: ``results/candidate_windows.csv`` (branch scan).
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from . import io
from . import mechanism as me
from . import models as mdl

REPO = io.REPO
OUT_CSV = REPO / "results" / "fingerprints.csv"
OUT_DIR = REPO / "results" / "anomaly"
MECH_DIR = REPO / "results" / "mechanism"
RADIAL_DIR = REPO / "results" / "radial"

FIELDS = ["defect", "dataset", "T", "T_lo", "T_hi", "dV_V", "dV_lo_V", "dV_hi_V", "alpha", "alpha_lo",
          "alpha_hi", "preferred_model", "indistinguishable_from", "r_core_nm", "r_apparent_nm", "ring",
          "ring_r_nm", "n_candidate_windows", "label", "label_rule"]
EXTRA = ["bw_selected_by_series", "bw_M2_dV_by_series", "bw_M2_chi2n", "neg_selected_by_series", "neg_model",
         "neg_params", "neg_chi2n", "pos_selected_by_series", "pos_model", "pos_params", "pos_chi2n",
         "full_range_chi2n", "r_apparent_brightwin_nm", "r_apparent_m2V_nm", "ring_detail", "n_windows_passed",
         "n_candidate_windows_strict", "candidate_clusters", "candidate_clusters_strict", "ring_with_d2_acq01",
         "tracking_note"]
EXCLUDE_ACQ = {2: (0, 1)}  # contract decision 9: D2 acq 0/1 (-2.0 V) anomalous junction state
BW_RANGE_V = (-0.7, -0.1)

RING_SUB_Z = 3.5  # sub-threshold annulus: ring_z >= this (the radial agent reports 3.5-5 in rings.csv)

LABEL_RULE = (
    "label = bright-window term + branch terms + 'no model fits the full range' + qualifiers. "
    "Bright window (-0.7..-0.1 V, fixed in advance; trace rep 0): if M2 is selected and its 95 % interval "
    "excludes 0, 'onset displacement / local gap widening: dV = x [lo, hi] V' when dV < 0 (the negative "
    "onset moves away from 0 V) or 'onset displacement toward 0 V: dV = ...' when dV > 0; otherwise "
    "'bright window: <model>' ('ambiguous: a or b' for a tie). Branch terms: 'neg branch <model>' / "
    "'pos branch <model>' (selected model of trace rep 0, 'ambiguous: a or b' for a tie) with its "
    "parameter words: T<1 / T>1 / T~1, alpha<1 / alpha>1 / alpha~1 (interval vs the neutral value), and a "
    "shift dV as 'onset away from 0 V' (dV<0 on neg, dV>0 on pos) or 'onset toward 0 V'. Branch and window "
    "intervals are not coverage-calibrated or rescaled for chi2/n (review Q6.6). 'no model fits the full "
    "range (chi2/n a-b)' always (review Q4; full-branch parameters are not tabulated, so T and alpha are "
    "empty). Qualifiers: 'series disagree (...)' if the 4 (channel, repeat) series select different models "
    "in the window or a branch; '+N candidate window(s) in K cluster(s): ...' from candidate_windows.csv "
    "(branch scan; windows merged when they overlap with the same z sign and |I| direction; per defect, "
    "both sweeps together; a candidate is a reproducible residual of the branch model, not an in-gap "
    "state); '(strict: M)' = windows passing exactly in all 8 series; 'ring' / 'sub-threshold annulus' "
    "from the ring rule. Wording follows the physics review: 'onset displacement', not 'rigid band shift', "
    "'band bending' or 'enhanced transmission'.")
RING_RULE = (
    "D2 acq 0/1 (-2.0 V, anomalous junction state, contract decision 9) are left out; "
    "ring_with_d2_acq01 gives the verdict with them. ring = 'confirmed' if any fitted-centre scan has ring_z >= 5 and survives the centre shift; "
    "'not confirmed' if some scan has ring_z >= 5 but none survives the shift; then "
    "'; reproducible sub-threshold annulus' if scans from both repeats at one bias have ring_z >= 3.5 "
    "with the same ring sign, '; sub-threshold annulus (one repeat)' if only one repeat does; "
    "'none' otherwise. ring_r_nm = median ring radius of those scans.")
D34_RULE = ("D3/D4: no clean surface in the 10 nm frame (radial flatness test fails), the reference is "
            "the frame edge, so no absolute T, dV, alpha and no window scan (prompt rule); radius and "
            "ring only (relative to frame edge).")
TRACKING_NOTE = {
    "A": ("tracking: A keeps its own fit at every bias (contract decision 8, reverted anchoring); the D1/D2 drift "
          "tracks agree at the boundary; at -1.6..-2 V the dark features sit ~+3 nm in x off the defect sites "
          "(probably a tip/image shift), so -1.6..-2 V core currents may be off-centre; the B-to-partner anchored "
          "D2 centre is a sensitivity only (results/tracking/dataset2_anchored_sensitivity.csv)"),
    "B": ("tracking: own fit at every bias; at -1.6..-2 V the dark feature sits ~+3 nm in x off B's site "
          "(D1 and D2), probably a tip/image shift"),
    "C": ("tracking: C drifts out of the 10 nm frame in D4 (21 of 82 frames fitted); C is probably B by "
          "position, not shown by signature, and is not pooled with B"),
}


# --------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------

def _read(path):
    p = Path(path)
    if not p.is_file():
        return []
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def _num(v, default=float("nan")):
    try:
        s = str(v).strip()
        return float(s) if s not in ("", "nan", "None") else default
    except (TypeError, ValueError):
        return default


def _flag_main(r):
    return str(r.get("includes_d2_acq01", "")).strip().lower() != "yes"  # decision 9: main excludes D2 acq 0/1


def mechanism_rows(dataset, defect, path=None) -> list[dict]:
    """Rows of the mechanism agent's real-data fits CSV for the primary configuration (rule radius,
    same-row surface, all centres, D2 acq 0/1 excluded), or []."""
    out = []
    for r in _read(path or MECH_DIR / f"dataset{dataset}_{defect}_fits.csv"):
        variant = str(r.get("radius_variant", "")).strip().lower()
        if str(r.get("surface_kind", "same_rows")).strip() not in ("same_rows", ""):
            continue
        if str(r.get("centres", "all")).strip() not in ("all", "") or not _flag_main(r):
            continue
        if variant and variant not in ("primary", "rule", "contract"):
            continue
        if not variant and abs(_num(r.get("r_core_scale"), 1.0) - 1.0) > 1e-6:
            continue
        out.append(r)
    return out


def _sel_from_rows(rows):
    """(selected, indistinguishable list) from fits-table rows of one series and branch/scope."""
    yes = [r["model"] for r in rows if r.get("selected") == "yes"]
    tie = [r["model"] for r in rows if r.get("selected") == "tie"]
    if yes:
        return yes[0], []
    if not tie:
        fails = sorted({r.get("status", "") for r in rows if str(r.get("status", "ok")) not in ("ok", "")})
        return ("failed: " + "; ".join(fails)) if fails else "no selection", []
    return "not distinguishable", tie


def _sel_name(sel, ind):
    return "ambiguous: " + " or ".join(ind) if sel == "not distinguishable" else sel


def _chi2n(r):
    n = _num(r.get("n"))
    return _num(r.get("chi2")) / n if n and np.isfinite(n) else float("nan")


def _series_rows(rows, ch, rep, key, value):
    return [r for r in rows if r.get("channel") == ch and int(_num(r.get("repeat"), -1)) == rep and r.get(key) == value]


def _ci(r, q):
    lo_k, hi_k = {"T": ("T_lo", "T_hi"), "dV_V": ("dV_lo_V", "dV_hi_V"), "alpha": ("alpha_lo", "alpha_hi")}[q]
    return _num(r.get(q)), _num(r.get(lo_k)), _num(r.get(hi_k))


def param_words(model, r, branch) -> list[str]:
    """Parameter words of LABEL_RULE for one fitted model row."""
    out = []
    if mdl.uses(model, "T"):
        _, lo, hi = _ci(r, "T")
        out.append("T<1" if hi < 1 else "T>1" if lo > 1 else "T~1")
    if mdl.uses(model, "dV_V"):
        v, lo, hi = _ci(r, "dV_V")
        if lo > 0 or hi < 0:
            away = (v < 0) if branch == "neg" else (v > 0)
            out.append(f"onset {'away from' if away else 'toward'} 0 V (dV {v:+.3f} V)")
        else:
            out.append("dV~0")
    if mdl.uses(model, "alpha"):
        _, lo, hi = _ci(r, "alpha")
        out.append("alpha<1" if hi < 1 else "alpha>1" if lo > 1 else "alpha~1")
    return out


def param_text(model, r) -> str:
    """'T 1.03 [1.02, 1.04]; dV -0.091 [-0.10, -0.08] V' for the parameters the model uses."""
    parts = []
    for q, unit in (("T", ""), ("dV_V", " V"), ("alpha", "")):
        if mdl.uses(model, q):
            v, lo, hi = _ci(r, q)
            parts.append(f"{q.split('_')[0]} {v:.4g} [{lo:.4g}, {hi:.4g}]{unit}")
    return "; ".join(parts)


def branch_params(dataset, defect, path=None) -> dict:
    """Per branch ("neg", "pos"): selected model by series, the trace rep 0 selection with its parameter
    text and words, its chi2/n; plus the chi2/n range of the full-branch selections ("full_chi2n")."""
    rows = mechanism_rows(dataset, defect, path)
    out = {"found": bool(rows)}
    for br in ("neg", "pos", "full"):
        by, chi = {}, []
        for ch in io.CHANNELS:
            for rep in (0, 1):
                sr = _series_rows(rows, ch, rep, "branch", br)
                if not sr:
                    continue
                sel, ind = _sel_from_rows(sr)
                by[f"{ch} rep{rep}"] = _sel_name(sel, ind)
                pick = [r for r in sr if r.get("selected") in ("yes", "tie")]
                chi += [_chi2n(r) for r in pick]
        prim = _series_rows(rows, "trace", 0, "branch", br)
        sel, ind = _sel_from_rows(prim) if prim else ("no selection", [])
        fits = {r["model"]: r for r in prim}
        if sel == "not distinguishable":
            best = min(ind, key=lambda m: _num(fits[m].get("bic"), float("inf")))
        else:
            best = sel if sel in fits else ""
        d = {"by_series": by, "selected": sel, "indistinguishable": ind, "model": _sel_name(sel, ind),
             "chi2n_range": (min(chi), max(chi)) if chi else (float("nan"), float("nan"))}
        if best:
            d.update(best=best, params=param_text(best, fits[best]), words=param_words(best, fits[best], br),
                     chi2n=_chi2n(fits[best]))
        out[br] = d
    return out


def bright_window_params(dataset, defect, path=None) -> dict:
    """Bright-window (-0.7..-0.1 V) result from bright_window.csv: the selection per series, the M2 dV
    per series and the trace rep 0 M2 row."""
    rows = [r for r in _read(path or MECH_DIR / "bright_window.csv")
            if int(_num(r.get("dataset"))) == dataset and r.get("defect") == defect and r.get("scope") == "window"
            and r.get("radius_variant", "rule") == "rule" and r.get("surface_kind", "same_rows") == "same_rows"
            and r.get("centres", "all") == "all" and _flag_main(r)]
    out = {"found": bool(rows), "by_series": {}, "dV_by_series": {}}
    for ch in io.CHANNELS:
        for rep in (0, 1):
            sr = [r for r in rows if r.get("channel") == ch and int(_num(r.get("repeat"), -1)) == rep]
            if not sr:
                continue
            sel = sr[0].get("scope_selected", "")
            out["by_series"][f"{ch} rep{rep}"] = sel
            m2 = next((r for r in sr if r["model"] == "M2"), None)
            if m2:
                v, lo, hi = _ci(m2, "dV_V")
                out["dV_by_series"][f"{ch} rep{rep}"] = f"{v:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            if ch == "trace" and rep == 0:
                out["selected"] = sel
                out["ties"] = [r["model"] for r in sr if _num(r.get("dbic"), 99) < me_dbic()] if sel == "not distinguishable" else []
                out["m2"] = m2
    return out


def me_dbic():
    return float(me.DBIC_THRESHOLD)


def apparent_radii(dataset, defect, path=None) -> dict:
    rows = [r for r in _read(path or RADIAL_DIR / "half_contrast.csv")
            if int(_num(r["dataset"])) == dataset and r["defect"] == defect and r["status"] == "ok"]
    def med(lo, hi):
        v = [_num(r["r_half_nm"]) for r in rows if lo - 1e-9 <= _num(r["bias_V"]) <= hi + 1e-9]
        v = [x for x in v if np.isfinite(x)]
        return float(np.median(v)) if v else float("nan")
    return {"r_apparent_nm": med(1.0, 2.0), "r_apparent_brightwin_nm": med(-0.7, -0.1),
            "r_apparent_m2V_nm": med(-2.0, -1.6)}


def ring_summary(rows, z_ring=5.0, z_sub=RING_SUB_Z) -> dict:
    """Apply RING_RULE to the rings.csv rows of one defect and dataset."""
    def z(r):
        return _num(r.get("ring_z"))
    tested = [r for r in rows if r.get("centre_status", "fitted") == "fitted" and np.isfinite(z(r))]
    above = [r for r in tested if z(r) >= z_ring and r.get("ring") in ("same_sign", "opposite_sign")]
    confirmed = [r for r in above if str(r.get("survives_centre_shift")).strip() == "True"]
    by_bias = {}
    for r in tested:
        if z(r) >= z_sub:
            sg = int(np.sign(_num(r.get("ring_minus_centre_nA"), 0.0)))
            by_bias.setdefault((round(_num(r["bias_V"]), 3), sg), []).append(r)
    repro = {k: v for k, v in by_bias.items() if len({int(_num(x["repeat"])) for x in v}) == 2}
    if confirmed:
        label = "confirmed"
        use = confirmed
    elif above:
        label = "not confirmed"
        use = above
    else:
        label = "none"
        use = []
    if repro:
        label = ("not confirmed; reproducible sub-threshold annulus" if label != "confirmed"
                 else "confirmed; reproducible annulus")
        use = [x for v in repro.values() for x in v]
    elif by_bias and label != "confirmed":
        label = (label if label != "none" else "") + ("; " if label not in ("none", "") else "") + \
            "sub-threshold annulus (one repeat)"
        use = use or [x for v in by_bias.values() for x in v]
    r_nm = float(np.median([_num(x["ring_r_nm"]) for x in use])) if use else float("nan")
    detail = "; ".join(f"{_num(x['bias_V']):+.1f} V {x['channel']} rep{int(_num(x['repeat']))} z={z(x):.1f}"
                       f" r={_num(x['ring_r_nm']):.2f} nm shift={x.get('survives_centre_shift', '') or '-'}"
                       for x in sorted(use, key=lambda x: -z(x)))
    return {"ring": label, "ring_r_nm": r_nm, "ring_detail": detail}


def candidate_clusters(cand_rows, field="candidate") -> list[str]:
    """Candidate windows of one defect merged into clusters of overlapping windows with the same z sign and
    |I| direction, e.g. '- enhanced |I| -2.0..-1.4 V (9 windows)'."""
    groups = {}
    for c in cand_rows:
        if str(c.get(field)).strip() != "True":
            continue
        groups.setdefault((c["sign"], c["abs_I_change"]), []).append((_num(c["V_lo_V"]), _num(c["V_hi_V"])))
    out = []
    for (sg, ai), spans in groups.items():
        merged = []
        for lo, hi in sorted(spans):
            if merged and lo < merged[-1][1] - 1e-9:
                merged[-1][1] = max(merged[-1][1], hi)
                merged[-1][2] += 1
            else:
                merged.append([lo, hi, 1])
        out += [(lo, f"{sg} {ai} |I| {lo:+.1f}..{hi:+.1f} V ({n} windows)") for lo, hi, n in merged]
    return [txt for _, txt in sorted(out)]


def label_for(p, n_cand, ring, clusters=None, n_strict=0) -> str:
    """Rule-based label (LABEL_RULE). p = {"bw": bright_window_params, "br": branch_params}."""
    bw, br = p.get("bw", {}), p.get("br", {})
    terms = []
    m2, sel = bw.get("m2"), bw.get("selected", "")
    if bw.get("found") and sel == "M2" and m2:
        v, lo, hi = _ci(m2, "dV_V")
        if hi < 0:
            terms.append(f"onset displacement / local gap widening: bright-window dV = {v:+.3f} [{lo:+.3f}, {hi:+.3f}] V")
        elif lo > 0:
            terms.append(f"onset displacement toward 0 V: bright-window dV = {v:+.3f} [{lo:+.3f}, {hi:+.3f}] V")
        else:
            terms.append("bright window: M2 with dV~0")
    elif bw.get("found"):
        terms.append("bright window: " + (_sel_name(sel, bw.get("ties", [])) if sel else "no selection"))
    else:
        terms.append("bright window: not available")
    for b in ("neg", "pos"):
        d = br.get(b)
        if not d:
            continue
        w = d.get("words") or []
        terms.append(f"{b} branch {d['model']}" + (f" ({', '.join(w)})" if w else ""))
    lo_c, hi_c = br.get("full", {}).get("chi2n_range", (float("nan"), float("nan")))
    terms.append("no model fits the full range" + (f" (chi2/n {lo_c:.1f}-{hi_c:.1f})" if np.isfinite(lo_c) else ""))
    q = []
    dis = []
    if len(set(bw.get("by_series", {}).values())) > 1:
        dis.append("window " + ", ".join(f"{k}: {v}" for k, v in bw["by_series"].items()))
    for b in ("neg", "pos"):
        by = br.get(b, {}).get("by_series", {})
        if len(set(by.values())) > 1:
            dis.append(f"{b} " + ", ".join(f"{k}: {v}" for k, v in by.items()))
    if dis:
        q.append("series disagree (" + "; ".join(dis) + ")")
    if clusters:
        q.append(f"+{n_cand} candidate window(s) in {len(clusters)} cluster(s): " + ", ".join(clusters)
                 + f" (strict: {n_strict})")
    elif n_cand:
        q.append(f"+{n_cand} candidate window(s) (strict: {n_strict})")
    if ring.startswith("confirmed"):
        q.append("ring")
    elif "annulus" in ring:
        q.append("sub-threshold annulus")
    return "; ".join(terms) + ("; " + "; ".join(q) if q else "")


def fingerprint_rows(candidates=None) -> list[dict]:
    from . import radial  # noqa: PLC0415
    core = radial.load_core_radius()
    rings = _read(RADIAL_DIR / "rings.csv")
    cand = candidates if candidates is not None else _read(REPO / "results" / "candidate_windows.csv")
    out = []
    for (d, X) in ((1, "A"), (2, "A"), (1, "B"), (2, "B"), (3, "C"), (4, "C")):
        rr_all = [r for r in rings if int(_num(r["dataset"])) == d and r["defect"] == X]
        rr = [r for r in rr_all if int(_num(r["acq_index"], -1)) not in EXCLUDE_ACQ.get(d, ())]
        ring = ring_summary(rr)
        ring_with = ring_summary(rr_all)["ring"] if len(rr) != len(rr_all) else ""
        rad = apparent_radii(d, X)
        row = {"defect": X, "dataset": d, "r_core_nm": float(core[(d, X)]["r_core_nm"]), **rad, **ring,
               "ring_with_d2_acq01": ring_with, "tracking_note": TRACKING_NOTE[X]}
        if d in (3, 4):
            row.update(label="no absolute mechanism (frame-edge reference)" +
                       ("; sub-threshold annulus" if "annulus" in ring["ring"] else ""),
                       label_rule=D34_RULE + " " + RING_RULE, n_candidate_windows="", n_windows_passed="")
            out.append(row)
            continue
        cx = [c for c in cand if c["defect"] == X]
        n_cand = sum(1 for c in cx if str(c["candidate"]).strip() == "True")
        n_strict = sum(1 for c in cx if str(c.get("candidate_strict")).strip() == "True")
        clusters = candidate_clusters(cx)
        bw, br = bright_window_params(d, X), branch_params(d, X)
        m2 = bw.get("m2")
        if m2:
            v, lo, hi = _ci(m2, "dV_V")
            row.update(dV_V=v, dV_lo_V=lo, dV_hi_V=hi, bw_M2_chi2n=_chi2n(m2))
        bsel = bw.get("selected", "")
        row.update(T="", T_lo="", T_hi="", alpha="", alpha_lo="", alpha_hi="",
                   preferred_model=f"{_sel_name(bsel, bw.get('ties', [])) if bsel else 'n/a'} (bright window "
                                   f"{BW_RANGE_V[0]:+.1f}..{BW_RANGE_V[1]:+.1f} V); none over -2..+2 V",
                   indistinguishable_from=";".join(bw.get("ties", [])),
                   bw_selected_by_series="; ".join(f"{k}: {v}" for k, v in bw.get("by_series", {}).items()),
                   bw_M2_dV_by_series="; ".join(f"{k}: {v}" for k, v in bw.get("dV_by_series", {}).items()),
                   n_candidate_windows=n_cand, n_candidate_windows_strict=n_strict, n_windows_passed=len(cx),
                   candidate_clusters="; ".join(clusters),
                   candidate_clusters_strict="; ".join(candidate_clusters(cx, "candidate_strict")),
                   label=label_for({"bw": bw, "br": br}, n_cand, ring["ring"], clusters, n_strict),
                   label_rule=LABEL_RULE + " " + RING_RULE)
        for b in ("neg", "pos"):
            bd = br.get(b, {})
            row[f"{b}_selected_by_series"] = "; ".join(f"{k}: {v}" for k, v in bd.get("by_series", {}).items())
            row[f"{b}_model"] = bd.get("model", "")
            row[f"{b}_params"] = (f"{bd['best']}: {bd['params']}" if bd.get("best") else "")
            row[f"{b}_chi2n"] = bd.get("chi2n", float("nan"))
        lo_c, hi_c = br.get("full", {}).get("chi2n_range", (float("nan"), float("nan")))
        row["full_range_chi2n"] = f"{lo_c:.1f}-{hi_c:.1f}" if np.isfinite(lo_c) else ""
        out.append(row)
    return out


SYSTEMATICS_NOTE = {
    "A": ("per review Q5, between-dataset differences in dV/alpha depend on the parametrisation (window M3 "
          "alpha and dV/V_onset differ, absolute dV overlaps); no defect change is claimed"),
    "B": "within systematics (review Q5: interval gap ~0.005 V < systematics ~0.01 V); no defect change is claimed",
}


def d1_vs_d2(rows) -> list[dict]:
    """Side-by-side D1 / D2 comparison per defect (no averaging), with the review-Q5 systematics note."""
    out = []
    keys = ["preferred_model", "dV_V", "bw_M2_dV_by_series", "neg_model", "neg_params", "pos_model", "pos_params",
            "full_range_chi2n", "r_core_nm", "r_apparent_nm", "r_apparent_brightwin_nm", "r_apparent_m2V_nm",
            "ring", "ring_r_nm", "label"]
    for X in ("A", "B"):
        a = next(r for r in rows if r["defect"] == X and r["dataset"] == 1)
        b = next(r for r in rows if r["defect"] == X and r["dataset"] == 2)
        for k in keys:
            va, vb = a.get(k, ""), b.get(k, "")
            note = ""
            if k == "dV_V" and va != "" and vb != "":
                ov = _num(a["dV_lo_V"]) <= _num(b["dV_hi_V"]) and _num(b["dV_lo_V"]) <= _num(a["dV_hi_V"])
                note = ("95 % intervals overlap" if ov else "95 % intervals do not overlap") + "; " + SYSTEMATICS_NOTE[X]
                va = f"{_num(va):+.4f} [{_num(a['dV_lo_V']):+.4f}, {_num(a['dV_hi_V']):+.4f}]"
                vb = f"{_num(vb):+.4f} [{_num(b['dV_lo_V']):+.4f}, {_num(b['dV_hi_V']):+.4f}]"
            elif isinstance(va, float) or isinstance(vb, float):
                va = f"{_num(va):.3g}" if va != "" else ""
                vb = f"{_num(vb):.3g}" if vb != "" else ""
                note = "" if va == vb else "differs (no interval)"
            else:
                note = "same" if va == vb else "differs"
            if k in ("neg_params", "pos_params", "bw_M2_dV_by_series") and va != vb:
                note += "; " + SYSTEMATICS_NOTE[X]
            out.append({"defect": X, "quantity": k, "D1_sweep_down": va, "D2_sweep_up": vb, "comparison": note})
    return out


def _fmt(v):
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (float, np.floating)):
        return "" if not math.isfinite(float(v)) else f"{float(v):.6g}"
    return v


def write_csv(path, rows, fields):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k, "")) for k in fields})


def main(argv=None):
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description="Fingerprints and rule-based labels (needs candidate_windows.csv).")
    ap.parse_args(argv)
    rows = fingerprint_rows()
    write_csv(OUT_CSV, rows, FIELDS + EXTRA)
    comp = d1_vs_d2(rows)
    write_csv(OUT_DIR / "fingerprint_d1_vs_d2.csv", comp, ["defect", "quantity", "D1_sweep_down", "D2_sweep_up",
                                                         "comparison"])
    for r in rows:
        print(f"D{r['dataset']} {r['defect']}: dV={r.get('dV_V', '')}  ring={r['ring']}  label={r['label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
