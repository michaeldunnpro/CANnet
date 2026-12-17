#!/usr/bin/env python3
"""plotting_1 -- I-V, dI/dV and mid-gap states of the defect(s) in MoS2 from a
U-Net spot table (e.g. "spots 10.csv", "spots 12.csv").

Usage
-----
Command line (one or more tables, from any folder):
    python "plotting day3/plotting_1" "plotting day3/spots_12.csv"
    python "plotting day3/plotting_1" a.csv b.csv --out-dir results/ --summary results/all_defects.csv
    python "plotting day3/plotting_1" *.csv --no-plots --quiet           # fast batch run
    python "plotting day3/plotting_1" spots.csv --defect-xy 3.1 1.2     # force the defect position
    python "plotting day3/plotting_1" spots.csv --gap -1.65 0.95        # force the band edges

From the model pipeline (Python), right after the spot table is made:
    import importlib.util, importlib.machinery
    path = "plotting day3/plotting_1"
    loader = importlib.machinery.SourceFileLoader("plotting_1", path)
    p1 = importlib.util.module_from_spec(importlib.util.spec_from_loader("plotting_1", loader))
    loader.exec_module(p1)
    summary = p1.process(spots_df, out_dir="results", name="spots_15")   # DataFrame, list of dicts or CSV path
    summary = p1.process("spots_15.csv", plots=False, n_defects=2)      # CLI flags as keyword arguments
(with the file renamed to plotting_1.py a plain `import plotting_1` works too).
process() never raises on bad data: a table or defect that cannot be analysed
comes back as a summary row with status "error: ..." / "skipped: ...".

Input
-----
One row per spot found by the model in one constant-height current image
(one image per bias), as a CSV (comma, semicolon or tab), a pandas DataFrame
or a list of dicts. Column names are matched case-insensitively (see ALIASES);
currents may be in nA, pA, uA or A and the bias in V or mV (unit taken from the
column-name suffix, e.g. mean_current_pA). If there is no bias column the bias
is read from the image name ("D2_-1.90V"). Duplicate rows are dropped.
    bias [V]                        required  (or image name containing it)
    mean_current_nA                 required  mean current inside the model contour (defect CORE)
    x_nm, y_nm                      optional  spot centre (without them every row = the defect)
    eq_diam_nm or area_nm2          optional  core size (used to recognise the defect)
    halo_eq_diam_nm                 optional  size of the halo around the core (new format)
    track_id                        optional  model track; spots on the defect's track are kept
                                              even if their centre moved
    unc_total_nA                    optional  1-sigma of the spot current
    background_nA                   optional  mean current of the background (see below)
    unc_total_background_nA         optional  1-sigma of the background
    source                          optional  dataset id; each source is analysed separately

Two background conventions are handled automatically:
    new format (has a halo column): background = clean surface, i.e. the image
        mean with every defect core AND its halo cut out.
    old format (no halo column):    background = everything outside the core
        contours, so it still contains the halos. The defect's own field pulls
        that background towards the defect -> excess current / dI/dV and band
        shifts come out too small. The report says so.

What it does
------------
1. Finds the defect(s). The model also flags spurious spots (mostly near the
   band edges where the lattice contrast is strong). A defect is a place that
   is flagged in many bias images: the most-flagged place first, then every
   further place flagged in at least --min-frac (default half) of the images
   (--n-defects N forces a number). At every bias only the spot overlapping
   each defect is kept; the rest are discarded as spurious. A kept spot whose
   centre is off by more than half the defect radius, or that is much smaller
   than the defect, is marked "low confidence" (hollow markers).
2. Removes the current offset I0 (the current at 0 V must be zero; any value
   there is amplifier offset). I0 is taken from the background at/around 0 V.
3. dI/dV by finite differences between neighbouring biases only. Biases that
   the model skipped are never differentiated across (dashed lines in I-V).
4. Band edges VB/CB from the background dI/dV: coming from +-2 V inwards, the
   first point where dI/dV drops below the threshold (max(--edge-thr, 3 sigma)).
   One noisy outermost point and single dips inside a band are ignored.
5. Mid-gap states. Inside the gap (one and a half bias steps away from each
   edge, so that band onsets are not counted) we look, above a detection floor
   set by the noise inside the gap (max(--peak-thr, 3 sigma)), for
     * peaks of the defect dI/dV,
     * peaks of the excess dI/dV  dG = dI/dV(defect) - dI/dV(background),
   and test every candidate with
     * background test: does the clean surface show the same peak?
     * net-current test: real extra states ADD current, so the excess current
       dI = I_defect - I_background must be larger beyond the peak than before
       it. A feature that is only shifted by the defect's electric field moves
       current around but adds none (dG shows a +/- pair, net ~ 0).
   Verdicts:
     DEFECT MID-GAP STATE   significant excess peak + extra current, not on the surface
     POSSIBLE defect state  extra current, but overlaps a surface feature or is unverifiable
     surface feature ...    also on the clean surface; the defect only shifts/reshapes it
6. Band bending: aligning the defect I-V with the background I-V inside the
   bands gives the local rigid shift of VB and CB at the defect
   (both > 0: bands bent up -> negatively charged defect; both < 0: positive).

7. Size: core and halo diameter vs bias (how far the defect's electronic
   footprint reaches at each bias).

Outputs (next to the CSV or in --out-dir), one set per source and defect.
<stem> = <file>_<source>_defect<k>, e.g. spots_12_D2_defect1 (the source is left
out when the file has no source column). Defects are numbered 1, 2, ... in reading
order of their position (by y from the top, then by x), so the same defect keeps
the same number in every file of the same scan.
    <stem>_analysis.png     7-panel figure
    <stem>_spectra.csv      per bias: currents, offset-corrected currents, excess, sizes, flags
    <stem>_didv.csv         per bias midpoint: dI/dV defect, background, excess
    <stem>_report.txt       numbers + physical interpretation (also printed)
and per input table
    <file>_summary.csv      one row per defect: position, sizes, band edges, gap, band
                            shifts, charge, states, status (compare datasets with this)
"""

from __future__ import annotations

import argparse
import csv
import textwrap
import warnings
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="All-NaN slice encountered")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# ----------------------------------------------------------------- input ----
# Column names are matched case-insensitively; the first alias found wins.
# Current / bias columns may carry a unit suffix (_na, _pa, _ua, _a / _v, _mv);
# values are converted to nA and V.
ALIASES = {
    "bias": ["bias", "bias_v", "bias_mv", "v", "voltage", "voltage_v", "sample_bias", "sample_bias_v",
             "surfacevoltage", "surface_voltage", "surface_voltage_v"],
    "I": ["mean_current_na", "mean_current_pa", "mean_current_ua", "mean_current_a", "mean_current",
          "current_na", "current_pa", "current", "i_na", "i_pa", "core_current_na", "defect_current_na"],
    "dI": ["unc_total_na", "unc_total_pa", "unc_noise_na", "unc_na", "unc_pa", "current_unc_na",
           "std_current_na", "std_current_pa", "sem_current_na"],
    "Ib": ["background_na", "background_pa", "bg_na", "bg_pa", "background_current_na",
           "background_current_pa", "background", "surface_current_na"],
    "dIb": ["unc_total_background_na", "unc_total_background_pa", "unc_background_na", "unc_background_pa",
            "background_unc_na", "unc_bg_na", "std_background_na"],
    "x": ["x_nm", "x", "x_center_nm", "cx_nm"],
    "y": ["y_nm", "y", "y_center_nm", "cy_nm"],
    "diam": ["eq_diam_nm", "core_eq_diam_nm", "diameter_nm", "eq_diam", "diam_nm"],
    "area": ["area_nm2", "core_area_nm2", "area"],
    "halo": ["halo_eq_diam_nm", "halo_diam_nm", "halo_eq_diam", "halo_diameter_nm"],
    "source": ["source", "dataset", "sample", "scan"],
    "image": ["image", "frame", "file", "image_name"],
    "track": ["track_id", "track", "id", "defect_id"],
}
NUMERIC = ["bias", "I", "dI", "Ib", "dIb", "x", "y", "diam", "area", "halo", "track"]
UNIT_SCALE = {"_pa": 1e-3, "_ua": 1e3, "_a": 1e9, "_mv": 1e-3}  # -> nA, V

C_DEF, C_BG, C_EXC = "#257de0", "#f47230", "#00b894"  # defect, background, excess
C_GAP, C_TXT, C_MUTED = "#ececec", "#191919", "#666666"


class InputError(ValueError):
    """The table cannot be analysed (missing columns, no usable rows)."""


def _bias_from_name(name):
    """'D2_-1.90V' -> -1.9 ; 'img_+500mV' -> 0.5 ; None if there is no bias in the name."""
    import re
    m = re.findall(r"([+-]?\d+(?:\.\d+)?)\s*(mV|V)(?![a-zA-Z])", str(name))
    if not m:
        return np.nan
    v, unit = m[-1]
    return float(v) * (1e-3 if unit == "mV" else 1.0)


def _rows_from(table):
    """Rows (list of dicts) from a CSV path, a pandas DataFrame or a list of dicts."""
    if isinstance(table, (str, Path)):
        with open(table, newline="", encoding="utf-8-sig") as f:
            sample = f.read(4096)
            f.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            except csv.Error:
                dialect = csv.excel
            return list(csv.DictReader(f, dialect=dialect))
    if hasattr(table, "to_dict"):  # pandas DataFrame
        return table.to_dict("records")
    return [dict(r) for r in table]


def load_table(table, default_source="data"):
    """Read a spot table into a dict of arrays (currents in nA, bias in V).
    `table` is a CSV path, a pandas DataFrame or a list of dicts."""
    rows = _rows_from(table)
    label = str(table) if isinstance(table, (str, Path)) else "table"
    if not rows:
        raise InputError(f"{label}: empty table")
    keys = {str(k).strip().lower(): k for k in rows[0].keys()}
    col = {}
    for field, names in ALIASES.items():
        for n in names:
            if n in keys:
                col[field] = keys[n]
                break
    if "I" not in col:
        raise InputError(f"{Path(label).name}: not a spot table - no current column like mean_current_nA "
                         f"(columns: {', '.join(map(str, rows[0].keys()))})")
    if "bias" not in col and "image" not in col:
        raise InputError(f"{Path(label).name}: no bias column and no image name to read the bias from "
                         f"(columns: {', '.join(map(str, rows[0].keys()))})")
    data = {}
    for field in NUMERIC:
        vals = np.full(len(rows), np.nan)
        if field in col:
            name = str(col[field]).strip().lower()
            scale = next((s for suf, s in UNIT_SCALE.items() if name.endswith(suf)), 1.0)
            for i, r in enumerate(rows):
                try:
                    vals[i] = float(r[col[field]]) * scale
                except (TypeError, ValueError):
                    pass
        data[field] = vals
    if "image" in col:  # fill a missing / empty bias from the image name
        miss = ~np.isfinite(data["bias"])
        data["bias"][miss] = [_bias_from_name(rows[i][col["image"]]) for i in np.where(miss)[0]]
    data["source"] = np.array([str(r[col["source"]]).strip() if "source" in col and r[col["source"]] not in
                               (None, "") else default_source for r in rows])
    data["image"] = np.array([str(r[col["image"]]) if "image" in col else "" for r in rows])
    ok = np.isfinite(data["bias"]) & np.isfinite(data["I"])
    if not ok.any():
        raise InputError(f"{label}: no row has both a bias and a current")
    out = {k: v[ok] for k, v in data.items()}
    # identical rows (e.g. a file exported twice into one table) would count twice
    seen, first = set(), []
    for i in range(len(out["bias"])):
        key = (out["source"][i], out["image"][i]) + tuple(np.round(np.nan_to_num(
            [out[k][i] for k in ("bias", "I", "x", "y")], nan=-1e30), 9))
        if key not in seen:
            seen.add(key)
            first.append(i)
    first = np.array(first, int)
    out = {k: v[first] for k, v in out.items()}
    out["n_dropped"] = int((~ok).sum()) + int(ok.sum() - len(first))
    out["has_source"] = "source" in col
    return out


# ----------------------------------------------------------- helpers ------
def bias_step(V):
    u = np.unique(np.round(V, 6))
    d = np.diff(u)
    d = d[d > 1e-9]
    return float(np.median(d)) if len(d) else 0.1


def spot_radius(d):
    r = d["diam"] / 2
    from_area = np.sqrt(d["area"] / np.pi)
    return np.where(np.isfinite(r), r, from_area)


def per_bias(V, Y, E):
    """Median of Y (and E) per unique bias."""
    u = np.unique(np.round(V, 6))
    y = np.array([np.nanmedian(Y[np.isclose(V, v)]) for v in u])
    e = np.array([np.nanmedian(E[np.isclose(V, v)]) if np.any(np.isfinite(E[np.isclose(V, v)])) else 0.0
                  for v in u])
    ok = np.isfinite(y)
    return u[ok], y[ok], np.nan_to_num(e[ok])


def runs(V, max_step):
    """Index lists of consecutive points (no bias skipped)."""
    if len(V) == 0:
        return []
    out, cur = [], [0]
    for i in range(1, len(V)):
        if V[i] - V[i - 1] <= max_step:
            cur.append(i)
        else:
            out.append(cur)
            cur = [i]
    out.append(cur)
    return out


def didv(V, I, E, max_step, conf=None):
    m, g, s, c = [], [], [], []
    for i in range(len(V) - 1):
        h = V[i + 1] - V[i]
        if 0 < h <= max_step:
            m.append(0.5 * (V[i] + V[i + 1]))
            g.append((I[i + 1] - I[i]) / h)
            s.append(np.hypot(E[i], E[i + 1]) / h)
            c.append(True if conf is None else bool(conf[i] and conf[i + 1]))
    return np.array(m), np.array(g), np.array(s), np.array(c, bool)


def at(Vq, V, Y, tol):
    """Value of Y at the grid point nearest Vq (NaN if none within tol)."""
    if len(V) == 0:
        return np.nan
    k = int(np.argmin(np.abs(V - Vq)))
    return Y[k] if abs(V[k] - Vq) <= tol else np.nan


# ------------------------------------------------- 1. find the defect -----
def find_defect(d, n_defects=None, defect_xy=None, defect_r=None, match_r=None, min_frac=0.5):
    """Return a list of defects: dict(center, radius, idx (row per bias), low (flags)).
    n_defects=None: the most-flagged place, plus every further place flagged in at
    least min_frac of the bias images."""
    n = len(d["bias"])
    n_images = len(np.unique(np.round(d["bias"], 6)))
    has_xy = np.any(np.isfinite(d["x"]) & np.isfinite(d["y"]))  # rows without x/y are never matched
    if not has_xy:  # no positions: every row belongs to the one defect
        return [dict(center=None, radius=np.nan, idx=np.arange(n), low=np.zeros(n, bool), rejected=np.array([], int),
                     others=np.array([], int), track=None)]
    r = spot_radius(d)
    default_r = defect_r or (np.nanmedian(r) if np.any(np.isfinite(r)) else 1.5)
    r = np.where(np.isfinite(r), r, default_r)
    V, x, y = d["bias"], d["x"], d["y"]
    free = np.ones(n, bool)
    defects = []
    for k in range(n_defects or n):
        cand = np.where(free)[0]
        if len(cand) == 0:
            break
        if defect_xy is not None and k == 0:
            cx, cy = defect_xy
            R = defect_r or default_r
        else:  # the place flagged in the most bias images
            best, best_score = None, None
            for i in cand:
                dist = np.hypot(x[cand] - x[i], y[cand] - y[i])
                inside = cand[dist <= np.maximum(r[i], r[cand])]
                score = (len(np.unique(np.round(V[inside], 6))), np.sum(r[inside] ** 2))
                if best_score is None or score > best_score:
                    best, best_score = i, score
            if n_defects is None and k > 0 and best_score[0] < min_frac * n_images:
                break  # only spurious spots left
            cx, cy, R = x[best], y[best], r[best]
            for _ in range(3):  # refine: median of the nearest core spot per bias
                dist = np.hypot(x - cx, y - cy)
                core = [c for c in cand if dist[c] <= R]
                pick = {}
                for c in core:
                    key = round(V[c], 6)
                    if key not in pick or dist[c] < dist[pick[key]]:
                        pick[key] = c
                p = np.array(list(pick.values()))
                cx, cy = np.median(x[p]), np.median(y[p])
                R = defect_r or float(np.median(r[p]))
        dist = np.hypot(x - cx, y - cy)
        lim = match_r if match_r else R + 0.5 * r
        ok = free & (dist <= lim)
        chosen = {}
        for c in np.where(ok)[0]:
            key = round(V[c], 6)
            if key not in chosen or dist[c] < dist[chosen[key]]:
                chosen[key] = c
        # model tracks: a spot on the defect's own track is the same object even when its
        # centre moved (e.g. the dark core shifts by a few nm at high bias)
        tr, main = d["track"], None
        if chosen and np.any(np.isfinite(tr)):
            t = tr[list(chosen.values())]
            t = t[np.isfinite(t)]
            if len(t):
                vals, cnt = np.unique(t, return_counts=True)
                if cnt.max() >= 0.5 * len(chosen):
                    main = vals[np.argmax(cnt)]
        if main is not None:
            for c in np.where(free & (tr == main) & (dist <= 4 * R))[0]:
                key = round(V[c], 6)
                if key not in chosen or tr[chosen[key]] != main:
                    chosen[key] = c
        idx = np.array(sorted(chosen.values(), key=lambda c: V[c]), int)
        same_track = (tr[idx] == main) if main is not None else np.zeros(len(idx), bool)
        low = ((dist[idx] > 0.5 * R) & ~same_track) | (r[idx] < 0.5 * R) | (r[idx] > 2.5 * R)
        free[idx] = False
        defects.append(dict(center=(cx, cy), radius=R, idx=idx, low=low, track=main))
    used = np.concatenate([df["idx"] for df in defects]) if defects else np.array([], int)
    for df in defects:
        df["rejected"] = np.setdiff1d(np.arange(n), used)
        df["others"] = np.setdiff1d(used, df["idx"])  # spots of the other defects
    return defects


def halo_merged(d, idx):
    """True where the spot's halo size equals another spot's in the same image:
    the halos overlap and were measured as one region."""
    out = np.zeros(len(idx), bool)
    for j, i in enumerate(idx):
        same = np.isclose(d["bias"], d["bias"][i]) & (np.arange(len(d["bias"])) != i)
        out[j] = np.isfinite(d["halo"][i]) and bool(np.any(np.isclose(d["halo"][same], d["halo"][i], rtol=1e-4)))
    return out


# ----------------------------------------------------- 4. band edges ------
def band_edges(Vm, G, thr, max_step, skip=1):
    """Coming from the largest |V| inwards, the first crossing of dI/dV below thr.
    Up to `skip` outermost points below thr are ignored as noise (e.g. a negative
    dI/dV from one noisy high-bias image) if the next point inwards, with no bias
    skipped, is above thr. Inside a band, a single point below thr is also ignored
    as noise when the point after it (no bias skipped) is above thr again: in the
    bands the current is large and one image that is a bit off gives a dip or even
    a negative finite difference."""
    def contiguous(a, b):
        return abs(Vm[a] - Vm[b]) <= max_step * 1.01

    def scan(order):
        prev, skipped, note, dips = None, [], "", []
        for j, k in enumerate(order):
            nxt = order[j + 1] if j + 1 < len(order) else None
            if (prev is not None and G[k] < thr and nxt is not None and G[nxt] >= thr
                    and contiguous(prev, k) and contiguous(k, nxt)):
                dips.append(k)  # isolated dip inside the band
                continue
            if G[k] >= thr:
                if prev is None and skipped:
                    if abs(Vm[skipped[-1]] - Vm[k]) > max_step * 1.01:
                        return None, "no band onset in range"
                    note = "; skipped noisy " + ", ".join(f"{Vm[s]:+.2f}" for s in skipped) + " V"
                prev = k
                continue
            if prev is None:
                if len(skipped) < skip:
                    skipped.append(k)
                    continue
                return None, "no band onset in range"
            if dips:
                note += "; ignored dip at " + ", ".join(f"{Vm[s]:+.2f}" for s in dips) + " V"
            if contiguous(prev, k):
                f = (thr - G[k]) / (G[prev] - G[k])
                return Vm[k] + f * (Vm[prev] - Vm[k]), "dI/dV threshold" + note
            return Vm[prev] - np.sign(Vm[prev]) * max_step / 3, "edge inside a data gap (uncertain)"
        return (Vm[prev], "above threshold down to the last measured point: edge at or inside this" + note) if prev is not None else (None, "no data")

    pos = [k for k in np.argsort(Vm)[::-1] if Vm[k] > 0]
    neg = [k for k in np.argsort(Vm) if Vm[k] < 0]
    cb, cb_how = scan(pos)
    vb, vb_how = scan(neg)
    return vb, cb, vb_how, cb_how


# ------------------------------------------------------- 5. states --------
def peaks(Vm, Y, S, lo, hi, step, floor, nsig=3.0):
    out = []
    for run in runs(Vm, step * 1.01):
        for j, k in enumerate(run):
            if not (lo <= Vm[k] <= hi) or not np.isfinite(Y[k]):
                continue
            left = Y[run[j - 1]] if j > 0 else -np.inf
            right = Y[run[j + 1]] if j < len(run) - 1 else -np.inf
            if Y[k] > left and Y[k] > right and Y[k] > floor and Y[k] > nsig * S[k]:
                out.append(dict(V=Vm[k], val=Y[k], sig=S[k], edge=(j == 0 or j == len(run) - 1)))
    return out


def net_current(Vp, Vc, dI, sdI, Ibc, step):
    """Change of excess current across a feature at Vp (sign: + = defect adds states)."""
    s = np.sign(Vp) if Vp != 0 else 1.0
    a = np.abs(Vc)
    # compare two biases each ~1.5 steps outside the feature (clear of its flanks)
    same_side_or_zero = (np.sign(Vc) == s) | np.isclose(Vc, 0)  # 0 V is a valid reference on both sides
    inner = np.where((a <= abs(Vp) - 1.4 * step) & (a >= abs(Vp) - 4 * step) & same_side_or_zero)[0]
    outer = np.where((a >= abs(Vp) + 1.4 * step) & (a <= abs(Vp) + 4 * step) & (np.sign(Vc) == s))[0]
    if len(inner) == 0 or len(outer) == 0:
        return None
    i, o = inner[np.argmax(a[inner])], outer[np.argmin(a[outer])]
    net = s * (dI[o] - dI[i])
    return dict(net=net, err=np.hypot(sdI[o], sdI[i]), ref=abs(Ibc[o] - Ibc[i]), Vin=Vc[i], Vout=Vc[o])


def band_shift(Vd, Id, Vb, Ib, edge, side, step):
    """Rigid shift of a band at the defect: V_defect - V_background at equal |I|."""
    if edge is None:
        return None
    sel_b = (np.sign(Vb) == side) & (side * Vb >= side * edge + 0.5 * step)
    sel_d = (np.sign(Vd) == side) & (side * Vd >= side * edge + 0.5 * step)
    if sel_b.sum() < 2 or sel_d.sum() == 0:
        return None
    o = np.argsort(np.abs(Vb[sel_b]))
    vb, ib = np.abs(Vb[sel_b])[o], np.maximum.accumulate(np.abs(Ib[sel_b])[o])
    shifts = []
    for v, i in zip(np.abs(Vd[sel_d]), np.abs(Id[sel_d])):
        if ib[0] <= i <= ib[-1]:
            j = min(np.searchsorted(ib, i), len(ib) - 1)
            j = max(j, 1)
            vref = vb[j - 1] + (i - ib[j - 1]) * (vb[j] - vb[j - 1]) / max(ib[j] - ib[j - 1], 1e-12)
        elif i > ib[-1]:  # extrapolate at most one bias step
            slope = (ib[-1] - ib[-2]) / max(vb[-1] - vb[-2], 1e-12)
            if slope <= 0:
                continue
            vref = vb[-1] + (i - ib[-1]) / slope
            if vref - vb[-1] > step:
                continue
        else:
            continue
        # v, vref are |V|; physical shift V_defect - V_surface = side * (v - vref)
        shifts.append(side * (v - vref))
    if not shifts:
        return None
    return dict(shift=float(np.median(shifts)), spread=float(np.std(shifts)), n=len(shifts))


# ----------------------------------------------------------- analysis -----
def safe(s):
    """File-name friendly version of a label."""
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(s).strip()).strip("_")


def analyze(d, file_label, src, opts):
    """file_label: CSV name; src: source id (None when the file has no source column)."""
    step = opts.max_step / 1.5 if opts.max_step else bias_step(d["bias"])
    max_step = opts.max_step or 1.5 * step
    has_bg = np.any(np.isfinite(d["Ib"]))
    # new format: a halo column means the background excludes cores AND halos (clean surface)
    has_halo = np.any(np.isfinite(d["halo"]))
    bg_clean = has_bg and has_halo

    # background: one value per image (all rows of an image share it)
    Vb, Ib, sIb = per_bias(d["bias"], d["Ib"], d["dIb"]) if has_bg else (np.array([]),) * 3

    defects = find_defect(d, opts.n_defects, opts.defect_xy, opts.defect_radius, opts.match_radius,
                          opts.min_frac)
    # number defects in reading order of position (stable across files of the same scan)
    if all(df["center"] is not None for df in defects):
        defects.sort(key=lambda df: (df["center"][1], df["center"][0]))  # by y (top first), then x
    results = []
    for n_def, df in enumerate(defects):
        idx = df["idx"]
        o = np.argsort(d["bias"][idx])
        idx, low = idx[o], df["low"][o]
        Vd = d["bias"][idx]
        core_all = 2 * spot_radius(d)
        if len(np.unique(Vd)) < len(Vd):  # no positions: several rows per bias -> average
            Vraw = d["bias"][idx]
            Vd, Id, sId = per_bias(Vraw, d["I"][idx], d["dI"][idx])
            low = np.zeros(len(Vd), bool)
            core_d = np.array([np.nanmedian(core_all[idx][np.isclose(Vraw, v)]) for v in Vd])
            halo_d = np.array([np.nanmedian(d["halo"][idx][np.isclose(Vraw, v)]) for v in Vd])
            merged = np.zeros(len(Vd), bool)
        else:
            Id, sId = d["I"][idx], np.nan_to_num(d["dI"][idx])
            core_d, halo_d = core_all[idx], d["halo"][idx]
            merged = halo_merged(d, idx) if has_halo else np.zeros(len(idx), bool)
        if len(Vd) < 3:  # too few biases for a spectrum
            results.append(dict(name=f"{file_label} | {src or ''} | defect {n_def + 1}", n_def=n_def,
                                error=f"only {len(Vd)} bias(es) for this defect; need at least 3"))
            continue

        # 2. offset
        ref_V, ref_I = (Vb, Ib) if has_bg else (Vd, Id)
        if opts.offset == "none":
            I0, I0_how = 0.0, "not removed"
        elif opts.offset not in (None, "auto"):
            I0, I0_how = float(opts.offset), "given"
        elif np.any(np.isclose(ref_V, 0)):
            I0, I0_how = float(ref_I[np.isclose(ref_V, 0)][0]), "measured at 0 V"
        else:
            neg, pos = ref_V < 0, ref_V > 0
            if neg.any() and pos.any():
                v1, i1 = ref_V[neg][-1], ref_I[neg][-1]
                v2, i2 = ref_V[pos][0], ref_I[pos][0]
                I0 = float(i1 + (0 - v1) * (i2 - i1) / (v2 - v1))
                I0_how = f"interpolated between {v1:+.2f} V and {v2:+.2f} V"
            else:
                k = int(np.argmin(np.abs(ref_V)))
                I0, I0_how = float(ref_I[k]), f"nearest point {ref_V[k]:+.2f} V"
        Idc, Ibc = Id - I0, Ib - I0

        # 3. dI/dV
        Gm, G, sG, Gconf = didv(Vd, Id, sId, max_step, ~low)
        Gbm, Gb, sGb, _ = didv(Vb, Ib, sIb, max_step) if has_bg else (np.array([]),) * 4
        dG = np.array([g - at(v, Gbm, Gb, 1e-6) for v, g in zip(Gm, G)])
        sdG = np.array([np.hypot(s, np.nan_to_num(at(v, Gbm, sGb, 1e-6))) for v, s in zip(Gm, sG)])

        # 4. band edges
        Vref, Gref, sref = (Gbm, Gb, sGb) if has_bg and len(Gbm) else (Gm, G, sG)
        thr = max(opts.edge_thr, 3 * float(np.median(sref)) if len(sref) else 0)
        if opts.gap:
            vb, cb, vb_how, cb_how = opts.gap[0], opts.gap[1], "given", "given"
        else:
            vb, cb, vb_how, cb_how = band_edges(Vref, Gref, thr, max_step)
        lo = (vb if vb is not None else min(Vd.min(), Vb.min() if has_bg else 0)) + opts.edge_margin * step
        hi = (cb if cb is not None else max(Vd.max(), Vb.max() if has_bg else 0)) - opts.edge_margin * step

        # 5. mid-gap candidates. Detection floor from the noise INSIDE the gap: the band-edge
        # threshold is set by the (much larger) scatter in the bands and would hide in-gap features.
        in_gap = (Vref >= lo) & (Vref <= hi)
        gap_noise = float(np.median(sref[in_gap])) if in_gap.any() else (float(np.median(sref)) if len(sref) else 0.0)
        pfloor = max(opts.peak_thr, 3 * gap_noise)
        pk_def = peaks(Gm, G, sG, lo, hi, step, pfloor)
        pk_exc = peaks(Gm, dG, sdG, lo, hi, step, pfloor) if has_bg else []
        pk_bg = peaks(Gbm, Gb, sGb, lo, hi, step, pfloor) if has_bg else []
        cands = sorted(pk_def + [p for p in pk_exc
                                 if all(abs(p["V"] - q["V"]) > 1.5 * step for q in pk_def)], key=lambda p: p["V"])
        # excess current on the common biases
        common = np.array([v for v in Vd if np.any(np.isclose(Vb, v))]) if has_bg else np.array([])
        dI = np.array([at(v, Vd, Id, 1e-6) - at(v, Vb, Ib, 1e-6) for v in common])
        sdI = np.array([np.hypot(at(v, Vd, sId, 1e-6), at(v, Vb, sIb, 1e-6)) for v in common])
        Ibc_common = np.array([at(v, Vb, Ibc, 1e-6) for v in common])

        states = []
        for p in cands:
            Vp = p["V"]
            exc = at(Vp, Gm, dG, 0.5 * step)
            sexc = at(Vp, Gm, sdG, 0.5 * step)
            exc_sig = np.isfinite(exc) and exc > max(3 * sexc, pfloor)
            win = (np.abs(Gm - Vp) <= 1.5 * step) & np.isfinite(dG)
            reshaped = bool(np.any(np.abs(dG[win]) > np.maximum(3 * sdG[win], pfloor)))  # +/- pair = shift
            bg_near = [q for q in pk_bg if abs(q["V"] - Vp) <= 1.5 * step]
            net = net_current(Vp, common, dI, sdI, Ibc_common, step) if has_bg else None
            near = np.abs(Vd - Vp) <= 1.01 * step
            lowc = bool(np.any(low[near]))
            if net is not None:
                lim = max(3 * net["err"], opts.net_thr * net["ref"], 1e-6)
                added, removed = net["net"] > lim, net["net"] < -lim
            else:
                added = removed = False
            if not has_bg:
                verdict = "unverified in-gap peak (no background column)"
            elif added and exc_sig and not bg_near:
                verdict = "DEFECT MID-GAP STATE"
            elif added:
                verdict = "POSSIBLE defect state (extra current, overlaps a surface feature)" if bg_near \
                    else "POSSIBLE defect state (extra current, no clear dI/dV excess peak)"
            elif net is None:
                verdict = "POSSIBLE defect state (cannot check current: data gap)" if exc_sig and not bg_near \
                    else ("surface feature (also on clean surface); defect effect unverifiable" if bg_near
                          else "weak in-gap feature, unverifiable (data gap)")
            elif bg_near:
                verdict = ("surface feature, shifted/reshaped by the defect field (no extra states)"
                           if exc_sig or removed or reshaped else "surface feature, unchanged at the defect")
            else:
                verdict = "redistributed current (field shift), not an extra state"
            states.append(dict(V=Vp, G=at(Vp, Gm, G, 0.5 * step), exc=exc, sexc=sexc, bg_peak=bool(bg_near),
                               net=net, verdict=verdict, low=lowc, edge=p.get("edge", False)))

        # 6. band bending
        shift_cb = band_shift(Vd, Idc, Vb, Ibc, cb, +1, step) if has_bg else None
        shift_vb = band_shift(Vd, Idc, Vb, Ibc, vb, -1, step) if has_bg else None

        # full bias grid (images where the model found nothing have no rows at all)
        all_V = np.round(np.arange(d["bias"].min(), d["bias"].max() + step / 2, step), 6)
        results.append(dict(
            name=" | ".join([file_label] + ([src] if src else [])
                            + [f"defect {n_def + 1}" + (f" of {len(defects)}" if len(defects) > 1 else "")
                               + (f" at x = {df['center'][0]:.1f}, y = {df['center'][1]:.1f} nm"
                                  if df["center"] is not None else "")]),
            tag="_".join([safe(file_label)] + ([safe(src)] if src else []) + [f"defect{n_def + 1}"]),
            n_def=n_def, n_total=len(defects),
            df=df, step=step, core_d=core_d, halo_d=halo_d, merged=merged, has_halo=has_halo,
            bg_clean=bg_clean,
            max_step=max_step, Vd=Vd, Id=Id, sId=sId, Idc=Idc, low=low, Vb=Vb, Ib=Ib, sIb=sIb, Ibc=Ibc,
            I0=I0, I0_how=I0_how, Gm=Gm, G=G, sG=sG, Gconf=Gconf, Gbm=Gbm, Gb=Gb, sGb=sGb, dG=dG, sdG=sdG,
            vb=vb, cb=cb, vb_how=vb_how, cb_how=cb_how, thr=thr, pfloor=pfloor, lo=lo, hi=hi, states=states, pk_bg=pk_bg,
            common=common, dI=dI, sdI=sdI, shift_cb=shift_cb, shift_vb=shift_vb, has_bg=has_bg, d=d,
            missing=[v for v in all_V if not np.any(np.isclose(Vd, v))],
        ))
    return results


# ------------------------------------------------------------- report -----
def report(res):
    L = []
    r = res
    df = r["df"]
    L.append(f"=== {r['name']} ===")
    if df["center"] is not None:
        L.append(f"Defect at x = {df['center'][0]:.2f} nm, y = {df['center'][1]:.2f} nm, "
                 f"radius ~ {df['radius']:.2f} nm (diameter {2 * df['radius']:.1f} nm)")
        L.append(f"  kept {len(r['Vd'])} spots ({int(r['low'].sum())} low confidence), "
                 f"rejected {len(df['rejected'])} spurious spots")
        if r["low"].any():
            L.append("  low-confidence biases: " + ", ".join(f"{v:+.1f}" for v in r["Vd"][r["low"]]))
    if r["missing"]:
        L.append("  no defect data at: " + ", ".join(f"{v:+.1f}" for v in r["missing"]) + " V")
    if r["has_bg"]:
        L.append("Background: " + ("clean surface (image mean with all defect cores AND halos excluded)"
                                   if r["bg_clean"] else
                                   "everything outside the core contours (old format: halos INCLUDED)"))
    L += size_lines(r)
    L.append(f"Current offset I0 = {r['I0'] * 1e3:+.2f} pA ({r['I0_how']}); subtracted from all currents")
    gap = (r["cb"] - r["vb"]) if (r["vb"] is not None and r["cb"] is not None) else None
    L.append(f"Band edges (threshold {r['thr']:.3f} nA/V): VB = "
             + (f"{r['vb']:+.2f} V ({r['vb_how']})" if r["vb"] is not None else f"not found ({r['vb_how']})")
             + ", CB = " + (f"{r['cb']:+.2f} V ({r['cb_how']})" if r["cb"] is not None else f"not found ({r['cb_how']})"))
    if not r["has_bg"] and not (r["vb_how"] == "given"):
        L.append("  !! no background column: edges come from the DEFECT's own dI/dV, not the clean surface; "
                 "in-gap defect states make this 'gap' too small. Use --gap VB CB from a file with background.")
    if gap:
        L.append(f"  apparent gap = {gap:.2f} eV; Fermi level (0 V) sits {r['cb']:.2f} eV below CB, "
                 f"{-r['vb']:.2f} eV above VB -> {'n-type' if r['cb'] < -r['vb'] else 'p-type'}")
    L.append(f"  in-gap search window: {r['lo']:+.2f} .. {r['hi']:+.2f} V, detection floor {r['pfloor']:.3f} nA/V")
    if r["pk_bg"]:
        L.append("Clean-surface (background) in-gap dI/dV peaks: "
                 + ", ".join(f"{p['V']:+.2f} V ({p['val']:.3f} nA/V)" for p in r["pk_bg"]))
    L.append("In-gap candidates at the defect:")
    if not r["states"]:
        L.append("  none above the detection floor")
    for k, s in enumerate(r["states"], 1):
        line = f"  S{k}: {s['V']:+.2f} V  dI/dV = {s['G']:.3f} nA/V"
        if np.isfinite(s["exc"]):
            line += f", excess = {s['exc']:+.3f} +- {s['sexc']:.3f} nA/V"
        if s["net"] is not None:
            line += (f", net extra current {s['net']['net'] * 1e3:+.1f} +- {s['net']['err'] * 1e3:.1f} pA "
                     f"({s['net']['Vin']:+.1f} -> {s['net']['Vout']:+.1f} V)")
        L.append(line)
        L.append(f"      -> {s['verdict']}" + ("  [low-confidence detections nearby]" if s["low"] else "")
                 + ("  [peak at edge of a data gap]" if s["edge"] else ""))
    for lab, sh in (("CB", r["shift_cb"]), ("VB", r["shift_vb"])):
        if sh:
            L.append(f"{lab} shift at defect (V_defect - V_surface at equal current): "
                     f"{sh['shift']:+.2f} +- {sh['spread']:.2f} V (n = {sh['n']})")
    L.append("")
    L.append("Interpretation:")
    L += ["  " + t for t in interpret(r)]
    return "\n".join(L)


def size_by_region(r, Y):
    """Median of Y (core or halo diameter) in the VB region, the gap and the CB region,
    using only confident spots whose halo is not merged with another defect's."""
    V, ok = r["Vd"], ~r["low"] & ~r["merged"] & np.isfinite(Y)
    vb = r["vb"] if r["vb"] is not None else -np.inf
    cb = r["cb"] if r["cb"] is not None else np.inf
    out = {}
    for lab, m in (("VB side", V <= vb), ("in gap", (V > vb) & (V < cb)), ("CB side", V >= cb)):
        if np.any(ok & m):
            out[lab] = float(np.median(Y[ok & m]))
    return out


def size_lines(r):
    L = []
    for lab, Y in (("Core", r["core_d"]), ("Halo", r["halo_d"])):
        if not np.any(np.isfinite(Y)):
            continue
        reg = size_by_region(r, Y)
        L.append(f"{lab} diameter: median {np.nanmedian(Y):.1f} nm"
                 + (" (" + ", ".join(f"{k} {v:.1f}" for k, v in reg.items()) + " nm)" if reg else ""))
    if r["merged"].any():
        L.append("  halo merged with another spot's (not used for sizes) at: "
                 + ", ".join(f"{v:+.1f}" for v in r["Vd"][r["merged"]]) + " V")
    return L


def interpret(r):
    out = []
    wrap = lambda s: textwrap.wrap(s, 92)
    if r["vb"] is not None and r["cb"] is not None:
        gap = r["cb"] - r["vb"]
        kind = ("close to monolayer MoS2 (quasiparticle gap ~2.1-2.7 eV depending on substrate)" if gap > 1.8
                else "closer to few-layer/bulk MoS2 (~1.2-1.6 eV)")
        out += wrap(f"The clean surface conducts only below VB = {r['vb']:+.2f} V (tunnelling out of the filled "
                    f"valence band) and above CB = {r['cb']:+.2f} V (tunnelling into the empty conduction band). "
                    f"The apparent gap of {gap:.2f} eV is {kind}; tip-induced band bending usually makes the "
                    f"STS gap look somewhat larger than the true one. E_F (0 V) lies nearer the "
                    f"{'CB: n-type, as usual for MoS2 (S vacancies)' if r['cb'] < -r['vb'] else 'VB: p-type'}.")
    elif r["vb"] is not None or r["cb"] is not None:
        Vall = np.concatenate([r["Vd"], r["Vb"]])
        # the missing edge lies beyond the measured range, so only one-sided conclusions are safe
        if r["cb"] is not None:
            found, other, lim = f"CB = {r['cb']:+.2f} V", "valence band down", float(Vall.min())
            gap_min = r["cb"] - lim
            doping = ("E_F (0 V) lies nearer the CB: n-type, as usual for MoS2 (S vacancies)."
                      if r["cb"] < -lim else "")
        else:
            found, other, lim = f"VB = {r['vb']:+.2f} V", "conduction band up", float(Vall.max())
            gap_min = lim - r["vb"]
            doping = "E_F (0 V) lies nearer the VB: p-type." if -r["vb"] < lim else ""
        out += wrap(f"Only one band onset is inside the measured range: {found}. The clean surface does not "
                    f"reach the {other} to {lim:+.2f} V, so the apparent gap is LARGER than {gap_min:.2f} eV "
                    f"(measure further out to find the other edge, or set it with --gap). {doping}")
    else:
        out += wrap("No band onset found on either side: the background dI/dV never rises clearly above the "
                    f"threshold ({r['thr']:.3f} nA/V). Set the edges with --gap VB CB, or lower --edge-thr.")
    if r["pk_bg"]:
        out += wrap("The clean surface itself has in-gap dI/dV peak(s) at "
                    + ", ".join(f"{p['V']:+.2f} V" for p in r["pk_bg"])
                    + ". Because they appear everywhere, they are not caused by this defect; possible origins "
                      "are substrate/interface states, a high density of small unresolved defects, or a tip state "
                      "(re-measure with a different tip to tell).")
    sc, sv = r["shift_cb"], r["shift_vb"]
    if sc or sv:
        vals = [s["shift"] for s in (sc, sv) if s]
        if all(v > 0.02 for v in vals):
            out += wrap(f"Inside the bands the defect needs ~{np.mean(vals):.2f} V more positive bias to reach the "
                        "same current: the bands are bent UPWARD around the defect. That is the signature of a "
                        "NEGATIVELY charged defect (acceptor-like, electrons trapped from the n-type sheet); its "
                        "screened Coulomb field suppresses the CB current over a few nm, which is why the defect "
                        "looks like a dark disc at positive bias.")
        elif all(v < -0.02 for v in vals):
            out += wrap(f"Inside the bands the defect reaches the same current ~{-np.mean(vals):.2f} V earlier: the "
                        "bands are bent DOWNWARD around it, the signature of a POSITIVELY charged (donor-like) defect.")
        elif sc and sv and np.sign(sc["shift"]) != np.sign(sv["shift"]):
            out += wrap("VB and CB move in opposite directions at the defect: a local change of the gap "
                        "(strain or a different local environment) rather than a rigid electrostatic shift.")
        else:
            out += wrap("No clear rigid band shift at the defect within the bias resolution.")
    real = [s for s in r["states"] if s["verdict"].startswith("DEFECT")]
    poss = [s for s in r["states"] if s["verdict"].startswith("POSSIBLE")]
    shifted = [s for s in r["states"] if "surface feature" in s["verdict"] or "redistributed" in s["verdict"]]
    if real:
        out += wrap("Defect-induced mid-gap state(s) at " + ", ".join(f"{s['V']:+.2f} V" for s in real)
                    + ": the defect has extra density of states there that the clean surface lacks, and it adds "
                      "net tunnelling current. A state at negative bias is FILLED (electrons tunnel out of it), "
                      "at positive bias EMPTY. Deep states like this are typical of chalcogen vacancies or "
                      "antisites in MoS2 and act as charge traps/recombination centres.")
    if poss:
        out += wrap("Possible defect state(s) at " + ", ".join(f"{s['V']:+.2f} V" for s in poss)
                    + " - real extra current or an excess peak, but it overlaps a surface feature or lies next to "
                      "biases the model skipped. Confirm with point spectroscopy on the defect.")
    if shifted:
        out += wrap("Feature(s) at " + ", ".join(f"{s['V']:+.2f} V" for s in shifted)
                    + " are also present on the clean surface; at the defect they are only shifted or reshaped "
                      "(excess dI/dV is a +/- pair and the excess current returns to ~0 past the feature). "
                      "That is the defect's electric field moving existing states, not new states.")
    if not real and not poss:
        out += wrap("No defect-specific mid-gap state is resolved with this bias spacing"
                    + ("; the defect shows up mainly through its charge (band bending)."
                       if r["shift_cb"] or r["shift_vb"] else "."))
    core, halo = size_by_region(r, r["core_d"]), size_by_region(r, r["halo_d"])
    ratios = {k: halo[k] / core[k] for k in halo if k in core and core[k] > 0}
    if ratios:
        big = max(halo, key=halo.get)
        lo_r, hi_r = min(ratios.values()), max(ratios.values())
        out += wrap(f"The halo (the ring where the defect changes the current of the surrounding lattice) is "
                    + (f"{lo_r:.1f}x" if hi_r - lo_r < 0.05 else f"{lo_r:.1f}-{hi_r:.1f}x")
                    + f" the core diameter, widest "
                    f"({halo[big]:.0f} nm) {'on the ' if big != 'in gap' else ''}{big}. The core is the defect "
                    "site itself; the halo is its electronic footprint, typically the screened Coulomb field of "
                    "a charged defect, which reaches further where few free carriers screen it."
                    + (" The background excludes the halo, so the excess compares the defect with surface it "
                       "does not perturb." if r["bg_clean"] else ""))
    if r["has_bg"] and not r["bg_clean"]:
        out += wrap("Caveat (old file format): the background still contains the defect halo. Because the halo "
                    "carries part of the defect's effect, the background is pulled towards the defect and the "
                    "excess current, excess dI/dV and band shifts above are UNDERestimated. Re-export with the "
                    "halo excluded (new format with halo_eq_diam_nm) for clean numbers.")
    if r["missing"]:
        out += wrap("Caveat: the model did not find the defect at "
                    f"{len(r['missing'])} bias(es); a state located there cannot be seen. Ask the model "
                    "pipeline to report the defect-area current (and the background) for EVERY image, using the "
                    "defect position found here, to close these gaps.")
    return out


# --------------------------------------------------------------- plot -----
def _segments(ax, V, Y, max_step, color, **kw):
    for k, run in enumerate(runs(V, max_step)):
        ax.plot(V[run], Y[run], color=color, lw=2, **(kw if k == 0 else {kk: vv for kk, vv in kw.items() if kk != "label"}))
    for i in range(len(V) - 1):
        if V[i + 1] - V[i] > max_step:
            ax.plot(V[i:i + 2], Y[i:i + 2], color=color, lw=1, ls=(0, (2, 3)), alpha=0.7)


def _markers(ax, V, Y, E, low, color):
    ax.errorbar(V, Y, yerr=E, fmt="none", ecolor=color, elinewidth=1, alpha=0.6)
    ax.plot(V[~low], Y[~low], "o", ms=5, color=color, mec="white", mew=0.8, ls="none")
    if low.any():
        ax.plot(V[low], Y[low], "o", ms=5, mfc="white", mec=color, mew=1.3, ls="none")


def _gap(ax, r):
    if r["vb"] is not None and r["cb"] is not None:
        ax.axvspan(r["vb"], r["cb"], color=C_GAP, zorder=0, lw=0)
    for v in (r["vb"], r["cb"]):
        if v is not None:
            ax.axvline(v, color=C_MUTED, lw=0.8, ls="--", zorder=1)


def _states(ax, r, label=True):
    for k, s in enumerate(r["states"], 1):
        strong = s["verdict"].startswith(("DEFECT", "POSSIBLE"))
        ax.axvline(s["V"], color=C_TXT if strong else C_MUTED, lw=1 if strong else 0.7,
                   ls="-" if strong else ":", zorder=1)
        if label:
            ax.annotate(f"S{k}", (s["V"], 1), xycoords=("data", "axes fraction"), xytext=(2, -11),
                        textcoords="offset points", fontsize=8, color=C_TXT)


def _style(ax, title, xl="Sample bias (V)", yl=None):
    ax.set_title(title, fontsize=10, loc="left", color=C_TXT)
    ax.set_xlabel(xl, fontsize=9, color=C_TXT)
    if yl:
        ax.set_ylabel(yl, fontsize=9, color=C_TXT)
    ax.tick_params(labelsize=8, colors=C_MUTED)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.grid(alpha=0.25, lw=0.5)


def plot(r, path):
    ms = r["max_step"]
    fig = plt.figure(figsize=(17, 11.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.7], hspace=0.42, wspace=0.25, top=0.95)
    ax = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]
    Vd, Vb = r["Vd"], r["Vb"]
    bg_short = "clean surface" if r["bg_clean"] else "background (incl. halo)"

    # (a) I-V
    a = ax[0]
    _gap(a, r)
    a.axhline(0, color="#999999", lw=0.6)
    if r["has_bg"]:
        _segments(a, Vb, r["Ibc"], ms, C_BG,
                  label="clean surface (cores + halos excluded)" if r["bg_clean"]
                  else "background (outside cores, halo INCLUDED)")
        _markers(a, Vb, r["Ibc"], r["sIb"], np.zeros(len(Vb), bool), C_BG)
    _segments(a, Vd, r["Idc"], ms, C_DEF, label="defect (core)")
    _markers(a, Vd, r["Idc"], r["sId"], r["low"], C_DEF)
    a.plot([], [], "o", mfc="white", mec=C_DEF, ls="none", label="defect, low-confidence detection")
    a.plot([], [], color=C_MUTED, lw=1, ls=(0, (2, 3)), label="no data between (bias skipped)")
    a.legend(fontsize=7.5, frameon=False, loc="upper left")
    _style(a, "(a) I-V (offset removed)", yl="I - I0 (nA)")

    # (b) |I| log
    b = ax[1]
    _gap(b, r)
    floor = 1e-4
    if r["has_bg"]:
        _segments(b, Vb, np.maximum(np.abs(r["Ibc"]), floor), ms, C_BG)
        b.plot(Vb, np.maximum(np.abs(r["Ibc"]), floor), "o", ms=4, color=C_BG, mec="white", mew=0.6)
    _segments(b, Vd, np.maximum(np.abs(r["Idc"]), floor), ms, C_DEF)
    _markers(b, Vd, np.maximum(np.abs(r["Idc"]), floor), 0 * Vd, r["low"], C_DEF)
    b.set_yscale("log")
    _states(b, r)
    if r["vb"] is not None and r["cb"] is not None:
        b.annotate("gap", ((r["vb"] + r["cb"]) / 2, 0.02), xycoords=("data", "axes fraction"),
                   ha="center", fontsize=9, color=C_MUTED)
    _style(b, "(b) |I - I0| on log scale: band onsets", yl="|I - I0| (nA)")

    # (c) spot map
    c = ax[2]
    d, df = r["d"], r["df"]
    if df["center"] is not None:
        rad = spot_radius(d)
        rad = np.where(np.isfinite(rad), rad, df["radius"])
        kept = set(df["idx"].tolist())
        others = set(df["others"].tolist())
        lowset = set(df["idx"][df["low"]].tolist()) if len(df["idx"]) else set()
        for i in range(len(d["bias"])):
            if i in kept:
                col, fill, alpha = C_DEF, i not in lowset, 0.35 if i not in lowset else 0.9
            elif i in others:
                col, fill, alpha = "#c8c8c8", True, 0.25
            else:
                col, fill, alpha = "#9a9a9a", False, 0.8
            c.add_patch(Circle((d["x"][i], d["y"][i]), rad[i], fc=col if fill else "none",
                               ec=col, alpha=alpha, lw=1))
            if i not in kept and i not in others:
                c.annotate(f"{d['bias'][i]:+.1f}", (d["x"][i], d["y"][i]), fontsize=6, ha="center",
                           va="center", color=C_MUTED)
        c.add_patch(Circle(df["center"], df["radius"], fc="none", ec=C_TXT, lw=1.5, ls="--"))
        ext = rad
        good_halo = r["halo_d"][~r["merged"] & np.isfinite(r["halo_d"])]
        if len(good_halo):
            R_halo = float(np.median(good_halo)) / 2
            c.add_patch(Circle(df["center"], R_halo, fc="none", ec=C_TXT, lw=1, ls=":"))
            c.plot([], [], color=C_TXT, ls=":", label=f"halo (median, {2 * R_halo:.0f} nm)")
            ext = np.maximum(rad, np.where(np.isin(np.arange(len(rad)), df["idx"]), R_halo, 0))
        c.plot(*df["center"], "+", color=C_TXT, ms=10)
        c.set_xlim(np.nanmin(d["x"] - ext) - 0.5, np.nanmax(d["x"] + ext) + 0.5)
        c.set_ylim(np.nanmax(d["y"] + ext) + 0.5, np.nanmin(d["y"] - ext) - 0.5)  # image convention
        c.set_aspect("equal")
        c.plot([], [], "o", color=C_DEF, alpha=0.5, label="kept (this defect)")
        c.plot([], [], "o", mfc="none", mec=C_DEF, label="kept, low confidence")
        if others:
            c.plot([], [], "o", color="#c8c8c8", label="other defect(s)")
        c.plot([], [], "o", mfc="none", mec="#9a9a9a", label="rejected (spurious, bias in V)")
        c.plot([], [], color=C_TXT, ls="--", label="defect core")
        c.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        _style(c, f"(c) spots: {len(df['idx'])} kept, {len(df['rejected'])} rejected"
               + (f" ({r['n_def'] + 1} of {r['n_total']} defects)" if r["n_total"] > 1 else ""),
               "x (nm)", "y (nm)")
    else:
        c.text(0.5, 0.5, "no x/y columns:\nall rows treated as the defect", ha="center", va="center",
               transform=c.transAxes, color=C_MUTED)
        c.axis("off")

    # (d) dI/dV full range
    e = ax[3]
    _gap(e, r)
    if r["has_bg"] and len(r["Gbm"]):
        _segments(e, r["Gbm"], r["Gb"], ms, C_BG, label=bg_short)
        e.plot(r["Gbm"], r["Gb"], "o", ms=4, color=C_BG, mec="white", mew=0.6)
    if len(r["Gm"]):
        _segments(e, r["Gm"], r["G"], ms, C_DEF, label="defect")
        _markers(e, r["Gm"], r["G"], r["sG"], ~r["Gconf"], C_DEF)
    e.set_yscale("symlog", linthresh=max(r["thr"], 1e-3))
    e.axhline(r["thr"], color=C_MUTED, lw=0.7, ls=":")
    e.annotate("band-edge threshold", (0.01, r["thr"]), xycoords=("axes fraction", "data"),
               xytext=(0, 3), textcoords="offset points", fontsize=7, color=C_MUTED)
    e.legend(fontsize=7.5, frameon=False, loc="upper left")
    _style(e, "(d) dI/dV (local density of states), full range", yl="dI/dV (nA/V), symlog")

    # (e) in-gap zoom
    z = ax[4]
    _gap(z, r)
    z.axhline(0, color="#999999", lw=0.6)
    lo_x, hi_x = r["lo"] - 1.5 * r["step"], r["hi"] + 1.5 * r["step"]
    sel = lambda V: (V >= lo_x) & (V <= hi_x)
    ys = []
    if r["has_bg"] and len(r["Gbm"]):
        s_ = sel(r["Gbm"])
        _segments(z, r["Gbm"][s_], r["Gb"][s_], ms, C_BG, label=bg_short)
        z.errorbar(r["Gbm"][s_], r["Gb"][s_], r["sGb"][s_], fmt="o", ms=4, color=C_BG, mec="white", mew=0.6)
        ys += list(r["Gb"][s_])
    s_ = sel(r["Gm"])
    if s_.any():
        _segments(z, r["Gm"][s_], r["G"][s_], ms, C_DEF, label="defect")
        _markers(z, r["Gm"][s_], r["G"][s_], r["sG"][s_], ~r["Gconf"][s_], C_DEF)
        ys += list(r["G"][s_])
        if r["has_bg"]:
            ok = s_ & np.isfinite(r["dG"])
            _segments(z, r["Gm"][ok], r["dG"][ok], ms, C_EXC, label=f"excess = defect core - {bg_short}")
            z.errorbar(r["Gm"][ok], r["dG"][ok], r["sdG"][ok], fmt="s", ms=4, color=C_EXC, mec="white", mew=0.6)
            ys += list(r["dG"][ok])
    z.axhline(r["pfloor"], color=C_MUTED, lw=0.7, ls=":")
    z.annotate("detection floor", (0.01, r["pfloor"]), xycoords=("axes fraction", "data"), xytext=(0, 3),
               textcoords="offset points", fontsize=7, color=C_MUTED)
    _states(z, r)
    z.set_xlim(lo_x, hi_x)
    if ys:
        ys = np.array(ys)
        pad = 0.15 * (ys.max() - ys.min() + 1e-6)
        z.set_ylim(ys.min() - pad, ys.max() + 2 * pad)
    z.legend(fontsize=7.5, frameon=False, loc="upper right")
    _style(z, "(e) inside the gap: dI/dV and excess (S# = candidates)", yl="dI/dV (nA/V)")

    # (f) excess current
    f = ax[5]
    _gap(f, r)
    f.axhline(0, color="#999999", lw=0.6)
    if r["has_bg"] and len(r["common"]):
        lowc = np.array([bool(r["low"][np.isclose(Vd, v)][0]) for v in r["common"]])
        _segments(f, r["common"], r["dI"], ms, C_EXC)
        _markers(f, r["common"], r["dI"], r["sdI"], lowc, C_EXC)
        lin = max(0.005, 3 * float(np.median(r["sdI"])))
        f.set_yscale("symlog", linthresh=lin)
        f.annotate("defect conducts MORE", (0.01, 0.97), xycoords="axes fraction", fontsize=7.5,
                   color=C_MUTED, va="top")
        f.annotate("defect conducts LESS", (0.01, 0.03), xycoords="axes fraction", fontsize=7.5, color=C_MUTED)
        _states(f, r, label=False)
    _style(f, f"(f) excess current I_defect core - I_{'surface' if r['bg_clean'] else 'background'}",
           yl="excess current (nA), symlog")

    # (g) core and halo size vs bias
    g = fig.add_subplot(gs[2, 0])
    _gap(g, r)
    plotted = False
    for Y, lab, ls in ((r["core_d"], "core", "-"), (r["halo_d"], "halo", "--")):
        ok = np.isfinite(Y)
        if not ok.any():
            continue
        plotted = True
        _segments(g, Vd[ok], Y[ok], ms, C_DEF, label=lab, ls=ls)
        bad = r["low"][ok] | (r["merged"][ok] if lab == "halo" else False)
        _markers(g, Vd[ok], Y[ok], 0 * Y[ok], bad, C_DEF)
    if plotted:
        g.plot([], [], "o", mfc="white", mec=C_DEF, ls="none", label="low confidence / merged halo")
        g.set_ylim(0, 1.3 * np.nanmax(np.concatenate([r["core_d"], r["halo_d"]])))
        g.legend(fontsize=7, frameon=False, loc="upper right", ncol=3)
    else:
        g.text(0.5, 0.5, "no size columns", ha="center", va="center", transform=g.transAxes, color=C_MUTED)
    _style(g, "(g) defect size vs bias", yl="eq. diameter (nm)")

    # summary text
    t = fig.add_subplot(gs[2, 1:])
    t.axis("off")
    lines = report(r).split("\n")
    head = [l for l in lines[1:lines.index("Interpretation:")] if l][:20]
    t.text(0, 1, "\n".join(head), va="top", ha="left", family="monospace", fontsize=7.6, color=C_TXT,
           transform=t.transAxes)
    fig.suptitle(f"MoS2 defect spectroscopy  |  {r['name']}", fontsize=13, color=C_TXT, x=0.08,
                 ha="left", y=0.995)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------- tables -----
def write_tables(r, stem):
    with open(f"{stem}_spectra.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bias_V", "I_defect_nA", "unc_defect_nA", "I_defect_minus_I0_nA", "low_confidence",
                    "I_background_nA", "unc_background_nA", "I_background_minus_I0_nA", "excess_current_nA",
                    "in_gap", "core_diam_nm", "halo_diam_nm", "halo_merged", "background_type"])
        bg_type = ("clean (cores+halos excluded)" if r["bg_clean"] else "incl. halo") if r["has_bg"] else ""
        for v in sorted(set(np.round(r["Vd"], 6)) | set(np.round(r["Vb"], 6))):
            idd = at(v, r["Vd"], r["Id"], 1e-6)
            ib = at(v, r["Vb"], r["Ib"], 1e-6) if r["has_bg"] else np.nan
            in_gap = r["vb"] is not None and r["cb"] is not None and r["vb"] < v < r["cb"]
            k = np.where(np.isclose(r["Vd"], v))[0]
            w.writerow([f"{v:.3f}", f"{idd:.6g}", f"{at(v, r['Vd'], r['sId'], 1e-6):.3g}",
                        f"{idd - r['I0']:.6g}", int(r["low"][k[0]]) if len(k) else "",
                        f"{ib:.6g}", f"{at(v, r['Vb'], r['sIb'], 1e-6):.3g}" if r["has_bg"] else "",
                        f"{ib - r['I0']:.6g}", f"{idd - ib:.6g}", int(in_gap),
                        f"{r['core_d'][k[0]]:.4g}" if len(k) else "", f"{r['halo_d'][k[0]]:.4g}" if len(k) else "",
                        int(r["merged"][k[0]]) if len(k) else "", bg_type])
    with open(f"{stem}_didv.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bias_mid_V", "dIdV_defect_nA_per_V", "unc", "dIdV_background_nA_per_V", "unc",
                    "excess_nA_per_V", "unc"])
        for v in sorted(set(np.round(r["Gm"], 6)) | set(np.round(r["Gbm"], 6))):
            g = [at(v, r["Gm"], r["G"], 1e-6), at(v, r["Gm"], r["sG"], 1e-6),
                 at(v, r["Gbm"], r["Gb"], 1e-6), at(v, r["Gbm"], r["sGb"], 1e-6),
                 at(v, r["Gm"], r["dG"], 1e-6), at(v, r["Gm"], r["sdG"], 1e-6)]
            w.writerow([f"{v:.3f}"] + [f"{x:.5g}" for x in g])


# ------------------------------------------------------------- summary ----
SUMMARY_FIELDS = [
    "file", "source", "defect", "status", "x_nm", "y_nm", "track_id", "n_biases", "n_low_confidence",
    "bias_min_V", "bias_max_V", "missing_biases_V", "background_type", "core_diam_nm", "halo_diam_nm",
    "halo_over_core", "VB_V", "CB_V", "gap_eV", "CB_shift_V", "CB_shift_err_V", "VB_shift_V", "VB_shift_err_V",
    "charge", "defect_states_V", "possible_states_V", "surface_or_shifted_features_V", "detection_floor_nA_per_V",
    "outputs"]


def summary_row(r, file_label, src):
    """One row per defect: the numbers you compare across datasets."""
    df, f = r["df"], (lambda v, n=3: "" if v is None or not np.isfinite(v) else f"{v:.{n}g}")
    vs = lambda L: " ".join(f"{s['V']:+.2f}" for s in L)
    shifts = [s["shift"] for s in (r["shift_cb"], r["shift_vb"]) if s]
    charge = ("" if not shifts else "negative" if all(v > 0.02 for v in shifts)
              else "positive" if all(v < -0.02 for v in shifts) else "unclear")
    Vall = np.concatenate([r["Vd"], r["Vb"]])
    if r["vb"] is not None and r["cb"] is not None:
        gap = f"{r['cb'] - r['vb']:.3g}"
    elif r["cb"] is not None:
        gap = f">{r['cb'] - Vall.min():.3g}"
    elif r["vb"] is not None:
        gap = f">{Vall.max() - r['vb']:.3g}"
    else:
        gap = ""
    core = np.nanmedian(r["core_d"]) if np.any(np.isfinite(r["core_d"])) else np.nan
    halo = np.nanmedian(r["halo_d"][~r["merged"]]) if np.any(np.isfinite(r["halo_d"][~r["merged"]])) else np.nan
    st = r["states"]
    return dict(
        file=file_label, source=src or "", defect=r["n_def"] + 1, status="ok",
        x_nm=f(df["center"][0] if df["center"] else None, 4), y_nm=f(df["center"][1] if df["center"] else None, 4),
        track_id=f(df.get("track")), n_biases=len(r["Vd"]), n_low_confidence=int(r["low"].sum()),
        bias_min_V=f(Vall.min()), bias_max_V=f(Vall.max()), missing_biases_V=" ".join(f"{v:+.1f}" for v in r["missing"]),
        background_type=("clean" if r["bg_clean"] else "incl_halo") if r["has_bg"] else "none",
        core_diam_nm=f(core), halo_diam_nm=f(halo), halo_over_core=f(halo / core if core else np.nan),
        VB_V=f(r["vb"]), CB_V=f(r["cb"]), gap_eV=gap,
        CB_shift_V=f(r["shift_cb"]["shift"] if r["shift_cb"] else None),
        CB_shift_err_V=f(r["shift_cb"]["spread"] if r["shift_cb"] else None),
        VB_shift_V=f(r["shift_vb"]["shift"] if r["shift_vb"] else None),
        VB_shift_err_V=f(r["shift_vb"]["spread"] if r["shift_vb"] else None), charge=charge,
        defect_states_V=vs([s for s in st if s["verdict"].startswith("DEFECT")]),
        possible_states_V=vs([s for s in st if s["verdict"].startswith("POSSIBLE")]),
        surface_or_shifted_features_V=vs([s for s in st if not s["verdict"].startswith(("DEFECT", "POSSIBLE"))]),
        detection_floor_nA_per_V=f(r["pfloor"]), outputs=r.get("stem", ""))


def write_summary(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------- pipeline -----
def build_parser():
    ap = argparse.ArgumentParser(description="I-V, dI/dV and mid-gap states of MoS2 defects from a spot table.")
    ap.add_argument("csv", type=Path, nargs="+", help="spot table(s) written by the model")
    ap.add_argument("--out-dir", type=Path, help="output folder (default: next to each CSV)")
    ap.add_argument("--summary", type=Path, help="also write one combined summary CSV for all inputs here")
    ap.add_argument("--no-plots", action="store_true", help="skip the figures (faster, for batch runs)")
    ap.add_argument("--quiet", action="store_true", help="do not print the reports")
    ap.add_argument("--source", help="only analyse this source id")
    ap.add_argument("--n-defects", default="auto",
                    help="number of real defects in the frame, or 'auto' (default): every place flagged in "
                         "at least --min-frac of the bias images")
    ap.add_argument("--min-frac", type=float, default=0.5,
                    help="auto mode: fraction of bias images a place must be flagged in to count as a defect")
    ap.add_argument("--defect-xy", type=float, nargs=2, metavar=("X", "Y"), help="force the defect centre, nm")
    ap.add_argument("--defect-radius", type=float, help="defect radius, nm (default: median spot radius)")
    ap.add_argument("--match-radius", type=float, help="max centre distance to accept a spot, nm "
                                                       "(default: defect radius + half the spot radius)")
    ap.add_argument("--gap", type=float, nargs=2, metavar=("VB", "CB"), help="force band edges, V")
    ap.add_argument("--edge-thr", type=float, default=0.02, help="dI/dV threshold for band edges, nA/V "
                                                                 "(used: max(this, 3 x median background sigma))")
    ap.add_argument("--peak-thr", type=float, default=0.02,
                    help="minimum dI/dV of an in-gap peak, nA/V (used: max(this, 3 x background sigma in the gap))")
    ap.add_argument("--edge-margin", type=float, default=1.5, help="bias steps excluded next to each edge")
    ap.add_argument("--net-thr", type=float, default=0.10,
                    help="extra current needed, as a fraction of the surface current change across the feature")
    ap.add_argument("--max-step", type=float, help="largest bias step to differentiate across (default 1.5 x step)")
    ap.add_argument("--offset", default="auto", help="'auto', 'none' or a value in nA")
    return ap


def make_options(**kw):
    """Default options, overridden by keyword arguments (same names as the CLI flags,
    with '_' instead of '-', e.g. n_defects=2, gap=(-1.9, 0.6), peak_thr=0.05)."""
    opts = build_parser().parse_args(["_"])
    for k, v in kw.items():
        if not hasattr(opts, k):
            raise TypeError(f"unknown option {k!r}")
        setattr(opts, k, v)
    opts.n_defects = None if opts.n_defects is None or str(opts.n_defects).lower() == "auto" else int(opts.n_defects)
    return opts


def process(table, out_dir=None, name=None, plots=True, verbose=True, **options):
    """Analyse one spot table and write all outputs. Use this to attach the
    analysis to the model pipeline:

        summary = process("spots_15.csv")                       # CSV path
        summary = process(df, out_dir="results", name="run7")   # pandas DataFrame / list of dicts

    Returns one summary dict per defect (see SUMMARY_FIELDS); a defect or source
    that could not be analysed gets status = "error: ..." instead of raising, so
    one bad dataset never stops a batch. Also writes <name>_summary.csv."""
    opts = options.pop("opts", None) or make_options(**options)
    is_path = isinstance(table, (str, Path))
    name = name or (Path(table).stem if is_path else "spots")
    file_label = safe(name)
    out_dir = Path(out_dir) if out_dir else (Path(table).parent if is_path else Path("."))
    out_dir.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)

    rows = []
    try:
        data = load_table(table, default_source=file_label)
    except (InputError, OSError) as e:
        say(f"!! {e}")
        return [dict(file=file_label, status=f"error: {e}")]
    if data["n_dropped"]:
        say(f"({name}: {data['n_dropped']} row(s) without bias/current or duplicated were dropped)")
    has_source = data.pop("has_source")
    data.pop("n_dropped")
    sources = [opts.source] if opts.source else list(dict.fromkeys(data["source"]))
    for src in sources:
        sel = data["source"] == src
        src_label = src if has_source else None
        if not sel.any():
            say(f"{name}: no rows for source {src}")
            rows.append(dict(file=file_label, source=src, status="error: no rows for this source"))
            continue
        d = {k: v[sel] for k, v in data.items()}
        try:
            results = analyze(d, file_label, src_label, opts)
        except Exception as e:  # keep the batch going; report what failed
            say(f"!! {name} [{src}]: analysis failed: {type(e).__name__}: {e}")
            rows.append(dict(file=file_label, source=src_label or "", status=f"error: {type(e).__name__}: {e}"))
            continue
        for r in results:
            if r.get("error"):
                say(f"!! {r['name']}: {r['error']}")
                rows.append(dict(file=file_label, source=src_label or "", defect=r["n_def"] + 1,
                                 status=f"skipped: {r['error']}"))
                continue
            stem = str(out_dir / r["tag"])
            r["stem"] = stem
            try:
                txt = report(r)
                say(txt + "\n")
                Path(stem + "_report.txt").write_text(txt + "\n")
                write_tables(r, stem)
                if plots:
                    plot(r, stem + "_analysis.png")
                say(f"  -> {stem}_" + ("analysis.png, _" if plots else "") + "spectra.csv, _didv.csv, _report.txt\n")
                rows.append(summary_row(r, file_label, src_label))
            except Exception as e:
                say(f"!! {r['name']}: writing outputs failed: {type(e).__name__}: {e}")
                rows.append(dict(file=file_label, source=src_label or "", defect=r["n_def"] + 1,
                                 status=f"error: {type(e).__name__}: {e}"))
    write_summary(rows, out_dir / f"{file_label}_summary.csv")
    say(f"  -> {out_dir / (file_label + '_summary.csv')}  ({len(rows)} defect row(s))")
    return rows


def main():
    opts = build_parser().parse_args()
    opts.n_defects = None if str(opts.n_defects).lower() == "auto" else int(opts.n_defects)
    all_rows = []
    for path in opts.csv:
        all_rows += process(path, out_dir=opts.out_dir, plots=not opts.no_plots, verbose=not opts.quiet, opts=opts)
    if opts.summary:
        opts.summary.parent.mkdir(parents=True, exist_ok=True)
        write_summary(all_rows, opts.summary)
        print(f"combined summary: {opts.summary} ({len(all_rows)} rows)")
    bad = [r for r in all_rows if not str(r.get("status", "")).startswith("ok")]
    if bad:
        print(f"{len(bad)} of {len(all_rows)} row(s) not analysed: "
              + "; ".join(f"{r.get('file')} {r.get('source', '')} {r.get('status')}" for r in bad))
    return 1 if bad and len(bad) == len(all_rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
