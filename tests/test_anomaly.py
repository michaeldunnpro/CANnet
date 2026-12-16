"""Tests for defect_iv.anomaly: windows, leave-window-out fit, injected feature vs matched null, candidate rule."""
import math

import numpy as np
import pytest

from defect_iv import anomaly as an
from defect_iv import mechanism as me
from defect_iv import simulate as sim


def _thr():
    t = an.current_threshold()
    return t if math.isfinite(t) else 6.0


# ---------------------------------------------------------------- windows

def test_bias_windows_counts_and_gaps():
    V = np.round(np.arange(-2.0, 2.0001, 0.1), 6)
    w = an.bias_windows(V)
    assert len(w) == sum(41 - n + 1 for n in range(3, 8))
    assert all(3 <= i1 - i0 + 1 <= 7 for i0, i1 in w)
    # a missing bias breaks windows across the gap
    Vg = np.delete(V, 20)
    for i0, i1 in an.bias_windows(Vg):
        assert np.all(np.abs(np.diff(Vg[i0:i1 + 1]) - 0.1) < 0.03)


def test_scan_model_prefers_lowest_bic_of_tie():
    sel = {"selected": "not distinguishable", "indistinguishable": ["M1", "M3"], "best": "M1+M3",
           "dbic": {"M1": 1.0, "M3": 0.4, "M1+M3": 0.0}}
    assert an.scan_model(sel) == "M3"
    assert an.scan_model({"selected": "M2", "indistinguishable": [], "best": "M2", "dbic": {}}) == "M2"


# ---------------------------------------------------------------- leave-window-out

def _analytic_series(rng, T=0.6, noise=0.002):
    V = np.round(np.arange(-2.0, 2.0001, 0.1), 6)
    S_true = sim.default_surface_iv()(V)
    eS = 0.002 + 0.02 * np.abs(S_true)
    eD = eS.copy()
    S = S_true + rng.normal(0, 1, V.size) * eS * 0.2
    D = T * S_true + rng.normal(0, 1, V.size) * eD * 0.2
    dI = np.hypot(eS, eD)
    return {"V": V, "D_nA": D, "D_err_nA": eD, "S_nA": S, "S_err_nA": eS, "dI_err_nA": dI,
            "n_rows": np.full(V.size, 30.0), "clipped_frac": np.zeros(V.size), "valid": np.ones(V.size),
            "cov_DS_nA2": me.cov_from_errors(eD, eS, dI)}


def test_leave_window_out_excludes_the_window():
    rng = np.random.default_rng(0)
    s = _analytic_series(rng)
    off = (0.0, 0.0)
    surf = me.smooth_surface(s["V"], s["S_nA"], s["S_err_nA"], offset=off)
    V, D, E, cov = s["V"], s["D_nA"], s["D_err_nA"], s["cov_DS_nA2"]
    wm = (V >= 0.5 - 1e-9) & (V <= 0.9 + 1e-9)
    r1 = an.loo_window("M1", V, D, E, cov, surf, wm)
    D2 = D.copy()
    D2[wm] += 5.0  # an absurd anomaly inside the window
    r2 = an.loo_window("M1", V, D2, E, cov, surf, wm)
    assert r1["params"]["T"] == pytest.approx(r2["params"]["T"], rel=1e-9)
    assert abs(r1["z"]) < 4
    assert r2["z"] > 50
    # and a fit that includes the window would be pulled
    f = me.fit_model("M1", V, D2, E, surf, cov_DS_nA2=cov, ci=False)
    assert abs(f["params"]["T"] - r1["params"]["T"]) > 0.01


# ---------------------------------------------------------------- injected feature vs matched null

def _sweep_series(in_gap, seed=3):
    surface = sim.default_surface_iv()
    d = sim.DefectSpec(x_nm=30.0, y_nm=30.0, sigma_nm=4.0, model="M1", T=0.5, in_gap=in_gap, label="A")
    cfg = sim.SimConfig(size_nm=60.0, n_px=128, defects=(d,), surface=surface, direction="down")
    sw = sim.make_sweep(cfg, seed)
    from defect_iv import radial
    rc = me.HALF_MAX_SIGMA * d.sigma_nm
    out = {}
    for rep in (0, 1):
        rows = []
        for j, sc in enumerate(sw.scans):
            if sc.repeat != rep:
                continue
            c = tuple(sw.truth.centre_nm[j, 0])
            rows.append((sc.bias_V, radial.core_current(sc, "trace", c, rc, mask_discs=[(c[0], c[1], 15.0)],
                                                        n_boot=300, seed=0)))
        out[rep] = an._series_from_rows(rows)
    return out


def test_scan_finds_injected_feature_and_not_its_matched_null():
    thr = _thr()
    feat = sim.InGapSpec(centre_V=-0.8, fwhm_V=0.3, amp_nA=0.02, sign="enhance")
    res = {}
    for name, ig in (("ingap", feat), ("null", None)):
        ser = _sweep_series(ig)
        off = (0.0, 1e-4)
        ex = me.repeat_excess_frac(ser[0], ser[1], off[0])
        res[name] = an.scan_series(ser[0], off, excess=ex)
    hits = an.passing(res["ingap"], thr)
    assert any(an._overlaps(lo, hi, -1.1, -0.5) and sg < 0 for lo, hi, sg in hits), (res["ingap"]["max_abs_z"], hits)
    # "enhance" at V < 0 makes the current more negative: |I| enhanced
    i = res["ingap"]["i_max"]
    assert res["ingap"]["enh"][i] == 1
    assert an.passing(res["null"], thr) == [], res["null"]["max_abs_z"]


# ---------------------------------------------------------------- candidate rule

def _fake_scan(windows, model="M1"):
    """windows: list of (lo, hi, z)."""
    lo, hi, z = zip(*windows) if windows else ((), (), ())
    return {"lo": list(lo), "hi": list(hi), "z": list(z), "n": [int(round((b - a) / 0.1)) + 1 for a, b in zip(lo, hi)],
            "enh": [1 if v < 0 else -1 for v in z], "dI_mean_nA": list(z), "model": model}


def _all_series(z_by_series, base=(-0.5, -0.3)):
    out = {}
    for (d, ch, rep), z in z_by_series.items():
        lo, hi = base
        if d == 2:
            lo, hi = lo - 0.2, hi - 0.2
        out[(d, ch, rep)] = _fake_scan([(lo, hi, z), (1.0, 1.2, 0.3)])
    return out


def test_candidate_when_every_series_agrees_with_sweep_shift():
    z = {(d, ch, r): 8.0 for d in (1, 2) for ch in ("trace", "retrace") for r in (0, 1)}
    rows = an.candidate_rows("A", _all_series(z), 6.0, null_max=np.linspace(0, 7, 100))
    d1 = [r for r in rows if r["V_lo_V"] == -0.5][0]
    assert d1["candidate"] and d1["consistent_repeats"] and d1["consistent_channels"] and d1["consistent_sweeps"]
    assert d1["sweep_shift_V"] == "D2-D1:-0.20"
    assert d1["abs_I_change"] == "reduced"  # z > 0 at V < 0 -> less negative current -> smaller |I|
    assert d1["p_global"] == pytest.approx(1 / 101)


def test_sign_mismatch_between_repeats_is_rejected_with_reason():
    z = {(d, ch, r): 8.0 for d in (1, 2) for ch in ("trace", "retrace") for r in (0, 1)}
    z[(1, "trace", 1)] = -8.0
    z[(1, "retrace", 1)] = -8.0
    rows = an.candidate_rows("B", _all_series(z), 6.0)
    r = [x for x in rows if x["V_lo_V"] == -0.5 and x["sign"] == "+"][0]
    assert not r["candidate"]
    assert not r["consistent_repeats"]
    assert r["consistent_channels"]
    assert "D1 trace rep1 opposite sign or |I| direction" in r["reason"]
    # the opposite-sign window is listed too, also rejected
    assert any(x["sign"] == "-" and not x["candidate"] for x in rows)


def test_window_missing_in_one_sweep_is_rejected():
    z = {(d, ch, r): (8.0 if d == 1 else 1.0) for d in (1, 2) for ch in ("trace", "retrace") for r in (0, 1)}
    rows = an.candidate_rows("A", _all_series(z), 6.0)
    r = rows[0]
    assert r["consistent_repeats"] and r["consistent_channels"]
    assert not r["consistent_sweeps"] and not r["candidate"]
    assert "D2 trace rep0 not passing" in r["reason"]


def test_null_rates_and_threshold_quantile():
    x = np.arange(1, 101, dtype=float)
    info = an.threshold_from_null(x, 0.95, n_boot=50)
    assert info["threshold"] == 96.0
    res = [{"defects": [{"series": {"trace/0": {**_fake_scan([(-0.5, -0.3, 7.0)]), "max_abs_z": 7.0},
                                    "trace/1": {**_fake_scan([(-0.5, -0.3, 1.0)]), "max_abs_z": 1.0}}}]}]
    nr = an.null_rates(res, 6.0)
    assert nr["series_false"] == 1 and nr["defects_any_series"] == 1 and nr["defects_candidate"] == 0


def test_same_z_sign_but_opposite_abs_I_direction_is_not_a_match():
    # across 0 V the same z sign means opposite |I| changes: such a window must not count as seen
    a = {"lo": [-0.5], "hi": [-0.3], "z": [-8.0], "n": [3], "enh": [1], "dI_mean_nA": [-1.0], "model": "M1"}
    b = {"lo": [-0.3], "hi": [0.1], "z": [-8.0], "n": [5], "enh": [-1], "dI_mean_nA": [-1.0], "model": "M1"}
    assert an.seen_in(b, -0.5, -0.3, -1, 6.0, tol=0.2, enh=1) == -1
    assert an.seen_in(a, -0.5, -0.3, -1, 6.0, tol=0.0, enh=1) == 1
    # a matching window must be centred inside the window (plus the sweep tolerance), not merely overlap it
    c = {"lo": [-0.3], "hi": [0.3], "z": [-8.0], "n": [7], "enh": [1], "dI_mean_nA": [-1.0], "model": "M1"}
    assert an.seen_in(c, -0.5, -0.3, -1, 6.0, tol=0.0, enh=1) == 0


# ---------------------------------------------------------------- branch scan (main real-data scan)

def test_branch_scan_uses_the_branch_model_and_only_its_biases():
    rng = np.random.default_rng(1)
    s = _analytic_series(rng)
    off = (0.0, 0.0)
    neg = an.scan_series(s, off, branch="neg", model="M2", param_cov=False)
    pos = an.scan_series(s, off, branch="pos", model="M1", param_cov=False)
    assert neg["model"] == "M2" and pos["model"] == "M1"
    assert max(neg["V_scan"]) < 0 and max(neg["hi"]) < 0
    assert min(pos["V_scan"]) > 0 and min(pos["lo"]) > 0
    m = an.merge_branches({"neg": {(1, "trace", 0): neg}, "pos": {(1, "trace", 0): pos}})[(1, "trace", 0)]
    assert m["branch_model"] == {"neg": "M2", "pos": "M1"}
    assert len(m["z"]) == len(neg["z"]) + len(pos["z"])
    i = len(neg["z"])  # first pos window
    assert m["branch_of_window"][i - 1] == "neg" and m["branch_of_window"][i] == "pos"
    assert an._window_model(m, "neg") == "M2" and an._window_model(m, "pos") == "M1"


def test_branch_models_csv_picks_selected_or_lowest_bic_tie_and_main_variant(tmp_path):
    hdr = "dataset,defect,channel,repeat,branch,model,bic,selected,series_selected,radius_variant,surface_kind,centres,includes_d2_acq01\n"
    rows = [
        "2,A,trace,0,neg,M1+M2,10,yes,M1+M2,rule,same_rows,all,no",
        "2,A,trace,0,neg,M3,12,,M1+M2,rule,same_rows,all,no",
        "2,A,trace,0,neg,M2,9,yes,M2,rule,same_rows,all,yes",        # with acq 0/1: sensitivity only
        "2,A,trace,0,neg,M3,5,yes,M3,0.5x,same_rows,all,no",          # other radius: ignored
        "2,A,trace,1,pos,M1,20,tie,not distinguishable,rule,same_rows,all,no",
        "2,A,trace,1,pos,M3,18,tie,not distinguishable,rule,same_rows,all,no",
        "2,A,trace,0,full,M1+M3,30,yes,M1+M3,rule,same_rows,all,no",
    ]
    p = tmp_path / "fits.csv"
    p.write_text(hdr + "\n".join(rows) + "\n")
    m = an.branch_models_csv(2, "A", path=p)
    assert m[("trace", 0, "neg")]["model"] == "M1+M2"
    assert m[("trace", 1, "pos")]["model"] == "M3"  # tie: lowest BIC
    assert an.branch_models_csv(2, "A", variant="with_d2_acq01", path=p)[("trace", 0, "neg")]["model"] == "M2"


def test_strict_flag_requires_the_exact_window_everywhere():
    thr = _thr()
    def sc(windows):
        lo, hi, z = zip(*windows)
        return {"lo": list(lo), "hi": list(hi), "n": [3] * len(lo), "z": list(z), "enh": [1] * len(lo),
                "dI_mean_nA": [0.0] * len(lo), "model": "M1", "V_scan": [-1.0, 1.0]}
    big = thr + 1
    exact = [(-0.5, -0.3, -big)]
    shifted = [(-0.4, -0.2, -big), (-0.5, -0.3, -1.0)]  # centre inside the window, exact window not passing
    scans = {(d, ch, r): sc(exact) for d in (1, 2) for ch in ("trace", "retrace") for r in (0, 1)}
    row = next(x for x in an.candidate_rows("A", scans, thr) if x["V_lo_V"] == -0.5)
    assert row["candidate"] and row["candidate_strict"] and row["n_series_exact"] == 8
    scans[(2, "trace", 1)] = sc(shifted)
    row = next(x for x in an.candidate_rows("A", scans, thr) if x["V_lo_V"] == -0.5)
    assert row["candidate"] and not row["candidate_strict"] and row["n_series_exact"] == 7
