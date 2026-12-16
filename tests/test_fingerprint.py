"""Tests for defect_iv.fingerprint: the rule-based label and the ring rule on hand-made inputs."""
from defect_iv import fingerprint as fp


def _row(model, **kw):
    r = {"model": model, "T": 1, "T_lo": "nan", "T_hi": "nan", "dV_V": 0, "dV_lo_V": "nan", "dV_hi_V": "nan",
         "alpha": 1, "alpha_lo": "nan", "alpha_hi": "nan"}
    r.update({k: str(v) for k, v in kw.items()})
    return r


def _p(bw_sel="M2", dv=(-0.085, -0.093, -0.078), neg=("M1+M2", {}), pos=("M1", {}), bw_by=None, neg_by=None,
       chi=(6.2, 11.8)):
    m2 = _row("M2", dV_V=dv[0], dV_lo_V=dv[1], dV_hi_V=dv[2])
    series = ("trace rep0", "trace rep1", "retrace rep0", "retrace rep1")
    br = {"full": {"chi2n_range": chi}}
    for b, (m, kw) in (("neg", neg), ("pos", pos)):
        row = _row(m, **kw)
        br[b] = {"model": m, "best": m, "words": fp.param_words(m, row, b),
                 "by_series": (neg_by if (b == "neg" and neg_by) else {k: m for k in series})}
    bw = {"found": True, "selected": bw_sel, "m2": m2, "ties": [],
          "by_series": bw_by or {k: bw_sel for k in series}}
    return {"bw": bw, "br": br}


def test_label_bright_window_branches_and_full_range_statement():
    p = _p(neg=("M1+M2", dict(T=1.03, T_lo=1.02, T_hi=1.04, dV_V=-0.09, dV_lo_V=-0.1, dV_hi_V=-0.08)),
           pos=("M1+M2", dict(T=0.59, T_lo=0.55, T_hi=0.62, dV_V=0.10, dV_lo_V=0.09, dV_hi_V=0.11)))
    lab = fp.label_for(p, 0, "none")
    assert lab.startswith("onset displacement / local gap widening: bright-window dV = -0.085 [-0.093, -0.078] V")
    assert "neg branch M1+M2 (T>1, onset away from 0 V (dV -0.090 V))" in lab
    assert "pos branch M1+M2 (T<1, onset away from 0 V (dV +0.100 V))" in lab
    assert lab.endswith("no model fits the full range (chi2/n 6.2-11.8)")
    for banned in ("band bending", "enhanced transmission", "rigid band shift"):
        assert banned not in lab


def test_label_window_toward_zero_alpha_words_and_ties():
    p = _p(dv=(0.03, 0.01, 0.05), pos=("M3", dict(alpha=1.25, alpha_lo=1.2, alpha_hi=1.3)))
    lab = fp.label_for(p, 0, "none")
    assert lab.startswith("onset displacement toward 0 V: bright-window dV = +0.030")
    assert "pos branch M3 (alpha>1)" in lab
    p = _p(bw_sel="not distinguishable")
    p["bw"]["ties"] = ["M2", "M3"]
    assert fp.label_for(p, 0, "none").startswith("bright window: ambiguous: M2 or M3")


def test_label_qualifiers():
    by = {"trace rep0": "M2", "trace rep1": "M2", "retrace rep0": "M1+M3", "retrace rep1": "M2"}
    lab = fp.label_for(_p(neg=("M2", dict(dV_V=-0.05, dV_lo_V=-0.06, dV_hi_V=-0.04)), neg_by=by), 2,
                       "not confirmed; reproducible sub-threshold annulus", ["- enhanced |I| -2.0..-1.5 V (2 windows)"], 1)
    assert "series disagree (neg trace rep0: M2" in lab and "retrace rep0: M1+M3" in lab
    assert "+2 candidate window(s) in 1 cluster(s): - enhanced |I| -2.0..-1.5 V (2 windows) (strict: 1)" in lab
    assert lab.endswith("sub-threshold annulus")


def test_candidate_clusters_merge_by_sign_and_direction():
    rows = [dict(candidate="True", sign="-", abs_I_change="enhanced", V_lo_V=lo, V_hi_V=hi)
            for lo, hi in ((-2.0, -1.8), (-1.9, -1.5), (-1.0, -0.8))]
    rows += [dict(candidate="True", sign="+", abs_I_change="reduced", V_lo_V=-1.9, V_hi_V=-1.6),
             dict(candidate="False", sign="-", abs_I_change="enhanced", V_lo_V=-1.2, V_hi_V=-0.9)]
    cl = fp.candidate_clusters(rows)
    assert cl == ["- enhanced |I| -2.0..-1.5 V (2 windows)", "+ reduced |I| -1.9..-1.6 V (1 windows)",
                  "- enhanced |I| -1.0..-0.8 V (1 windows)"]
    rows[0]["candidate_strict"] = "True"
    assert fp.candidate_clusters(rows, "candidate_strict") == ["- enhanced |I| -2.0..-1.8 V (1 windows)"]


def _ring(bias, ch, rep, z, ring="none", survives="", r=2.25, rmc=-0.005):
    return {"bias_V": str(bias), "channel": ch, "repeat": str(rep), "ring_z": str(z), "ring": ring,
            "survives_centre_shift": survives, "ring_r_nm": str(r), "ring_minus_centre_nA": str(rmc),
            "centre_status": "fitted"}


def test_ring_rule_reproduces_the_d1_b_verdict():
    rows = [_ring(-2.0, "trace", 0, 5.7, "same_sign", "False"), _ring(-2.0, "retrace", 0, 4.8),
            _ring(-2.0, "trace", 1, 4.1), _ring(-2.0, "retrace", 1, 3.7), _ring(1.0, "trace", 0, 0.3)]
    s = fp.ring_summary(rows)
    assert s["ring"] == "not confirmed; reproducible sub-threshold annulus"
    assert s["ring_r_nm"] == 2.25


def test_ring_rule_confirmed_one_repeat_and_none():
    assert fp.ring_summary([_ring(-2.0, "trace", 0, 6.0, "same_sign", "True")])["ring"] == "confirmed"
    one = fp.ring_summary([_ring(-2.0, "trace", 1, 4.8, r=2.75), _ring(-2.0, "retrace", 1, 4.4)])
    assert one["ring"] == "sub-threshold annulus (one repeat)"
    assert fp.ring_summary([_ring(-2.0, "trace", 0, 1.0)])["ring"] == "none"
    # interpolated centres are not tested
    bad = _ring(-2.0, "trace", 0, 9.0, "same_sign", "True")
    bad["centre_status"] = "interpolated"
    assert fp.ring_summary([bad])["ring"] == "none"
