"""Mechanism fit (Feature 2): recovery, degeneracies, bounds, domain, offset, M2 at 0 V, branches."""
from datetime import datetime

import numpy as np
import pytest

from defect_iv import io
from defect_iv import mechanism as me
from defect_iv import models as mdl

V = np.round(np.arange(-2.0, 2.0001, 0.1), 10)


def diode(v):
    """Rectifying, non-power-law, non-exponential surface I-V (nA): S(0) = 0, C1 at 0 V."""
    v = np.asarray(v, float)
    return np.where(v > 0, 0.05 * (np.exp(2.6 * v) - 1), 0.03 * np.tanh(4.2 * v) + 0.004 * v)


def errors(I, rel=0.01, floor=3e-4):
    return floor + rel * np.abs(I)


def surface_of(S, *, rng=None, offset=None, rel=0.01):
    Sv = S(V)
    E = errors(Sv, rel)
    noisy = Sv + (E * rng.standard_normal(len(V)) if rng is not None else 0.0)
    if offset is not None:
        noisy = noisy + offset[0]
    return me.smooth_surface(V, noisy, E, offset=offset)


def data_of(model, S, *, rng=None, offset=0.0, rel=0.01, **p):
    D = mdl.predict(model, S, V, **p)
    E = errors(D, rel)
    noisy = D + (E * rng.standard_normal(len(V)) if rng is not None else 0.0)
    return noisy + offset, E


TRUTH = [("M1", {"T": 0.4}), ("M2", {"dV_V": 0.3}), ("M3", {"alpha": 0.75}),
         ("M1+M2", {"T": 2.0, "dV_V": -0.25}), ("M1+M3", {"T": 0.6, "alpha": 1.2})]


@pytest.mark.parametrize("model,p", TRUTH)
def test_noiseless_recovery(model, p):
    surf = surface_of(diode)
    D, E = data_of(model, diode, **p)
    f = me.fit_model(model, V, D, E, surf, V_used=V[mdl_in_domain(model, p)])
    for k, v in p.items():
        assert f["params"][k] == pytest.approx(v, abs=3e-3, rel=5e-3)
    assert f["chi2"] < 0.1 * f["n"]


def mdl_in_domain(model, p):
    x = mdl.s_argument(model, V, dV_V=p.get("dV_V", 0.0), alpha=p.get("alpha", 1.0))
    return (x >= -2 - 1e-9) & (x <= 2 + 1e-9)


@pytest.mark.parametrize("model,p", TRUTH)
def test_noisy_recovery_and_selection(model, p):
    rng = np.random.default_rng(3)
    surf = surface_of(diode, rng=rng)
    D, E = data_of(model, diode, rng=rng, **p)
    fits = me.fit_all(V, D, E, surf)
    sel = me.select_model(fits)
    assert sel["selected"] == model
    f = fits[model]
    for k, v in p.items():
        lo, hi = f["ci95"][k]
        assert lo <= v <= hi, (k, v, lo, hi)
    assert f["chi2"] / f["n"] < 2.0
    # every model is compared on the same biases
    assert all(np.array_equal(g["V_used"], f["V_used"]) for g in fits.values())


def test_power_law_makes_m1_m3_indistinguishable():
    S = lambda v: 0.7 * np.sign(v) * np.abs(np.asarray(v, float)) ** 2.5  # noqa: E731
    rng = np.random.default_rng(1)
    surf = surface_of(S)  # noise-free S: the two models then read equivalent S information
    D, E = data_of("M3", S, rng=rng, alpha=0.8)
    sel = me.select_model(me.fit_all(V, D, E, surf))
    assert sel["selected"] == "not distinguishable"
    assert {"M1", "M3"} <= set(sel["indistinguishable"])


def test_exponential_makes_m1_m2_indistinguishable():
    S = lambda v: 0.05 * np.exp(3.0 * np.asarray(v, float))  # noqa: E731
    rng = np.random.default_rng(2)
    surf = surface_of(S)
    D, E = data_of("M2", S, rng=rng, dV_V=0.2)
    fits = me.fit_all(V, D, E, surf)
    sel = me.select_model(fits)
    assert sel["selected"] == "not distinguishable"
    assert {"M1", "M2"} <= set(sel["indistinguishable"])
    assert fits["M1"]["params"]["T"] == pytest.approx(np.exp(-0.6), rel=0.02)


def test_parsimony_rule():
    fake = {m: {"bic": b} for m, b in zip(mdl.MODELS, (100.0, 0.0, 50.0, 40.0, 2.0, 3.0))}
    sel = me.select_model(fake, dbic_threshold=6)
    assert sel["best"] == "M1" and sel["selected"] == "M1" and sel["indistinguishable"] == []
    assert set(sel["within"]) == {"M1", "M1+M2", "M1+M3"}


def test_bound_reporting_and_alpha_gt_1():
    surf = surface_of(diode)
    D, E = data_of("M1", diode, T=8.0)
    f = me.fit_model("M1", V, D, E, surf)
    assert f["params"]["T"] == pytest.approx(5.0)
    assert "T" in f["at_bound"]
    assert f["ci_at_bound"]["T"][1]
    D, E = data_of("M3", diode, alpha=1.3)
    fits = me.fit_all(V, D, E, surf)
    f3 = fits["M3"]
    assert f3["alpha_gt_1"] and f3["params"]["alpha"] == pytest.approx(1.3, abs=0.01)
    assert not f3["at_bound"]


def test_surface_never_evaluated_outside_domain(monkeypatch):
    surf = surface_of(diode)
    with pytest.raises(me.DomainError):
        surf(np.array([2.05]))
    with pytest.raises(me.DomainError):
        surf.basis(np.array([-2.2]))
    seen = []
    orig = me.SurfaceModel._check

    def spy(self, x):
        seen.append((float(np.min(x)), float(np.max(x))))
        return orig(self, x)

    monkeypatch.setattr(me.SurfaceModel, "_check", spy)
    D, E = data_of("M1+M3", diode, T=0.7, alpha=1.25)
    fits = me.fit_all(V, D, E, surf)
    assert seen and min(a for a, _ in seen) >= -2 - 1e-9 and max(b for _, b in seen) <= 2 + 1e-9
    f = fits["M1+M3"]
    assert f["V_used"].max() <= 2 / 1.25 + 1e-9  # biases needing S beyond +2 V were dropped
    assert f["params"]["alpha"] == pytest.approx(1.25, abs=0.01)


def test_offset_is_subtracted():
    I0 = -0.0205
    off = (I0, 2e-4)
    rng = np.random.default_rng(5)
    surf = surface_of(diode, rng=rng, offset=off)
    assert surf.offset_corrected and surf.offset_nA == I0
    assert abs(surf(np.array([0.0]))[0]) < 1e-3  # corrected surface passes through ~0 at 0 V
    D, E = data_of("M1", diode, rng=rng, offset=I0, T=0.4)
    f = me.fit_model("M1", V, D, E, surf)
    assert f["offset_corrected"] and f["I_offset_nA"] == I0
    assert f["params"]["T"] == pytest.approx(0.4, rel=0.02)
    assert f["chi2"] / f["n"] < 2.0
    # without the correction the same curve is not a transmission change
    raw = me.smooth_surface(V, diode(V) + I0, errors(diode(V)))
    g = me.fit_model("M1", V, D, E, raw)
    assert not g["offset_corrected"]
    assert g["chi2"] / g["n"] > 20


def test_offset_error_is_common_to_s_and_d():
    """A large offset error barely matters for T = 1 (it cancels) and widens T otherwise."""
    rng = np.random.default_rng(6)
    D, E = data_of("M1", diode, rng=rng, T=0.4)
    small = me.fit_model("M1", V, D, E, surface_of(diode, offset=(0.0, 1e-5)))
    big = me.fit_model("M1", V, D, E, surface_of(diode, offset=(0.0, 5e-3)))
    w = lambda f: f["ci95"]["T"][1] - f["ci95"]["T"][0]  # noqa: E731
    assert w(big) > w(small)


def test_m2_zero_bias_current():
    surf = surface_of(diode)
    D, E = data_of("M2", diode, dV_V=0.3)
    fits = me.fit_all(V, D, E, surf)
    i0 = me.m2_zero_bias_current_nA(fits["M2"], surf)
    assert i0 == pytest.approx(float(diode(np.array([-0.3]))[0]), rel=0.02)
    assert abs(i0) > 0.01  # a rigid shift predicts current at 0 V
    assert abs(me.m2_zero_bias_current_nA(fits["M1"], surf)) < 1e-3


def test_branch_fits():
    rng = np.random.default_rng(7)
    surf = surface_of(diode, rng=rng)
    T = np.where(V > 0, 0.5, 2.0)
    Dv = T * diode(V)
    E = errors(Dv)
    D = Dv + E * rng.standard_normal(len(V))
    pos = me.fit_all(V, D, E, surf, branch="pos", models=("M0", "M1"))
    neg = me.fit_all(V, D, E, surf, branch="neg", models=("M0", "M1"))
    assert np.all(pos["M1"]["V_used"] > 0) and np.all(neg["M1"]["V_used"] < 0)
    assert pos["M1"]["params"]["T"] == pytest.approx(0.5, rel=0.03)
    assert neg["M1"]["params"]["T"] == pytest.approx(2.0, rel=0.03)


def test_fit_offset_nA():
    if me.OFFSETS_CSV.is_file():
        I0, e = me.fit_offset_nA(1)
        assert -0.03 < I0 < -0.01 and e > 0
    with pytest.raises(ValueError):
        me.fit_offset_nA(150)

    class Cfg:
        offset_nA = -0.02

    class Truth:
        config = Cfg()

    a = me.fit_offset_nA(150, truth=Truth(), seed=1, err_nA=1e-3)
    assert a == me.fit_offset_nA(150, truth=Truth(), seed=1, err_nA=1e-3)
    assert a[1] == 1e-3 and abs(a[0] + 0.02) < 5e-3


def test_repeat_excess_frac_recovers_common_jitter():
    rng = np.random.default_rng(8)
    Sv = diode(V)
    Dv = 0.5 * Sv

    def scan_pair():
        g = 1 + 0.05 * rng.standard_normal(len(V))
        e = 1e-4
        return {"V": V, "D_nA": g * Dv + e * rng.standard_normal(len(V)), "S_nA": g * Sv + e * rng.standard_normal(len(V)),
                "D_err_nA": np.full(len(V), e), "S_err_nA": np.full(len(V), e), "dI_err_nA": np.full(len(V), e)}

    ex = me.repeat_excess_frac(scan_pair(), scan_pair(), 0.0)
    assert 0.03 < ex["pos"] < 0.08
    assert ex["g_pos"] < 0.03  # the jitter is common to D and S, not core-only


def _scan(img):
    n = img.shape[0]
    return io.Scan(dataset=100, file="SIM_t_0", file_number=0, acq_index=0, bias_V=1.0, bias_note_V=1.0,
                   step_index=0, repeat=0, has_repeat=True, scan_down=True, saved_at=datetime(2026, 1, 1),
                   line_rate_Hz=15.625, fast_size_nm=float(n), slow_size_nm=float(n),
                   current_nA={"trace": img, "retrace": img}, note="")


def test_private_core_current():
    n = 64
    X, Y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    rng = np.random.default_rng(9)
    streak = rng.standard_normal(n)[:, None] * 0.01
    img = 1.0 + streak + np.where(np.hypot(X - 32, Y - 32) < 5, 0.5, 0.0)
    r = me.core_current_private(_scan(img), "trace", (32.0, 32.0), 5.0, n_boot=500)
    # same rows: the streak nearly cancels (core and surface weight the rows differently)
    assert abs(r["dI_nA"] - 0.5) < 0.002
    assert np.isfinite(r["I_surface_err_nA"]) and r["clipped_frac"] == 0
    assert r["I_nA"] - r["I_surface_nA"] == pytest.approx(r["dI_nA"])
    assert r["n_rows"] == 10 and r["surface_kind"] == "same_rows"


def test_fit_radial_profiles():
    T_core, sig = 0.4, 3.0
    rng = np.random.default_rng(10)
    S = diode(V)
    rows = []
    for r_lo in np.arange(0, 8, 1.0):
        r_mid = r_lo + 0.5
        Tr = 1 + (T_core - 1) * np.exp(-0.5 * (r_mid / sig) ** 2)
        for v, s in zip(V, S):
            e = 3e-4 + 0.01 * abs(Tr * s)
            rows.append({"dataset": "100", "defect": "A", "channel": "trace", "repeat": "0", "bias_V": f"{v:.1f}",
                         "r_lo_nm": str(r_lo), "r_hi_nm": str(r_lo + 1), "r_nm": str(r_mid),
                         "I_nA": str(Tr * s + e * rng.standard_normal()), "I_err_nA": str(e), "valid": "True"})
    surf = surface_of(diode)
    out = me.fit_radial(rows, surf, models=("M1", "M3"))
    m1 = [r for r in out if r["model"] == "M1"]
    assert len(m1) == 8 and all(r["status"] == "ok" for r in m1)
    for r in m1:
        expect = 1 + (T_core - 1) * np.exp(-0.5 * (r["r_nm"] / sig) ** 2)
        assert r["T_lo"] <= expect <= r["T_hi"] or abs(r["T"] - expect) < 0.01
    assert m1[0]["T"] < m1[-1]["T"]


def test_surface_model_draw_and_err():
    surf = surface_of(diode)
    d = surf.draw(np.random.default_rng(0))
    assert d.domain_V == surf.domain_V and d.offset_nA == surf.offset_nA
    assert np.all(surf.err(V) > 0)
    # interpolating: passes through the points
    assert np.allclose(surf(V), surf.S_nA, rtol=1e-6, atol=1e-9)


def _profile_rows(rng, repeat, gain_sd=0.05, T_core=0.5):
    rows = []
    for r_lo in (0.0, 1.0):
        g = 1 + gain_sd * rng.standard_normal(len(V))
        for v, s, gi in zip(V, diode(V), g):
            e = 2e-4
            D = gi * T_core * s + e * rng.standard_normal()
            S = gi * s + e * rng.standard_normal()
            rows.append({"dataset": 100, "defect": "A", "channel": "trace", "repeat": repeat, "bias_V": round(v, 1),
                         "r_lo_nm": r_lo, "r_hi_nm": r_lo + 1, "r_nm": r_lo + 0.5, "I_nA": D, "I_err_nA": e,
                         "I_surface_nA": S, "I_surface_err_nA": e, "dI_err_nA": e * 1.2, "clipped_frac": 0.0,
                         "valid": True})
    return rows


def test_fit_radial_repeat_terms():
    rng = np.random.default_rng(21)
    rows = _profile_rows(rng, 0) + _profile_rows(rng, 1)
    out = me.fit_radial(rows, None, models=("M0", "M1"), offset=(0.0, 1e-5), repeat_excess=True)
    m1 = [r for r in out if r["model"] == "M1"]
    assert len(m1) == 4 and all(r["status"] == "ok" and r["errors"] == "block16+repeat" for r in m1)
    assert all(0.02 < r["f_pos"] < 0.1 for r in m1)
    assert all(r["T_lo"] < 0.5 < r["T_hi"] for r in m1)  # coverage needs the measured gain jitter
    # without a partner repeat the bins keep the block-16 errors
    lone = me.fit_radial(_profile_rows(rng, 0), None, models=("M0", "M1"), offset=(0.0, 1e-5), repeat_excess=True)
    assert all(r["errors"] == "block16" and r["f_pos"] == 0.0 for r in lone)


def test_single_repeat_bias_kept_but_not_in_excess():
    rng = np.random.default_rng(3)

    def ser(Vs, gain_sd):
        g = 1 + gain_sd * rng.standard_normal(len(Vs))
        e = np.full(len(Vs), 1e-4)
        s = {"V": Vs, "D_nA": g * 0.5 * diode(Vs), "S_nA": g * diode(Vs), "D_err_nA": e, "S_err_nA": e,
             "dI_err_nA": e, "clipped_frac": np.zeros(len(Vs)), "valid": np.ones(len(Vs))}
        s["cov_DS_nA2"] = me.cov_from_errors(e, e, e)
        return s

    s0, s1 = ser(V[:-1], 0.05), ser(V, 0.05)  # +2.0 V only in repeat 1
    s1["D_nA"][-1] *= 10  # a wild single-repeat point must not change f
    ex = me.repeat_excess_frac(s0, s1, 0.0)
    assert ex["n_pos"] == len(V[V > 1e-9]) - 1
    s1b = dict(s1)
    s1b["D_nA"] = s1["D_nA"].copy()
    s1b["D_nA"][-1] /= 10
    assert me.repeat_excess_frac(s0, s1b, 0.0)["pos"] == pytest.approx(ex["pos"])
    fits, sel, surf = me.fit_series(s1b, (0.0, 1e-5), excess=ex, branch="pos", models=("M0", "M1"))
    assert surf.domain_V[1] == pytest.approx(2.0)  # the single-repeat bias is fitted, not dropped
    assert np.isfinite(fits["M1"]["chi2"])


def test_fit_series_d_keep_keeps_full_surface():
    rng = np.random.default_rng(4)
    e = errors(diode(V))
    s = {"V": V, "D_nA": 0.5 * diode(V) + e * rng.standard_normal(len(V)), "S_nA": diode(V), "D_err_nA": e,
         "S_err_nA": e, "dI_err_nA": e, "clipped_frac": np.zeros(len(V)), "valid": np.ones(len(V))}
    s["cov_DS_nA2"] = np.zeros(len(V))
    keep = (V > 0.4) | (V < -1.5)
    fits, sel, surf = me.fit_series(s, (0.0, 1e-5), d_keep=keep, models=("M0", "M1"))
    assert surf.domain_V == (pytest.approx(-2.0), pytest.approx(2.0)) and len(surf.V) == len(V)
    assert set(np.round(fits["M1"]["V_used"], 6)) <= set(np.round(V[keep], 6))
    assert fits["M1"]["ci95"]["T"][0] < 0.5 < fits["M1"]["ci95"]["T"][1]


def test_bright_window_fits_detect_local_transmission():
    # D = S except a local dip of |D| in -0.5..-0.1 V: one T cannot describe window and outside together
    e = errors(diode(V))
    Tloc = np.where((V >= -0.5) & (V <= -0.1), 0.5, 1.0)
    s = {"V": V, "D_nA": Tloc * diode(V), "S_nA": diode(V), "D_err_nA": e, "S_err_nA": e, "dI_err_nA": e,
         "clipped_frac": np.zeros(len(V)), "valid": np.ones(len(V)), "cov_DS_nA2": np.zeros(len(V))}
    bw = me.bright_window_fits(s, (0.0, 1e-5), window=(-0.5, -0.1))
    fw, _ = bw["window"]
    fo, _ = bw["neg_outside"]
    assert abs(fw["M1"]["params"]["T"] - 0.5) < 0.02
    assert abs(fo["M1"]["params"]["T"] - 1.0) < 0.02
    q = bw["ratio"]
    w = (q["V"] >= -0.5) & (q["V"] <= -0.1)
    assert np.allclose(q["ratio"][w], 0.5, atol=1e-6)


def test_shift_centres_moves_only_interpolated_rows_of_the_defect():
    rows = [{"acq_index": 0, "defect": "A", "x_nm": 10.0, "y_nm": 5.0, "x_err_nm": 0.4, "status": "fitted"},
            {"acq_index": 1, "defect": "A", "x_nm": 11.0, "y_nm": 5.0, "x_err_nm": 0.9, "status": "interpolated"},
            {"acq_index": 1, "defect": "B", "x_nm": 40.0, "y_nm": 5.0, "x_err_nm": 0.9, "status": "interpolated"}]
    plus = me._shift_centres(rows, "A", "interp+xerr", 1)
    minus = me._shift_centres(rows, "A", "interp-xerr", 1)
    assert [r["x_nm"] for r in plus] == [10.0, 11.9, 40.0]
    assert [r["x_nm"] for r in minus] == [10.0, 10.1, 40.0]
    assert rows[1]["x_nm"] == 11.0  # input untouched


# --- likelihood correlation terms, V_used rules, repeat terms, decision-9 exclusion (review wave 4b) ---

def _node_problem(cov, s0=0.0, T_true=1.0, seed=0, sig=1e-3, sig_c=0.0):
    """D and S on the same biases; S points carry common noise sig_c shared with D (same rows)."""
    rng = np.random.default_rng(seed)
    S_true = diode(V)
    common = sig_c * rng.standard_normal(len(V))
    S = S_true + common + sig * rng.standard_normal(len(V))
    D = T_true * S_true + T_true * common + sig * rng.standard_normal(len(V))
    E = np.full(len(V), np.hypot(sig, sig_c))
    surf = me.smooth_surface(V, S, E, offset=(0.0, s0))
    return me._Problem(V, D, E, surf, cov_DS_nA2=cov), surf


def test_ds_covariance_term_sign_and_presence_in_C():
    c = np.full(len(V), 4e-7)
    prob, _ = _node_problem(c)
    tr = prob.terms(V)
    _, _, diagC = prob.evaluate(1.0, tr)
    # at the S nodes the spline linearisation is the identity: C_ii = vD + vS - 2 cov
    assert np.allclose(diagC, prob.vD + prob.vS - 2 * c, rtol=1e-6)
    p0 = me._Problem(V, prob.Dc + prob.surface.offset_nA, np.sqrt(prob.vD), prob.surface)
    _, _, diagC0 = p0.evaluate(1.0, p0.terms(V))
    assert np.allclose(diagC0, prob.vD + prob.vS, rtol=1e-6)


def test_ds_covariance_makes_chi2_right_for_shared_row_noise():
    # D and S share scan noise (sig_c >> sig): with the covariance chi2/n ~ 1, without it << 1
    with_cov, without = [], []
    for seed in range(6):
        sig, sig_c = 1e-3, 5e-3
        cov = np.full(len(V), sig_c ** 2)
        prob, surf = _node_problem(cov, seed=seed, sig=sig, sig_c=sig_c)
        D = prob.Dc
        E = np.sqrt(prob.vD)
        with_cov.append(me.fit_model("M0", V, D, E, surf, cov_DS_nA2=cov)["chi2"] / len(V))
        without.append(me.fit_model("M0", V, D, E, surf)["chi2"] / len(V))
    assert 0.6 < np.mean(with_cov) < 1.5
    assert np.mean(without) < 0.2


def test_offset_error_cancels_at_T_equal_1():
    prob0, _ = _node_problem(None, s0=0.0)
    prob1, _ = _node_problem(None, s0=5e-3)
    tr0, tr1 = prob0.terms(V), prob1.terms(V)
    # same data (same seed); at T = 1 the common offset shifts D and T*S alike: no contribution
    assert np.allclose(prob0.evaluate(1.0, tr0)[2], prob1.evaluate(1.0, tr1)[2], rtol=1e-9)
    # at T = 0.5 it adds (T - 1)^2 var(I0) to every C_ii
    d = prob1.evaluate(0.5, tr1)[2] - prob0.evaluate(0.5, tr0)[2]
    assert np.allclose(d, 0.25 * 5e-3 ** 2, rtol=1e-6)


def test_vused_stops_before_fewer_than_k_plus_2_biases(monkeypatch):
    surf = surface_of(diode)
    D, E = data_of("M1", diode, T=0.5)
    calls = []

    def three_left(fits, Vv, current, surface, bounds, dbic_trim):
        calls.append(int(current.sum()))
        out = np.zeros(Vv.shape, bool)
        out[np.nonzero(current)[0][:3]] = True  # would leave 3 biases: M1+M2 needs 4
        return out

    monkeypatch.setattr(me, "_next_vused", three_left)
    fits = me.fit_all(V, D, E, surf, models=("M0", "M1", "M1+M2"))
    assert calls and all(f["n"] >= 4 for f in fits.values())
    assert fits["M1"]["vused_history"] == [fits["M1"]["n"]]


def test_domain_limit_shrink_rule():
    surf = surface_of(diode)
    Vv = np.round(np.arange(-1.0, 1.0001, 0.1), 10)
    cur = np.ones(Vv.shape, bool)
    lim_hit = {"M2": {"bic": 0.0, "ci95": {"dV_V": (0.05, 0.1)}, "limits": {"dV_V": (-0.5, 0.1)}}}
    nxt = me._next_vused(lim_hit, Vv, cur, surf, mdl.BOUNDS, me.DBIC_TRIM)
    assert not nxt[0] and nxt[1:].all()  # dV limited from above -> the most negative bias goes
    lim_lo = {"M2": {"bic": 0.0, "ci95": {"dV_V": (-0.3, -0.2)}, "limits": {"dV_V": (-0.3, 0.5)}}}
    nxt = me._next_vused(lim_lo, Vv, cur, surf, mdl.BOUNDS, me.DBIC_TRIM)
    assert not nxt[-1] and nxt[:-1].all()  # limited from below -> the most positive bias goes
    free = {"M2": {"bic": 0.0, "ci95": {"dV_V": (0.05, 0.08)}, "limits": {"dV_V": (-0.5, 0.1)}},
            "M0": {"bic": 0.5, "ci95": {}, "limits": {}}}
    assert me._next_vused(free, Vv, cur, surf, mdl.BOUNDS, me.DBIC_TRIM).all()
    # a non-competitive model does not trim
    weak = {"M0": {"bic": 0.0, "ci95": {}, "limits": {}}, **{"M2": {**lim_hit["M2"], "bic": 50.0}}}
    assert me._next_vused(weak, Vv, cur, surf, mdl.BOUNDS, me.DBIC_TRIM).all()


def test_apply_excess_terms_exact():
    Vv = np.array([-1.0, -0.5, 0.5, 1.0])
    s = {"V": Vv, "D_nA": np.array([-0.4, -0.2, 0.3, 0.9]), "S_nA": np.array([-0.5, -0.3, 0.6, 1.5]),
         "D_err_nA": np.full(4, 0.01), "S_err_nA": np.full(4, 0.02), "dI_err_nA": np.full(4, 0.015),
         "cov_DS_nA2": np.full(4, 1e-4)}
    off = 0.1
    ex = {"pos": 0.1, "neg": 0.05, "g_pos": 0.2, "g_neg": 0.03}
    o = me.apply_excess(s, ex, off)
    f = np.array([0.05, 0.05, 0.1, 0.1])
    g = np.array([0.03, 0.03, 0.2, 0.2])
    Dc, Sc = s["D_nA"] - off, s["S_nA"] - off
    assert np.allclose(o["D_err_nA"] ** 2, 0.01 ** 2 + (f * Dc) ** 2 + (g * Sc) ** 2)
    assert np.allclose(o["S_err_nA"] ** 2, 0.02 ** 2 + (f * Sc) ** 2)
    assert np.allclose(o["dI_err_nA"] ** 2, 0.015 ** 2 + (f * (Dc - Sc)) ** 2 + (g * Sc) ** 2)
    assert np.allclose(o["cov_DS_nA2"], 1e-4 + f * f * Dc * Sc)


def test_repeat_excess_frac_recovers_core_only_noise():
    rng = np.random.default_rng(12)
    Sv = diode(V)

    def scan(core_sd):
        e = 1e-4
        S = Sv + e * rng.standard_normal(len(V))
        D = 0.5 * Sv + core_sd * np.abs(Sv) * rng.standard_normal(len(V)) + e * rng.standard_normal(len(V))
        return {"V": V, "D_nA": D, "S_nA": S, "D_err_nA": np.full(len(V), e), "S_err_nA": np.full(len(V), e),
                "dI_err_nA": np.full(len(V), e)}

    g = [me.repeat_excess_frac(scan(0.06), scan(0.06), 0.0)["g_pos"] for _ in range(5)]
    g0 = [me.repeat_excess_frac(scan(0.0), scan(0.0), 0.0)["g_pos"] for _ in range(5)]
    # f is estimated from D and S together, so it absorbs part of a core-only scatter; g takes the rest
    assert 0.03 < np.mean(g) < 0.08
    assert np.mean(g0) < 0.01


def _fake_ext(dataset):
    rows = []
    acq = 0
    for v in V:
        for rep in (0, 1):
            for ch in ("trace", "retrace"):
                S = float(diode(v)) - 0.02
                rows.append({"key": me.PRIMARY_KEY, "channel": ch, "repeat": rep, "bias_V": float(v),
                             "acq_index": acq, "file": f"f{acq}", "centre_status": "fitted",
                             "I_nA": 0.5 * (S + 0.02) - 0.02, "I_err_nA": 1e-3 + 0.01 * abs(S),
                             "I_surface_nA": S, "I_surface_err_nA": 1e-3 + 0.01 * abs(S),
                             "dI_nA": 0.0, "dI_err_nA": 1e-3 + 0.01 * abs(S), "n_px": 100, "n_rows": 20,
                             "clipped_frac": 0.0, "cover_frac": 1.0, "surface_kind": "same_rows", "valid": True,
                             "reason": ""})
            acq += 1
    return {"dataset": dataset, "defect": "A", "rows": rows,
            "variants": [{"variant": "rule", "scale": 1.0, "r_core_nm": 3.0, "surface": "same_rows",
                          "key": me.PRIMARY_KEY}]}


def test_d2_acq01_exclusion_takes_effect(monkeypatch):
    assert me.ANOMALOUS_ACQ.get(2) == (0, 1)
    ext = _fake_ext(2)  # acq 0 and 1 are the -2.0 V scans (repeat 0 and 1)
    s = me.real_series(ext, me.PRIMARY_KEY, "trace", 0, me.ANOMALOUS_ACQ[2])
    assert s["V"].min() == pytest.approx(-1.9)
    assert me.real_series(ext, me.PRIMARY_KEY, "trace", 0)["V"].min() == pytest.approx(-2.0)
    monkeypatch.setattr(me, "_ext", lambda *a, **k: ext)

    def n_outside(rows, wrows):
        # the "neg_outside" window fit uses every usable bias with V <= -0.8 V (no V_used rule)
        return {r["n"] for r in wrows if r["scope"] == "neg_outside"}

    rows, wrows = me._fit_real_job((2, "A", me.PRIMARY_KEY, "trace", 0, "all", 10, 0, False))
    assert n_outside(rows, wrows) == {12} and all(r["includes_d2_acq01"] == "no" for r in rows)
    rows, wrows = me._fit_real_job((2, "A", me.PRIMARY_KEY, "trace", 0, "all", 10, 0, True))
    assert n_outside(rows, wrows) == {13} and all(r["includes_d2_acq01"] == "yes" for r in rows)
    rows, wrows = me._fit_real_job((1, "A", me.PRIMARY_KEY, "trace", 0, "all", 10, 0, False))
    assert n_outside(rows, wrows) == {13} and all(r["includes_d2_acq01"] == "n/a" for r in rows)


def test_real_offset_subtracts_combined_minus_adopted(tmp_path):
    p = tmp_path / "offsets.csv"
    p.write_text("dataset,method,I_offset_nA,I_offset_err_nA,n_scans,note\n"
                 "1,combined,-0.02,0.002,2,x\n1,adopted,-0.015,0.001,0,x\n")
    I0, e = me.real_offset_nA(1, path=p)
    assert I0 == pytest.approx(-0.005) and e == pytest.approx(0.002)
    assert me.fit_offset_nA(1, path=p) == (pytest.approx(-0.02), pytest.approx(0.002))


def test_compare_marks_domain_pinned_pairs(tmp_path):
    fields = me.FIT_FIELDS
    base = {k: "" for k in fields}
    rows = {}
    for d in (1, 2):
        rr = []
        for model, T, dV, lo, hi, ab in (("M1", 1.0, 0.0, "", "", ""), ("M1+M2", 1.0, 0.0, "0", "0", "dV_V(domain)")):
            r = dict(base, dataset=d, defect="A", channel="trace", repeat=0, branch="full", model=model, T=T,
                     T_lo=0.99 if d == 1 else 1.05, T_hi=1.01 if d == 1 else 1.07, dV_V=dV, dV_lo_V=lo, dV_hi_V=hi,
                     alpha=1, at_bound=ab, radius_variant="rule", surface_kind="same_rows", centres="all",
                     includes_d2_acq01="n/a", series_selected="M1", status="ok", dbic=0)
            rr.append(r)
        me._write_csv(tmp_path / f"dataset{d}_A_fits.csv", rr, fields)
    out = me.compare_datasets(tmp_path, defects=("A",))
    by = {(r["model"], r["param"]): r["overlap_95"] for r in out}
    assert by[("M1", "T")] == "no"
    assert by[("M1+M2", "T")] == "pinned" and by[("M1+M2", "dV_V")] == "pinned"
