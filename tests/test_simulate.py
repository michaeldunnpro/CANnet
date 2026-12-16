"""Synthetic sweeps: truth recovery, reproducibility, clipping, missing repeat, drift timing, nulls."""
from dataclasses import replace

import numpy as np
import pytest

from defect_iv import io, models as mdl
from defect_iv import simulate as sm

N = 48  # pixels per side: fast tests, physical size stays 86 nm
STILL = sm.DriftSpec(0.0, 0.0, 0.0, 0.0, 0.0)
QUIET = replace(sm.NoiseSpec(), scale=0.0)


def _pix(cfg, x_nm, y_nm):
    """(row, col) of the pixel whose centre is (x, y)."""
    dx = cfg.size_nm / cfg.n_px
    return int(round(y_nm / dx - 0.5)), int(round(x_nm / dx - 0.5))


def _centred(cfg, i):
    """Coordinate (nm) of pixel centre i."""
    return (i + 0.5) * cfg.size_nm / cfg.n_px


def small_cfg(**kw):
    c = sm.SimConfig(n_px=N, case="t")
    x, y = _centred(c, 31), _centred(c, 30)
    base = dict(defects=(sm.DefectSpec(x, y, 4.0, "M1", T=0.4),), drift=STILL, noise=QUIET)
    base.update(kw)
    return replace(c, **base)


@pytest.fixture(scope="module")
def sweep():
    return sm.make_sweep(small_cfg(noise=sm.NoiseSpec(), drift=sm.DriftSpec()), seed=3)


def test_returns_scans_with_contract_layout(sweep):
    scans = sweep.scans
    assert len(scans) == 82 and all(isinstance(s, io.Scan) for s in scans)
    s = scans[0]
    assert s.dataset >= 100 and s.file == "SIM_t_0" and s.note == ""
    assert set(s.current_nA) == {"trace", "retrace"}
    for ch in ("trace", "retrace"):
        a = s.current_nA[ch]
        assert a.shape == (N, N) and a.dtype == np.float64
    assert s.fast_size_nm == s.slow_size_nm == 86.0 and s.dx_nm == pytest.approx(86.0 / N)
    assert [x.acq_index for x in scans] == list(range(82))
    # down scan then up scan per bias, +2 -> -2 V, as in Dataset 1
    assert [(x.step_index, x.repeat, x.scan_down) for x in scans[:4]] == [(0, 0, True), (0, 1, False),
                                                                        (1, 0, True), (1, 1, False)]
    assert scans[0].bias_V == 2.0 and scans[-1].bias_V == -2.0 and all(x.has_repeat for x in scans)
    assert all(b.saved_at > a.saved_at for a, b in zip(scans, scans[1:]))
    # positive bias -> positive current; raw current keeps the offset at 0 V
    assert np.median(scans[0].current_nA["trace"]) > 1.0
    zero = [x for x in scans if x.bias_V == 0.0][0]
    expect = sweep.truth.offset_nA + float(sweep.truth.S(0.0))  # raw frame: S(0) ~ -0.021 nA
    assert np.median(zero.current_nA["trace"]) == pytest.approx(expect, abs=0.002)
    assert expect == pytest.approx(-0.0207, abs=0.002)


def test_up_sweep_direction():
    sw = sm.make_sweep(small_cfg(direction="up", n_px=16), 0)
    assert sw.scans[0].bias_V == -2.0 and sw.scans[-1].bias_V == 2.0
    assert sw.scans[0].scan_down and not sw.scans[1].scan_down


@pytest.mark.parametrize("model", mdl.MODELS)
def test_noise_free_recovers_S_far_away_and_D_at_centre(model):
    cfg0 = small_cfg()
    x, y = cfg0.defects[0].x_nm, cfg0.defects[0].y_nm
    d = sm.DefectSpec(x, y, 4.0, model, T=0.4, dV_V=0.3, alpha=0.7)
    sw = sm.make_sweep(replace(cfg0, defects=(d,)), seed=1)
    tr = sw.truth
    rc = _pix(cfg0, x, y)
    for s in sw.scans[::7]:
        V = np.array(s.bias_V)
        for ch in ("trace", "retrace"):
            img = s.current_nA[ch] - tr.offset_nA
            assert img[2, 2] == pytest.approx(float(tr.S(V)), rel=1e-9, abs=1e-12)
            assert img[rc] == pytest.approx(float(tr.D(V, 0)), rel=1e-9, abs=1e-12)
            assert img[rc] == pytest.approx(float(mdl.predict(model, tr.surface, V, T=0.4, dV_V=0.3, alpha=0.7)),
                                            rel=1e-9, abs=1e-12)


def test_radial_profile_matches_contract():
    cfg = small_cfg()
    d = cfg.defects[0]
    sw = sm.make_sweep(cfg, 0)
    s = [x for x in sw.scans if x.bias_V == 1.0][0]
    X, Y = s.coords_nm()
    r = np.hypot(X - d.x_nm, Y - d.y_nm)
    expect = mdl.predict_radial("M1", sw.truth.surface, 1.0, r, d.sigma_nm, T=d.T)
    # the defect is rendered out to 6 sigma: the truncation error is < 1e-7 nA
    assert np.allclose(s.current_nA["trace"] - sw.truth.offset_nA, expect, rtol=0, atol=1e-7)


def test_seed_reproducibility():
    cfg = small_cfg(noise=sm.NoiseSpec(), drift=sm.DriftSpec(), n_px=24)
    a, b, c = sm.make_sweep(cfg, 5), sm.make_sweep(cfg, 5), sm.make_sweep(cfg, 6)
    for x, y, z in zip(a.scans, b.scans, c.scans):
        assert np.array_equal(x.current_nA["trace"], y.current_nA["trace"])
        assert np.array_equal(x.current_nA["retrace"], y.current_nA["retrace"])
    assert np.array_equal(a.truth.centre_nm, b.truth.centre_nm)
    assert not np.array_equal(a.scans[3].current_nA["trace"], c.scans[3].current_nA["trace"])
    assert not np.array_equal(a.truth.centre_nm, c.truth.centre_nm)  # random-walk drift differs


def test_clipping_when_rail_lowered():
    cfg = small_cfg(noise=sm.NoiseSpec(), clip_nA=5.0, n_px=32)
    sw = sm.make_sweep(cfg, 0)
    tol = io.CLIP_TOL_NA
    for i, s in enumerate(sw.scans):
        for j, ch in enumerate(("trace", "retrace")):
            a = s.current_nA[ch]
            assert np.abs(a).max() <= 5.0 + 1e-12
            mask = np.abs(a) >= 5.0 - tol
            assert sw.truth.clipped_frac[i, j] == pytest.approx(mask.mean())
    V = sw.truth.bias_V
    assert sw.truth.clipped_frac[V >= 1.9].min() > 0.05  # S(+2) ~ 6.3 nA is above a 5 nA rail
    assert sw.truth.clipped_frac[V <= 1.0].max() == 0.0
    # the default rail is io.CLIP_NA and the default sweep never reaches it (as in the real data)
    assert sm.SimConfig().clip_nA == io.CLIP_NA
    assert sm.make_sweep(small_cfg(noise=sm.NoiseSpec(), n_px=16), 0).truth.clipped_frac.max() == 0.0


@pytest.mark.parametrize("direction", ["down", "up"])
def test_missing_repeat_only_on_first_step(direction):
    sw = sm.make_sweep(small_cfg(drop_first_scan=True, direction=direction, n_px=16), 0)
    s = sw.scans
    assert len(s) == 81
    single = [x for x in s if not x.has_repeat]
    assert len(single) == 1 and single[0] is s[0] and s[0].step_index == 0
    assert s[0].repeat == 1 and not s[0].scan_down and s[0].file == "SIM_t_1"
    assert s[0].bias_V == (2.0 if direction == "down" else -2.0)


def test_true_centres_follow_drift_law_in_acquisition_time():
    drift = sm.DriftSpec(vx_nm_s=-0.004, vy_nm_s=0.002, ax_nm_s2=1e-6, ay_nm_s2=-5e-7, rw_nm_sqrt_s=0.0)
    cfg = small_cfg(drift=drift)
    sw = sm.make_sweep(cfg, 0)
    tr, d = sw.truth, cfg.defects[0]
    t = tr.centre_t_s[:, 0]
    assert np.all(np.diff(t) > 0)  # acquisition order, not bias order
    x = d.x_nm + drift.vx_nm_s * t + drift.ax_nm_s2 * t ** 2
    y = d.y_nm + drift.vy_nm_s * t + drift.ay_nm_s2 * t ** 2
    assert np.allclose(tr.centre_nm[:, 0, 0], x) and np.allclose(tr.centre_nm[:, 0, 1], y)
    # row timing: the stored time is the scan start plus the row time of the centre row
    n, rate, dy = cfg.n_px, cfg.line_rate_Hz, cfg.size_nm / cfg.n_px
    for i, s in enumerate(sw.scans):
        row = tr.centre_row[i, 0]
        assert row == pytest.approx(tr.centre_nm[i, 0, 1] / dy - 0.5)
        assert t[i] - tr.t_start_s[i] == pytest.approx(float(s.row_time_s(row)))
    # a down scan and the following up scan: the gap differs from one scan period by the row timing
    period = cfg.duration_s + cfg.gap_s
    row0 = tr.centre_row[0, 0]
    expect = period + (row0 + 0.5) / rate - (n - 1 - row0 + 0.5) / rate
    assert t[1] - t[0] == pytest.approx(expect, abs=0.01)
    # saved_at is the end of the scan, rounded to 1 s like the real Date/Time
    assert abs((sw.scans[5].start_time - cfg.t0).total_seconds() - tr.t_start_s[5]) <= 0.5 + 1e-9


def test_drift_shears_down_and_up_scans_oppositely():
    """Within a scan the defect moves as rows are acquired: the shear flips with scan direction."""
    drift = sm.DriftSpec(vx_nm_s=0.25, vy_nm_s=0.0, ax_nm_s2=0.0, ay_nm_s2=0.0, rw_nm_sqrt_s=0.0)
    cfg = small_cfg(drift=drift, defects=(sm.DefectSpec(30.0, 43.0, 4.0, "M1", T=0.2),))
    sw = sm.make_sweep(cfg, 0)
    dx = cfg.size_nm / cfg.n_px
    slopes = []
    for s in sw.scans[:2]:  # +2 V down scan, then up scan
        img = sw.truth.S(s.bias_V) + sw.truth.offset_nA - s.current_nA["trace"]  # contrast > 0
        X, Y = s.coords_nm()
        rows = [r for r in range(cfg.n_px) if img[r].max() > 0.3 * img.max()]
        xc = [np.sum(img[r] * X[r]) / np.sum(img[r]) for r in rows]
        slopes.append(np.polyfit(Y[rows, 0], xc, 1)[0])
        # the centroid of the contrast is the true centre at the centre row
        w = np.clip(img, 0, None)
        assert np.sum(w * X) / w.sum() == pytest.approx(sw.truth.centre_nm[s.acq_index, 0, 0], abs=0.5 * dx)
    expect = drift.vx_nm_s / (cfg.line_rate_Hz * dx)  # nm of x per nm of y
    assert slopes[0] == pytest.approx(-expect, rel=0.15)  # down scan: top rows first
    assert slopes[1] == pytest.approx(+expect, rel=0.15)


def test_null_cases_have_no_in_gap_and_models_are_balanced():
    null = [sm.case_config(i, 7, "null")[0] for i in range(24)]
    assert all(d.in_gap is None for c in null for d in c.defects)
    ingap = [sm.case_config(i, 7, "ingap")[0] for i in range(12)]
    assert all(sum(d.in_gap is not None for d in c.defects) == 1 for c in ingap)
    mixed = [sm.case_config(i, 7, "mixed")[0] for i in range(40)]
    n_on = sum(any(d.in_gap is not None for d in c.defects) for c in mixed)
    assert 8 < n_on < 32
    for b in range(4):  # block-balanced true models for defect A
        assert sorted(null[6 * b + k].defects[0].model for k in range(6)) == sorted(mdl.MODELS)
    # a case does not depend on how many cases are drawn
    assert sm.case_config(5, 7, "null")[0].defects == null[5].defects
    # rendered null case: truth agrees
    sw = sm.make_cases(1, 7, "null", ranges=sm.CaseRanges(n_px=16))[0]
    assert not sw.truth.has_in_gap and sw.truth.kind == "null"
    assert all(np.all(sw.truth.in_gap_dI(sw.truth.bias_V, k) == 0) for k in range(len(sw.truth.defects)))


def test_case_parameters_in_range():
    R = sm.CaseRanges()
    for i in range(36):
        c = sm.case_config(i, 1, "mixed")[0]
        assert len(c.defects) == 2
        for d in c.defects:
            if mdl.uses(d.model, "T"):
                assert R.T_range[0] <= d.T <= R.T_range[1] and not (R.T_exclude[0] < d.T < R.T_exclude[1])
            else:
                assert d.T == 1.0
            if mdl.uses(d.model, "dV_V"):
                assert R.dV_abs_range[0] <= abs(d.dV_V) <= R.dV_abs_range[1]
            else:
                assert d.dV_V == 0.0
            if mdl.uses(d.model, "alpha"):
                assert R.alpha_range[0] <= d.alpha <= R.alpha_range[1]
                assert not (R.alpha_exclude[0] < d.alpha < R.alpha_exclude[1])
            else:
                assert d.alpha == 1.0
            assert R.edge_margin_nm_86 <= d.x_nm <= 86 - R.edge_margin_nm_86
            lo, hi = mdl.BOUNDS["T"]
            assert lo < d.T <= hi
        a, b = c.defects
        assert np.hypot(a.x_nm - b.x_nm, a.y_nm - b.y_nm) >= R.min_sep_nm
    small = sm.case_config(0, 1, "null", ranges=sm.CaseRanges(size_nm=10.0))[0]
    assert small.size_nm == 10.0 and len(small.defects) == 1


def test_in_gap_feature_adds_current_in_window():
    cfg0 = small_cfg()
    x, y = cfg0.defects[0].x_nm, cfg0.defects[0].y_nm
    ig = sm.InGapSpec(centre_V=-0.3, fwhm_V=0.3, amp_nA=0.01, sign="enhance")
    d = sm.DefectSpec(x, y, 4.0, "M1", T=0.5, in_gap=ig)
    sw = sm.make_sweep(replace(cfg0, defects=(d,)), 0)
    rc = _pix(cfg0, x, y)
    tr = sw.truth
    for s in sw.scans:
        V = s.bias_V
        extra = s.current_nA["trace"][rc] - tr.offset_nA - float(tr.D_mech(V, 0))
        assert extra == pytest.approx(float(ig.dI_core(V)), abs=1e-12)
    assert ig.dI_core(-0.3) == pytest.approx(-0.01)  # enhances |I| at negative bias
    assert ig.dI_core(-1.0) == pytest.approx(0.0, abs=1e-6)
    assert sm.InGapSpec(centre_V=0.5, sign="reduce", amp_nA=1.0).dI_core(0.5) == pytest.approx(-1.0)


def test_ring_only_at_chosen_biases():
    cfg0 = small_cfg()
    x, y = cfg0.defects[0].x_nm, cfg0.defects[0].y_nm
    ring = sm.RingSpec(radius_nm=8.0, width_nm=1.5, amp_frac=0.5, biases_V=(-2.0,))
    d = sm.DefectSpec(x, y, 3.0, "M0", ring=ring)
    sw = sm.make_sweep(replace(cfg0, defects=(d,)), 0)
    for s in sw.scans:
        c = s.current_nA["trace"] - sw.truth.offset_nA - float(sw.truth.S(s.bias_V))
        if s.bias_V == -2.0:
            assert c.max() == pytest.approx(0.5 * abs(float(sw.truth.S(-2.0))), rel=0.2)
        else:
            assert np.abs(c).max() < 1e-12


def test_noise_levels_follow_model():
    """Surface pixel noise and row streak std match a + b|I| on both branches (within ~25 %)."""
    cfg = small_cfg(noise=replace(sm.NoiseSpec(), burst_rate=0.0, row_scan_jitter=0.0), n_px=128,
                    defects=())
    sw = sm.make_sweep(cfg, 2)
    nz = cfg.noise
    for V in (1.5, -1.0):
        s = [x for x in sw.scans if x.bias_V == V]
        img = np.concatenate([x.current_nA["trace"] for x in s])
        I = float(sw.truth.S(V))
        px_exp, row_exp = sm.noise_sigma(nz, V, I)
        rm = img.mean(axis=1)
        res = img - np.median(img, axis=1, keepdims=True)
        px = 1.4826 * np.median(np.abs(res))
        assert px == pytest.approx(px_exp, rel=0.25)
        assert rm.std() == pytest.approx(np.hypot(row_exp, px_exp * (0.45 if V > 0 else 0.05)), rel=0.35)


def test_default_surface_matches_step0():
    S = sm.default_surface_iv()  # contract frame: adopted offset 0, raw current
    anchors = {2.0: 5.9, 1.5: 3.4, 1.0: 0.74, 0.0: -0.0207, -0.3: -0.035, -0.5: -0.047, -1.0: -0.051,
               -1.5: -0.052, -2.0: -0.060}  # raw frame medians from Step 0
    for v, raw in anchors.items():
        assert float(S(v)) == pytest.approx(raw, rel=0.15, abs=0.003), v
    assert np.all(S(np.linspace(-2, 0.2, 23)) < 0)  # signed: negative up to ~+0.35 V when uncorrected
    assert S(2.5) > S(2.0) > 0 and S(-2.5) < S(-2.0) < 0  # extrapolation keeps |I| growing
    # zero-bias-corrected variant: same curve shifted, S(0) = 0, plateau ~ -0.03 nA
    Sc = sm.default_surface_iv(sm.MEASURED_ZERO_BIAS_NA)
    v = np.linspace(-2, 2, 41)
    # smoothing is done in asinh space, so the two frames differ by < 0.002 nA (inside the point errors)
    assert np.allclose(Sc(v), S(v) - sm.MEASURED_ZERO_BIAS_NA, rtol=0.01, atol=2e-3)
    assert abs(float(Sc(0.0))) < 0.002 and float(Sc(-1.0)) == pytest.approx(-0.0305, abs=0.003)
    assert np.all(Sc(np.linspace(-2, -0.2, 19)) < 0)


def test_surface_iv_from_table_and_fallback(tmp_path):
    truth = sm.default_surface_iv()
    rows = []
    for v in np.round(np.arange(-2, 2.0001, 0.1), 3):
        for ch in ("trace", "retrace"):
            I = float(truth(v))
            rows.append({"bias_V": f"{v:.6g}", "channel": ch, "I_surface_nA": f"{I:.6g}",
                         "I_surface_err_tot_nA": f"{0.0005 + 0.02 * abs(I):.6g}", "surface_valid": "True"})
    rows.append({"bias_V": "0.05", "I_surface_nA": "99", "I_surface_err_tot_nA": "0.001", "surface_valid": "False"})
    S = sm.surface_iv_from_table(rows)
    v = np.linspace(-2, 2, 81)
    assert np.allclose(S(v), truth(v), rtol=0.15, atol=0.002)
    assert S.v_range == (-2.0, 2.0)
    # non-monotonic tables stay non-monotonic
    bump = [{"bias_V": str(x), "I_surface_nA": str(-0.03 - 0.02 * np.exp(-((x + 1) / 0.2) ** 2))}
            for x in np.round(np.arange(-2, 0.01, 0.1), 2)]
    Sb = sm.surface_iv_from_table(bump)
    assert Sb(-1.0) < Sb(-1.6) and Sb(-1.0) < Sb(-0.4)
    # file path and missing-file fallback
    import csv
    p = tmp_path / "dataset1_surface.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows[:-1])
    assert np.allclose(sm.load_surface_iv(1, p)(v), S(v))
    with pytest.warns(UserWarning):
        Sd = sm.load_surface_iv(1, tmp_path / "missing.csv")
    assert np.allclose(Sd(v), truth(v))


def test_noise_model_loader(tmp_path):
    assert sm.load_noise_model(1, tmp_path / "none.csv") == sm.NoiseSpec()
    p = tmp_path / "noise_model.csv"
    p.write_text("dataset,kind,a_nA,b_frac\n1,px,0.004,0.06\n1,row,0.0001,0.03\n2,px_posV,9,9\n"
                 "1,px_posV,0.0066,0.07\n1,px_negV,0.0065,0.001\n1,row_negV,0.00026,0.009\n")
    nz = sm.load_noise_model(1, p)
    assert (nz.px_a_nA, nz.px_b_frac, nz.px_a_neg_nA, nz.px_b_neg_frac) == (0.0066, 0.07, 0.0065, 0.001)
    # no row_posV: the single-fit row is used for V > 0 only
    assert (nz.row_a_nA, nz.row_b_frac, nz.row_a_neg_nA, nz.row_b_neg_frac) == (0.0001, 0.03, 0.00026, 0.009)
    assert sm.noise_sigma(nz, -1.0, 0.03) == pytest.approx((0.0065 + 0.00003, 0.00026 + 0.00027))
    assert sm.noise_sigma(nz, 0.0, 0.0) == pytest.approx((0.0065, 0.00026))  # 0 V uses the V <= 0 branch


def test_real_background_option(tmp_path):
    rng = np.random.default_rng(0)
    for k in range(2):
        np.savez(tmp_path / f"bg{k}.npz", image=rng.standard_normal((40, 40)).astype(np.float32))
    cfg = small_cfg(noise=replace(sm.NoiseSpec(), background_dir=str(tmp_path)), n_px=32)
    sw = sm.make_sweep(cfg, 0)
    assert np.isfinite(sw.scans[0].current_nA["trace"]).all()
    assert sw.scans[0].current_nA["trace"].std() > 0


def test_iter_cases_matches_make_cases():
    R = sm.CaseRanges(n_px=12)
    a = sm.make_cases(2, 4, "mixed", ranges=R)
    b = list(sm.iter_cases(1, 4, "mixed", start=1, ranges=R))
    assert np.array_equal(a[1].scans[10].current_nA["trace"], b[0].scans[10].current_nA["trace"])
    assert a[0].truth.case != a[1].truth.case


def test_null_and_ingap_cases_are_matched_pairs():
    for i in range(6):
        (cn, sn), (ci, si) = sm.case_config(i, 3, "null"), sm.case_config(i, 3, "ingap")
        assert sn == si and cn.drift == ci.drift and cn.direction == ci.direction
        assert [replace(d, in_gap=None) for d in ci.defects] == list(cn.defects)
        cm, _ = sm.case_config(i, 3, "mixed")
        assert [replace(d, in_gap=None) for d in cm.defects] == list(cn.defects)
        if any(d.in_gap for d in cm.defects):
            assert cm.defects == ci.defects
