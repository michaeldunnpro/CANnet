"""Tests for defect_iv.tracking on small synthetic sweeps built here (no simulate.py)."""
import re
from datetime import datetime, timedelta

import numpy as np
import pytest

from conftest import REPO, needs_data
from defect_iv import io, tracking

SIZE_NM = 40.0
NPX = 64
LINE_HZ = 15.625
FRAME_GAP_S = 20.0
N_FRAMES = 34
T0 = datetime(2026, 1, 1, 12, 0, 0)
SIGMA_NM = 6.0 / 2.3548  # blob FWHM 6 nm
TR_OFFSET_NM = 0.3  # built-in trace - retrace x shift
JUMP_FRAME = 12
JUMP_NM = (4.0, 0.0)
N_DARK_END = 3  # last frames: no contrast (tests the interpolated path beyond the last detection)


def true_centre(t_s):
    u = np.atleast_1d(np.asarray(t_s, float)) / (N_FRAMES * FRAME_GAP_S)
    return np.stack([14.0 + 9.0 * u - 3.0 * u ** 2, 24.0 - 6.0 * u + 2.0 * u ** 2], axis=-1)


def _scan(k, bias, t_start, centre, amp, rng, scan_down):
    yy, xx = np.mgrid[:NPX, :NPX]
    d = SIZE_NM / NPX
    X, Y = (xx + 0.5) * d, (yy + 0.5) * d
    cur = {}
    for ch, sgn in (("trace", 0.5), ("retrace", -0.5)):
        cx, cy = centre[0] + sgn * TR_OFFSET_NM, centre[1]
        blob = amp * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * SIGMA_NM ** 2))
        surface = 0.5 * bias
        streaks = 0.004 * rng.standard_normal((NPX, 1))
        cur[ch] = surface + blob + streaks + 0.006 * rng.standard_normal((NPX, NPX))
    dur = NPX / LINE_HZ
    return io.Scan(dataset=101, file=f"SIM_track_{k}", file_number=k, acq_index=k, bias_V=float(bias),
                   bias_note_V=float(bias), step_index=k, repeat=0 if scan_down else 1, has_repeat=False,
                   scan_down=scan_down, saved_at=T0 + timedelta(seconds=round(t_start + dur)),
                   line_rate_Hz=LINE_HZ, fast_size_nm=SIZE_NM, slow_size_nm=SIZE_NM,
                   current_nA=cur, note="")


def make_sweep(seed=0):
    """One defect, drift smooth in time, bias in random (non-monotonic) order.

    Contrast: dark at V > 0, bright at V < 0 (blob_fit's expected sign), none in the last
    N_DARK_END frames; frame JUMP_FRAME is displaced by JUMP_NM from the drift track.
    """
    rng = np.random.default_rng(seed)
    biases = np.round(rng.permutation(np.r_[np.linspace(-1.0, -0.2, 9), np.linspace(0.2, 1.0, 9)]), 1)
    biases = np.resize(biases, N_FRAMES)
    rng.shuffle(biases)
    scans, truth = [], []
    for k in range(N_FRAMES):
        t_start = k * FRAME_GAP_S
        scan_down = k % 2 == 0
        dur = NPX / LINE_HZ
        # true centre at the time its row is acquired (approximately the centre row)
        c = true_centre(t_start + 0.5 * dur)[0]
        shown = c + (np.array(JUMP_NM) if k == JUMP_FRAME else 0.0)
        b = float(biases[k])
        amp = -0.3 * abs(b) if b > 0 else 0.15 * abs(b)
        if k >= N_FRAMES - N_DARK_END:
            amp = 0.0
        scans.append(_scan(k, b, t_start, shown, amp, rng, scan_down))
        truth.append(c)
    return scans, np.array(truth)


@pytest.fixture(scope="module")
def sweep():
    scans, truth = make_sweep(0)
    rows, info = tracking._track(scans, cache=False, n_boot=100, seed=0)
    return scans, truth, rows, info


def test_bias_is_not_monotonic_in_time(sweep):
    scans = sweep[0]
    b = np.array([s.bias_V for s in scans])
    assert np.any(np.diff(b) > 0) and np.any(np.diff(b) < 0)


def test_drift_model_recovers_truth_in_time_not_in_bias(sweep):
    scans, truth, rows, info = sweep
    assert set(info["labels"]) == {"A"}
    t = np.array([r["t_s"] for r in rows])
    true_at_t = true_centre(t)
    drift = np.array([[r["x_drift_nm"], r["y_drift_nm"]] for r in rows])
    rms_time = np.sqrt(np.mean(np.sum((drift - true_at_t) ** 2, axis=1)))
    assert rms_time < 0.3, rms_time
    # the same centres, but with the drift modelled against bias order instead of time
    fitted = np.array([r["status"] == "fitted" for r in rows])
    xy = np.array([[r["x_fit_nm"], r["y_fit_nm"]] for r in rows])
    err = np.array([[r["x_fit_err_nm"], r["y_fit_err_nm"]] for r in rows])
    bias = np.array([s.bias_V for s in scans])
    mb = tracking.fit_drift(bias, xy, err, fitted, n_boot=0)
    rms_bias = np.sqrt(np.mean(np.sum((mb.curve(bias) - true_at_t) ** 2, axis=1)))
    assert rms_bias > 1.0, rms_bias
    assert rms_bias > 5 * rms_time


def test_t_s_uses_row_timing(sweep):
    scans, truth, rows, info = sweep
    for s, r in zip(scans, rows):
        t0 = (s.start_time - scans[0].start_time).total_seconds()
        row = r["y_nm"] / s.dy_nm - 0.5
        assert r["t_s"] == pytest.approx(t0 + s.row_time_s(row), abs=1e-3)


def test_interpolated_centres_come_from_the_drift_model(sweep):
    scans, truth, rows, info = sweep
    blob_rows = tracking.blob_fit_rows(scans, cache=False)
    end = range(N_FRAMES - N_DARK_END, N_FRAMES)
    for k in end:
        r = rows[k]
        assert r["status"] == "interpolated", (k, r["status"], r["reason"])
        assert r["reason"].startswith("no_contrast")
        assert r["x_nm"] == pytest.approx(r["x_drift_nm"]) and r["y_nm"] == pytest.approx(r["y_drift_nm"])
        assert np.isfinite(r["x_err_nm"]) and r["x_err_nm"] > 0
        true_k = true_centre(r["t_s"])[0]
        ours = np.hypot(r["x_nm"] - true_k[0], r["y_nm"] - true_k[1])
        # blob_fit holds the last detected position constant beyond the last detection
        seed = [b for b in blob_rows if b["index"] == k and b["model"] == "gauss"][0]
        flat = np.hypot(seed["x_seed"] - true_k[0], seed["y_seed"] - true_k[1])
        assert ours < 0.6, ours
        assert ours < flat, (ours, flat)


def test_jump_is_rejected(sweep):
    scans, truth, rows, info = sweep
    r = rows[JUMP_FRAME]
    assert r["status"] == "rejected" and r["reason"].startswith("jump")
    assert r["x_fit_nm"] - truth[JUMP_FRAME][0] == pytest.approx(JUMP_NM[0], abs=0.5)
    assert abs(r["x_nm"] - truth[JUMP_FRAME][0]) < 0.5  # centre used = drift prediction
    others = [q for i, q in enumerate(rows) if i != JUMP_FRAME and i < N_FRAMES - N_DARK_END]
    assert sum(q["status"] == "fitted" for q in others) >= len(others) - 1


def test_trace_retrace_offset_and_combination(sweep):
    scans, truth, rows, info = sweep
    F = info["final"]["A"]
    assert F["off"][0] == pytest.approx(TR_OFFSET_NM, abs=0.08)
    trx = np.array([r["trace_minus_retrace_x_nm"] for r in rows if r["status"] == "fitted"])
    assert np.nanmedian(trx) == pytest.approx(TR_OFFSET_NM, abs=0.08)
    fitted = [r for r in rows if r["status"] == "fitted"]
    res = np.array([r["x_nm"] - true_centre(r["t_s"])[0, 0] for r in fitted])
    assert abs(np.mean(res)) < 0.05  # combined centre = channel mean, unbiased


def test_combine_unit():
    recs = {"trace": {"x": 1.0, "y": 2.0, "xe": 0.1, "ye": 0.2},
            "retrace": {"x": 2.0, "y": 4.0, "xe": 0.2, "ye": 0.2}}
    both = {"trace": True, "retrace": True}
    x, y, xe, ye, n = tracking._combine(recs, both, ["trace", "retrace"], np.ones(2), np.zeros(2), np.zeros(2))
    assert n == 2
    assert x == pytest.approx((1 / 0.01 * 1 + 1 / 0.04 * 2) / (1 / 0.01 + 1 / 0.04))
    assert y == pytest.approx(3.0)
    assert xe == pytest.approx(1 / np.sqrt(1 / 0.01 + 1 / 0.04))
    # inflation factor and jitter
    x2, y2, xe2, ye2, _ = tracking._combine(recs, both, ["trace", "retrace"], np.array([2.0, 1.0]),
                                            np.array([0.3, 0.0]), np.zeros(2))
    assert x2 == pytest.approx(x)  # common factor does not change the weights
    assert xe2 == pytest.approx(np.hypot(2 * xe, 0.3))
    # one channel: shifted by half the systematic offset towards the channel mean
    one = {"trace": True, "retrace": False}
    x3, *_ = tracking._combine(recs, one, ["trace", "retrace"], np.ones(2), np.zeros(2), np.array([0.4, 0.0]))
    assert x3 == pytest.approx(1.0 - 0.2)


def test_estimate_inflation_recovers_f_and_jitter():
    rng = np.random.default_rng(0)
    sig = rng.uniform(0.05, 0.6, 4000)
    r = rng.normal(0, np.sqrt((2.0 * sig) ** 2 + 0.2 ** 2))
    f, j = tracking.estimate_inflation(r, sig)
    assert f == pytest.approx(2.0, rel=0.1)
    assert j == pytest.approx(0.2, abs=0.05)


def test_fit_drift_order_chosen_by_cv():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 1000, 60))
    truth = np.c_[3 + 0.004 * t, 10 - 2e-6 * (t - 500) ** 2]
    xy = truth + rng.normal(0, 0.05, truth.shape)
    m = tracking.fit_drift(t, xy, np.full(60, 0.05), np.ones(60, bool), n_boot=50)
    assert m.orders[0] == 1 and m.orders[1] == 2
    p, e = m.predict(t)
    assert np.sqrt(np.mean((p - truth) ** 2)) < 0.03
    assert np.all(e > 0)


def _contract_columns():
    text = (REPO / "docs" / "contract.md").read_text(encoding="utf-8")
    m = re.search(r"### Tracking: `results/tracking/dataset\{N\}_centres.csv`.*?```\n(.*?)```", text, re.S)
    return [c.strip() for c in m.group(1).replace("\n", " ").split(",") if c.strip()]


def test_output_columns_match_contract(sweep, tmp_path):
    scans, truth, rows, info = sweep
    assert tracking.CENTRE_COLS == _contract_columns()
    out = tracking.track_scans(scans, cache=False, n_boot=20)
    assert all(list(r) == tracking.CENTRE_COLS for r in out)
    path = tmp_path / "dataset101_centres.csv"
    tracking.write_centres(rows, path)
    header = path.read_text().splitlines()[0].split(",")
    assert header == tracking.CENTRE_COLS
    back = tracking.load_centres(101, path)
    assert len(back) == len(rows)
    assert back[0]["status"] in ("fitted", "interpolated", "rejected")
    assert back[3]["x_nm"] == pytest.approx(rows[3]["x_nm"], rel=1e-5)
    assert isinstance(back[0]["acq_index"], int)


@needs_data
@pytest.mark.parametrize("d", [1, 2, 3, 4])
def test_real_centres_table(d):
    path = tracking.OUT_DIR / f"dataset{d}_centres.csv"
    if not path.exists():
        pytest.skip("run python -m defect_iv.tracking first")
    rows = tracking.load_centres(d)
    labels = {"A", "B"} if d in (1, 2) else {"C"}
    assert {r["defect"] for r in rows} == labels
    assert len(rows) == len(labels) * (81 if d == 1 else 82)
    for r in rows:
        assert r["status"] in ("fitted", "interpolated", "rejected")
        assert np.isfinite(r["x_nm"]) and np.isfinite(r["y_nm"]) and np.isfinite(r["t_s"])
        if r["status"] == "fitted":  # feature's own fit everywhere (decision 8 reverted)
            assert r["x_nm"] == r["x_fit_nm"]
            assert "anchored_to_partner" not in r["reason"] and "drift_point" not in r["reason"]
        else:
            assert r["x_nm"] == r["x_drift_nm"]
    if d in (1, 2):
        # the dark-core frames at -2 V are recovered by the free refit
        m2 = [r for r in rows if r["bias_V"] == -2.0 and r["defect"] == "B"]
        assert all(r["status"] == "fitted" and r["reason"].startswith("refit_dark_core") for r in m2)
        # the anchored alternative (decision 8, now a sensitivity) covers D2 A at -2.0..-1.8 V only
        alt = tracking.OUT_DIR / f"dataset{d}_anchored_sensitivity.csv"
        if d == 2:
            arows = tracking.load_centres(d, path=alt)
            assert {(r["defect"], r["bias_V"]) for r in arows} == {("A", -2.0), ("A", -1.9), ("A", -1.8)}
        else:
            assert not alt.exists()


def make_two_defect_sweep(seed=1, n_frames=26, displaced=(0, 1, 2), shift=(-3.0, 0.0), enh=()):
    """Two defects with one rigid drift; defect A's apparent centre is displaced in the first
    frames (as when a fit locks onto part of a ring at the start of a sweep). Frames in ``enh``
    get negative bias and dark contrast (|I| enhanced, the -2 V regime of the real data)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:NPX, :NPX]
    d = SIZE_NM / NPX
    X, Y = (xx + 0.5) * d, (yy + 0.5) * d
    sep = np.array([16.0, -14.0])  # A - B
    biases = np.round(rng.choice(np.r_[np.linspace(-1.0, -0.3, 8), np.linspace(0.3, 1.0, 8)], n_frames), 1)
    scans, truth = [], []
    dur = NPX / LINE_HZ
    for k in range(n_frames):
        t_start = k * FRAME_GAP_S
        c = true_centre(t_start + 0.5 * dur)[0] - np.array([2.0, -2.0])
        cA = c + 0.5 * sep + (np.array(shift) if k in displaced else 0.0)
        cB = c - 0.5 * sep
        b = float(biases[k]) if k not in enh else -abs(float(biases[k]))
        amp = -0.3 * abs(b) if b > 0 else 0.15 * abs(b)
        if k in enh:
            amp = -0.15 * abs(b)
        cur = {}
        for ch in ("trace", "retrace"):
            img = 0.5 * b + 0.004 * rng.standard_normal((NPX, 1)) + 0.006 * rng.standard_normal((NPX, NPX))
            for cc in (cA, cB):
                img = img + amp * np.exp(-((X - cc[0]) ** 2 + (Y - cc[1]) ** 2) / (2 * SIGMA_NM ** 2))
            cur[ch] = img
        scans.append(io.Scan(dataset=102, file=f"SIM_track2_{k}", file_number=k, acq_index=k, bias_V=b,
                             bias_note_V=b, step_index=k, repeat=k % 2, has_repeat=False,
                             scan_down=k % 2 == 0, saved_at=T0 + timedelta(seconds=round(t_start + dur)),
                             line_rate_Hz=LINE_HZ, fast_size_nm=SIZE_NM, slow_size_nm=SIZE_NM,
                             current_nA=cur, note=""))
        truth.append((c + 0.5 * sep, cB))
    refs = {"A": tuple(truth[n_frames // 2][0]), "B": tuple(truth[n_frames // 2][1])}
    return scans, truth, refs


def test_common_drift_rejects_displaced_start_frames():
    scans, truth, refs = make_two_defect_sweep()
    common, info = tracking._track(scans, cache=False, n_boot=60, label_refs=refs, drift_mode="common")
    get = lambda rows, lab, k: [r for r in rows if r["defect"] == lab and r["acq_index"] == k][0]
    for k in (0, 1, 2):
        rc = get(common, "A", k)
        assert rc["status"] == "rejected", (k, rc["status"], rc["reason"])
        assert np.hypot(rc["x_nm"] - truth[k][0][0], rc["y_nm"] - truth[k][0][1]) < 0.6
    assert all(r["status"] == "fitted" for r in common if r["defect"] == "B")
    off = info["final"]["A"]["model"].offsets()  # group 0 = A, group 1 = B
    assert off[1] == pytest.approx([-16.0, 14.0], abs=0.2)


def _anchor_rows(dx_enh):
    """Six normal scans with A = B + (32, 27) and one enhanced-|I| scan where A's own fit is
    off by dx_enh in x."""
    rows = []
    for k in range(7):
        bx, by = 25.0 + 0.1 * k, 28.0 - 0.05 * k
        enh = k == 6
        ax = bx + 32.0 + (dx_enh if enh else 0.02 * (-1) ** k)
        for lab, x, y in (("B", bx, by), ("A", ax, by + 27.0)):
            rows.append({"file": f"f{k}", "defect": lab, "status": "fitted", "reason": "bf_detected",
                         "x_nm": x, "y_nm": y, "x_err_nm": 0.2, "y_err_nm": 0.2,
                         "_enh": enh and lab == "A"})
    return rows


def test_anchor_enhanced_to_partner_replaces_displaced_fit():
    rows = _anchor_rows(-2.7)
    changed = tracking.anchor_enhanced_to_partner(rows, pairs={"A": "B"}, dev_nm=1.5)
    a = next(r for r in rows if r["file"] == "f6" and r["defect"] == "A")
    b = next(r for r in rows if r["file"] == "f6" and r["defect"] == "B")
    assert changed == [a]
    assert a["x_nm"] == pytest.approx(b["x_nm"] + 32.0, abs=0.05)
    assert a["y_nm"] == pytest.approx(b["y_nm"] + 27.0, abs=0.05)
    assert a["reason"].endswith("+anchored_to_partner") and a["status"] == "fitted"
    assert a["x_err_nm"] >= 0.2


def test_anchor_enhanced_to_partner_keeps_consistent_fit_and_normal_frames():
    rows = _anchor_rows(-0.5)  # within tolerance: own fit kept
    before = [dict(r) for r in rows]
    assert tracking.anchor_enhanced_to_partner(rows, pairs={"A": "B"}, dev_nm=1.5) == []
    assert rows == before


ENH = (21, 22, 23, 24, 25)


def test_enhanced_frames_keep_own_fit_and_stay_out_of_drift_fit():
    """Decision 4 (8 and the drift-point half of 11 reverted): enhanced-|I| fits keep their own
    centre, are not jump-rejected and are not drift points, even when both defects agree."""
    scans, truth, refs = make_two_defect_sweep(displaced=(), enh=ENH)
    rows, info = tracking._track(scans, cache=False, n_boot=60, label_refs=refs, drift_mode="common")
    for r in rows:
        if r["acq_index"] in ENH:
            assert r["status"] == "fitted" and r["reason"].endswith("+enhanced_absI"), r["reason"]
            assert r["x_nm"] == r["x_fit_nm"]
    for lab in ("A", "B"):
        assert not info["final"][lab]["rigid"].any()
        used_t = info["final"][lab]["t_use"]
        t_enh = [r["t_s"] for r in rows if r["defect"] == lab and r["acq_index"] in ENH]
        assert not np.any(np.isclose(np.asarray(t_enh)[:, None], used_t[None, :], atol=1e-6))


def test_gap_error_floor_grows_with_gap(sweep):
    """Decision 11 (error half): interpolated drift errors grow with the time gap to the nearest
    drift point; the calibrated rate is positive on a sweep with real drift."""
    scans, truth, rows, info = sweep
    lab = next(iter(info["labels"]))
    assert np.all(info["final"][lab]["gap_k"] > 0)
    model = info["final"][lab]["model"]
    t_use = info["final"][lab]["t_use"]
    for r in rows:
        if r["status"] == "interpolated":
            _, e0 = model.predict(r["t_s"])
            gap = np.min(np.abs(t_use - r["t_s"]))
            assert r["drift_err_nm"] >= np.sqrt(np.mean(e0[0] ** 2)) - 1e-9
            if gap > 60:
                assert r["drift_err_nm"] > np.sqrt(np.mean(e0[0] ** 2))


def test_anchored_sensitivity_on_displaced_enhanced_fit():
    """The anchored alternative (sensitivity): a displaced enhanced fit of A is kept in the main
    rows; anchor_enhanced_to_partner on a copy puts A at B + separation, near the truth."""
    scans, truth, refs = make_two_defect_sweep(displaced=ENH, shift=(-2.7, 0.0), enh=ENH)
    rows, info = tracking._track(scans, cache=False, n_boot=60, label_refs=refs, drift_mode="common")
    alt = {r["acq_index"]: r for r in tracking.anchor_enhanced_to_partner([dict(r) for r in rows])}
    for k in ENH:
        a = [r for r in rows if r["defect"] == "A" and r["acq_index"] == k][0]
        assert a["x_nm"] == a["x_fit_nm"] and "anchored" not in a["reason"]
        assert alt[k]["reason"].endswith("+anchored_to_partner")
        assert np.hypot(alt[k]["x_nm"] - truth[k][0][0], alt[k]["y_nm"] - truth[k][0][1]) < 0.6
