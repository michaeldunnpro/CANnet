"""Tests for defect_iv.radial (Feature 1: radius-vs-bias maps)."""
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from conftest import needs_data, load
from defect_iv import io, radial, simulate

N = 128  # synthetic frames: 128 px over 43 nm keeps the 0.336 nm pixel of the real 86 nm scans
SIZE = 43.0


def make_scan(img, *, bias=1.0, size=SIZE, dataset=200, acq=0, repeat=0, has_repeat=True, step=None, retrace=None):
    return io.Scan(dataset=dataset, file=f"SYN_{acq}", file_number=acq, acq_index=acq, bias_V=bias, bias_note_V=bias,
                   step_index=acq if step is None else step, repeat=repeat, has_repeat=has_repeat,
                   scan_down=repeat == 0, saved_at=datetime(2026, 1, 1), line_rate_Hz=15.625, fast_size_nm=size,
                   slow_size_nm=size, current_nA={"trace": img, "retrace": img.copy() if retrace is None else retrace},
                   note="")


def grid(n=N, size=SIZE):
    x = (np.arange(n) + 0.5) * size / n
    return np.meshgrid(x, x)  # X varies along columns (fast), Y along rows (slow)


def spot(cx, cy, S, factor, sigma=3.0, noise=0.002, seed=0, n=N, size=SIZE):
    """Surface S with a defect whose current is factor * S at the centre (Gaussian profile)."""
    X, Y = grid(n, size)
    g = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma ** 2))
    rng = np.random.default_rng(seed)
    return S + (factor - 1.0) * S * g + noise * rng.standard_normal(X.shape)


EDGES = np.arange(0, 12.01, 0.5)


def prof(scan, centre, **kw):
    kw.setdefault("edges_nm", EDGES)
    kw.setdefault("n_boot", 300)
    return radial.radial_profile(scan, "trace", centre, **kw)


def test_edges():
    wide = make_scan(np.zeros((256, 256)), size=86.0)
    e = radial.radial_edges_nm(wide)
    assert e[0] == 0 and abs(e[-1] - 30.0) < 1e-9 and np.allclose(np.diff(e), 0.5)
    zoom = make_scan(np.zeros((256, 256)), size=10.0)
    ez = radial.radial_edges_nm(zoom)
    assert np.allclose(np.diff(ez), 0.1) and ez[-1] >= np.hypot(10, 10) - 1e-9


def test_sign_dark_at_positive_bias():
    s = make_scan(spot(20, 22, S=1.0, factor=0.5), bias=1.0)
    p = prof(s, (20, 22))
    assert p["valid"][0] and p["dI_nA"][0] < 0 and p["z"][0] < -10
    assert abs(p["I_surface_nA"][0] - 1.0) < 0.01


def test_sign_negative_bias_dark_means_larger_absI():
    dark = make_scan(spot(20, 22, S=-0.05, factor=1.6), bias=-1.0)  # more negative current = dark
    p = prof(dark, (20, 22))
    assert p["dI_nA"][0] < 0 and p["z"][0] < -5
    assert abs(p["I_nA"][0]) > abs(p["I_surface_nA"][0])  # dark at V < 0 = larger |I|
    bright = make_scan(spot(20, 22, S=-0.05, factor=0.4), bias=-1.0)  # reduced transmission
    q = prof(bright, (20, 22))
    assert q["dI_nA"][0] > 0 and abs(q["I_nA"][0]) < abs(q["I_surface_nA"][0])


def test_axis_order_x_is_column():
    s = make_scan(spot(10, 30, S=1.0, factor=0.3), bias=1.0)  # x = 10 nm (column), y = 30 nm (row)
    mask = radial._discs_mask(s, [(10, 30, 8)])
    X, Y = s.coords_nm()
    r, c = np.unravel_index(np.argmin(s.current_nA["trace"]), s.shape)
    assert abs(X[r, c] - 10) < 1 and abs(Y[r, c] - 30) < 1
    right = prof(s, (10, 30), surface_mask=mask)
    swapped = prof(s, (30, 10), surface_mask=radial._discs_mask(s, [(30, 10, 8), (10, 30, 8)]))
    assert right["z"][0] < -20 and abs(swapped["z"][0]) < 4


def test_same_rows_cancels_row_streaks():
    rng = np.random.default_rng(1)
    img = spot(21, 21, S=1.0, factor=1.0, noise=0.002) + 0.05 * rng.standard_normal(N)[:, None]  # no defect
    s = make_scan(img)
    mask = radial._discs_mask(s, [(21, 21, 10)])
    same = prof(s, (21, 21), surface_mask=mask)
    frame = prof(s, (21, 21), surface_mask=mask, surface_kind="frame")
    assert set(same["surface_kind"]) == {"same_rows"} and set(frame["surface_kind"]) == {"frame"}
    k = slice(2, 12)
    assert np.all(np.abs(same["z"][k]) < 5)
    assert np.median(same["dI_err_nA"][k]) < 0.2 * np.median(frame["dI_err_nA"][k])
    assert same["block_rows"] == 16


def test_angular_coverage_mask():
    s = make_scan(spot(20, 20, S=1.0, factor=0.5))
    corner = prof(s, (1.0, 1.0), surface_mask=radial._discs_mask(s, [(1, 1, 13), (20, 20, 10)]))
    assert corner["valid"][0] and corner["cover_frac"][0] == 1.0
    far = corner["r_lo_nm"] >= 2.0
    assert np.all(corner["cover_frac"][far] < 0.5) and not corner["valid"][far].any()
    assert all("cover<0.5" in r for r in corner["reason"][far])
    # an excluded disc (the other defect) removes its pixels and part of the circle; a disc that
    # does not contain the centre blocks < 50 %, so the bin stays valid but is flagged
    ex = prof(s, (20, 20), exclude=[(28, 20, 7.0)])
    k = int(np.searchsorted(ex["r_lo_nm"], 5.0))
    assert 0.5 <= ex["cover_frac"][k] < 0.8 and ex["valid"][k] and "other_defect_masked" in ex["reason"][k]
    X, Y = s.coords_nm()
    assert ex["n_px"][k] < np.sum((np.hypot(X - 20, Y - 20) >= 5.0) & (np.hypot(X - 20, Y - 20) < 5.5))
    assert ex["valid"][0]


def test_clipping_lowered_rail():
    img = spot(20, 20, S=0.5, factor=5.0, noise=0.001)  # peak 2.5 nA
    rail = 1.0
    s = make_scan(np.clip(img, -rail, rail))
    lowered = prof(s, (20, 20), clip_nA=rail)
    assert lowered["clipped_frac"][0] > 0.05 and not lowered["valid"][0] and "clipped>0.05" in lowered["reason"][0]
    assert lowered["valid"][-1]
    default = prof(s, (20, 20))  # the 20 nA rail: nothing clipped
    assert default["valid"][0] and np.nanmax(default["clipped_frac"]) == 0


def ring_scans(n_steps=2):
    """Donut: dark annulus at 3 nm with a weaker dark centre, S = 1 nA, low noise."""
    X, Y = grid()
    scans = []
    for k in range(n_steps):
        for rep in (0, 1):
            r = np.hypot(X - 21, Y - 21)
            img = 1.0 - 0.2 * np.exp(-(r - 3.0) ** 2 / (2 * 0.7 ** 2)) - 0.05 * np.exp(-r ** 2 / 2) \
                + 0.002 * np.random.default_rng(10 * k + rep).standard_normal(X.shape)
            scans.append(make_scan(img, acq=2 * k + rep, step=k, repeat=rep, bias=1.0 - 0.1 * k))
    return scans


def centre_rows(scans, status):
    return [dict(dataset=s.dataset, acq_index=s.acq_index, defect="A", x_nm=21.0, y_nm=21.0, x_err_nm=0.1,
                 y_err_nm=0.1, status=status) for s in scans]


def test_ring_detected_and_interpolated_centre_refused():
    scans = ring_scans(1)
    ok = radial.analyse_defect(scans, centre_rows(scans, "fitted"), "A", n_boot=300, edges_nm=EDGES)
    assert all(r["ring"] == "same_sign" and r["survives_centre_shift"] == "True" for r in ok["rings"])
    assert all(abs(r["ring_r_nm"] - 3.0) <= 0.75 for r in ok["rings"])
    bad = radial.analyse_defect(scans, centre_rows(scans, "interpolated"), "A", n_boot=300, edges_nm=EDGES)
    for r in bad["rings"]:
        assert r["ring"] == "untestable" and r["survives_centre_shift"] == ""
        assert r["reason"].startswith("centre_interpolated")


def test_no_ring_for_plain_gaussian():
    s = make_scan(spot(21, 21, S=1.0, factor=0.3))
    p = prof(s, (21, 21), return_draws=True)
    rt = radial.ring_test(p["r_nm"], p["dI_nA"], p["valid"], p["draws"], floor=p["dI_err_floor_nA"])
    assert rt["ring"] == "none"


def test_missing_repeat_bias():
    img = spot(21, 21, S=1.0, factor=0.5)
    scans = [make_scan(img, acq=0, step=0, repeat=1, has_repeat=False, bias=2.0),
             make_scan(img, acq=1, step=1, repeat=0, bias=1.9), make_scan(img, acq=2, step=1, repeat=1, bias=1.9)]
    rows = radial.profiles_for_scans(scans, centre_rows(scans, "fitted"), "A", n_boot=200, edges_nm=EDGES)
    assert {r["has_repeat"] for r in rows if r["bias_V"] == 2.0} == {False}
    m0 = radial.map_arrays(rows, "trace", 0)
    m1 = radial.map_arrays(rows, "trace", 1)
    j = list(m0["bias_V"]).index(2.0)
    assert m0["missing"][j] and np.all(np.isnan(m0["dI"][:, j]))
    assert not m1["missing"][j] and np.isfinite(m1["dI"][0, j])


def test_half_contrast_gaussian():
    sigma = 3.6
    r = np.arange(0.25, 20, 0.5)
    d = -0.3 * np.exp(-r ** 2 / (2 * sigma ** 2))
    rh, err = radial.half_contrast_radius(r, d, np.full_like(r, 1e-4))
    assert abs(rh - sigma * np.sqrt(2 * np.log(2))) < 0.05 * sigma and err < 0.05


def test_core_current_keys():
    s = make_scan(spot(20, 22, S=1.0, factor=0.5))
    c = radial.core_current(s, "trace", (20, 22), 2.0, n_boot=200)
    for k in ("I_nA", "I_err_nA", "I_surface_nA", "I_surface_err_nA", "dI_nA", "dI_err_nA", "n_px", "n_rows",
              "clipped_frac", "surface_kind"):
        assert k in c
    assert c["surface_kind"] == "same_rows" and c["offset_corrected"] is False and c["dI_nA"] < 0
    assert abs(c["dI_nA"] - (c["I_nA"] - c["I_surface_nA"])) < 1e-12


@pytest.fixture(scope="module")
def sim_sweep():
    cfg = simulate.SimConfig(
        defects=(simulate.DefectSpec(43.0, 43.0, 3.6, "M1", T=0.5, label="A"),),
        noise=replace(simulate.NoiseSpec(), step_rate=0.0))
    return simulate.make_sweep(cfg, seed=3)


def test_sim_core_current_recovers_truth(sim_sweep):
    sw, t = sim_sweep, sim_sweep.truth
    rows = radial.centres_rows_from_truth(sw)
    r_core = 2.0
    pulls = []
    for i, s in enumerate(sw.scans):
        c = rows[i]
        cc = radial.core_current(s, "trace", (c["x_nm"], c["y_nm"]), r_core, n_boot=500)
        X, Y = s.coords_nm()
        rr = np.hypot(X - c["x_nm"], Y - c["y_nm"])
        sel = rr <= r_core
        true_dI = float(np.mean(t.D(s.bias_V, 0, rr[sel]) - t.S(s.bias_V)))
        assert cc["surface_kind"] == "same_rows" and cc["valid"]
        pulls.append((cc["dI_nA"] - true_dI) / cc["dI_err_nA"])
    pulls = np.array(pulls)
    assert np.mean(np.abs(pulls) < 3) >= 0.9, pulls
    assert np.sqrt(np.mean(pulls ** 2)) < 2.0


def test_sim_half_contrast_matches_sigma(sim_sweep):
    sw = sim_sweep
    rows = radial.centres_rows_from_truth(sw)
    strong = [s for s in sw.scans if abs(s.bias_V) >= 1.0]
    a = radial.analyse_defect(strong, rows, "A", n_boot=300, channels=("trace",), ring_test_on=False)
    rh = np.array([h["r_half_nm"] for h in a["half"] if h["status"] == "ok" and abs(h["amp_z"]) >= 20])
    assert rh.size >= 10
    assert abs(np.median(rh) - 3.6 * np.sqrt(2 * np.log(2))) < 0.1 * 3.6 * np.sqrt(2 * np.log(2))
    # simulated scans have no auditor mask: the surface excludes a disc around the known centre
    assert {r["surface_kind"] for r in a["profiles"]} == {"same_rows"}


@needs_data
def test_real_d1_A_plus2V_dark_and_d3_frame_edge():
    from defect_iv import tracking
    s1 = load(1)
    c1 = tracking.load_centres(1)
    scan = s1[0]  # +2.0 V, the only scan of that step (repeat 1)
    assert scan.bias_V == 2.0 and scan.repeat == 1 and not scan.has_repeat
    ca = next(r for r in c1 if r["acq_index"] == 0 and r["defect"] == "A")
    cb = next(r for r in c1 if r["acq_index"] == 0 and r["defect"] == "B")
    p = radial.radial_profile(scan, "trace", (ca["x_nm"], ca["y_nm"]), exclude=[(cb["x_nm"], cb["y_nm"], 29.0)],
                              n_boot=500)
    assert p["valid"][0] and p["dI_nA"][0] < 0 and p["z"][0] < -5 and p["surface_kind"][0] == "same_rows"
    assert p["I_offset_nA"] == 0.0  # adopted offset (user decision: not corrected)
    s3 = load(3)
    c3 = next(r for r in tracking.load_centres(3) if r["acq_index"] == 0)
    cc = radial.core_current(s3[0], "trace", (c3["x_nm"], c3["y_nm"]), 1.0, n_boot=200)
    assert cc["surface_kind"] == "frame_edge"


# --- local-annulus surface reference (sensitivity check, contract decision 6) ---

def test_surface_default_is_same_rows_and_unchanged():
    s = make_scan(spot(20, 22, S=1.0, factor=0.5))
    a = radial.core_current(s, "trace", (20, 22), 2.0, n_boot=200)
    b = radial.core_current(s, "trace", (20, 22), 2.0, n_boot=200, surface="same_rows")
    assert a == b and a["surface_kind"] == "same_rows"
    c = radial.core_current(s, "trace", (20, 22), 2.0, n_boot=200, surface="annulus", annulus_r_in_nm=12.0,
                            annulus_r_out_nm=19.0)
    assert c["surface_kind"] == "annulus" and set(c) == set(a)
    assert abs(c["I_nA"] - a["I_nA"]) < 1e-12  # same core, only the reference differs
    with pytest.raises(ValueError):
        radial.core_current(s, "trace", (20, 22), 2.0, surface="local")


def test_annulus_raises_in_10nm_frame():
    s = make_scan(spot(5, 5, S=1.0, factor=0.5, size=10.0, n=256), size=10.0)
    with pytest.raises(ValueError, match="annulus reference"):
        radial.core_current(s, "trace", (5, 5), 1.0, n_boot=100, surface="annulus")
    assert radial.core_current(s, "trace", (5, 5), 1.0, n_boot=100)["surface_kind"] == "frame_edge"


def test_annulus_removes_position_background_on_sim():
    cfg = simulate.SimConfig(bias_max_V=0.5,
                             defects=(simulate.DefectSpec(31.0, 43.0, 3.6, "M1", T=0.5, label="A"),),  # annulus fits in-frame
                             noise=replace(simulate.NoiseSpec(), step_rate=0.0))
    sw = simulate.make_sweep(cfg, seed=5)
    t = sw.truth
    rows = radial.centres_rows_from_truth(sw)
    grad = 0.0005  # nA per nm along x (fast axis): a position background the same-row reference keeps
    pulls = {"same_rows": [], "annulus": []}
    for i, s in enumerate(sw.scans):
        X, Y = s.coords_nm()
        s2 = replace(s, current_nA={ch: v + grad * (X - 43.0) for ch, v in s.current_nA.items()})
        c = rows[i]
        rr = np.hypot(X - c["x_nm"], Y - c["y_nm"])
        true_dI = float(np.mean(t.D(s.bias_V, 0, rr[rr <= 2.0]) - t.S(s.bias_V)))
        for kind in pulls:
            cc = radial.core_current(s2, "trace", (c["x_nm"], c["y_nm"]), 2.0, n_boot=300, surface=kind,
                                     annulus_r_in_nm=15.0)
            assert cc["surface_kind"] == kind
            pulls[kind].append((cc["dI_nA"] - true_dI) / cc["dI_err_nA"])
    ann, same = np.array(pulls["annulus"]), np.array(pulls["same_rows"])
    assert np.mean(np.abs(ann) < 3) >= 0.9, ann
    assert np.median(np.abs(same)) > 5, same  # the background biases the same-row reference


@needs_data
def test_default_profile_reproduces_written_csv():
    """The default path must still reproduce results/radial (written before surface= existed)."""
    from defect_iv import tracking
    path = radial.OUT_DIR / "dataset1_A_profiles.csv"
    if not path.is_file():
        pytest.skip("results/radial not generated")
    rows = [r for r in radial.load_profiles(1, "A") if r["acq_index"] == 0 and r["channel"] == "trace"]
    s = load(1)[0]
    c = {r["defect"]: r for r in tracking.load_centres(1) if r["acq_index"] == 0}
    m = radial.default_surface_mask(s, (c["A"]["x_nm"], c["A"]["y_nm"]),
                                    exclude=[(c["B"]["x_nm"], c["B"]["y_nm"], 29.0)], own_radius_nm=15.0)
    p = radial.radial_profile(s, "trace", (c["A"]["x_nm"], c["A"]["y_nm"]),
                              exclude=[(c["B"]["x_nm"], c["B"]["y_nm"], 29.0)], surface_mask=m)
    got = np.array([float(radial._fmt(v)) for v in p["dI_nA"]])
    exp = np.array([r["dI_nA"] for r in rows])
    np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-12)
    ge = np.array([float(radial._fmt(v)) for v in p["dI_err_nA"]])
    np.testing.assert_allclose(ge, [r["dI_err_nA"] for r in rows], rtol=1e-5)
