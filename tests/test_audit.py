"""Auditor: row bootstrap, clipping, offset sign handling, mask union, offset estimates, axis order."""
from datetime import datetime

import numpy as np
import pytest

from conftest import needs_data
from defect_iv import audit, io


def _scan(img, bias=0.0, down=True, i=0, size_nm=86.0, retrace=None):
    img = np.asarray(img, float)
    return io.Scan(dataset=99, file=f"F{i}", file_number=i, acq_index=i, bias_V=bias, bias_note_V=bias,
                   step_index=0, repeat=0 if down else 1, has_repeat=True, scan_down=down,
                   saved_at=datetime(2026, 1, 1), line_rate_Hz=15.625, fast_size_nm=size_nm,
                   slow_size_nm=size_nm, current_nA={"trace": img, "retrace": img if retrace is None else retrace},
                   note="")


def test_row_bootstrap_se_exceeds_pixel_se_with_row_streaks():
    rng = np.random.default_rng(1)
    ny, nx = 128, 128
    img = rng.normal(0, 1.0, (ny, 1)) + rng.normal(0, 0.1, (ny, nx))
    good = np.ones(img.shape, bool)
    mean, se = audit.row_bootstrap_mean(img, good, seed=0)
    naive = img.std(ddof=1) / np.sqrt(img.size)
    expected = img.mean(axis=1).std(ddof=1) / np.sqrt(ny)
    assert mean == pytest.approx(img.mean())
    assert se > 5 * naive
    assert se == pytest.approx(expected, rel=0.15)


def test_row_bootstrap_matches_pixel_se_for_white_noise_and_rows_option():
    rng = np.random.default_rng(2)
    img = rng.normal(0, 1.0, (128, 128))
    good = np.ones(img.shape, bool)
    _, se = audit.row_bootstrap_mean(img, good, seed=0)
    assert se == pytest.approx(img.std() / np.sqrt(img.size), rel=0.15)
    m, _ = audit.row_bootstrap_mean(img, good, rows=np.arange(10, 20), seed=0)
    assert m == pytest.approx(img[10:20].mean())


def test_block_bootstrap_larger_than_row_bootstrap_for_correlated_streaks():
    rng = np.random.default_rng(3)
    ny, nx = 256, 64
    off = np.zeros(ny)
    for k in range(1, ny):  # AR(1) row offsets, rho = 0.9
        off[k] = 0.9 * off[k - 1] + rng.normal()
    img = off[:, None] + rng.normal(0, 0.1, (ny, nx))
    good = np.ones(img.shape, bool)
    _, se1 = audit.row_bootstrap_mean(img, good, seed=0)
    _, se16 = audit.row_bootstrap_mean(img, good, seed=0, block=16)
    assert se16 > 1.8 * se1


def test_clipping_mask_and_clipped_frac():
    img = np.full((64, 64), 1.0)
    img[0:4, :] = 20.0  # rail, 4 of 64 rows
    img[10, 0:8] = -20.0
    s = _scan(img)
    n_clip = 4 * 64 + 8
    assert s.clipped("trace").sum() == n_clip
    r = audit.surface_current(s, "trace", np.zeros(img.shape, bool), n_boot=50)
    assert r["clipped_frac"] == pytest.approx(n_clip / img.size)
    assert r["I_raw_nA"] == pytest.approx(1.0)  # rail pixels excluded from the mean
    assert r["n_px"] == img.size - n_clip
    rows = audit.surface_rows([s], np.zeros(img.shape, bool), (0.0, 0.0), n_boot=50)
    assert rows[0]["clipped_frac"] == pytest.approx(n_clip / img.size)
    assert rows[0]["clipped_frac_surface"] == pytest.approx(n_clip / img.size)


def test_surface_invalid_when_too_clipped():
    img = np.full((64, 64), 1.0)
    img[:8] = 20.0  # 12.5 % clipped > 5 %
    rows = audit.surface_rows([_scan(img)], np.zeros(img.shape, bool), (0.0, 0.0), n_boot=20)
    assert not rows[0]["surface_valid"]


def test_offset_correction_keeps_sign(tmp_path):
    rng = np.random.default_rng(4)
    img = -0.05 + rng.normal(0, 0.002, (64, 64))
    s = _scan(img, bias=-1.0)
    rows = audit.surface_rows([s], np.zeros(img.shape, bool), (-0.02, 0.001), n_boot=100)
    r = rows[0]
    assert r["I_surface_raw_nA"] == pytest.approx(-0.05, abs=1e-3)
    assert r["I_surface_nA"] == pytest.approx(r["I_surface_raw_nA"] + 0.02)
    assert r["I_surface_nA"] < 0  # offset smaller than |I|: still negative
    assert r["I_surface_err_tot_nA"] > r["I_surface_err_nA"]
    # adopted offset of 0 leaves the current unchanged, and load_offsets reads only the adopted row
    p = tmp_path / "offsets.csv"
    audit.write_csv([dict(dataset=99, method="zero_bias", I_offset_nA=-0.02, I_offset_err_nA=0.001, n_scans=2, note=""),
                     dict(dataset=99, method="adopted", I_offset_nA=0.0, I_offset_err_nA=0.0, n_scans=0, note="")],
                    p, audit.OFFSET_FIELDS)
    assert audit.load_offsets(p) == {99: (0.0, 0.0)}
    r0 = audit.surface_rows([s], np.zeros(img.shape, bool), audit.load_offsets(p)[99], n_boot=100)[0]
    assert r0["I_surface_nA"] == r0["I_surface_raw_nA"] < 0


def test_mask_union_covers_planted_discs():
    s = _scan(np.zeros((256, 256)))
    X, Y = s.coords_nm()
    centres = [(20.0, 30.0), (60.0, 55.0), (22.0, 31.0)]
    radii = [10.0, 15.0, 10.0]
    m = audit.defect_mask(s, centres, radii)
    inside = np.zeros(m.shape, bool)
    outside = np.ones(m.shape, bool)
    for (x, y), r in zip(centres, radii):
        d = np.hypot(X - x, Y - y)
        inside |= d < r - s.dx_nm
        outside &= d > r + s.dx_nm
    assert m[inside].all()
    assert not m[outside].any()
    assert audit.defect_mask(s, [(20, 30)], 10.0).sum() == pytest.approx(np.pi * 100 / s.dx_nm ** 2, rel=0.03)


def test_estimate_offset_recovers_planted_offset():
    rng = np.random.default_rng(5)
    scans, k = [], 0
    for V in np.round(np.arange(0.3, -0.31, -0.1), 1):
        for down in (True, False):
            img = -0.02 + 0.1 * V + rng.normal(0, 0.003, (64, 64))
            scans.append(_scan(img, bias=float(V) + 0.0, down=down, i=k))
            k += 1
    est = audit.estimate_offset(scans, None, n_boot=100)
    assert est["zero_bias"]["I_offset_nA"] == pytest.approx(-0.02, abs=1e-3)
    assert est["smooth_fit"]["I_offset_nA"] == pytest.approx(-0.02, abs=1e-3)
    assert est["trace_retrace_halfdiff"]["I_offset_nA"] == pytest.approx(0.0, abs=1e-9)
    assert est["adopted"]["I_offset_nA"] == 0.0 and est["adopted"]["I_offset_err_nA"] == 0.0
    assert est["combined"]["I_offset_err_nA"] >= est["zero_bias"]["I_offset_err_nA"]


def test_axis_stats_identifies_correlated_axis_on_synthetic():
    rng = np.random.default_rng(6)
    e = rng.normal(size=(256, 257))
    img = e[:, 1:] - 0.57 * e[:, :-1]  # MA(1) along columns (fast), white along rows
    assert audit.fast_axis_ratio(img) > 10
    assert audit.fast_axis_ratio(img.T) < 0.1


@needs_data
@pytest.mark.parametrize("d,V", [(1, 0.0), (2, -1.0), (3, 0.0), (4, -0.5)])
def test_axis_order_on_real_low_signal_scans(scans, d, V):
    """The line-means test fails near 0 V and -1 V; the multi-lag autocorrelation test does not."""
    for s in [x for x in scans(d) if abs(x.bias_V - V) < 1e-6]:
        for ch in io.CHANNELS:
            img = s.current_nA[ch]
            assert audit.fast_axis_ratio(img) > 4
            assert audit.fast_axis_ratio(img.T) < 0.25


def test_load_surface_table_roundtrip(tmp_path):
    img = np.full((64, 64), 0.5)
    rows = audit.surface_rows([_scan(img)], np.zeros(img.shape, bool), (0.0, 0.0), n_boot=20)
    p = tmp_path / "t.csv"
    audit.write_csv(rows, p, audit.SURFACE_FIELDS)
    back = audit.load_surface_table(99, p)
    assert len(back) == 2 and back[0]["channel"] == "trace" and back[0]["surface_valid"] is True
    assert back[0]["I_surface_nA"] == pytest.approx(0.5)
    assert isinstance(back[0]["acq_index"], int)
