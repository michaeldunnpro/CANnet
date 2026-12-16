"""Loader: axis order, sign, bias order, the missing-repeat bias, orientation of down/up scans."""
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from conftest import needs_data
from defect_iv import io


def _fake(bias, down, i):
    z = np.zeros((4, 4))
    return io.Scan(dataset=9, file=f"F{i}", file_number=i, acq_index=i, bias_V=bias, bias_note_V=bias,
                   step_index=-1, repeat=-1, has_repeat=False, scan_down=down,
                   saved_at=datetime(2026, 1, 1), line_rate_Hz=10.0, fast_size_nm=4.0,
                   slow_size_nm=4.0, current_nA={"trace": z, "retrace": z}, note="")


def _sweep(biases_downs):
    return [_fake(b, d, i) for i, (b, d) in enumerate(biases_downs)]


def test_assign_steps_marks_single_first_scan_without_repeat():
    s = io.assign_steps(_sweep([(0.2, False), (0.1, True), (0.1, False), (0.0, True), (0.0, False)]), -1)
    assert [x.step_index for x in s] == [0, 1, 1, 2, 2]
    assert [x.repeat for x in s] == [1, 0, 1, 0, 1]
    assert [x.has_repeat for x in s] == [False, True, True, True, True]


@pytest.mark.parametrize("seq,sign", [
    ([(0.0, True), (0.0, False), (0.1, True), (0.1, False)], -1),     # wrong direction
    ([(0.2, True), (0.2, False), (0.0, True), (0.0, False)], -1),     # skipped step
    ([(0.2, True), (0.2, False), (0.1, True), (0.0, True), (0.0, False)], -1),  # single inside
    ([(0.1, False), (0.1, True), (0.0, True), (0.0, False)], -1),     # up then down
])
def test_assign_steps_rejects_bad_order(seq, sign):
    with pytest.raises(io.BiasOrderError):
        io.assign_steps(_sweep(seq), sign)


def test_row_time_reverses_for_down_scan():
    up, down = _fake(0.0, False, 0), _fake(0.0, True, 1)
    assert up.row_time_s(0) < up.row_time_s(3)
    assert down.row_time_s(0) > down.row_time_s(3)
    assert down.row_time_s(3) == pytest.approx(up.row_time_s(0))


@needs_data
def test_dataset1_missing_repeat_is_plus_2V(scans):
    s = scans(1)
    assert len(s) == 81 and s[0].file == "MoS2_0025"
    single = [x for x in s if not x.has_repeat]
    assert [(x.file, x.bias_V, x.scan_down) for x in single] == [("MoS2_0025", 2.0, False)]


@needs_data
@pytest.mark.parametrize("d,first,last", [(1, 2.0, -2.0), (2, -2.0, 2.0), (3, 2.0, -2.0), (4, -2.0, 2.0)])
def test_bias_order_and_step_count(scans, d, first, last):
    s = scans(d)
    assert s[0].bias_V == first and s[-1].bias_V == last
    assert len({x.step_index for x in s}) == 41
    assert all(x.has_repeat for x in s) or d == 1


@needs_data
@pytest.mark.parametrize("d,size", [(1, 86.0), (2, 86.0), (3, 10.0), (4, 10.0)])
def test_axis_order_and_size(scans, d, size):
    from igor2 import binarywave
    x = scans(d)[0]
    assert x.shape == (256, 256)
    assert x.fast_size_nm == pytest.approx(size) and x.slow_size_nm == pytest.approx(size)
    raw = np.asarray(binarywave.load(str(io.dataset_dir(d) / f"{x.file}.ibw"))["wave"]["wData"])
    # row index of our array is the second (slow) axis of wData
    assert np.allclose(x.current_nA["trace"][5, 7], raw[7, 5, 6] * 1e9)


@needs_data
def test_streaks_run_along_fast_axis(scans):
    """At +1 V (strong signal) line-to-line offsets dominate: rows are scan lines."""
    x = next(s for s in scans(1) if s.bias_V == 1.0)
    img = x.current_nA["trace"]
    assert np.var(img.mean(axis=1)) > 5 * np.var(img.mean(axis=0))


@needs_data
def test_current_sign_follows_bias_at_2V(scans):
    for d in (1, 2):
        s = scans(d)
        pos = [x for x in s if x.bias_V == 2.0]
        neg = [x for x in s if x.bias_V == -2.0]
        assert all(np.median(x.current_nA["trace"]) > 1.0 for x in pos)
        assert all(np.median(x.current_nA["trace"]) < 0.0 for x in neg)


@needs_data
def test_down_and_up_scans_share_orientation(scans):
    """The repeat pair lines up without a vertical flip (stored in spatial orientation)."""
    from scipy import ndimage
    s = [x for x in scans(1) if x.bias_V == 1.9]
    a, b = (ndimage.gaussian_filter(x.current_nA["trace"] - np.median(x.current_nA["trace"], 1, keepdims=True), 3)
            for x in s)
    def peak(u, v):
        F = np.fft.rfft2(u - u.mean()) * np.conj(np.fft.rfft2(v - v.mean()))
        return np.fft.irfft2(F, s=u.shape).max() / (u.std() * v.std() * u.size)
    assert peak(a, b) > 0.8 and peak(a, b) > peak(a, b[::-1]) + 0.2
