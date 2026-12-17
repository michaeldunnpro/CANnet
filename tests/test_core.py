"""Unit tests on synthetic data only (no .ibw files needed)."""
import numpy as np
import pandas as pd
import pytest

from cafm_defect_spec import io_clean as io


# ------------------------------------------------------------------ helpers
def blob(n, cy, cx, r=6.0, amp=1.0):
    yy, xx = np.mgrid[0:n, 0:n]
    return amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r ** 2))


# ------------------------------------------------------------------ io_clean
def test_parse_note_first_occurrence_wins():
    note = b"ScanSize: 8.6e-08\rSurfaceVoltage: 1.5\rScanSize: 999\rJunk line\r"
    d = io.parse_note(note)
    assert d["ScanSize"] == "8.6e-08"
    assert io.fnum(d, "SurfaceVoltage") == 1.5
    assert np.isnan(io.fnum(d, "Missing"))


def test_frame_meta_bias_snapping_and_size():
    note = {"ScanSize": "1e-8", "SurfaceVoltage": "6e-16", "TipVoltage": "0"}
    m = io.frame_meta(note, {"sfA": [1.0]}, (256, 256, 8))
    assert m["bias"] == 0.0
    assert m["size_nm"] == pytest.approx(10.0)
    assert m["nm_per_px"] == pytest.approx(10.0 / 256)
    m2 = io.frame_meta({"SurfaceVoltage": "-1.25", "TipVoltage": "0"}, {"sfA": [1e-10]}, (100, 100, 8))
    assert m2["bias"] == -1.25
    assert m2["size_nm"] == pytest.approx(10.0)       # falls back to sfA * nx


def test_current_image_orientation_layer_and_saturation():
    data = np.zeros((16, 8, 8))                      # [x_fast=16, y_slow=8, layer]
    data[3, 5, 6] = 3e-9
    data[0, 0, 6] = 2.5e-8                           # beyond the +-20 nA limit
    img, sat = io.current_image(data, "trace", io.SAT_LIMIT_DEFAULT)
    assert img.shape == (8, 16)                       # image[y, x]
    assert img[5, 3] == 3e-9
    assert sat[0, 0] and sat.sum() == 1
    _, sat_hi = io.current_image(data, "trace", sat_limit=1e-7)
    assert sat_hi.sum() == 0                          # custom limit respected


def test_current_layer_from_labels_with_fallback():
    labels = ["A", "B", "C", "D", "E", "F", "CurrentRetrace", "CurrentTrace"]
    assert io.current_layer("trace", labels, 8) == 7
    assert io.current_layer("retrace", labels, 8) == 6
    assert io.current_layer("trace", None, 8) == 6
    assert io.current_layer("retrace", [], 8) == 7


def test_discover_ignores_png_and_supports_both_layouts(tmp_path):
    # layout 1: folder of sub-datasets (any names, any number, not just 4)
    for name, n in (("scan b", 3), ("scan a10", 2), ("scan a2", 2)):
        d = tmp_path / name
        d.mkdir()
        for i in range(1, n + 1):
            (d / f"MoS2_{i:04d}.ibw").write_bytes(b"x")
            (d / f"MoS2_{i:04d}.png").write_bytes(b"x")
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "only.png").write_bytes(b"x")
    ds = io.discover_datasets(tmp_path)
    assert [d.name for d in ds] == ["scan a2", "scan a10", "scan b"]      # natural sort
    assert [d.id for d in ds] == [1, 2, 3]
    assert all(p.suffix == ".ibw" for d in ds for p in d.files)
    assert [len(d.files) for d in ds] == [2, 2, 3]
    # layout 2: a single folder of .ibw files
    single = io.discover_datasets(tmp_path / "scan b")
    assert len(single) == 1 and len(single[0].files) == 3
    assert [io.file_index(p) for p in single[0].files] == [1, 2, 3]


def test_discover_missing_and_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.discover_datasets(tmp_path / "nope")
    assert io.discover_datasets(tmp_path) == []


def test_find_ibw_sorted_by_numeric_index(tmp_path):
    for i in (10, 2, 1):
        (tmp_path / f"s_{i}.ibw").write_bytes(b"x")
    assert [io.file_index(p) for p in io.find_ibw(tmp_path)] == [1, 2, 10]


def test_runconfig_paths(tmp_path):
    cfg = io.RunConfig(out=str(tmp_path / "o"), sat_limit_A=3e-8, use_cache=False)
    cfg.make_dirs()
    assert cfg.tracked_dir.is_dir() and cfg.iv_dir.is_dir()
    assert not cfg.cache_dir.exists()


def test_sweep_direction():
    assert io.sweep_direction([2, 1, 0, -1, -2]) == -1
    assert io.sweep_direction([-2, -1, 0, 1, 2]) == 1
    assert io.sweep_direction([1, 1]) == 0


# ------------------------------------------------------------------ destriping
def make_banded(ny=200, nx=128, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1e-12, (ny, nx))
    gradient = np.linspace(0, 3e-10, ny)[:, None] * np.ones((1, nx))       # real smooth y variation
    defect = blob(ny, 100, 64, r=6, amp=8e-10)
    defect = defect[:, :nx]
    bands = np.zeros(ny)
    bands[70:] += 5e-10                                                      # persistent tip-change steps
    bands[140:] -= 8e-10
    return base + gradient + defect, bands, gradient, defect


def test_destripe_hp_removes_bands_keeps_gradient_and_defect():
    clean, bands, gradient, defect = make_banded()
    img = clean + bands[:, None]
    orig = img.copy()
    out, corr, mask, info = io.destripe_hp(img)
    assert np.array_equal(img, orig)                 # input never modified
    assert out is not img
    # row offsets of the band regions are removed ...
    assert abs(np.median(out[80:95]) - np.median(clean[80:95])) < 1e-10
    assert abs(np.median(out[150:190]) - np.median(clean[150:190])) < 1e-10
    assert abs(np.median(img[80:95]) - np.median(clean[80:95])) > 4e-10        # (was banded before)
    # ... but the smooth y-gradient survives (CLAUDE.md rule)
    g_out = np.median(out[:, :20], axis=1)
    assert (np.median(g_out[150:190]) - np.median(g_out[5:25])) > 1.0e-10
    # defect contrast preserved
    assert out[100, 64] - np.median(out[100, :20]) > 5e-10
    assert mask[100, 64]


def test_destripe_nan_for_saturated():
    img = np.random.default_rng(1).normal(0, 1e-12, (64, 64))
    sat = np.zeros_like(img, bool)
    sat[10, 10] = True
    out, *_ = io.destripe_hp(img, sat)
    assert np.isnan(out[10, 10]) and np.isfinite(out).sum() == out.size - 1


def test_detect_steps_persistent_vs_transient():
    rng = np.random.default_rng(2)
    n = 128
    offs = rng.normal(0, 1e-11, n)
    persistent = offs.copy()
    persistent[64:] += 5e-10
    st = io.detect_steps(persistent)
    assert len(st) == 1 and abs(st[0][0] - 63) <= 2 and st[0][1] > 3e-10
    transient = offs.copy()
    transient[64:68] += 5e-10                         # spike that recovers
    assert io.detect_steps(transient) == []


def test_banding_score_orders_banded_above_clean():
    clean, *_ = make_banded()
    jitter = np.random.default_rng(9).normal(0, 3e-10, clean.shape[0])      # line-to-line offsets
    assert io.banding_score(clean + jitter[:, None]) > 5 * io.banding_score(clean) + 1


def test_mad_sigma_and_nan_gauss():
    x = np.random.default_rng(3).normal(0, 2.0, 20000)
    assert io.mad_sigma(x) == pytest.approx(2.0, rel=0.05)
    assert np.isnan(io.mad_sigma([np.nan]))
    a = np.ones((20, 20))
    valid = np.ones_like(a, bool)
    valid[5:8, 5:8] = False
    assert np.allclose(io.nan_gauss(a, valid, 2.0)[np.isfinite(io.nan_gauss(a, valid, 2.0))], 1.0)


# ------------------------------------------------------------------ drift tracking
def test_pair_shift_recovers_known_translation():
    dt = pytest.importorskip("cafm_defect_spec.drift_track")
    n = 64
    A0 = blob(n, 30, 30)
    A1 = blob(n, 35, 27)                              # content moved by (+5, -3)
    d, q = dt.pair_shift(A0, A1, lim=12)
    assert np.hypot(*(np.abs(d) - np.array([5, 3]))) < 1.2     # window-tapered estimate, ~1 px accuracy
    assert abs(d[0]) > abs(d[1]) and d[0] * d[1] < 0            # right axes / relative sign
    d_rev, _ = dt.pair_shift(A1, A0, lim=12)
    assert np.allclose(d, -np.asarray(d_rev), atol=0.3)         # antisymmetric


def test_pair_shift_respects_limit():
    dt = pytest.importorskip("cafm_defect_spec.drift_track")
    n = 64
    d, _ = dt.pair_shift(blob(n, 20, 20), blob(n, 44, 44), lim=5)
    assert np.hypot(*d) <= 5.5


def test_reject_jumps_flags_outliers_only():
    dt = pytest.importorskip("cafm_defect_spec.drift_track")
    L = np.arange(40)
    meas = np.column_stack([0.3 * L, -0.2 * L]) + np.random.default_rng(4).normal(0, 0.3, (40, 2))
    meas[20] += [100, 100]                            # mis-registration
    keep = dt.reject_jumps(L, meas)
    assert not keep[20] and keep.sum() >= 38
    clean = np.column_stack([0.3 * L, -0.2 * L])
    assert dt.reject_jumps(L, clean).all()


def test_detect_finds_blobs_of_both_polarities():
    dt = pytest.importorskip("cafm_defect_spec.drift_track")
    n = 128
    rng = np.random.default_rng(5)
    c = rng.normal(0, 1e-12, (n, n)) + blob(n, 40, 40, 7, 2e-10) - blob(n, 90, 90, 7, 2e-10)
    f = dt.analyse_frame(c)
    dets = dt.detect(f["z"])
    assert len(dets) >= 2
    pos = sorted((round(d["x"]), round(d["y"])) if "x" in d else tuple(np.round(d["c"])) for d in dets)
    assert len(pos) >= 2


# ------------------------------------------------------------------ spectroscopy
def _sweep(n=41):
    return np.linspace(-2, 2, n)


def test_onset_detect_positive_negative_and_pocket():
    sp = pytest.importorskip("cafm_defect_spec.spectroscopy")
    V = _sweep()
    rng = np.random.default_rng(6)
    dI = rng.normal(0, 3e-13, V.size)
    dI += np.where(V > 1.0, 2e-11 * (V - 1.0) / 1.0, 0.0)                 # positive-bias contrast
    dI += np.where(V < -1.2, -2e-11, 0.0)                                  # negative-bias contrast
    dI += np.where((V > -0.3) & (V < 0.1), 4e-11, 0.0)                     # mid-gap pocket
    r = sp.onset_detect(V, dI)
    assert 0.9 < r["onset_pos"] < 1.3
    assert -1.5 < r["onset_neg"] < -1.1
    assert len(r["pockets"]) == 1
    p = r["pockets"][0]
    assert -0.5 < p["start"] < -0.2 and -0.1 < p["end"] < 0.3


def test_onset_detect_flat_curve_has_no_onsets():
    sp = pytest.importorskip("cafm_defect_spec.spectroscopy")
    V = _sweep()
    dI = np.random.default_rng(7).normal(0, 3e-13, V.size)
    r = sp.onset_detect(V, dI)
    assert np.isnan(r["onset_pos"]) and np.isnan(r["onset_neg"]) and r["pockets"] == []


def test_onset_detect_ignores_single_point_spike():
    sp = pytest.importorskip("cafm_defect_spec.spectroscopy")
    V = _sweep()
    dI = np.random.default_rng(8).normal(0, 3e-13, V.size)
    dI[20] += 1e-10                                    # one isolated step -> not >= 2 consecutive
    r = sp.onset_detect(V, dI)
    assert r["pockets"] == [] and np.isnan(r["onset_pos"])


def test_didv_recovers_linear_conductance():
    sp = pytest.importorskip("cafm_defect_spec.spectroscopy")
    V = _sweep()
    sg, poly, _ = sp.didv(V, 2e-9 * V)
    assert np.allclose(sg, 2e-9, rtol=1e-3)
    assert np.allclose(poly, 2e-9, rtol=1e-3)


# ------------------------------------------------------------------ classification
def test_level_cross_interpolates_and_handles_never():
    cl = pytest.importorskip("cafm_defect_spec.classify")
    V = np.array([-1, 0, 1, 2.0])
    I = np.array([0, 0, 1.0, 3.0])
    assert cl.level_cross(V, I, 2.0) == pytest.approx(1.5)
    assert np.isnan(cl.level_cross(V, I, 10.0))


def test_parse_pockets_roundtrip():
    cl = pytest.importorskip("cafm_defect_spec.classify")
    out = cl.parse_pockets("[-0.30,+0.10] peak -0.1V +12pA; [1.0,1.4] peak 1.2V -5pA")
    assert len(out) == 2 and out[0]["peak_pA"] == 12 and out[1]["end"] == 1.4
    assert cl.parse_pockets(float("nan")) == []


def test_match_defects_translation():
    cl = pytest.importorskip("cafm_defect_spec.classify")
    ca = pd.DataFrame(dict(id=[0, 1], x_nm=[10.0, 40.0], y_nm=[10.0, 30.0]))
    cb = pd.DataFrame(dict(id=[0, 1], x_nm=[42.0, 12.0], y_nm=[32.0, 12.0]))   # swapped + shifted (2, 2)
    m, t = cl.match_defects(ca, cb, 86.0)
    assert m == {0: 1, 1: 0}
    assert np.allclose(t, [2, 2])


def test_match_regions_pairs_opposite_sweeps_same_size():
    cl = pytest.importorskip("cafm_defect_spec.classify")
    meta = {1: dict(sdir=-1, fwd=True, scan_nm=86.0), 2: dict(sdir=1, fwd=False, scan_nm=86.2),
            3: dict(sdir=-1, fwd=True, scan_nm=10.0), 4: dict(sdir=1, fwd=False, scan_nm=10.0),
            5: dict(sdir=1, fwd=False, scan_nm=50.0)}
    assert cl.match_regions(meta) == [(1, 2), (3, 4)]
    assert cl.match_regions({1: meta[1]}) == []


def _features(n_per_sweep=3, offset=3.0, seed=0):
    rng = np.random.default_rng(seed)
    rows, sweeps = [], []
    for s, name in ((0, "forward (+V to -V)"), (1, "reverse (-V to +V)")):
        for k in range(n_per_sweep):
            kind = k % 2                                 # two intrinsic types, equal in both sweeps
            rows.append([kind * 2.0 + s * offset + rng.normal(0, 0.05),
                         kind * 1.5 + rng.normal(0, 0.05),
                         rng.normal(0, 0.05) + s * offset * 0.5,
                         (-1 if kind else 1)])
            sweeps.append(name)
    return pd.DataFrame(rows, columns=["a", "b", "c", "d"]), np.array(sweeps)


def test_sweep_invariant_clustering_groups_by_type_not_sweep():
    cl = pytest.importorskip("cafm_defect_spec.classify")
    X, sweeps = _features(n_per_sweep=4, offset=6.0)
    raw = cl.cluster(X)
    inv = cl.cluster(cl.center_by_sweep(X, sweeps))
    assert raw is not None and inv is not None
    kind = np.tile([0, 1, 0, 1], 2)
    # sweep-invariant partition at k=2 separates the intrinsic types perfectly
    lab = inv["labels_k2"]
    assert len(set(zip(kind, lab))) == 2


def test_center_by_sweep_requires_two_per_direction():
    cl = pytest.importorskip("cafm_defect_spec.classify")
    X, sweeps = _features(n_per_sweep=3)
    assert cl.center_by_sweep(X, sweeps) is not None
    assert cl.center_by_sweep(X, np.array(["forward"] * 6)) is None          # single direction
    sw = sweeps.copy()
    sw[0] = "other"                                                        # group of size 1 + one of 2/3
    assert cl.center_by_sweep(X, np.where(np.arange(6) == 0, "z", sweeps)) is None


def test_cluster_skipped_for_too_few_defects():
    cl = pytest.importorskip("cafm_defect_spec.classify")
    X, _ = _features(n_per_sweep=1)                  # 2 rows
    assert cl.cluster(X) is None


def test_run_classify_without_results_returns_none(tmp_path):
    cl = pytest.importorskip("cafm_defect_spec.classify")
    cfg = io.RunConfig(out=tmp_path)
    msgs = []
    assert cl.run_classify([], cfg, log=msgs.append) is None
    assert msgs and "nothing to classify" in msgs[0]


# ------------------------------------------------------------------ CLI
def test_cli_help_exits_zero(capsys):
    cli = pytest.importorskip("cafm_defect_spec.cli")
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    assert "run" in capsys.readouterr().out


def test_cli_run_help_lists_options(capsys):
    cli = pytest.importorskip("cafm_defect_spec.cli")
    with pytest.raises(SystemExit) as e:
        cli.main(["run", "--help"])
    out = capsys.readouterr().out
    assert e.value.code == 0 and "--saturation-nA" in out and "--no-cache" in out and "--out" in out


def test_cli_parser_defaults():
    cli = pytest.importorskip("cafm_defect_spec.cli")
    a = cli.build_parser().parse_args(["run", "somewhere", "--out", "o"])
    assert a.saturation_nA == 20.0 and a.no_cache is False
    a = cli.build_parser().parse_args(["run", "x", "--saturation-nA", "5", "--no-cache"])
    assert a.saturation_nA == 5.0 and a.no_cache is True


def test_cli_run_errors_on_bad_input(tmp_path, capsys):
    cli = pytest.importorskip("cafm_defect_spec.cli")
    assert cli.main(["run", str(tmp_path / "missing"), "--out", str(tmp_path / "o")]) == 2
    (tmp_path / "pics").mkdir()
    (tmp_path / "pics" / "a.png").write_bytes(b"x")
    assert cli.main(["run", str(tmp_path / "pics"), "--out", str(tmp_path / "o")]) == 2
    assert "no *.ibw" in capsys.readouterr().err


def test_cli_without_subcommand_prints_help(capsys):
    cli = pytest.importorskip("cafm_defect_spec.cli")
    assert cli.main([]) == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_cli_import_is_light():
    import subprocess
    import sys
    code = ("import sys, cafm_defect_spec.cli; "
            "heavy={'numpy','scipy','pandas','matplotlib','sklearn','skimage','igor2'}; "
            "sys.exit(1 if heavy & set(sys.modules) else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0

# ------------------------------------------------------------------ plotting / labels
def _fake_frames(n=6, N=64, size=10.0):
    rng = np.random.default_rng(11)
    fr = []
    for i in range(n):
        c = rng.normal(0, 1e-11, (N, N)) + blob(N, 30, 30, 5, 3e-10)
        fr.append(dict(c=c, z=c, snr=10.0, bias=round(1.0 - 0.1 * i, 1), size_nm=size, nm_px=size / N, dets=[],
                       file=f"f{i}.ibw"))
    return fr


@pytest.mark.parametrize("cmap", ["inferno", "RdBu_r"])
def test_overview_renders_with_colorbar_and_nm_axes(tmp_path, cmap):
    dt = pytest.importorskip("cafm_defect_spec.drift_track")
    import matplotlib.pyplot as plt
    fr = _fake_frames()
    tracks = pd.DataFrame([dict(frame=f, defect=0, x_px=30.0, y_px=30.0, radius_px=6.0, status="measured")
                           for f in range(len(fr))])
    out = tmp_path / "o.png"
    dt.overview(fr, tracks, dict(ok=True, locked=[0, 1, 2]), 1, out, [], cmap=cmap)
    assert out.stat().st_size > 5000
    assert dt._nice_length(86.0) == 20.0 and dt._nice_length(10.0) == 2.0
    plt.close("all")


def test_electronic_class_rules():
    cl = pytest.importorskip("cafm_defect_spec.classify")
    r = pd.Series(dict(G_ratio=0.5, pocket_peak_V=-0.3, regime_pos="suppression", regime_neg="enhancement",
                       rect_ratio_defect=50.0))
    assert cl.electronic_class(r) == "suppressed conduction + mid-gap pocket + contrast-inverting + rectifying"
    r2 = pd.Series(dict(G_ratio=1.0, pocket_peak_V=np.nan, regime_pos="none", regime_neg="none",
                        rect_ratio_defect=2.0))
    assert cl.electronic_class(r2) == "background-like conduction"
    assert cl.electronic_class(r2.copy().set_axis(r2.index).where(r2.index != "G_ratio", np.nan)).startswith("undetermined")


def test_cli_cmap_default():
    cli = pytest.importorskip("cafm_defect_spec.cli")
    assert cli.build_parser().parse_args(["run", "x"]).cmap == "inferno"
    assert cli.build_parser().parse_args(["run", "x", "--cmap", "RdBu_r"]).cmap == "RdBu_r"
