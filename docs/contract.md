# Shared contract: defect I-V analysis (`defect_iv/`)

All agents read this before writing code. If something here turns out to be wrong, say so in
your notes file and tell the lead. Don't silently work around it, and don't edit files you
don't own.

## Environment

- Python 3.14 in the repo venv: `.venv/Scripts/python.exe` (Windows). Run tests with
  `.venv/Scripts/python.exe -m pytest -q tests`. No new dependencies beyond `requirements.txt`
  (numpy, scipy, matplotlib, igor2, pytest). No pandas: use `csv` and numpy.
- Fixed seeds everywhere: `np.random.default_rng(seed)` with the seed as a function argument
  (default `0`). No global RNG state.
- Matplotlib: call `matplotlib.use("Agg")` inside `main()`, not at import time.
- Each module has a `main(argv=None)` CLI runnable as `python -m defect_iv.<module>`.

## Data facts established in Step 0

| Fact | Value / evidence |
|---|---|
| File layout | `wData` (256, 256, 8) float32, axes [fast, slow, channel]. Labels: layer 6 `CurrentTrace`, layer 7 `CurrentRetrace`, in A |
| Array convention | `current_nA[ch]` = `wData[:, :, layer].T * 1e9` → **[row = slow, col = fast]**. Row streaks run along the fast axis (checked at +1 V: variance of line means 16x larger along slow than along fast) |
| Coordinates | Pixel (r, c) centre: `x_nm = (c + 0.5) * dx_nm`, `y_nm = (r + 0.5) * dy_nm`, origin lower-left (plot with `origin="lower"`). `x` = fast, `y` = slow. Same as `blob_fit.Frame.coords()` |
| Scan size | **86 nm** for Datasets 1-2 (the prompt says 85), 10 nm for 3-4; Fast = Slow = ScanSize; 256 x 256 px (0.336 and 0.039 nm/px) |
| Slow-scan direction | Each bias step is a **down scan** (`ScanDown: 1`) then an **up scan** (`ScanDown: 0`). Images are stored in spatial orientation: the pair lines up without a vertical flip (correlation 0.89-0.97 unflipped against 0.51-0.63 flipped). In a down scan, row 255 is acquired first |
| Timing | `ScanRate` 15.625 lines/s → 16.4 s per frame. `Date`/`Time` (1 s resolution) is the save time, about 16-21 s apart; treat it as the end of the scan. `Scan.row_time_s(row)` gives the time within the scan |
| Missing scan | Dataset 1 has no `MoS2_0024`. The **+2.0 V** step has only `MoS2_0025` (the up scan, `repeat = 1`, `has_repeat = False`) |
| Bias | `SurfaceVoltage` from the note, snapped to the 0.1 V grid (`-0.000` → `0.0`). Order matches the task table: D1 and D3 go +2 → -2 V, D2 and D4 go -2 → +2 V. `defect_iv.io.load_dataset` raises `BiasOrderError` otherwise |
| Gain / clipping | `Initial OrcaGain: 2e-09` A/V. Largest |I| seen is about 11.8 nA (D1, +1.9 V), so no clipping is expected at the ±20 nA rail. Mask `|I| >= 19.95 nA` anyway (`io.CLIP_NA`, `io.CLIP_TOL_NA`) |
| Field of view | D1/D2: XOffset 1.2154 µm, YOffset -1.1731 µm. D3/D4: 1.1910 µm, -1.2004 µm, about (-24.4, -27.3) nm from the D1/D2 centre, i.e. near (18.6, 15.7) nm in D1 frame coordinates **if** the offsets are frame centres with +x = +col and +y = +row (unverified) |
| Raw surface level (frame median, trace) | 0 V: about -0.020 nA in all four datasets (-0.0208, -0.0197, -0.0198, -0.0192). -1 V: -0.051 (D1), -0.055 (D2), -0.061 (D3), -0.068 (D4). +1 V: +0.74 (D1), +0.13 (D2), +0.05 (D3), -0.005 (D4). Trace and retrace agree to < 0.002 nA |

## Sign convention and units

- **Current is signed everywhere**, as stored by the amplifier, converted to nA. Positive bias
  (`SurfaceVoltage` > 0, sample bias relative to the tip) gives positive current.
- Never take `abs()` silently. A derived magnitude gets its own column with `abs` in the name
  (`absI_nA`).
- **Offset correction is explicit.** `I_raw_nA` is as measured. `I_nA` = `I_raw_nA - I_offset_nA`,
  where `I_offset_nA` comes from the auditor (`results/audit/offsets.csv`, per dataset). Any
  column holding corrected current says so in the docstring, and the raw value stays available.
- **Offset decision (user, 2026-12-16): do not correct.** The Step 0 numbers already fail the
  Gate's offset condition (0 V offset ≈ -0.020 nA, i.e. 40-65% of |I_surface| at -1 V), and the
  user chose to continue with raw current. So the `adopted` row in `offsets.csv` has
  `I_offset_nA = 0` and `I_offset_err_nA = 0`, and `I_nA == I_raw_nA` everywhere. The auditor
  still measures and reports the `zero_bias` (and trace/retrace) estimates. Code must still go
  through `audit.load_offsets()` and subtract the adopted value, so that reversing the decision
  changes one CSV row and nothing else. Reports must say that currents are not offset-corrected.
- Contrast: `dI_nA = I_nA(defect) - I_surface_nA` (signed). "Dark" = more negative signed current;
  at negative bias this means a **larger** |I|.
- Units go in every column name and axis label: `_nA`, `_nm`, `_V`, `_s`, `_px`. Dimensionless:
  `_frac`, `T`, `alpha`.
- Flattened or contrast-normalised images are **only** for detection and alignment. Every I-V
  number comes from `Scan.current_nA` (raw) with the offset subtracted.

## Data structures

### `defect_iv.io.Scan` (frozen dataclass, owned by the lead)

```
dataset:int  file:str  file_number:int  acq_index:int  bias_V:float  bias_note_V:float
step_index:int  repeat:int (0 = down/first, 1 = up/second)  has_repeat:bool  scan_down:bool
saved_at:datetime  line_rate_Hz:float  fast_size_nm:float  slow_size_nm:float
current_nA: {"trace": ndarray[row, col], "retrace": ndarray[row, col]}  (float64, raw, signed)
note:str
properties/methods: shape, dx_nm, dy_nm, coords_nm() -> (X, Y), clipped(ch) -> bool mask,
                    row_time_s(row), duration_s, start_time
```

`io.load_dataset(d) -> list[Scan]` in acquisition order. `io.load_scan(path, dataset, acq_index)`
loads a single file. Simulated sweeps must return the same `Scan` type (use a dataset id ≥ 100,
`file = "SIM_<case>_<k>"`, and `note = ""`), so all downstream code runs unchanged on them.

### Model forms (`defect_iv/models.py`, owned by the Simulator, imported by Wave 2)

Here `S` is a callable surface I-V (nA), `V` is an array of biases in V, and `D` is the defect I-V (nA).

```
M0: D = S(V)                   M1: D = T * S(V)            (0 < T <= 5)
M2: D = S(V - dV)              (|dV| <= 1 V)               M3: D = S(alpha * V)   (0 < alpha <= 1.5)
M1+M2: D = T * S(V - dV)       M1+M3: D = T * S(alpha * V)
def predict(model: str, S, V, *, T=1.0, dV_V=0.0, alpha=1.0) -> ndarray
MODELS = ("M0", "M1", "M2", "M3", "M1+M2", "M1+M3");  BOUNDS = {"T": (0, 5), "dV_V": (-1, 1), "alpha": (0, 1.5)}
```

The spatial model has radial parameter profiles, `p(r) = p_bulk + (p_core - p_bulk) * g(r)`, with
`g(r) = exp(-r^2 / (2 sigma^2))`. That gives `T(r) = 1 + (T - 1) g`, `dV(r) = dV * g` and
`alpha(r) = 1 + (alpha - 1) g`. Wave 2 fits T(r), dV(r) and alpha(r) per radial bin against these.

## Output tables (fixed column names)

All CSVs use `csv.DictWriter`, numbers formatted `%.6g`, with one header row.

### Auditor: `results/audit/dataset{N}_surface.csv` (one row per scan and channel)

```
dataset, file, acq_index, step_index, repeat, has_repeat, scan_down, channel, bias_V,
I_frame_raw_nA, I_surface_raw_nA, I_surface_nA, I_surface_err_nA, I_surface_err_tot_nA,
noise_px_nA, noise_row_nA, trace_minus_retrace_nA, clipped_frac, clipped_frac_surface,
n_surface_px, n_surface_rows, surface_valid
```

- `I_surface_*` is the mean over unclipped pixels outside every defect mask. `I_surface_nA` is
  offset-corrected.
- `I_surface_err_nA` is the standard error from bootstrapping whole rows (2000 resamples,
  seed 0). `I_surface_err_tot_nA` adds the offset uncertainty in quadrature.
- `noise_px_nA`: robust std of the surface pixels after subtracting each row's median (noise
  within a line). `noise_row_nA`: std of the per-row surface means (streak amplitude).
- `surface_valid`: False when there aren't enough defect-free pixels for a surface reference
  (expected for the 10 nm scans unless shown otherwise).

### Auditor: `results/audit/offsets.csv`

`dataset, method, I_offset_nA, I_offset_err_nA, n_scans, note`. Methods include at least
`zero_bias` (the 0 V scans, both repeats and channels). The row used for correction has
`method = "adopted"`.

### Auditor: `results/audit/gate_summary.md`

For each dataset: the surface current at -2, -1, +1 and +2 V, with error, `z = I / err_tot`
and the repeat-to-repeat difference; the offset and `|offset| / |I_surface|` at ±1 V; and
whether each Gate condition holds. Numbers only, no physics conclusions.

### Tracking: `results/tracking/dataset{N}_centres.csv` (one row per scan and defect)

```
dataset, file, acq_index, step_index, repeat, bias_V, defect, blob_track, t_s,
x_nm, y_nm, x_err_nm, y_err_nm, x_fit_nm, y_fit_nm, x_fit_err_nm, y_fit_err_nm,
x_drift_nm, y_drift_nm, drift_err_nm, trace_minus_retrace_x_nm, status, reason
```

- `x_nm, y_nm` is the centre to use. It is the fit when `status = "fitted"`, and the drift-model
  prediction when the status is `"interpolated"` (no usable fit) or `"rejected"` (the fit jumped
  away from the drift track).
- `t_s` is seconds from the start of the dataset, at the defect's row (acquisition order,
  including the down/up row timing).
- `defect` is a stable label: `A` is the D1/D2 defect near (58, 56) nm in D1, `B` is the one
  near (25, 28) nm in D1, and `C` is the D3/D4 defect (until shown to be A or B).

## Function signatures (stable interfaces for Wave 2)

```python
# defect_iv/audit.py (Auditor)
def defect_mask(scan, centres_nm, radius_nm) -> ndarray[bool]          # union of discs
def surface_current(scan, channel, mask, rows=None, *, n_boot=2000, seed=0) -> dict
    # keys: I_raw_nA, err_nA, noise_px_nA, noise_row_nA, n_px, n_rows, clipped_frac
def row_bootstrap_mean(img, good, rows=None, *, n_boot=2000, seed=0) -> (mean, se)
def estimate_offset(scans, masks) -> dict                               # per dataset
def load_offsets(path=None) -> dict[int, tuple[float, float]]           # dataset -> (I_offset_nA, err)
def load_surface_table(dataset, path=None) -> list[dict]

# defect_iv/simulate.py (Simulator)
@dataclass class SimConfig: ...   # every knob, with defaults that match the real data
@dataclass class SimTruth: ...    # every true parameter, including per-scan true centres
@dataclass class SimSweep: scans: list[Scan]; truth: SimTruth
def make_sweep(cfg: SimConfig, seed: int = 0) -> SimSweep
def make_cases(n: int, seed: int = 0, kind: str = "mixed" | "null", **overrides) -> list[SimSweep]
def default_surface_iv() -> Callable[[ndarray], ndarray]
def surface_iv_from_table(rows) -> Callable                             # from the auditor table

# defect_iv/tracking.py (Tracking)
def blob_fit_rows(scans, *, args_overrides=None) -> list[dict]          # blob_fit in-process, typed
def fit_drift(t_s, xy_nm, err_nm, good, **kw) -> DriftModel             # .predict(t_s) -> (xy, err)
def track_scans(scans, **kw) -> list[dict]                              # centres-table rows; works on SimSweep.scans
def track_dataset(dataset: int, **kw) -> list[dict]
def load_centres(dataset, path=None) -> list[dict]
```

## File ownership

| Owner | Files |
|---|---|
| Lead | `defect_iv/__init__.py`, `defect_iv/io.py`, `tests/conftest.py`, `tests/test_io.py`, `docs/*`, `requirements.txt`, `.gitignore`, `README.md` |
| Auditor | `defect_iv/audit.py`, `tests/test_audit.py`, `results/audit/**`, `docs/notes_audit.md` |
| Simulator | `defect_iv/simulate.py`, `defect_iv/models.py`, `tests/test_simulate.py`, `tests/test_models.py`, `results/sim/**`, `docs/notes_simulate.md` |
| Tracking | `defect_iv/tracking.py`, `tests/test_tracking.py`, `results/tracking/**`, `docs/notes_tracking.md` |
| Radial map (Wave 2) | `defect_iv/radial.py`, `tests/test_radial.py`, `results/radial/**`, `docs/notes_radial.md` |
| Mechanism fit (Wave 2) | `defect_iv/mechanism.py`, `tests/test_mechanism.py`, `results/mechanism/**`, `docs/notes_mechanism.md` |
| Anomaly and fingerprint (Wave 3) | `defect_iv/anomaly.py`, `defect_iv/fingerprint.py`, `tests/test_anomaly.py`, `tests/test_fingerprint.py`, `results/anomaly/**`, `docs/notes_anomaly.md` |
| Nobody | `blob_fit.py`, `synthetic/*`, `unet*/`, `Datasets/` (read and import only; never edit; never change behaviour) |

Agents never run `git` commands that change state (no add, commit, stash, checkout or reset);
the lead commits. Run only your own test files while others are working
(`.venv/Scripts/python.exe -m pytest -q tests/test_<yours>.py`). Keep your test file under
about 2 minutes; put slow real-data checks behind `conftest.needs_data`.

## Wave 2 and 3 interfaces

### Radial map: `results/radial/` (Wave 2)

`dataset{N}_{defect}_profiles.csv`, one row per scan, channel and radial bin:

```
dataset, file, acq_index, step_index, repeat, has_repeat, channel, bias_V, defect,
centre_status, x_nm, y_nm, r_lo_nm, r_hi_nm, r_nm, I_nA, I_err_nA, I_surface_nA,
I_surface_err_nA, dI_nA, dI_err_nA, z, n_px, n_rows, cover_frac, clipped_frac,
surface_kind, valid, reason
```

- `I_nA` is the mean signed current in the annulus (offset handled as above). `I_surface_nA` is
  the defect-free reference taken **from the same scan rows** as the annulus where possible.
  `surface_kind` says which reference was used: `same_rows`, `frame` or `frame_edge` (D3/D4
  with no clean surface; then `dI_nA` is relative to the outermost valid annulus and must be
  labelled "relative to frame edge").
- `dI_err_nA` comes from **one joint bootstrap over whole scan rows** that resamples annulus
  and surface together (so their row-correlated noise cancels correctly), 2000 resamples,
  seed 0. `z = dI_nA / dI_err_nA`.
- `valid` is False when `cover_frac < 0.5` (angular coverage), when `clipped_frac > 0.05`, or
  when the bin overlaps the other defect's mask; `reason` says why.

`core_radius.csv`: `dataset, defect, r_core_nm, r_core_err_nm, bias_V_max_z, channel, repeat,
z_max, surface_kind, method`: the half-contrast radius at the bias with the largest |z|, fixed
per defect and dataset (Feature 2 uses it).

`half_contrast.csv` (one row per scan and channel): `dataset, defect, file, acq_index,
step_index, repeat, channel, bias_V, r_half_nm, r_half_err_nm, status`.

`rings.csv` (one row per scan and channel): `dataset, defect, file, acq_index, step_index,
repeat, channel, bias_V, ring_r_nm, ring_r_err_nm, centre_dI_nA, ring_dI_nA,
ring_minus_centre_nA, ring_z, survives_centre_shift, ring`.

Python (all of these must work on `SimSweep.scans` as well as real scans):

```python
def radial_edges_nm(scan) -> ndarray                    # 0.5 nm to 20 nm (85 nm scans); 0.1 nm to frame edge (10 nm)
def radial_profile(scan, channel, centre_nm, *, edges_nm=None, exclude=(), n_boot=2000, seed=0) -> dict
    # exclude: iterable of (x_nm, y_nm, radius_nm) discs (the other defect). Returns arrays keyed like the CSV.
def core_current(scan, channel, centre_nm, r_core_nm, *, exclude=(), n_boot=2000, seed=0) -> dict
    # keys: I_nA, I_err_nA, I_surface_nA, I_surface_err_nA, dI_nA, dI_err_nA, n_px, n_rows, clipped_frac, surface_kind
def profiles_for_scans(scans, centres_rows, defect, *, n_boot=2000, seed=0) -> list[dict]   # CSV rows
def half_contrast_radius(r_nm, dI_nA, dI_err_nA, *, n_boot=500, seed=0) -> tuple[float, float]
def load_profiles(dataset, defect, path=None) -> list[dict]
def load_core_radius(path=None) -> dict[tuple[int, str], dict]
```

### Mechanism fit: `results/mechanism/` (Wave 2)

```python
class SurfaceModel:                 # smooth, not forced monotonic
    domain_V: tuple[float, float]   # measured bias range; never evaluate outside it
    def __call__(self, V) -> ndarray            # S(V), nA
    def err(self, V) -> ndarray                 # 1-sigma, nA
    def draw(self, rng) -> "SurfaceModel"       # one realisation consistent with the S noise
def smooth_surface(V, S_nA, S_err_nA) -> SurfaceModel
def fit_model(model, V, D_nA, D_err_nA, surface, *, bounds=models.BOUNDS) -> dict
    # keys: model, params {T, dV_V, alpha}, ci95 {name: (lo, hi)}, chi2, n, k, bic, at_bound [names],
    #       alpha_gt_1, pred_nA (array), resid_nA, V_used (biases where every model is in-domain)
def fit_all(V, D_nA, D_err_nA, surface, *, branch="full", models=models.MODELS) -> dict[str, dict]
    # branch: "full", "pos" (V > 0), "neg" (V < 0). All models are compared on the same V_used.
def select_model(fits, *, dbic_threshold) -> dict    # keys: best, dbic {model: value}, indistinguishable [models]
def m2_zero_bias_current_nA(fit, surface) -> float
def fit_radial(profile_rows, surface, *, models=("M1", "M2", "M3")) -> list[dict]   # T(r), dV(r), alpha(r)
DBIC_THRESHOLD: float               # calibrated on synthetic sweeps; documented in docs/notes_mechanism.md
```

Real-data fit table (written only after the user approves the radial maps):
`dataset{N}_{defect}_fits.csv`: `dataset, defect, channel, repeat, branch, r_core_scale,
r_core_nm, model, T, T_lo, T_hi, dV_V, dV_lo_V, dV_hi_V, alpha, alpha_lo, alpha_hi, chi2, n, k,
bic, dbic, at_bound, alpha_gt_1, M2_I0_nA, selected, indistinguishable_from`.

### Anomaly and fingerprint (Wave 3)

`results/candidate_windows.csv` (every tested window that passed the detection threshold in
at least one series, including rejected ones): `defect, V_lo_V, V_hi_V, n_bias, model, sign,
abs_I_change (enhanced/reduced), stat, threshold, p_global, consistent_repeats,
consistent_channels, consistent_sweeps, candidate, reason`.

`results/fingerprints.csv`: `defect, dataset, T, T_lo, T_hi, dV_V, dV_lo_V, dV_hi_V, alpha,
alpha_lo, alpha_hi, preferred_model, indistinguishable_from, r_core_nm, r_apparent_nm,
ring, ring_r_nm, n_candidate_windows, label, label_rule`.

Caches (blob_fit runs, bootstrap draws) go in `results/cache/`, which is git-ignored. Each notes
file covers: what was built, decisions and thresholds chosen, findings, open questions, and how
to run it.
