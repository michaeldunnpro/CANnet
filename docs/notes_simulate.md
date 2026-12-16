# Simulator notes (Wave 1)

Files: `defect_iv/models.py`, `defect_iv/simulate.py`, `tests/test_models.py`, `tests/test_simulate.py`,
`results/sim/`. Run `python -m defect_iv.simulate` (≈ 20 s, needs Dataset 1 for the comparison panels;
`--no-real` skips them). Tests: `.venv/Scripts/python.exe -m pytest -q tests/test_simulate.py tests/test_models.py`
(34 tests, ≈ 8 s).

## API

`models.py` (pure functions, imported by Wave 2)
- `MODELS`, `BOUNDS`, `PARAMS[model]`, `n_params(model)`, `uses(model, p)`.
- `predict(model, S, V, *, T, dV_V, alpha)`. Parameters a model doesn't use are ignored. Everything broadcasts.
- `s_argument(model, V, ...)` returns the biases where S is evaluated (V, V - dV or αV). Use it to drop points that would need S extrapolated.
- `profile_g(r, sigma)`, `radial_params(r, sigma, T, dV_V, alpha)` (contract profiles) and `predict_radial(model, S, V, r, sigma, ...)`.
- Degeneracies are tested: power-law S gives M3(α) = M1(T = α^p), exponential S gives M2(dV) = M1(T = e^(-k dV)). M2 at 0 V gives S(-dV) ≠ 0. Without offset correction S(0) ≈ -0.021 nA, so compare that number with S(0), not with 0.

`simulate.py`
- `SimConfig` holds every knob. Its parts are `DefectSpec` (model, T, dV_V, alpha, sigma_nm, `sigma_neg_nm`, `RingSpec`, `InGapSpec`), `DriftSpec` and `NoiseSpec`.
- `make_sweep(cfg, seed) -> SimSweep(scans: list[io.Scan], truth: SimTruth)`. Scans go through `io.assign_steps`, so step/repeat/has_repeat semantics are the real ones. `current_nA` is raw signed current: mechanism, ring, in-gap, offset, noise, then clip.
- `SimTruth` holds per-scan `centre_nm[i, k]`, `centre_t_s` and `centre_row` (the trace, at the defect's centre row), `t_start_s`, `clipped_frac[i, ch]` and `gain_steps`. Methods: `S(V)`, `D(V, k, r)`, `D_mech`, `in_gap_dI`, `in_gap_enhances(k)`, `centre_at(t, k)`, `drift_at(t)`, `summary()` and `from_config(cfg)`.
- `make_cases(n, seed, kind="mixed"|"null"|"ingap", ranges=CaseRanges(...), surface=, noise=, **SimConfig fields)`, `iter_cases(...)` (same sweeps, one at a time) and `case_config(i, seed, kind)` (config only, no render). Case i doesn't depend on n. **Null case i and ingap case i are matched pairs**: identical defects, drift and noise seed, differing only in the feature.
- `default_surface_iv(offset_nA=0)`, `surface_iv_from_table(rows | path)`, `load_surface_iv(dataset)` (falls back to the default with a warning), `load_noise_model(dataset)`, `noise_sigma(nz, V, I)` and `core_mean_noise_nA(cfg, V, I, sigma)`.

## Frame (offset)

This follows the contract after the user's decision: the adopted offset is 0, so **S is the raw Dataset 1 surface table** (S(0) = -0.021, S(-1) = -0.051, S(+1) = +0.77, S(+2) = +6.3 nA) and `offset_nA = 0`. The mechanisms act on the same current the analysis fits. To simulate a genuine instrument offset that the analysis leaves in, use `surface=default_surface_iv(MEASURED_ZERO_BIAS_NA)` with `SimConfig(offset_nA=-0.0205)` (or `CaseRanges(offset_nA=(-0.024, -0.017))`).

## Defaults (measured by me on Dataset 1 in Step 0; superseded by the auditor's numbers when present)

- S(V) is a smoothing spline in asinh(I / 0.01 nA) through the 41-bias surface table. Monotonicity is not forced: the table really has +1.9 V > +2.0 V. Beyond ±2 V it is extrapolated with the secant slope of the last 0.5 V; don't fit there.
- Noise is σ = a + b|I| with **separate branches**. In Dataset 1 the noise grows with |I| only for V > 0:

  | | a | b (V > 0) | b (V ≤ 0) |
  |---|---|---|---|
  | pixel | 0.0064 nA | 0.073 | 0.009 |
  | row | 0.0003 nA | 0.10 | 0.008 |

  `load_noise_model` reads the auditor's `px_posV`/`px_negV`/`row_posV`/`row_negV` rows (they agree with mine) and `main()` uses them. Other noise settings:
  - Row streaks: AR(1) between rows (ρ 0.7), correlated 0.9 between trace and retrace, with a per-scan amplitude that is log-normal (sd 0.35).
  - Bursts: 0.3 per scan, 1-8 rows, 3-8 σ.
  - Tip-change gain steps: 0.15 per scan, sd 10%.
  - Pixel texture: blue MA(1) (θ = -0.5) at the floor and red AR(1) along the fast axis (ρ 0.9) for the |I| part. Measured lag-1 correlation: -0.41 at negative bias, +0.91 at +1 V.
- Drift: vx = -0.0032 nm/s, vy = 0.0005 nm/s, ax = 1e-6 nm/s², random walk 0.001 nm/√s. It is applied per row in acquisition time.
- Timing: 15.625 lines/s, 2.3 s gap between scans, `saved_at` = end of scan rounded to 1 s. Truth times are exact.
- The default config is D1-like *by eye only*: A is M3 α = 0.75, B is M3 α = 0.8 plus a ring (2.6 nm radius, +0.3|S|) at -1.9 and -2.0 V. **This is not a fit.**

## Random ranges (`CaseRanges`)

| Parameter | Range |
|---|---|
| Frame | 86 nm, 256 px, 2 defects ≥ 25 nm apart and ≥ 12 nm from the edge (10 nm: 1 defect near the centre, drift × 0.25) |
| Models | block-balanced over 6 consecutive cases for defect A; B is a different model, uniform |
| T | log-uniform 0.25-4, excluding 0.8-1.25 |
| \|dV\| | 0.1-0.6 V, random sign |
| α | 0.5-1.3, excluding 0.9-1.1 |
| σ | 3-5.5 nm (10 nm frames: 2-5 nm) |
| `sigma_neg` | off by default (`p_sigma_neg = 0`) |
| Ring | p = 0.3, radius 1.6-2.5 σ, width 0.3-0.6 σ, ±0.05-0.3 \|S\|, at -2.0 V or at -1.9 and -2.0 V |
| In-gap | mixed cases p = 0.5, one defect; centre -1.7 to +1.7 V, FWHM 0.2-0.5 V, SNR log-uniform 3-30 (relative to the single-scan core-mean noise at the centre bias; `core_mean_noise_nA` was checked to within 15% against rendered sweeps); 20% "reduce" |
| Sweep | direction 50/50; first scan dropped with p = 0.25 |
| Drift | v ±0.005 nm/s, a ±2e-6 nm/s², random walk 0-0.003 nm/√s |
| Noise | `noise_scale` 1 |

Cost: a 256 px sweep takes about 3 s and holds about 86 MB. For 200 cases use `iter_cases`, which takes about 10 min.

## Comparison with real data (`results/sim/`)

- `noise_sim_vs_real.png` / `.csv`: surface level, pixel noise and row noise against bias, simulated and real D1, measured the same way. They agree on both branches. The exception: at +0.1 to +0.2 V the auditor's row a = 0.0025 nA gives streaks about 5x too strong (real 0.0004-0.0006).
- `montage_sim_vs_real.png` (same grey scale per pair) and `lineprofiles_sim_vs_real.png`: the streak look and noise level match. Remaining differences:
  1. Real cores are cusp-like (sharp centre with broad shoulders), not Gaussian.
  2. Real spots shrink strongly at V < 0 (σ about 1.2-1.5 nm by eye; the knob is `sigma_neg_nm`).
  3. Real B at -2 V has a dark core inside a bright ring, which none of my simple models gives.
  4. Real frames have broader slow-axis bands and slight fast-axis smear behind defects.
  5. Real data show some static surface texture at +0.6 V (repeat correlation 0.3); the simulation has none.
- `true_S_and_D.png`: S and the true D for the default config and six random cases. `case_examples.png`: null, mixed and ingap cases.

## Findings and issues for the lead

1. **`io.Scan.clipped()` hard-codes `io.CLIP_NA`**, so downstream code can't see a lowered simulated rail. Suggest `clipped(ch, clip_nA=None)` or a `clip_nA` field. Until then use `truth.config.clip_nA` or `truth.clipped_frac`.
2. Trace and retrace streaks are 0.77-0.97 correlated in real data. A trace-plus-retrace agreement is therefore not independent evidence (Wave 3 candidate rule).
3. Pixel noise at high current is strongly correlated along the fast axis. Within-row pixel counts overstate N, so bootstrap whole rows.
4. With no offset correction, any T ≠ 1 predicts a contrast of (T - 1)·S(0) at 0 V, e.g. +0.011 nA for T = 0.45. Real D1 shows |ΔI| ≤ 0.001 nA at 0 V for both defects (r < 2 nm). This bears on the offset decision; I haven't changed the convention.
5. The contract says "positive bias gives positive current", but uncorrected D1 current is negative up to about +0.35 V. `InGapSpec(sign="enhance")` adds current with the sign of V; `truth.in_gap_enhances(k)` reports what happens to |I|.
6. The D2 surface differs strongly from D1 (S(+1) = 0.11 against 0.77 nA). Calibrations run with D1's S may not transfer; pass `surface=load_surface_iv(2)`.
7. By eye, defect A looks like M3 with α ≈ 0.75 except at -2 V. This is a hint, not a result.

## Limitations

- g(r) is Gaussian and has one σ per branch.
- The surface is the same in every case.
- No hysteresis, and no S change between the first and later scans.
- The real-background option (`NoiseSpec.background_dir`) is only tested on synthetic npz files; I didn't run `sort_spots.py`.
- The 10 nm-frame settings (drift scale, σ range) are guesses.
