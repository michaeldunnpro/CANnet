# Auditor notes (Wave 1)

Every number below was produced by `python -m defect_iv.audit` and is in `results/audit/`
(`audit_summary.md` holds the full machine-written version, `gate_summary.md` the Gate tables).

## How to run

```
.venv/Scripts/python.exe -m defect_iv.audit            # ~6 min; uses cached blob_fit tracks and masks
.venv/Scripts/python.exe -m defect_iv.audit --refresh  # also reruns blob_fit (~65 s per dataset) and the masks
.venv/Scripts/python.exe -m pytest -q tests/test_audit.py
```

Caches: `results/cache/audit/blobfit_tracks_d{N}.json` (blob_fit tracks, run in-process exactly as
`blob_fit.main()` does) and `results/cache/audit/mask_d{N}.json` (the mask discs, extents and spot search).
Scratch exploration scripts are in the same folder (not part of the pipeline).

## What was built (`defect_iv/audit.py`)

- Contract functions: `defect_mask` (union of discs; the radius may be scalar or one per centre),
  `surface_current` (with `rows=`, plus an extra `block=` option and a `row_lag1` key),
  `row_bootstrap_mean` (ratio estimator over whole rows; `block>1` gives a circular block bootstrap),
  `estimate_offset`, `load_offsets` (reads the `adopted` rows), `load_surface_table`.
- Extras that Wave 2 can use: `blob_tracks(d)`, `track_position(track, acq_index)`,
  `mask_spec(d, scans)` / `mask_from_spec(scan, spec, scale)` (the dataset mask), `axis_stats`,
  `fast_axis_ratio(img)` (the new axis-order test), `loader_checks(d)`, `fit_noise_model`.
- Outputs: `dataset{1..4}_surface.csv` (contract columns), `offsets.csv`, `gate_summary.md`,
  `noise_model.csv`, `loader_checks.csv`, `audit_summary.md`, and figures `surface_iv_d{N}.png`,
  `noise_vs_bias.png`, `offsets.png`, `mask_example_d{N}.png`, `axis_test.png`. I opened and checked
  every figure.

## Decisions and thresholds

- **Offset: not corrected** (user decision 2026-12-16, contract). The `adopted` row is 0 ± 0, so
  `I_surface_nA == I_surface_raw_nA` and `err_tot` has no offset term. The measured estimates are separate rows.
- **Mask** = the union over the whole sweep of discs around every blob_fit hit of every track. The radius per
  track is max(15 nm, extent + 3 nm), where the extent is the radius beyond which the bias-stacked, normalised,
  same-sign radial contrast stays below 2% of its centre value. It is the median over scans with a centre
  contrast of at least 10 sigma, and comes from a line-flattened copy used for detection only. The extent uses
  the signed profile, so opposite-sign overshoots (streak steps) don't extend it.
- **Extra spots**: `synthetic.common.flatten_and_detect` (k_sigma 5) on trace+retrace averages over six bias
  groups. A detection more than 10 nm from every track hit would be masked at 15 nm. None were found.
- **10 nm scans**: same rule (floor 15 nm). With the defect at (4.5, 3.6) nm (D3) and (2.9, 0.1) nm (D4), every
  pixel is within 15 nm, so `n_surface_px = 0`, `I_surface_* = NaN` and `surface_valid = False`. The noise columns
  are then computed over the whole frame and include the defect's own structure.
- `surface_valid` needs ≥ 2000 px, ≥ 32 rows and a clipped fraction ≤ 5%.
- Gate (a) threshold: |I| / max(err_tot, |rep0 − rep1|) > 3.

## Findings

**Loader (independent raw igor2 reads).** All 327 files have labels CurrentTrace and CurrentRetrace at
layers 6 and 7, shape 256×256×8, ScanPoints = ScanLines = 256 and Fast = Slow size (86 or 10 nm). The note sizes
therefore cannot fix the axis order, so only the data test below can. Bias order and down/up pairing pass an
independent grouping. `io.load_dataset` agrees on bias, ScanDown and arrays (== raw.T·1e9) for every file.
The D1 single-scan step is MoS2_0025, +2.0 V, ScanDown 0.
- **"0 V" bias**: SurfaceVoltage is −6.3838e-16 V (D1, D3) and +6.3838e-16 V (D2, D4). That is exactly the float64
  result of 20 accumulated ±0.1 V steps from ±2 V, so the bias is zero to rounding.
- **Axis test that works at every bias.** First remove a smooth surface (Gaussian, 8 px). Then double-centre
  (all line means removed). Then take q = n·Σ_{k=1..8} ρ_k² of the autocorrelation along each axis. The ratio
  q(raw axis 0) / q(raw axis 1) is ≥ 4.09 on all 654 scan-channels (minimum at D4 −2.0 V; D1 28.9, D2 8.7,
  D3 10.1; median about 570–680). It is never below 1, so raw axis 0 (columns of `current_nA`) is the fast axis
  everywhere from −2 to +2 V. The old line-means test points the wrong way at 20 (D1), 20 (D2), 25 (D3) and
  23 (D4) biases, mostly −1.9 to −0.4 V and around 0 V. Reason: at low signal the pixel noise is anticorrelated
  along the fast axis (lag 1 −0.43, lag 2 −0.20, lag 3 +0.23; slow axis ≈ 0.00), and row streaks are weak.
- **Down/up orientation.** Unflipped beats flipped by a median of +0.99 (D1), +1.02 (D2), +0.30 (D3) and
  +0.47 (D4) in correlation. A comparison removing only line medians is biased: a fast-position background
  survives a slow-axis flip and gives about 0.7–0.8 in *both* orientations at −1 V. I also remove column medians.
  The test is ambiguous where there is no contrast: D1 −1.8…−0.6, −0.1, 0.0 V; D2 −1.6…−0.8, −0.2…+0.2 V;
  D3 −1.8…−0.5, −0.2…+0.5 V; D4 −1.7…−0.8, −0.2…+0.7 V. Where the flipped correlation is higher, both correlations are below 0.1 (22 pairs, all at no-contrast biases).
- **Clipping.** Largest |I|: 11.82 nA (D1, MoS2_0027, +1.9 V), 7.08 (D2), 7.54 (D3) and 5.77 nA (D4). There are no
  pixels at ≥ 19.95 nA and only one pixel within 0.1% of each file's maximum, so there is no pile-up and no
  clipping anywhere (`clipped_frac` = 0 in all rows). The ±20 nA rail itself cannot be confirmed from data that
  never reach it.

**Masks.** Track 0 is A (D1 mean (56.2, 55.4) nm; D2 (52.7, 51.1)) with an extent of 11 nm in both, so radius
15 nm. Track 1 is B (D1 (23.6, 28.1); D2 (20.1, 23.8)) with an extent of **26 nm** in both, so radius 29 nm. B has
a long same-sign halo: the normalised profile is 0.24 / 0.14 / 0.07 / 0.02 at 10.5 / 15.5 / 20.5 / 25.5 nm. That
is far larger than the "5–8 nm" in the prompt, and could also include a smooth large-scale gradient near the
frame edge. 53.3% (D1) and 56.5% (D2) of the pixels remain, and all 256 rows have surface pixels.
Sensitivity (radii ×0.67 / ×1.33): ≤ 0.17 pA at −1 V and −2 V (D1), ≤ 1.5 pA at −2 V (D2), 0.3–6 pA at +1 V,
and 0.07–0.25 nA at +2 V (2–4%). blob_fit tracks cover only part of each sweep: D1 acq 0–48, D2 28–81,
D3 0–60, D4 26–81. The D4 defect sits on the bottom edge (y = 0.0–0.9 nm).

**Offset (nA).** Measured with `zero_bias`; `combined` = the same value with an error that includes the largest
deviation of the other estimates.

| dataset | zero_bias | rep0 / rep1 | trace / retrace | (trace−retrace)/2 | smooth_fit (quadratic, 0<\|V\|≤0.3) | combined |
|---|---|---|---|---|---|---|
| 1 | −0.02078 ± 0.00001 | −0.02077 / −0.02079 | −0.02077 / −0.02078 | +0.00000 | −0.01899 ± 0.00026 | −0.02078 ± 0.00179 |
| 2 | −0.01975 ± 0.00004 | −0.01972 / −0.01978 | −0.01974 / −0.01977 | +0.00002 | −0.02045 ± 0.00017 | −0.01975 ± 0.00070 |
| 3 | −0.01975 ± 0.00002 | −0.01977 / −0.01974 | −0.01976 / −0.01975 | −0.00000 | −0.02010 ± 0.00009 | −0.01975 ± 0.00034 |
| 4 | −0.01925 ± 0.00004 | −0.01921 / −0.01928 | −0.01925 / −0.01925 | +0.00000 | −0.01948 ± 0.00016 | −0.01925 ± 0.00023 |

Repeats and channels agree to ≤ 0.07 pA within a dataset. The datasets differ by up to 1.5 pA (D1 vs D4), so one
offset per dataset is justified but one global offset is not. The trace/retrace half-difference is ≤ 0.02 pA, so the
offset doesn't depend on scan direction (no capacitive pickup). The quadratic cross-check fits badly
(χ²/dof 731–6430), which is why the `combined` error is 0.23–1.79 pA.

**Noise** (`noise_model.csv`, σ = a + b·|I|, robust fit in log σ). Use the per-polarity kinds:
- `px_negV`: a = 0.0063–0.0067 nA, b = 0.0004–0.010. Pixel noise is flat at negative bias.
- `px_posV`: a = 0.0056–0.0066 nA, b = 0.063–0.072 (D1/D2) and 0.12–0.14 (D3/D4, frame).
- `row_negV`: a = 0.00017–0.00031 nA, b = 0.004–0.009.
- `row_posV`: a = 0.0025–0.0026 nA, b = 0.12–0.15 (D1/D2).

The row noise is poorly described by |I| alone: median relative deviation 0.16–0.95, maximum up to 9.6.
Streaks are strongly correlated from row to row: the lag-1 correlation of row means has a median of +0.67 to +0.93
across bias ranges, except D4 near 0 V (+0.21). **As a result, the row bootstrap (contract) underestimates the SE
by ×2.6–3.9 (16-row blocks) and ×2.7–5.3 (32-row blocks)** at the Gate biases. The pixel noise is also not white
along the fast axis (see the lags above).

**Surface current** (trace, `I_surface_nA` = raw, ± row-bootstrap `err_tot`; rep0 | rep1):

| bias_V | D1 rep0 | D1 rep1 | D2 rep0 | D2 rep1 |
|---:|---:|---:|---:|---:|
| −2.0 | −0.05958 ± 0.00006 | −0.05997 ± 0.00010 | −0.07467 ± 0.00035 | −0.08082 ± 0.00025 |
| −1.5 | −0.05226 ± 0.00007 | −0.05302 ± 0.00006 | −0.05645 ± 0.00005 | −0.05615 ± 0.00006 |
| −1.0 | −0.05073 ± 0.00006 | −0.05104 ± 0.00005 | −0.05558 ± 0.00005 | −0.05565 ± 0.00005 |
| −0.5 | −0.04655 ± 0.00005 | −0.04765 ± 0.00004 | −0.03525 ± 0.00014 | −0.03829 ± 0.00009 |
| −0.3 | −0.03442 ± 0.00005 | −0.03615 ± 0.00012 | −0.02683 ± 0.00005 | −0.02607 ± 0.00003 |
| 0.0 | −0.02078 ± 0.00001 | −0.02077 ± 0.00001 | −0.01971 ± 0.00001 | −0.01977 ± 0.00001 |
| +0.5 | +0.03136 ± 0.00082 | +0.01321 ± 0.00051 | −0.00780 ± 0.00041 | +0.00146 ± 0.00038 |
| +1.0 | +0.81681 ± 0.00965 | +0.73581 ± 0.00868 | +0.14034 ± 0.00163 | +0.13400 ± 0.00156 |
| +2.0 | n/a (no down scan) | +6.47622 ± 0.07813 | +4.02015 ± 0.03810 | +3.91295 ± 0.06091 |

D3/D4 have no valid surface. Frame means at −1 / +1 V (rep0): D3 −0.06135 / +0.04615; D4 −0.06764 / −0.00316 nA.
The trace − retrace difference of the surface has a median of 0.07 pA (D1) and 0.12 pA (D2), with maxima of
0.091 and 0.018 nA, both at high positive bias. D1 and D2 differ strongly at positive bias (+1 V: 0.74–0.82 vs
0.13–0.14 nA), and D1 rep0 − rep1 at +1 V is 0.081 nA (10%).

**Gate, two ways** (from `gate_summary.md`). Raw means the adopted offset of 0. Corrected means the zero_bias
offset subtracted, with the combined offset error in err_tot. Trace values are shown; the retrace values are in
the file.

| D | V | rep | raw I ± err_tot (z) | corrected I ± err_tot (z) | rep0−rep1 |
|---|---:|---:|---|---|---:|
| 1 | −2 | 0 / 1 | −0.05958 ± 0.00006 (−963) / −0.05997 ± 0.00010 (−580) | −0.03880 ± 0.00179 (−21.7) / −0.03919 ± 0.00179 (−21.9) | +0.00040 |
| 1 | −1 | 0 / 1 | −0.05073 ± 0.00006 (−821) / −0.05104 ± 0.00005 (−1108) | −0.02995 ± 0.00179 (−16.7) / −0.03026 ± 0.00179 (−16.9) | +0.00031 |
| 2 | −2 | 0 / 1 | −0.07467 ± 0.00035 (−213) / −0.08082 ± 0.00025 (−317) | −0.05492 ± 0.00078 (−70.5) / −0.06106 ± 0.00074 (−82.4) | +0.00615 |
| 2 | −1 | 0 / 1 | −0.05558 ± 0.00005 (−1123) / −0.05565 ± 0.00005 (−1126) | −0.03583 ± 0.00070 (−51.4) / −0.03590 ± 0.00070 (−51.4) | +0.00007 |

- (a), raw: True in D1 (smallest |I|/noise 118.2) and D2 (11.7, set by the 6.2 pA repeat difference at −2 V).
- (a), corrected: True in D1 (16.7) and D2 (8.6).
- (b), with the measured zero_bias offset: |offset|/|I| = 0.41 (D1, −1 V), 0.355 (D2, −1 V), 0.025–0.028
  (D1, +1 V) and 0.141–0.147 (D2, +1 V), so it is True in D1 and D2.
- D3/D4 are not evaluated (no surface).

## Where the data contradict the contract, io.py or the prompt

1. Contract "Row streaks … checked at +1 V via the variance of line means": the conclusion holds, but that test
   inverts at 20–25 biases per dataset. Use `audit.fast_axis_ratio`.
2. Contract orientation numbers (flipped 0.51–0.63): these depend on preprocessing. With line offsets removed
   only, the flipped correlation is 0.7–0.8 at low bias because of a fast-position background. The result
   "no flip" stands wherever there is contrast.
3. Prompt "defects 5–8 nm in radius": the contrast reaches about 11 nm (A) and about 26 nm (B) at the 2% level.
4. The contract mandates a row bootstrap. Row means are correlated (lag 1 ≈ 0.7–0.9), so that SE is 2.6–5× too
   small. Wave 2 likelihoods should use a block bootstrap (`block=16` or `32`) or the repeat scatter.
5. `io.py`: no problems found.

## Open questions

- Should Wave 2 use the block bootstrap (`row_bootstrap_mean(..., block=16)`) instead of the contract's row
  bootstrap? This needs a lead decision, because it changes the contract's error definition.
- Is B's 26 nm halo real, or a large-scale surface gradient near the frame edge? Feature 1's same-row surface
  will show it.
- D3/D4 −2 V frames show a dark circular feature near (8, 2) nm, away from the tracked centre. I did not
  investigate it.
- blob_fit finds no defect at strongly negative bias (D1 after acq 48, D2 before 28). The masks rely on the
  union of the other hits plus the radius margin; the bias-averaged search at −2…−1.5 V found B within 3.3 nm
  of its hits.
