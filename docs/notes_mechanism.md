# Mechanism-fit notes (Wave 2, Feature 2)

Files: `defect_iv/mechanism.py`, `tests/test_mechanism.py`, `results/mechanism/`, cache in
`results/cache/mechanism/`. Calibrated on synthetic sweeps (below), then run on the real Datasets 1
and 2 (defects A, B) after the user approved the maps (contract decisions 6-10). D3/D4 are not fitted
(see "Real data").

## How to run

```
.venv/Scripts/python.exe -m defect_iv.mechanism                 # real data: D1, D2 x A, B (~15 min, 5 workers)
.venv/Scripts/python.exe -m defect_iv.mechanism --figures-only  # redraw the real-data figures + comparison
.venv/Scripts/python.exe -m defect_iv.mechanism --synthetic     # 320 synthetic cases, seed 0 (~14 min, 5 workers)
.venv/Scripts/python.exe -m defect_iv.mechanism --synthetic --n-cases 60 --extractor private   # quick check
.venv/Scripts/python.exe -m pytest -q tests/test_mechanism.py   # 39 tests
```

Real data: D(V), S(V) per scan, channel and radius/surface variant are cached in
`results/cache/mechanism/real_d{N}_{defect}_b2000_s0.json`, keyed on the sha1 of the inputs (the
dataset's centres table, the defect's `core_radius.csv` row, the auditor's mask, the adopted-offset row), so regenerated
inputs re-extract automatically; `--refresh` forces it. `--no-radial` skips the per-bin fits.
Synthetic: `--extractor auto` (default) uses `radial.core_current` when it imports, else the private
stand-in; cases are cached in `results/cache/mechanism/cases_{radial|private}/` (`--refresh`
re-renders). Synthetic outputs: `calibration_cases.csv`, `coverage.csv`, `threshold_scan.csv`,
`confusion.csv`, `calibration_summary.json`, `calibration.png`, `fit_demo_case*_*.png`. Note: a
`--synthetic --n-cases 40` run overwrites these with 40-case numbers.

## What was built

Contract interface: `SurfaceModel` (`domain_V`, `__call__`, `err`, `draw`, plus `basis`), `smooth_surface`,
`fit_model`, `fit_all` (branch `full`/`pos`/`neg`), `select_model`, `m2_zero_bias_current_nA`, `fit_radial`,
`DBIC_THRESHOLD`, `fit_offset_nA`, `main`. Extras the lead will need for real data: `extract_series`
(D, S per bias from scans with any extractor), `repeat_excess_frac` + `apply_excess` (the error model
below), `fit_series` (surface + fit_all + select in one call), `fit_table_rows` (the contract's
`dataset{N}_{defect}_fits.csv` rows), `plot_fit` (the fit figure), `core_current_private` (fallback
extractor with the same keys and disc semantics as `radial.core_current`; used only when radial
doesn't import, and for the cross-check below; the final calibration uses `radial.core_current`).

### Frame (offset)

The fit uses S − I0 and D − I0. `fit_offset_nA(d)` returns the `combined` row of
`results/audit/offsets.csv` (D1: −0.02078 ± 0.00179 nA). For simulations (id ≥ 100) it returns the true
offset plus one Gaussian draw of a realistic error, by default Dataset 1's combined error (0.00179 nA,
the largest of the four), so the calibration carries a real offset error. The offset is attached to the
`SurfaceModel` (`smooth_surface(..., offset=(I0, err))`) and `fit_model` subtracts the same value from D,
so they can't get out of step. The I0 error enters the residual covariance as one common term,
var(I0) u uᵀ with u_i = T Σ_j L_ij − 1 ≈ T − 1: it cancels for T = 1 and is fully correlated across biases.
Fit outputs carry `offset_corrected`, `I_offset_nA`, `I_offset_err_nA`.
Calibration frame: `simulate.default_surface_iv(MEASURED_ZERO_BIAS_NA)` with
`CaseRanges(offset_nA=(-0.024, -0.017))`, `kind="null"` (no in-gap features; rings at −1.9/−2.0 V stay
on with the simulator's p = 0.3, as a realistic model violation).

### Surface model

Interpolating cubic spline of y = asinh(S / s) against V (s = median |S| of the points; 0.032 nA for
the calibration surface, deliberately not the simulator's own 0.01 nA), S_model = s sinh(y). Not
monotonic. `domain_V` = measured range; any evaluation outside raises `DomainError`.
Why this form:
- A spline in linear current has 3-5 % interpolation error at the turn-on knee (+0.4…+0.7 V), up to
  3.3σ at realistic errors. In asinh space the error is ≤ 0.2σ (≤ 0.6σ when the asinh scale is off by 2-3×).
- Smoothing doesn't work: the exponential branch is so curved on a 0.1 V grid that every λ that smooths
  at all biases S by more than its noise (GCV on synthetic S picks interpolation anyway). With the
  inflated errors of the final error model GCV did smooth, which biased every model and broke the
  cancellation of the scan-level noise shared by D_i and S_i (true-model χ²/n rose to ~6). So the
  default is interpolation; `lam="gcv"` or a number is still available.
- `basis(x)` = exact linearisation dS_model(x)/dS_j, used to propagate the S errors. `err(V)` is the
  1σ of S_model, `draw(rng)` moves the points by their errors and keeps the same spline operator.

### Likelihood

Every model is D_i = T · S_model(x_i), x_i = V_i, V_i − dV or αV_i (`models.s_argument`). With
L = basis(x), the residual r = (D − I0) − T S_model(x) has covariance

    C = diag(var D) + T² L diag(var S) Lᵀ − T (M + Mᵀ) + var(I0) u uᵀ,
    M[i, k] = cov(D_i, S_j(i)) · L[k, j(i)]

where S_j(i) is the S point measured on the same scan (and the same rows) as D_i, and
cov(D_i, S_i) = (var D + var S − var(D − S)) / 2 from the joint bootstrap errors (`cov_from_errors`).
This is how "noise in S counts": S errors are propagated exactly through the (linearised) spline, and
the D–S correlation from the shared rows is kept. Objective: χ² = rᵀ C(θ)⁻¹ r, the profile likelihood
over the true S values (York / effective-variance form). I first used the marginal likelihood
(χ² + ln det C). It is wrong here: the S part of C grows as T², so ln det C rewards small T, and on an
exponential S the M1+M2 fit slid along its degenerate ridge to T = 0.23 and beat the true M2 by
ΔBIC 15. BIC = χ² + k ln n.

**95 % intervals:** profile likelihood, Δχ² = 3.84, other parameters re-optimised (T profiled inside,
the S-argument parameter on a 41-point grid plus Brent polish). Intervals that reach a bound end at the
bound and are flagged (`ci_at_bound`). Not rescaled by χ²/dof.

### Error model (the key calibration finding)

The contract's block-16 bootstrap errors alone are not honest for a defect core:

| pull width (robust; 60 cases, private extractor) | D | S | D − S |
|---|---|---|---|
| block-16 bootstrap only | 0.99 | **2.14** | 0.80 |

- **S is underestimated ~2.1×.** The core spans only 20-40 rows, i.e. 1-3 blocks of 16. Checked with a
  pure AR(1) streak (ρ = 0.7): a block-16 bootstrap over a 20 / 30 / 40 / 64-row window gives 0.15 / 0.36 /
  0.38 / 0.60 of the true variance (`results/cache/mechanism/scratch/cbb.py`). The radial agent found
  the same degeneracy for small bins (docs/notes_radial.md, point 2).
- **Heavy tails:** the simulator's tip-change gain steps (0.15 per scan, sd 10 %) and bursts move D and
  S of one scan together by up to ~17 % (e.g. −0.6 V in case 0 B: 100σ on the bootstrap errors). The
  real data show the same scale between repeats (D1 +1 V: 10 %; D2 −2 V: 8 %). No within-scan bootstrap
  can see this.

Fix (no fudge factor fitted to the residuals): two scan-to-scan terms on top of the bootstrap
covariance, measured from the **two repeat scans** of the same series (`repeat_excess_frac`), per
bias branch (V > 0 and V ≤ 0), by the method of moments over the biases that have both repeats:

- f (common, multiplicative): each scan's current × (1 + e), sd(e) = f, the same for D and S:
  var D += f² Dc², var S += f² Sc², cov += f² Dc Sc. It covers gain steps and the proportional streak
  variance the block bootstrap misses, with the right D–S correlation. For M1 at the measured biases it
  cancels exactly (D − T S is unchanged by a common gain).
  f² = Σ_{X∈{D,S}} Σ[(X0 − X1)² − e0² − e1²] / Σ_{X} Σ[X0² + X1²].
- g (core only): extra independent D noise with sd g |Sc| (streak left over because core and surface
  weight the rows differently, bursts, centre scatter). Estimated the same way from the repeat
  differences of D − S after f.

At negative bias |S| is nearly constant, so the "proportional" terms act as additive ones there. I also
tried rescaling the streak part with a frame-level block-16 bootstrap (correct S pulls, 1.09). It needed
a model of how strongly the streak in the core follows the surface, broke the D − S variance (pulls
0.55, coverage of dV/α fell to ~80 %), and is redundant with f and g. I removed it.

This needs both repeats. Real D1 +2.0 V has a single scan; it simply doesn't enter the f, g estimate.

### V_used (no extrapolation)

All models in one `fit_all` share the biases V_used, and every S argument lies inside `domain_V`:

1. Inner set: branch biases where every model is in-domain for any parameter inside the bounds
   (|V| ≤ 1 V for the default bounds and a ±2 V surface). Fit all models there, with intervals.
2. First V_used: branch biases where every *competitive* model (ΔBIC ≤ 10 on the current set,
   `DBIC_TRIM`) stays in-domain over its whole 95 % interval box.
3. Refit all models on V_used, parameters restricted to in-domain values. New V_used = old ∩ the
   in-domain set of the new boxes; a competitive model whose interval reaches the domain restriction
   also drops the outermost bias on that side. V_used only shrinks after step 2, so the loop terminates
   (≤ 8 refits); `vused_history` records the sizes.

Non-competitive models are fitted on the same V_used with their parameters restricted
(`domain_limited`). A first version without the shrink-on-limit rule left one true M3 (α = 1.25) pinned
at α = 2/1.8 with χ²/n = 90.

### Model selection

`select_model`: best = lowest BIC; `within` = models with ΔBIC < threshold; parsimony: a model in
`within` that strictly contains another member (M1+M2 ⊃ M1, M2, M0; M1+M3 ⊃ M1, M3, M0; M1/M2/M3 ⊃ M0) is
dropped. If one model remains it is `selected`; otherwise `selected = "not distinguishable"` and
`indistinguishable` lists the remaining non-nested models. Without the parsimony rule a nested superset
is always within ln n ≈ 3.7 of the true model, so nothing would ever be "selected" at ΔBIC < 6.
Degeneracies are tested: power-law S (M3 data) gives "not distinguishable" {M1, M3}; exponential S (M2
data) gives {M1, M2}, with T = e^(−k dV).

## Calibration results (final run: `radial.core_current`, 320 cases, seed 0)

`python -m defect_iv.mechanism --synthetic --n-cases 320 --workers 5` → 640 synthetic defects (2 per
case; trace, repeat 0 fitted; repeat 1 used only for f, g), full branch, 0 failed fits, 805 s with 5
workers. Cases are seeded per case, so cases 0-199 reproduce the earlier 200-case run exactly (T 205/209,
dV 132/138, α 130/132); the 120 new cases bring dV and α above the prompt's 200. Extraction as the real
analysis will do it: `radial.core_current` (same-row surface weighted like the core, joint block-16
bootstrap, max(block, row) SE), core radius = the true half-contrast radius √(2 ln 2) σ, centres =
truth + 0.3 nm Gaussian jitter per axis, the other defect excluded and every defect's disc
(max(15 nm, 4σ)) masked from the surface.

**What the coverage is against.** Truth for coverage = the **pseudo-true** parameter: the true model
fitted to the noise-free core-mean current (true S, same V_used, the fit's error weights). The core mean
dilutes the centre value (for M1 exactly T_eff = 1 + (T − 1)·mean g over the core), so the centre
parameter itself is not recoverable from a core mean without σ. Against the generating (centre)
parameters the intervals cover **0/323 (T), 0/223 (dV), 0/211 (α)**. So the real-data T, dV and α are
**core averages** over r ≤ r_core, not values at the defect centre, and are smaller in magnitude
(closer to neutral) than the centre values. **Only the full branch is calibrated**; the pos/neg branch
fits, the bright-window fits and the radial per-bin fits use the same likelihood and error model but
have no coverage run of their own.

**Coverage of the 95 % intervals** (`coverage.csv`; Wilson 95 % range in brackets):

| parameter | all | by true model |
|---|---|---|
| T | 313/323 = 96.9 % [94.4, 98.3] | M1 97/97, M1+M2 114/121, M1+M3 102/105 |
| dV | 210/223 = 94.2 % [90.3, 96.6] | M2 96/102, M1+M2 114/121 |
| α | 206/211 = 97.6 % [94.6, 99.0] | M3 102/106, M1+M3 104/105 |

Close to nominal (T and α slightly conservative). The true model's χ²/n has median 0.64 (90 % quantile
1.59, 99 % 6.1; 200-case run 0.64 / 1.55 / 3.95). No true-model fit ended on a bound or on the domain
restriction. V_used: median 38 biases, minimum 26. Fitted excess terms: f_pos median 0.019 (IQR
0-0.042), f_neg 0.007 (0-0.024); g was 0 in 95 % (pos) and > 99 % (neg) of series (the radial
extractor's errors already cover the D − S part).

**Confusion table** at ΔBIC 6 (`confusion.csv`, rows = true, columns = selected):

| true \ selected | M0 | M1 | M2 | M3 | M1+M2 | M1+M3 | not distinguishable |
|---|---|---|---|---|---|---|---|
| M0 | 109 | 0 | 0 | 0 | 0 | 0 | 0 |
| M1 | 0 | 97 | 0 | 0 | 0 | 0 | 0 |
| M2 | 0 | 0 | 95 | 0 | 7 | 0 | 0 |
| M3 | 0 | 0 | 0 | 105 | 0 | 1 | 0 |
| M1+M2 | 0 | 0 | 0 | 0 | 121 | 0 | 0 |
| M1+M3 | 0 | 0 | 0 | 0 | 0 | 105 | 0 |

The 7 M2 → M1+M2 cases all have |dV| = 0.50-0.59 V and the true M2 is worse by ΔBIC 20-58, so no
threshold fixes them. In the core mean the shift varies from dV (centre) to dV/2 (r_core). Averaging
S over that range of shifts is not a single rigid shift, and an extra amplitude factor fits it better.
This is what a core-mean fit of a real rigid shift will also show. 3 of the 7 have a ring.
M3 → M1+M3 (case 43 A, α = 0.64): ΔBIC 8.9.

**Threshold scan** (`threshold_scan.csv`; wrong = a single model selected that isn't the true one):

| ΔBIC threshold | 2 | 4 | 6 | 8 | 10 | 15 | 20 | 30 |
|---|---|---|---|---|---|---|---|---|
| wrong / unique | 17/638 | 11/638 | 8/640 | 8/640 | 7/640 | 7/640 | 6/640 | 4/640 |
| 95 % upper bound | 4.2 % | 3.1 % | 2.4 % | 2.4 % | 2.2 % | 2.2 % | 2.0 % | 1.6 % |
| true model in reported set | 97.0 % | 98.0 % | 98.8 % | 98.8 % | 98.9 % | 98.9 % | 99.1 % | 99.4 % |

**DBIC_THRESHOLD = 6** (kept from the starting value). Rule: the wrong-selection rate's 95 % upper
bound must stay ≤ 5 %. With 320 cases it holds at every threshold scanned (ΔBIC 2: 4.2 %; in the
200-case run ΔBIC 2 failed at 5.2 %). Going from 6 to 4 raises wrong selections from 8 to 11 of 640, so there's no reason
to move. Caveat: the synthetic surface is neither a power law nor an
exponential, and the true parameters stay away from neutral (T ∉ 0.8-1.25, α ∉ 0.9-1.1, |dV| ≥ 0.1 V),
so "not distinguishable" almost never happens here (2 of 640 at ΔBIC 2-4). The threshold is calibrated
for *wrong* selections, not for how often ties are reported on real data.

Figures (opened and checked): `calibration.png` (interval pulls per parameter against N(0, 1); confusion
heat map), `fit_demo_case0_B.png` (true M3, α = 1.25: V_used trimmed to ±1.6 V, M3 and M1+M3 tie
within ΔBIC 0.1 and parsimony picks M3), `fit_demo_case1_B.png` (true M1+M3), `fit_demo_case2_A.png`
(true M2, dV = 0.50, with a ring; M1+M2 within ΔBIC 1.7, parsimony picks M2). The fit figure
(`plot_fit`) has three panels: S, D and all model curves (symlog current); the contrast D − S_model with
the model contrasts; normalised residuals against bias.

**Cross-check with the private extractor** (`core_current_private`: plain block-16 SE, no single-row
maximum, no pixel floor, surface not weighted like the core; the first 200 cases only, not rerun at 320, same fits, run from
`results/cache/mechanism/scratch/xcheck_private.py`): coverage T 193/209 = 92.3 %, dV 124/138 = 89.9 %,
α 125/132 = 94.7 %; wrong selections at ΔBIC 6: 15/396 (3.8 %, upper 6.2 %); 12 of 68 true-M0 defects
got another model or a tie. So the honest calibration above holds for `radial.core_current`, whose
errors are more conservative, and **not** automatically for any extractor. If `radial.core_current`'s
error treatment changes (max(block, row), floors), rerun this calibration.

## Real data (Datasets 1 and 2): method

**D3 and D4 are not fitted.** Their 10 nm frames have no defect-free surface (`core_radius.csv`
surface_kind `frame_edge`), so S is not a surface reference and the absolute T, dV and α are undefined:
- D3 defect C: no absolute T/dV/α (no valid surface; frame_edge reference only).
- D4 defect C: no absolute T/dV/α (no valid surface; frame_edge reference only).

Pipeline (`run_real`, `extract_real`, `_fit_real_job`):
- **Centres** `tracking.load_centres(d)`: every frame's own fit (decision 4; decision 8 was reverted to a
  sensitivity), interpolated centres with the gap-length error floor (decision 11). **Masks**
  as `radial.analyse_defect`: the auditor's dataset mask plus discs (auditor radius: A 15 nm, B 29 nm)
  around both defects form the surface exclusion; the other defect's disc is also cut from the core.
- **D, S** from `radial.core_current` (block-16 bootstrap, 2000 resamples, seed 0) per scan and channel,
  for five variants: core radius = the rule `r_core_nm` (primary), 0.5x, 1.5x, and `r_core_negV_nm`
  (`radius_variant` rule / 0.5x / 1.5x / negV), all with the same-row surface; plus the rule radius with
  the local annulus surface (`surface="annulus"`, inner radius `radial.ANNULUS_R_IN_NM`, outer 30 nm).
- **Offset** `real_offset_nA(d)` = `combined - adopted` from `results/audit/offsets.csv` (error = the
  combined row's), subtracted from D and S, error common to both. `radial.core_current` already removes
  the `adopted` offset, so subtracting `combined` again would double-count it if `adopted` ever became
  non-zero. Today adopted = 0, so this changes no number. The extraction cache stamp includes the
  dataset's adopted-offset row, so a change there forces re-extraction. (`fit_offset_nA` still returns
  `combined`, as the contract says; it is the right value for raw-frame inputs and for simulations.)
- **Series**: every (channel, repeat) is fitted on its own (decision 7: trace and retrace are not
  independent evidence). Error model = block-16 + the repeat terms f, g per branch, estimated per
  (variant, channel) from that channel's two repeats.
- **D1 +2.0 V** exists only in repeat 1 (file 0024 missing). It cannot give a repeat difference, so it
  does not enter f, g (only biases measured in both repeats do). It is still fitted in the repeat-1 series,
  with the positive branch's f, g, and is listed in the column `single_repeat_V`.
- **D2 acq 0 and 1** (both -2.0 V, anomalous junction state, decision 9) are excluded from the main
  fits, from f, g and from the radial fits; a sensitivity run of the primary variant keeps them
  (`includes_d2_acq01 = yes`; `no` = main; `n/a` for D1).
- Biases with > 5 % of the core clipped or `valid` false are dropped (`excluded_V`); none were.
- **Branches** full, pos, neg; all six models; `fit_all`'s V_used rule; `select_model` at ΔBIC 6.
  One change made during the real run: the V_used shrink now stops before it would leave fewer biases
  than the largest model needs (k + 2); the limited parameter is flagged `(domain)` in `at_bound`. No
  calibration result changes (in the synthetic run such a shrink would have been a failed fit; there were none).
- **Fitted-centres check** (`centres = fitted_only`, primary variant): D is fitted only at biases whose
  centre is `fitted` (not interpolated); S still uses every bias. This tests the interpolated D1/D2
  centres at -1.8..-0.5 V. B's negative branch then has only 3 biases in the inner set (-0.4..-0.2 V)
  and fails (`status failed: M1+M2: only 3 usable biases`; D1 all four series, D2 repeat 1).
- **Centre sensitivity** (primary variant, all branches; `centres` column): `interp+xerr` / `interp-xerr`
  move this defect's interpolated (non-`fitted`) centres by +/- `x_err_nm` in x (decision 11); for D2 A,
  `anchored` takes the -2.0..-1.8 V centres from `results/tracking/dataset2_anchored_sensitivity.csv`
  (A = B + separation, decision 8 as a sensitivity). The other defect's exclusion disc stays at its main
  centre. Main rows have `centres = all`.
- **Radial fits** `fit_radial(load_profiles(d, defect), None, offset=real_offset_nA(d),
  repeat_excess=True, models=M0-M3)` per branch: each bin's current against that bin's same-row
  surface, with the D-S covariance and with f, g estimated per bin from the bin's two repeats
  (feasible: about 20 matched biases per branch and bin). Bins without a partner repeat would keep
  block-16 errors (column `errors`); every fitted bin had one. D2 B's outermost bins (28.5-29.5 nm) have no
  valid bias and are `failed: only 0 usable biases`.
- **Bright-window check** (`bright_window_fits`): M0-M3 fitted only to D in -0.7..-0.1 V (fixed before
  fitting: the union of the windows in `notes_radial.md`; relative to the surface onset of the physics
  review, -0.31 V in D1 and -0.51 V in D2, this is onset -0.39..+0.21 V for D1 and -0.19..+0.41 V for
  D2), and M1 fitted to V <= -0.8 V ("outside"), with S from all biases; plus the window's share of the
  full-branch χ² for every model and the local ratio (D - I0)/(S - I0) per bias.

Outputs (`results/mechanism/`): `dataset{N}_{defect}_fits.csv` (contract columns + `surface_kind`,
`offset_corrected`, `I_offset_nA`, `radius_variant`, `includes_d2_acq01`, `centres`, `series_selected`,
`errors`, `f_pos/f_neg/g_pos/g_neg`, `n_pairs_*`, `V_min_used/V_max_used`, `single_repeat_V`,
`excluded_V`, `status`, `ci_at_limit`: which interval endpoint sits on a parameter bound, e.g.
`dV_V:lo(bound)`, or on the V_used domain limit, `dV_V:hi(domain)`; such an endpoint is a limit, not a
measured value); `selection_summary.csv` (one row per series and branch: selection, models
within ΔBIC 6, parameters of the selected model, or of the best one when not distinguishable);
`dataset{N}_{defect}_radial_fits.csv`; `bright_window.csv`; `comparison_D1_D2.csv`. Figures:
`dataset{N}_{defect}_fit.png` (primary series: rule radius, same-row surface, trace, repeat 0, full
branch) and `_fit_pos.png` / `_fit_neg.png` (same series, branches);
`dataset{N}_{defect}_radial_fits.png` (T(r) of M1, dV(r) of M2, α(r) of M3 per branch, plus the
selected model per bin); `bright_window.png`; `comparison_A.png`, `comparison_B.png`.

## Real data: results (final run, inputs of 2026-12-16 ~20:45)

Primary series = rule radius, same-row surface, all centres, D2 acq 0/1 excluded. Four series per
defect (trace/retrace x repeat 0/1); "×n" counts series. Numbers are offset-corrected; intervals are
95 % profile intervals. Full tables: `selection_summary.csv` and the fits CSVs.

### 1. No single mechanism describes the full -2..+2 V range

Full branch, every defect and dataset: **M1+M3 selected** (D1 B repeat-1 trace: M3), but with
**χ²/n 6.2-12.3** (D1 A 6.2-7.1, D1 B 7.3-8.3, D2 A 7.2-10.5, D2 B 7.6-12.3). The error model was
calibrated to give χ²/n ≈ 0.6-1 for a correct model, so these fits are rejected as descriptions. They
are a compromise between branches that disagree. Full-branch parameters: D1 A T 1.06-1.09, α 0.744-0.757;
D1 B T 1.03-1.04, α 0.815-0.851; D2 A T 1.06-1.09, α 0.760-0.808; D2 B T 1.06-1.12, α 0.761-0.804.
In the full branch, M2 and M1+M2 have dV pinned at 0 by the domain (M1+M2 reduces to M1; V_used covers the whole
measured range, so no shift fits inside it; flagged `dV_V(domain)`). BIC still counts such a pinned parameter in k
(M1+M2 pays for a dV it can't move). That makes the pinned models look slightly worse than they are, but
in every real fit where a parameter is domain-pinned (full-branch M2 and M1+M2 in all variants, ≥ 430 BIC behind
the best; 4 positive-branch M1+M3 fits, 30-44 behind) that model is far outside ΔBIC 6, so no selection
depends on it.

### 2. Per branch (primary series)

| defect | branch | Dataset 1 | Dataset 2 |
|---|---|---|---|
| A | pos | **M1+M2** ×4: T 0.54-0.60, dV +0.074..+0.104 V; χ²/n 2.2-3.6; V_used +0.1..+1.7-1.9 | M1 ×1, not distinguishable ×3 (M1, M1+M2, M1+M3, M3 within 6): T 0.37-0.49; χ²/n 0.7-0.9; V_used only +0.1..+1.0-1.3 |
| A | neg | **M1+M2** ×4: T 1.03, dV -0.084..-0.102 V; χ²/n 2.6-3.8 | M1+M2 ×3 (T 1.02-1.03, dV -0.085..-0.096 V), M1+M3 ×1 (T 1.07, α 0.79); χ²/n 5.9-8.9 |
| B | pos | **repeat-dependent**: repeat 0 M1+M3 T 0.17, α 1.25-1.26 (α > 1, V_used shrinks to +1.2 V); repeat 1 M1+M2 T 0.83-0.86, dV +0.12 V (V_used to +1.9 V); χ²/n 1.2-4.7 | M1 ×2 (T 0.41-0.42), M1+M3 ×1 (T 0.39, α 1.03), n.d. ×1; χ²/n 0.4-1.0; V_used +0.1..+1.3-1.6 |
| B | neg | **M2** ×4: dV -0.045..-0.047 V; χ²/n 4.0-7.1 | M1+M3 ×3 (T 1.05-1.07, α 0.81-0.83), n.d. ×1; χ²/n 7.8-13.2 |

- **Interval endpoints on a bound** (primary series, `ci_at_limit`): besides the 32 full-branch
  domain-pinned dV rows, three D2 positive-branch fits reach a parameter bound, all in the "within ΔBIC 6"
  set rather than the selected model: D2 A trace r0 M1+M2 (dV -0.97, lower end -1 = bound, T 0.011),
  D2 A trace r0 M1+M3 (α 1.45, upper end 1.5 = bound), D2 B retrace r0 M1+M3 (T 4.6, upper end 5 =
  bound). These are degenerate trade-offs (tiny T with a large shift, or large T with small α), and the
  bound ends are limits, not measurements. Over all variants 310 rows have such a flag.
- **Branches disagree**: the positive branch wants a transmission below 1 plus a *positive* shift
  (D1 A: T 0.54-0.60, dV +0.07..+0.10 V), the negative branch T ≈ 1 with a *negative* shift
  (-0.045..-0.10 V). Opposite-sign shifts on the two branches mean the defect's current onsets move away
  from 0 V on both sides. One α < 1 does that qualitatively (hence M1+M3 on the full range), but it does
  not fit quantitatively (χ²/n 6-12).
- **The negative-branch fits are poor** in D2 (χ²/n 6-13) and moderate in D1 (2.6-7). The residual
  figures show where: **-2.0 V (D1) and -1.9..-1.6 V (D2) have a darker core (larger |I|) than any model
  predicts** (residuals beyond -6σ in `dataset*_fit_neg.png`). That is the "-2 V enhanced conduction"
  feature, and none of M0-M3 can produce it. Per the reviews, the -1.6..-2 V features sit ~+3 nm in x
  from the sites (probably a tip/image shift). The core at the site then samples only part of the feature,
  so its size here is not a property of the defect alone.
- D2's positive-branch V_used stops at +1.0..+1.6 V (the V_used rule: the competitive models' interval
  boxes would need S beyond +2 V), where M1 alone is adequate (χ²/n 0.4-0.9). D1 is fitted to +1.7..+1.9 V, where a shift is needed.
  **D1 and D2 positive-branch selections are therefore made on different bias ranges.** The tip degrades
  on the positive branch D1 -> D2 (physics review), so the positive branch is not comparable at fixed V.

### 3. The -0.5..0 V "bright" feature is not reduced transmission (M1)

(`bright_window.csv`, `bright_window.png`; window -0.7..-0.1 V, fixed in advance.)
- Local ratio (D - I0)/(S - I0): 0.96-1.01 at -1.6..-0.7 V, then it falls through the window to
  **0.07-0.71 at -0.3..-0.1 V** (D1 A 0.23-0.52, D1 B 0.54-0.69, D2 A 0.07-0.57, D2 B 0.20-0.71; the lowest
  values sit at -0.1 V, where |S - I0| is only a few pA, so the ratio there is offset-sensitive). At small positive bias (+0.2..+0.6 V) it is 0.2-0.45, rising to 0.55-0.7 at
  +2 V. So
  "bright" means a smaller |I| (signed current less negative).
- **M1 fitted to the window alone fails in every series**: χ²/n 30-87 (D1 A), 10-18 (D1 B), 13-22 (D2 A),
  7-17 (D2 B); ΔBIC to the best model 40-591 (≥ 8 in all 124 window fits over every radius, surface,
  centre and acq-0/1 variant). A constant T cannot go from 1.00 at -0.7 V to 0.4 at -0.2 V.
- **M2 (a rigid shift of the negative onset) is selected in the window in 119 of 124 window fits** (the
  other 5, all D1 A, are "not distinguishable" between M2 and M3): dV -0.078..-0.094 V (D1 A),
  -0.044..-0.045 (D1 B), -0.075..-0.091 (D2 A), -0.064..-0.066 (D2 B), χ²/n 0.6-4.8. M3 in the window:
  α 0.74-0.87, χ²/n 2-22, ΔBIC 5-111 behind M2. The shift scales with the core radius (D1 A: -0.12..-0.14 V
  at 0.5x, -0.05 V at 1.5x), as expected for a contrast that falls off with r.
- In the full-branch fits, the window's share of χ² is 229-724 over 7 points for M1 (mean residual
  +5..+8σ: D above the model) and 16-160 for M1+M3 (mean -0.7..+1.3σ).
- Outside the window (V ≤ -0.8 V), M1 gives T = 0.98-1.02 in 14 of 16 series. D1 A repeat 1 (trace and
  retrace) gives T 1.46/1.60 with χ²/n ≈ 26, a failed fit. There is no transmission deficit there.
- **Plainly: the bright feature is not ordinary reduced transmission.** The defect's negative-bias current
  onset sits 0.045-0.09 V further from 0 V than the surface's. Together with the opposite-sign shift on the
  positive branch, this looks like a local widening of the conduction gap (M3-like in spirit; the reviewer's
  inversion gives V'/V 0.55-0.85). But the M3 fit itself is not adequate over a full branch, and within
  the window the data prefer a rigid shift to a rescaling.
- Relative to the surface onset (physics review: half-way voltage -0.31 V D1, -0.51 V D2), the
  ratio minimum sits near the onset in both datasets. The fixed window is onset -0.39..+0.21 V in D1 and
  -0.19..+0.41 V in D2.

### 4. M2's zero-bias current

M2 predicts D(0) - S(0) = S(-dV) - S(0) ≠ 0. With the positive-branch shift: **-1.9..-5.6 pA**
(D1 A -4.0..-5.6, D1 B -2.4..-3.7, D2 A -2.5..-3.1, D2 B -1.9..-2.8). Measured D - S at 0 V (offset-free):
**+0.0..+0.7 pA ± 0.2 pA**. The positive-branch M2 is off by 11-49σ in all 16 series (σ = the block-16
error of D - S at 0 V; the prediction's own uncertainty is not included). With the negative-branch shift
M2 predicts +1.0..+3.1 pA in D1 (off by 2.5-19σ) and +0.1..+0.3 pA in D2 (within 2σ in all 8 series).
Full-branch M2 (dV pinned at 0) trivially gives about 0. In the fits CSVs, `M2_I0_nA` is the predicted
offset-corrected D at 0 V.

### 5. Radial fits (`dataset*_radial_fits.csv/.png`)

Per bin, every channel and repeat agree closely (the four series overlap within their intervals):
- Positive branch: dV(r) of M2 is +0.26..+0.35 V at the centre and falls smoothly to half by r ≈ 2.8 nm
  (A, both datasets) or 4.3 nm (B), and to 0 by ~12 nm (A) / ~20 nm (B). T(r) of M1 runs 0.28-0.46 at the
  centre, half-way at 3.3-3.8 nm (A) and 4.8-6.3 nm (B).
- Negative branch: dV(r) -0.13..-0.15 V (A) and -0.07..-0.08 V (B) at the centre, half-way at 2.3-3.3 nm
  (A) and 5.3-6.8 nm (B). M1 T(r) ≈ 1.00 at every r: no transmission contrast on the negative branch
  at any radius.
- Full branch: α(r) of M3 0.71-0.79 at the centre, 0.85-0.88 at r_core, 1 by 12-20 nm. M3 is the
  selected model inside r_core in every bin and series (full branch). On the branches it is mostly M2
  (exceptions: D1 A positive branch M3 in 14 of 20 core bins; D2 B negative branch M3 in 27 of 36).
- The radial fits compare M0-M3 only (no M1+M2 / M1+M3), so "M3 selected per bin" can't be compared
  directly with the core fits' M1+M3.
- Same caveat as the core fits: the best full-branch model per bin inside r_core has χ²/n 2.2-25 (D1 A
  2.2-9.1, D1 B 2.5-12.3, D2 A 3.7-12.5, D2 B 5.5-25.3), so it is not an adequate description.

### 6. Sensitivity (what changes, what doesn't)

- **Radius 0.5x / 1.5x / negV, annulus surface**: same selections in almost every branch. Parameters move
  monotonically with radius (smaller core = stronger contrast: D1 A full α 0.70 / 0.75 / 0.81 for
  0.5x / 1x / 1.5x). Exceptions: D1 B neg is M2 at rule/0.5x/annulus but M1+M2 (T 0.98, dV -0.03 V) at
  1.5x and negV (6.4 nm); D1 B full is M3 at negV; D2 B neg and full are M3 at negV (8.0 nm); D2 A pos
  stays mostly n.d.; D2 B pos is M1 at rule/negV but M1+M3 (α 1.05) with the annulus. Annulus vs same-row:
  D1 B neg dV -0.036..-0.040 vs -0.045..-0.047 V; otherwise within the intervals.
- **Interpolated centres moved by +/- x_err (decision 11; ~3 nm in D1's -1.8..-0.6 V gap, up to 2.2 nm in
  D2)**: no conclusion changes. Full-branch selection and α are unchanged (D1 A α 0.746-0.757 vs
  0.744-0.757). Negative branches keep the same model, with 1-2 of 4 series turning "not distinguishable"
  (D1 A, D2 A) and dV within about ±0.01 V. D1 B full is M1+M3 or M3, as in the main run. The window
  result is unchanged (M2 in 31 of 32 window fits). Reason: in the gap D ≈ S (no contrast at
  -1.8..-0.6 V), so a 3 nm centre error barely changes D. The one place selections move is D2 B's positive
  branch (M1 / M1+M2 / M1+M3 swap between series), which was already marginal (χ²/n 0.4-1.0, several models
  within ΔBIC 6).
- **Fitted centres only** (D only at `fitted` biases): the full-branch selection is unchanged (M1+M3),
  but T rises to 1.11-1.40 and α falls to 0.69-0.81, because the fit loses most of the negative saturation.
  Negative branches: D1 A M1+M3 / n.d., D2 A M1+M2 (T 1.12-1.27), B fails (3 biases) except D2 B repeat 0
  (M1+M2 / n.d.). Positive branches keep their models (D2 B: M1 ×4).
- **D2 A at the anchored centre** (A = B + separation at -2.0..-1.8 V; decision 8 as a sensitivity): no
  change in selection (full M1+M3 ×4, neg M1+M2 ×4 instead of 3 + 1 M1+M3, pos unchanged). Parameters move
  within their intervals (full α 0.765-0.811 vs 0.760-0.808).
- **D2 acq 0/1 included (decision 9 sensitivity)**: it matters. With them, the D2 negative-branch repeat
  term f doubles for B (0.027-0.033 -> 0.059-0.071, g 0.016-0.027 -> 0.052-0.076); the -2.0 V scans differ
  between repeats. D2 A neg turns M1+M3 / n.d. (χ²/n 13.5-15.4 vs 5.9-8.9). D2 B neg includes a degenerate
  M1+M3 fit (T 4.86, α 0.28) in one series, and full-branch χ²/n gets worse for A (10.7-12.0). The main
  (excluded) results are the ones to quote.

### 7. Dataset 1 vs Dataset 2 (`comparison_D1_D2.csv`, `comparison_A.png`, `comparison_B.png`; not averaged)

Of 168 parameter pairs (primary series; T, dV, α of every model that has them; 3 branches; 4 series;
2 defects), 24 belong to a full-branch model with a domain-pinned parameter (M2, M1+M2: dV fixed at 0 in
both datasets). Their "overlap" says nothing, so they are reported separately (`overlap_95 = pinned`) and
left out of the counts and of `comparison_*.png`. Of the other 144, the 95 % intervals overlap in 74 and
miss in 70. Non-overlap by branch: full A 7/16, B 6/16; neg A 11/28, B 12/28; pos A 15/28, B 19/28
(where V_used differs). The earlier "rarest on the full branch" came from counting the pinned pairs as
overlaps; without them the full branch is in line with the negative one. Many misses are significant but
small (T ≈ 1 with intervals of ±0.01).
What agrees and what doesn't:
- **A**: negative-branch M1+M2 agrees (T 1.02-1.03 both; dV -0.084..-0.102 D1 vs -0.085..-0.096 D2), and
  so do the window shift (-0.078..-0.094 vs -0.075..-0.091 V) and the radial profiles. The full-branch α
  differs (D1 0.744-0.757 vs D2 0.760-0.808), as does the positive-branch model (D1 M1+M2 to +1.9 V vs D2
  M1/n.d. to +1.3 V; different V_used).
- **B**: the negative branch differs: D1 M2 dV -0.045..-0.047 V vs D2 M1+M3 (α 0.81-0.83), M2 dV
  -0.064..-0.071 V. The window shift also differs (-0.044 vs -0.065 V), and so do the positive-branch
  models (repeat-dependent in D1). Full-branch α is close (D1 0.815-0.851 vs D2 0.761-0.804; M3 alone
  0.84-0.85 vs 0.82-0.84).
- Between-dataset differences at fixed V are confounded by the surface onset moving -0.2 V D1 -> D2 and by
  the positive-branch tip degradation (physics review). They are not evidence of a defect change.

### 8. Error model on real data

Repeat terms (primary, main): f+ 0.10-0.14 on the positive branch (gain jumps between repeats), f- 0.022-0.033,
g+ 0, g- 0-0.027 (mostly B). The block-16 bootstrap alone would underestimate the positive-branch scatter
several-fold. Even so, full-branch χ²/n stays at 6-12, which is model inadequacy, not noise.

### For the lead to check by eye

1. `dataset1_B_fit_pos.png` vs the repeat-1 series (`selection_summary.csv`): D1 B pos is M1+M3 with α 1.25 on
   +0.1..+1.2 V in repeat 0 and M1+M2 on +0.1..+1.9 V in repeat 1. The difference comes from V_used (α > 1
   eats the domain), not the data. Treat the D1 B positive-branch model as unresolved.
2. `dataset2_B_fit_neg.png` and `dataset1_A_fit_neg.png`: the -2.0 V (D1) / -1.9..-1.6 V (D2) points sit
   below every model curve. That is the -2 V feature no model explains, at a position ~3 nm off the site.
3. `bright_window.png`: the ratio drops inside the shaded window, and M1 (dotted) cannot follow it.
4. `comparison_B.png`, negative branch: D1 and D2 B differ (dV -0.046 vs -0.067 V).

## Decisions and thresholds (mine; small coding choices)

| choice | value | why |
|---|---|---|
| S interpolation | cubic spline in asinh(S / median\|S\|), interpolating | see "Surface model" |
| objective | χ² = rᵀC⁻¹r (profile over true S) | ln det C biases T towards 0 |
| intervals | profile likelihood, Δχ² = 3.84, not rescaled by χ²/dof | coverage 94-98 % without rescaling (320 cases) |
| error model | block-16 bootstrap + repeat-calibrated f (common) and g (core only), per branch | bootstrap alone: S pull 2.1, heavy tails |
| competitive models for V_used | ΔBIC ≤ 10 (`DBIC_TRIM`) | a model 10 BIC worse doesn't get to trim the data |
| T, α lower bound | 1e-3 (open bound 0) | numerics |
| parsimony | drop nested supersets inside the threshold | otherwise nothing is ever "selected" |
| dropped biases | clipped_frac > 0.05 or `valid` false | prompt rule |
| sim offset error | Dataset 1 combined error, 0.00179 nA | the largest of the four, realistic |
| sim core radius | true √(2 ln 2) σ | the radial agent's `core_radius.csv` exists only for real data |

## Contract and interface notes

1. **Decision 1 (block-16 bootstrap) is not enough for the mechanism likelihood.** On a core of 20-40
   rows a block-16 bootstrap underestimates the streak variance (S pulls 2.1×) and can't see scan-level
   gain jumps. The fit uses the block-16 errors as the base and adds two terms measured on the repeat
   scans (above). This is an extension, not a replacement; it needs the lead's / user's OK.
2. Signatures are the contract's, with keyword-only extras: `smooth_surface(..., offset=(I0, err),
   lam=)`, `fit_model(..., cov_DS_nA2=, V_used=, ci=)`, `fit_all(..., cov_DS_nA2=, dbic_trim=,
   max_iter=)`, `fit_radial(..., branch=, offset=, dbic_threshold=)`, `fit_offset_nA(d, *, truth=, seed=,
   err_nA=)`. `select_model` also returns `selected` and `within`. The offset travels with the
   `SurfaceModel`, so `fit_model` needs no offset argument.
3. `fit_radial(rows, surface)` with a fixed SurfaceModel sets the D-S covariance to 0;
   `fit_radial(rows, None, offset=...)` builds a per-bin surface from the bin's same-row reference
   (`I_surface_nA`, `I_surface_err_nA`, `dI_err_nA`) and keeps the covariance. Prefer the second.
   `repeat_excess=True` (keyword, default False) adds the repeat terms per bin from the bin's other repeat.
4. `models.py` says the analysis frame is raw current. That's right for the maps; the mechanism fit
   works in the corrected frame (contract decision 2).

## Open questions / for the lead

- The models describe each branch only partly, and the full range not at all (χ²/n 6-12). Whether to
  add a model with branch-specific shifts, or an explicit "-2 V extra conduction" term, is a physics
  decision. It is not something to tune here.
- The pos/neg branch fits are unit-tested but not coverage-calibrated (the calibration runs the full
  branch only), and the calibrated values are core averages (see "What the coverage is against"). The real positive branch is close to exponential, so M1 and M2 are nearly degenerate
  there (D2 positive branch: mostly "not distinguishable").
- The V_used rule makes the positive-branch range depend on whether an α > 1 model is competitive (D1 B
  repeat 0 vs 1; D2 stops at +1.0..+1.3 V). A fixed common bias range for between-dataset comparisons
  would remove that, at the cost of the no-extrapolation guarantee for α > 1.
- Public API used by Wave 3 is unchanged. The additions are keyword-only: `fit_radial(..., repeat_excess=)`,
  `fit_series(..., d_keep=)` and `plot_fit(..., excluded=, s_label=)`, plus the new real-data helpers
  `extract_real`, `real_series`, `real_series_pair`, `bright_window_fits`, `run_real`, `load_fits`,
  `selection_summary`, `compare_datasets`, `real_figures`, `ANOMALOUS_ACQ`.
