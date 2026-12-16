# Anomaly and fingerprint notes (Wave 3)

Files: `defect_iv/anomaly.py`, `defect_iv/fingerprint.py`, `tests/test_anomaly.py`, `tests/test_fingerprint.py`,
`results/anomaly/`, `results/candidate_windows.csv`, `results/fingerprints.csv`; caches in `results/cache/anomaly/`.
Currents are signed. The fits work in the offset-corrected frame (S - I0, D - I0, contract decision 2).
"enhanced" means |I| is larger than the model predicts, "reduced" means |I| is smaller. At negative bias a positive
residual (current less negative) is reduced |I|.

## How to run

```
.venv/Scripts/python.exe -m defect_iv.anomaly        # synthetic calibration + D1/D2 scan; writes results/candidate_windows.csv
.venv/Scripts/python.exe -m defect_iv.fingerprint    # results/fingerprints.csv (needs candidate_windows.csv)
.venv/Scripts/python.exe -m defect_iv.anomaly --no-real            # synthetic part only
.venv/Scripts/python.exe -m defect_iv.anomaly --refresh-real       # re-extract the real series (else cached)
.venv/Scripts/python.exe -m pytest -q tests/test_anomaly.py tests/test_fingerprint.py
```

Seeds are fixed (simulation seed 0, bootstrap seed 0). Every synthetic scan is cached per case in
`results/cache/anomaly/scan_{null,ingap}/`, and real extractions and scans in `results/cache/anomaly/real/`. A rerun with warm
caches takes minutes. A cold run takes about 1.5-2 h of CPU with 6 workers: 200 calibration cases, 100 held-out
cases and 100 ingap cases. The null trace extraction of cases 0-199 is read (read-only) from the mechanism
calibration cache `results/cache/mechanism/cases_radial/`. That is the same `mechanism.extract_case` output, so it is
not recomputed. If that cache is missing, the anomaly module extracts the cases itself.

## Method

### Series and error model (unchanged from the mechanism fit)

One series = (dataset, defect, channel, repeat). D(V) and S(V) come from `radial.core_current`: the primary core
radius from `core_radius.csv`, the same-row surface, tracking centres `x_nm, y_nm`, the other defect excluded with
the auditor's radius, and the auditor's surface mask. Errors are the block-16 joint bootstrap plus the two
repeat-measured terms (`mechanism.repeat_excess_frac`: f common to D and S, g D-only, per bias branch). For each
channel those terms come from that channel's two repeats. The offset I0 comes from `mechanism.fit_offset_nA`
(`combined` row). Synthetic series are made with `mechanism.extract_case`: the same extractor, the true core radius
and 0.3 nm centre jitter, which is how the mechanism calibration made them.

### Leave-window-out scan

1. `mechanism.fit_series` fits all six models. The **scan model** is the selected model. When the selection is
   "not distinguishable", it is the lowest-BIC model of the reported set. Its `V_used` (no S extrapolation) is the
   scanned bias set.
2. **Windows:** every run of 3-7 consecutive grid biases (0.2-0.6 V) inside V_used. A missing bias breaks a
   window. For 41 biases that gives 185 windows per series.
3. For each window, the scan model is refitted on the other biases. Its parameters are restricted so that S stays
   in-domain over the **whole** scan set, so the prediction inside the window never extrapolates (mechanism's
   `_Problem`, `_param_limits` and `_Fitter`, imported unchanged). The fitter runs on a coarser grid (12 x 11
   instead of 41 x 31), seeded with the full-fit estimate and then polished. On 10 synthetic defects it reached the
   same minimum (largest chi2 excess 3e-11) 3.6x faster.
4. **Statistic:** z_W = sum_W r / sqrt(1' C_W 1), where r = D - I0 - prediction. C_W is the mechanism likelihood's
   full residual covariance restricted to the window (D errors, S errors through the spline, the D-S covariance from
   the shared rows, the common offset error), plus the leave-out fit's parameter covariance (2 H^-1 from a numerical
   chi2 Hessian, propagated with a numerical Jacobian). A coherent sum was chosen because an in-gap state adds a
   single-signed bump over several biases. The window chi2 is stored too, but not used. Series statistic:
   max_W |z_W|.

### Branch scan (main real-data scan, user decision after Wave 4b)

No model describes the full -2..+2 V range (chi2/n 6-12; physics review wave 4b, Q4). A full-range scan therefore
mostly traces one broad S-shaped misfit of the full-branch model, and the null calibration (generated with a correct
model) does not cover that. The main scan now runs **per bias branch**: negative V < 0 (-2.0..-0.1 V, D2 -1.9..-0.1
V without acq 0/1) and positive V > 0 (+0.1 V up to the branch's V_used). 0 V belongs to neither branch, and no
window crosses it. Each branch of each (channel, repeat) series is scanned against **that branch's selected model
from `results/mechanism/dataset{N}_{X}_fits.csv`** (`branch_models_csv`: rule radius, same-row surface, all centres,
`includes_d2_acq01` = no/n/a for the main scan and yes for the decision 9 sensitivity). For a tie the lowest-BIC tie
row is used. The fit, V_used, the leave-window-out refit and the statistic are as above, restricted to the branch
(`mechanism.fit_series(branch=...)`, repeat terms of that branch). The annulus and +/- x_err centre-shift scans keep
the same-row branch model, so only the reference or the centres change. The scan caches store the model and are
redone if the mechanism CSV changes its selection. The full-range scan is kept as a sensitivity
(`candidate_windows_full_range.csv`, `window_scan_d*_full_range.png`).

The threshold stays at **4.248** (the full-range null quantile). A branch has about half the windows of the full
range, so the maximum over fewer windows is stochastically smaller, and a per-series threshold calibrated on the
full range is conservative for a branch. Merging both branches of a series gives roughly the same window count as
the full range. The held-out branch-scan null (below) checks this directly.

### Multiple-testing correction (null calibration)

The windows overlap and the scan model is refitted every time, so the per-window z values are strongly
correlated and not N(0, 1). A Bonferroni factor of 185 would be wrong in both directions. The threshold is instead
the **95 % quantile of the per-series maximum |z| over all windows**, taken from null synthetic series:
`simulate` kind "null" (no in-gap feature; rings at -1.9/-2.0 V stay on with p = 0.3, as in the mechanism
calibration). These series go through the same extractor, the same error model and the same scan-model choice as
the real data. This sets a family-wise false-alarm rate of 5 % **per series**. The true models are balanced over
M0-M1+M3, so the null includes scan-model misfits from imperfect model selection, the rings, and heavy-tailed
single-scan events (gain steps and bursts in the simulator, which the real repeats also show at the 8-10 % level).
Permutations were not used: the residuals are correlated across biases through S and the offset, so permuting
biases would destroy the structure under test.

### Candidate rule (`candidate_rows`)

Each row of `results/candidate_windows.csv` is one (defect, window, sign) that passed |z| >= threshold in **at least
one** of the 8 series of that defect (D1 and D2, trace and retrace, repeat 0 and 1). Rows are never dropped.
"Seen in series s" (`seen_in`) means that s has a passing window whose **centre lies inside the row's window**,
with the **same z sign and the same |I| direction** (enhanced/reduced). The direction is that of the strongest
passing window of the row anywhere. In a dataset where this exact window never passed, the window is widened by 0.2 V
on each side first. This is the sweep-direction tolerance: the physics review shows that the bright window follows
the surface onset, which moves -0.2 V from D1 to D2. The first version of the rule matched on any overlap plus
0.2 V everywhere. It let windows be "seen" through a different feature with the opposite |I| meaning (for example
an enhanced -V window matched by a reduced window at small +V) and gave 160 candidates. The tightened rule gives 115.
The test `test_same_z_sign_opposite_absI_is_not_a_match` covers it.

- `consistent_repeats`: in every dataset where the window passed, some channel has it in both repeats.
- `consistent_channels`: in every dataset where it passed, some repeat has it in trace and retrace.
- `consistent_sweeps`: both D1 and D2 have it in at least one series.
- `candidate`: seen in **all 8 series** (both repeats x both channels x both sweeps).
- `candidate_strict` (extra column): the **exact** window passes, with the same sign and |I| direction, in all 8
  series, with no centre matching and no sweep tolerance. `n_series_exact` counts the series where it does. The
  main rule stays `candidate`.
- `reason`: every series that fails, as "not passing" or "opposite sign or |I| direction", with that series' z for
  this exact window ("window not scanned" when the window lies outside that series' V_used).

Trace and retrace share the scan rows and their streaks are 0.8-0.97 correlated, so trace-retrace agreement is
**weak evidence**. It is required, but it adds little beyond repeat 0 vs 1, and repeat 0 vs 1 is itself limited
(the same tip, 16 s apart). The decisive independent check is the other sweep direction, which is about 15 min
later and after -2 V.

Extra columns: `datasets_pass`, `n_series_pass`, `series_z` (z of this exact window in every series),
`sweep_shift_V` (centre of the strongest same-sign window in D2 minus that in D1, near this window), `onset_ref`,
`rel_onset_D1_V`, `rel_onset_D2_V` (the window relative to each dataset's surface onset), `peak_D{1,2}_V` and
`peak_rel_onset_D{1,2}_V`, `annulus_series_seen` and `annulus_candidate` (the same test on the
`surface="annulus"` extraction, user decision), and `dI_mean_nA` (mean residual in the window, offset-corrected
frame). `results/anomaly/candidate_clusters.csv` merges overlapping same-sign rows into clusters for reading.

**Surface onsets** (`surface_onsets`, from the auditor's table, trace, mean over repeats, the review's definitions):
"neg" = the bias where S is halfway between S(0) and S(-1 V); "pos" = the positive-side zero crossing of S. Windows
centred at V <= 0 are quoted relative to "neg", windows at V > 0 relative to "pos".

## Results: synthetic calibration (`results/anomaly/null_calibration.json`)

- **Threshold z = 4.248**: the 95 % quantile of max|z| over 800 null series (cases 0-199, trace, repeat 0 and 1).
  The bootstrap 90 % interval is 3.96-4.40, and no series failed. Split by rings: 214 series with a -1.9/-2.0 V
  ring give a quantile of 4.39, the 586 without give 4.11. The rings are part of the null on purpose.
- **Held-out null** (cases 200-299, trace and retrace, 800 series, 200 defects, the same candidate rule as the
  real data):
  - series false alarm 5.0 % (40/800, Wilson 95 % 3.7-6.7 %); the held-out 95 % quantile is 4.275
  - **defect with a false candidate (all 4 series): 0.5 % (1/200, upper 2.8 %)**, which meets the <= 5 % target
  - defect with any series passing: 10.5 % (21/200, 7.0-15.5 %)
  The 10.5 % means that a window that passes in one series of a defect is not by itself evidence. The candidate
  rule is what brings the rate down.
- The matched null of the feature defects (the same cases without the feature, 400 series) gives series 7.25 %,
  any 16 %, candidate 1 %.
- **Detection** (`detection_ingap.csv`, `detection_rate.png`): 100 matched ingap features (cases 200-299, feature
  defect only). Found in >= 1 series: 60. Candidate: 46. A false window elsewhere in the same defect: 46. A found
  feature is matched by a passing window of the right sign whose centre lies within the feature FWHM.

  | nominal SNR | n | found (any) | candidate |
  |---|---|---|---|
  | 3-5 | 18 | 7 | 4 |
  | 5-10 | 33 | 21 | 15 |
  | 10-20 | 33 | 18 | 15 |
  | 20-30 | 16 | 14 | 12 |

  The nominal simulator SNR overstates detectability because the extractor errors are larger than the simulator
  noise. The effective SNR = 0.72 x amplitude / D_err at the feature centre (0.72 = mean core coverage); its median
  is 4.2:

  | effective SNR | <1 | 1-2 | 2-3 | 3-5 | 5-10 | >=10 |
  |---|---|---|---|---|---|---|
  | n | 11 | 9 | 16 | 24 | 28 | 12 |
  | found | 0 | 1 | 8 | 17 | 22 | 12 |
  | candidate | 0 | 0 | 3 | 12 | 20 | 11 |

  Features that enhance |I|: 79 (45 found, 34 candidates). Features that reduce |I|: 21 (15 found, 12 candidates).
  Detection reaches about 50 % at an effective SNR of 2.5-3, and the candidate rule passes about 70 % of features at
  5-10. A real in-gap state with a coherent window sum of z >~ 6 would be expected to survive.

## Results: branch-scan null (indicative)

Held-out null cases 200-249 (50 cases, 100 defects, trace and retrace, both branches; the cached part of a run that
was stopped because the full 100 cases take about 1 h; `null_calibration.json` -> `holdout_branch_scan`), at the
unchanged threshold 4.248:

| | series false rate | defect any series | defect candidate (all 4 series) | held-out 95 % quantile |
|---|---|---|---|---|
| both branches | 10.2 % [7.6, 13.6] | 23 % | **1/100 (upper 5.4 %)** | 6.26 |
| neg branch only | 9.5 % [7.0, 12.8] | 21 % | 1/100 | 6.26 |
| pos branch only | 0.8 % [0.3, 2.2] | 2 % | 0/99 | 3.29 |

**The conservativeness argument holds for the positive branch only.** On the negative branch the per-series false
rate is about twice the nominal 5 %. It does not come from the -2 V rings: ring series 1 %, no-ring series 12 %,
with the maximum windows at -0.9..-0.5 V, i.e. branch-model misfit around the simulated negative onset. The
candidate rule still keeps the defect-level false candidate rate at 1/100. A window near the negative onset that
passes in one series or one sweep is therefore not evidence by itself. The threshold was not recalibrated
(user instruction). A per-branch calibration (neg about 6.3) would be the stricter option.

## Results: real data, branch scan (main)

Files: `results/candidate_windows.csv` (main), `results/anomaly/candidate_clusters.csv`,
`candidate_windows_with_d2_acq01.csv` / `candidate_clusters_with_d2_acq01.csv` (decision 9 sensitivity),
`candidate_windows_full_range.csv` / `candidate_clusters_full_range.csv` (the earlier full-range scan),
`series_scans.csv` (one row per scan and branch with the model source), `surface_onsets.json`.

Surface onsets: D1 neg -0.306 V, pos +0.330 V; D2 neg -0.508 V, pos +0.553 V. Branch models (all from the mechanism
CSV): A neg M1+M2 (D2 retrace rep1 M1+M3), A pos M1+M2 (D1) / M1 or ties (D2); B neg M2 (D1) / M1+M3 (D2), B pos
M1+M3 / M1+M2 / M1. The positive branch is scanned only up to its V_used (+1.2..+1.9 V, D2 mostly +1.3 V).

**171 windows passed in at least one series; 28 are candidates (main rule); 0 pass the strict rule.**

Candidates (both are negative-branch, enhanced |I|):

| defect | cluster | best window | stat (dI) | rel. D1 onset | rel. D2 onset | annulus | centre shift | strict |
|---|---|---|---|---|---|---|---|---|
| A | -2.0..-1.3 V (14/14 windows) | -1.9..-1.6 | -10.5 | -1.59..-1.29 | -1.39..-1.09 | 14/14 (8/8 series) | survives | 0 |
| B | -2.0..-1.3 V (14/14 windows) | -1.9..-1.7 | -14.4 | -1.59..-1.39 | -1.39..-1.19 | 14/14 (8/8 series) | survives | 0 |

D2 is strong (z -8.6..-14.4), but D1's exact window is only z -0.6..-3.3. D1 is "seen" through neighbouring
passing windows (-2.0..-1.8), which is why the strict rule fails. These windows lie 1.1-1.6 V beyond the negative
onset, in the valence branch, so not in-gap. They sit where the features are ~3 nm off site, next to the D1-end /
D2-start junction change (review Q6.4: tip/junction-state-dependent, undecided). Wording: "consistent with a
possible feature below the valence-band edge"; alternatives: tip/image shift, contact change after -2 V, sweep
hysteresis, wrong surface reference (B's 2-4 % x-gradient), branch-model misfit at the branch end. With the branch
models, A now survives the centre shift too (it failed with the full-range model).

Rejected clusters (reasons in `main_rejections` / `reason`):

- **A -1.1..-0.1 V and B -1.2..-0.1 V, enhanced |I|** (A best -0.9..-0.4 z -17.9, B best -0.9..-0.3 z -18.2; relative
  to D2 onset about -0.4..+0.2). Strongest in D2, and D1 does not reproduce it (D1 not passing in 3-4 series). This
  is the region where the branch null shows its excess false alarms (around the negative onset). This is the most
  in-gap-like position, but it is single-sweep and also a known false-alarm region. Not a candidate.
- A -1.7..-0.7 V and B -1.8..-0.7 V, reduced |I| (A z 9.1, B z 13.6): D2 only.
- A -0.6..-0.1 V and B -0.4..-0.1 V, reduced |I| (z 6.9 / 5.5; relative to D1 onset about -0.2..+0.2): one series.
- Positive branch: A +1.0..+1.9 enhanced (z 7.9) and B +0.6..+1.9 enhanced (z 9.0): D1 only, and D2 does not scan
  above about +1.3 V. B +0.2..+0.9 and +1.1..+1.8 reduced, A/B +0.1..+0.7 enhanced: 1-2 series.

**The bias range -0.5..0 V has no candidate.** The bright window is described by the M2 onset displacement (see
Fingerprints), and no residual window there reproduces across repeats and sweeps.

**Strict rule** (`candidate_strict`): 0 windows in the main scan. **Decision 9 sensitivity** (with D2 acq 0/1): A
13 and B 7 candidates, all at -2.0..-1.4 V. Strict: A 4 and B 5 windows (-2.0..-1.8 up to -2.0..-1.4 V), because
D1's -2.0 V point then also passes (D1 z -5..-9). The -2.0 V point drives the -2 V cluster.

**Full-range sensitivity** (the earlier scan): 289 passing windows, 115 candidates, mostly broad full-model misfit
(+0.1..+0.5 V reduced, A +0.7..+2.0 enhanced). Those clusters disappear in the branch scan, which supports reading
them as misfit.

## Fingerprints (`results/fingerprints.csv`, `results/anomaly/fingerprint_d1_vs_d2.csv`)

Not labelled from the full-branch fit (review Q4: "No model describes -2..+2 V"; full-branch T and alpha are left
empty). The contract column dV_V holds the bright-window (-0.7..-0.1 V) M2 onset displacement of trace rep 0 (a core
mean at r_core). Branch parameters: trace rep 0, 95 % intervals not coverage-calibrated or rescaled (review Q6.6).

| | bright window dV (M2) [95 %] | neg branch (trace rep0) | pos branch (trace rep0) | full range chi2/n | r_core / r_app (nm) | ring |
|---|---|---|---|---|---|---|
| D1 A | -0.085 [-0.093, -0.078] | M1+M2: T 1.028 [1.022, 1.035], dV -0.091 [-0.099, -0.084] | M1+M2: T 0.59 [0.50, 0.68], dV +0.101 [+0.060, +0.136] | 6.2-7.1 | 2.71 / 3.10 | none |
| D2 A | -0.075 [-0.083, -0.068] | M1+M2: T 1.026 [1.019, 1.032], dV -0.086 [-0.095, -0.079] | M1: T 0.37 [0.34, 0.40] (other series tie M1/M3) | 7.2-10.5 | 3.14 / 3.42 | none |
| D1 B | -0.045 [-0.051, -0.039] | M2: dV -0.047 [-0.053, -0.041] | M1+M3: T 0.17 [0.15, 0.23], alpha 1.25 [1.16, 1.30] | 7.4-8.3 | 4.67 / 4.79 | not confirmed; reproducible sub-threshold annulus |
| D2 B | -0.066 [-0.073, -0.059] | M1+M3: T 1.047 [1.028, 1.068], alpha 0.83 [0.81, 0.84] | M1+M3: T 0.39 [0.34, 0.43], alpha 1.03 [1.01, 1.06] | 7.6-12.3 | 4.50 / 5.01 | none |
| D3/D4 C | - | - | - | - | 2.43 / 3.00; 1.68 / 1.80 | none |

The labels read "onset displacement / local gap widening: bright-window dV = ...; neg branch ...; pos branch ...;
no model fits the full range (chi2/n ...)", plus 'series disagree' and candidate qualifiers (`LABEL_RULE`). For A,
both branch onsets move away from 0 V (neg dV < 0, pos dV > 0), the opposite-sign pattern of review Q2. The wording
avoids "band bending", "rigid band shift" and "enhanced transmission". The bright-window M2 is selected in 15 of 16
series (D1 A trace rep1: M2/M3 not distinguishable).

**D1 vs D2:** B's window dV (-0.045 vs -0.066) and its negative-branch model (M2 vs M1+M3) differ. These are
**within systematics** (review Q5: an interval gap of ~0.005 V < ~0.01 V systematics; the conclusion flips with the
parametrisation), and no defect change is claimed. A's window dV intervals overlap. Per Q5, A's differences depend
on the parametrisation, and no change is claimed. The radii have no intervals. D3/D4: no absolute parameters (frame-
edge reference; `label_rule`). The tracking note is in `tracking_note` (decision 8 reverted, ~3 nm off-site features
at -1.6..-2 V, C not pooled with B).

## Figures (checked by eye)

- `results/anomaly/window_scan_d{1,2}_{A,B}.png`: main branch scan. Per branch, one line per window width, a dotted
  line at 0 V, the branch models in each panel title; the bands mark candidate windows.
- `..._annulus.png`, `window_scan_d2_{A,B}_with_acq01.png`, `..._full_range.png` (sensitivities).
- `null_calibration.png`, `detection_rate.png` (full-range calibration, unchanged).

## Open questions / for the lead

- Negative-branch null false rate ~10 % per series at 4.248 (indicative, 50 cases). Keep the threshold, or calibrate
  per branch (neg about 6.3)? With 6.3, the D2-only onset residuals (z 17-18) and the D2 -2 V windows still pass; D1's
  -2 V windows would not.
- Main rule: 2 candidate clusters (A and B, -2.0..-1.3 V). Strict rule: none (with D2 acq 0/1: -2.0..-1.4 V).
- Quick flag: `python -m defect_iv.anomaly --no-real` (synthetic part from cache, seconds).
