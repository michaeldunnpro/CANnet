# Code review, Wave 4b: mechanism fit (`defect_iv/mechanism.py`)

Independent checker; I wrote none of this code. Scratch scripts are in `results/cache/review4b_mech/`
(`hand.py`, `claims.py`, `claims2.py`, `vused.py`, and `mut/` with mutated copies of the package; the real
package was not edited). `pytest -q tests/test_mechanism.py`: **29 passed** (14 s).

I found no bug that changes a reported number. The extraction, the likelihood, the V_used rule, the
selection and the calibration tables all reproduce. The findings are about test coverage, one latent
offset path, and how a few results are reported.

## Ranked findings

**1. Medium: the tests don't pin the likelihood's correlation terms, the D2 exclusion or the V_used stop rule.**
I applied single mutations to a copy of the package. All 29 tests still pass with each of these:
- the D–S covariance term flipped in sign (`- T*A1` → `+ T*A1`, mechanism.py:329) or removed;
- the offset-error vector `u = T*sL - 1` replaced by ones (:331), so the offset error no longer cancels at T = 1. The docstring of `test_offset_error_is_common_to_s_and_d` claims the cancellation, but the test only checks that the "big" interval is wider than the "small" one;
- `ANOMALOUS_ACQ = {}` (:1464), which removes the decision-9 exclusion;
- the k+2 stop removed (`or nxt.sum() < need`, :654);
- the domain-limit shrink rule in `_next_vused` disabled (:606);
- the g term or the f² Dc Sc covariance dropped from `apply_excess` (:992, :995).

Mutations that the tests do catch: S-error propagation removed, offset not applied to D or applied twice, BIC penalty removed, the `alpha_gt_1` flag disabled, parsimony removed, Δχ² changed.
*Fix:* add targeted tests:
- T = 1 data that shares scan noise with S: χ²/n ≈ 1 with the covariance, far from 1 without it;
- the T = 1 interval width does not depend on the offset error;
- `real_series(..., exclude_acq)` and `_fit_real_job` meta for D2 (V_min_used = -1.9);
- a `fit_all` case where the shrink would leave fewer than k + 2 biases.

**2. Medium (latent): the offset would be subtracted twice if the `adopted` row changes.**
`radial.core_current` subtracts the *adopted* offset (radial.py:289, 170; 0 today). `fit_offset_nA`
(mechanism.py:254-269) then subtracts the *combined* value from D and S again, with no reference to
the adopted value. The same applies to `fit_radial` on the profile CSV. Today the adopted offset is 0,
so the result is correct. But the contract says that reversing the offset decision changes one CSV row
and nothing else; after that change the mechanism fit would be off by I0 ≈ -0.0208 nA. `_inputs_stamp`
(:1542) also doesn't hash `offsets.csv`, so the extraction cache would not refresh either.
*Fix:* subtract `combined − adopted`, or carry radial's `I_offset_nA` in `_EXTRACT_KEYS` and subtract
only the difference. Add `offsets.csv` to the stamp.

**3. Low-medium: what the calibration covers is narrower than the headline.**
- Coverage is computed against *pseudo-true* values (the true model fitted to the noise-free core mean, with the noisy fit's V_used and err_eff weights). Against the generating parameters, the intervals cover **0/209 (T), 0/138 (dV), 0/132 (α)**, because the core mean dilutes the centre value. This is documented, but it means the real-data T, dV and α are core-averaged numbers. The fingerprints and REPORT must say so.
- The counts per parameter (138 for dV, 132 for α) are below the "≥ 200 cases" in the done-criterion; only the 400 defects in total exceed it.
- Only the full branch was calibrated, while the conclusions rest on the pos and neg branches. The real full-branch χ²/n is 6-12, and the intervals are not rescaled for it.

**4. Low: the D1-vs-D2 comparison counts pinned parameters as overlaps.**
In the full branch, the dV of M2 and M1+M2 is fixed at 0 by the domain, with CI [0, 0]. M1+M2's T is
then M1's T again. These pairs make up 8 of the 28 full-branch pairs per defect (all 8 "overlap"
for A, 6 for B). Without them, non-overlap is **A 7/16, B 6/16**, not 7/28 and 8/28, so "rarest on the
full branch" is partly an artefact. *Fix:* in `compare_datasets` (:2067), skip rows with `(domain)` in
`at_bound` or with lo == hi.

**5. Low: interval endpoints on a bound are not written out.**
`fit_model` returns `ci_at_bound`, but `_fit_row` (:797) drops it. 27 rows have a 95 % endpoint on a
model bound, including:
- D2 A primary pos: M1+M2 dV reaching -1 V, which is why that series' V_used never grows beyond the +1.0 V inner set;
- D2 B primary pos: an M1+M3 "tie" with T at the bound;
- D2 B acq-0/1 sensitivity neg: the selected M1+M3 with T at the bound.

Estimates on a bound are flagged correctly (0 unflagged).

**6. Low: BIC counts parameters that the domain pins.**
In the full branch, `_param_limits` gives dV lo = hi = 0, but k stays 1 for M2 and 2 for M1+M2
(:514, :547). This is harmless here (these models trail by more than 700 BIC), but it is formally
wrong. Either count only parameters with lo < hi, or mark these models as "not testable".

**7. Low: the radial fits use M0-M3 only** (`_fit_radial_job`, :1754); the core fits use all six models.
"M3 is selected inside r_core in every bin" can't be compared with the core's M1+M3; say so in the notes.

**8. Low (wording, notes_mechanism.md).**
- Local ratio at -0.3..-0.1 V: the notes say 0.3-0.6; the measured range is **0.07-0.71** (D1 B 0.54-0.69, D2 B 0.69-0.71 at -0.3 V, D2 A 0.07 at -0.1 V).
- M2 zero-bias ranges: D1 A is -4.0..-5.6 pA (notes: -4.1..-5.5) and D1 B is -2.4..-3.7 pA (notes: -2.5..-3.7). These differences are at rounding level.

## Task 1: hand recomputation (D1 B, trace, repeat 0, rule radius 4.675 nm, same-row S)

D: plain mean of unclipped pixels with r < r_core, outside A's 15 nm disc. S: per-row surface mean
(auditor discs plus A 15 nm / B 29 nm discs excluded), weighted by the core's pixel count in each row.
I0 = -0.0207797 nA. Errors: my own block-16 and single-row bootstraps (different seed), taking the max.

| V | D−I0 hand / mech (nA) | S−I0 hand / mech (nA) | σD h/m (pA) | σS h/m | σ(D−S) h/m |
|---|---|---|---|---|---|
| +1.0 | 0.443488 / 0.443488 | 0.896816 / 0.896816 | 28.3 / 27.4 | 28.5 / 28.1 | 38.1 / 36.9 |
| -0.3 | -0.008815 / -0.008815 | -0.013458 / -0.013458 | 0.47 / 0.43 | 0.15 / 0.15 | 0.40 / 0.36 |
| -1.5 | -0.030645 / -0.030645 | -0.031957 / -0.031957 | 0.22 / 0.24 | 0.13 / 0.14 | 0.13 / 0.15 |

- Max |ΔD| and |ΔS| over all 40 biases: 9e-16 and 2e-15 nA. The pixel counts are identical.
- The errors agree to bootstrap-seed scatter (≤ 10 %).
- Repeat terms recomputed: f− 0.0236, g− 0.0225, f+ 0.1370, g+ 0. The CSV has 0.0234, 0.0222, 0.1371, 0.

Negative-branch refit: natural cubic spline in asinh(S/s) (scipy CubicSpline, my own code), numerical
basis, full covariance including the D–S term and the offset term, V −2.0..−0.1:

| model | hand | dataset1_B_fits.csv |
|---|---|---|
| M1 T | 0.95940 [0.95115, 0.96730], χ² 358.6 | 0.95943 [0.95109, 0.96744], χ² 355.5 |
| M2 dV (V) | −0.04727 [−0.05344, −0.04129], χ² 144.2 | −0.04712 [−0.05323, −0.04118], χ² 141.3 |

The χ² values differ by 1 %, which matches the different bootstrap draws (the errors enter squared).
A naive diagonal WLS (σD only) gives T = 0.948 and χ² 276. The covariance terms clearly matter.

## Task 2: report claims

| claim | check | verdict |
|---|---|---|
| (a) M1 ≥ 8 BIC behind in all 124 window fits | 124 window M1 rows, n = 7 each; min ΔBIC 8.15 (D2 B, acq-0/1 sensitivity), primary 40.0-591; M2 selected 119, n.d. 5 | holds |
| (b) M2 D−S at 0 V | pos-branch prediction −1.9..−5.6 pA vs measured −0.04..+0.73 ± 0.08-0.24 pA: off by 11-49σ in 16/16 series. Neg branch: D1 +1.0..+3.1 pA (2.5-19σ), D2 +0.1..+0.3 pA (within 2σ) | holds |
| (c) coverage 205/209, 132/138, 130/132 | recomputed lo ≤ pt ≤ hi from calibration_cases.csv: identical. 400 defects from 200 cases, 0 failed fits. Intervals are profile likelihood (Δχ² 3.841, the other parameter re-optimised in `_Fitter.interval`/`profile`) | holds, with the caveats in finding 3 |
| (d) confusion near-diagonal, n.d. at ΔBIC < 6 | confusion recomputed from the stored BICs with my own selection code: identical (off-diagonal: 4 M2→M1+M2, 1 M3→M1+M3). Real data: selection re-derived for all 414 series × branch groups, 0 mismatches; within uses strict `< 6` | holds |

## Checked and OK

- The S spline interpolates and is not monotonic. `domain_V` raises outside the measured range (tested, and spied in a test).
- `_param_limits`, `_inner_limits` and `_in_domain_for_box` are correct for both dV sides and for α at both bias signs.
- V_used histories on 32 real series converge in 1-4 refits, so `max_iter` is never binding. No competitive model's interval sits on the domain limit at the end. The k+2 change cannot alter the synthetic results (it would have shown up as failed fits; there were 0).
- M2 shift direction: `s_argument` = V − dV, so a positive dV moves the onset to positive V. The zero-bias test pins S(−dV).
- The offset is subtracted exactly once, from both S (`smooth_surface`) and D (`_Problem`). The offset error is a rank-one common term, and `u` is the correct linearisation.
- The covariance is the exact linearised propagation. The joint (D, S) covariance is positive semi-definite (one S per D). The implied corr(D, S) lies in −0.92..0.99 and the 0.999 clip is never hit.
- BIC k per model is 0/1/1/1/2/2 in all CSV rows.
- `alpha_gt_1` is set whenever α > 1. Estimates on a bound are always flagged.
- D2 acq 0/1 are excluded from the main core fits (V_min_used −1.9), from f and g, and from the radial fits (neg n ≤ 19). The sensitivity rows have −2.0.
- D1 +2.0 V (MoS2_0025, repeat 1) is fitted only in the repeat-1 series, listed in `single_repeat_V`, and kept out of f and g (n_pairs_pos = 19).
- Trace/retrace and the two repeats are always fitted as separate series.
