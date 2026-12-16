# Code review, Wave 4a (independent checker)

Scope: `io.py`, `audit.py`, `tracking.py` (also the new `anchor_enhanced_to_partner`), `radial.py`,
`models.py` and their tests. I did not touch `mechanism.py` or `anomaly.py`. I edited no code, tests or results.

## Findings (ranked)

**1. Interpolated D1 centres are biased by 0.5-3.5 nm, but `drift_err_nm` reports 0.34 nm.** Code:
`tracking.py:396-405`, where `fit_drift` bootstraps points iid, plus `predict` at :292-295.
- Evidence: the last 8 fitted A frames in D1 (acq 43-50, -0.2..-0.5 V) all have fit − drift x = +0.41..+0.57 nm. That is a systematic lag, not scatter.
- The enhanced fits of both A and B at -1.9/-2.0 V sit +3.4..+3.8 nm in x from the track, with `drift_err_nm` = 0.36. So the gap from -0.6 to -1.8 V (27 frames) is extrapolated with a 10x understated error.
- Impact on the core contrast (`core_current`, r = 2.71 nm, trace):
  - A at -0.6 V: +0.35/+0.39 pA at the track centre, against −0.02/+0.02 pA with the centre moved +3.5 nm.
  - A at -0.5 V (fitted, used as an illustration): 3.2-3.7 pA against 0.7-1.1 pA.
- So D1 "no contrast from -0.6 to -1.8 V" and the window scan there depend on an unknown centre offset.
- Fix: give the error a floor that grows with gap length (block or leave-gap-out residuals, or the measured 3.5 nm). Downstream, recompute D with the centre moved by ±err. The notes already say the A−B separation at D1 -2 V is unchanged, so using those fits as drift anchors is an option.

**2. `test_real_centres_table` will fail after decision 8.** Code: `tests/test_tracking.py:232` asserts
`x_nm == x_fit_nm` for every `fitted` row. Rows with `+anchored_to_partner` are `fitted` but have `x_nm != x_fit_nm`. Fix: exempt those rows, or check them against B + separation.

**3. Decision 8 anchors A to B's enhanced fit, which is itself off-track.** Code: `tracking.py`, `anchor_enhanced_to_partner`. I reproduced it on `results/cache/dataset2_centres_before_d8.csv`:
- The normal separation from 42 frames is (32.40, 27.54) nm.
- A's own fits in 6 frames (-2.0..-1.8 V, including -1.9 V) are within 0.1-0.75 nm of A's drift track.
- The anchored positions are +2.70..+3.07 nm from A's track, because B's enhanced fits are +2.7..+3.1 nm from B's track.
- So the rule assumes that B's -2 V feature marks B's site and that A's own fit is the outlier. The code applies this silently and with no outlier protection.
- Other points:
  - `t_s` and the drift columns are not recomputed.
  - The anchored error (B error ⊕ separation scatter, about 0.2-0.3 nm) ignores the 2.7 nm disagreement between the two hypotheses.
- Suggest: record the alternative (the own fit) in the outputs and run the D2 A core-current sensitivity at both centres.

**4. A clean checkout crashes `radial_profile` / `core_current` on real scans when no `spec=` is given.** Code: `radial.py:272` calls `audit.mask_spec(d, None)`. When the git-ignored `results/cache/audit/mask_d{N}.json` is missing, `audit.py:461` indexes `scans[0]` with `scans=None` and raises `TypeError`. Verified in the clean env: `test_real_d1_A_plus2V_dark_and_d3_frame_edge` and `test_default_profile_reproduces_written_csv` fail until `radial`/`audit` main has run once. Fix: `scans = scans if scans is not None else io.load_dataset(dataset)` at the top of `mask_spec`.

**5. Running only some datasets silently changes or deletes results.**
- `python -m defect_iv.tracking --datasets 1` skips the partner anchors (`tracking.py:1457`). I measured the D1-only run against the full run: drift orders [2,2] instead of [4,1], and interpolated centres move by up to **4.6 nm** (MoS2_0103, A).
- `python -m defect_iv.radial --datasets 1` overwrites `half_contrast.csv`, `rings.csv` and `core_radius.csv` with D1 rows only (`radial.py:1403-1405`, where `OUT_DIR` is hard-coded).
- Fix: load the partner's pass A from the cache or CSV, and merge rows by dataset.

**6. Untracked, unkeyed caches decide the committed results.** Code: `audit.py:332-335` (`blobfit_tracks_d{N}.json`) and `:457-459` (`mask_d{N}.json`). Neither is keyed to the inputs (compare `tracking._scans_key`), so a change to `blob_fit` or the extent logic would silently reuse old masks in audit and radial. They are consistent at the moment: the clean regeneration is byte-identical.

**7. Test gaps.**
- No test exercises the enhanced-|I| regime (decision 4: fit kept, excluded from the drift and jump test), the pass-B partner anchors, or `outside_frame`.
- In the synthetic tracking sweep, amp < 0 at V > 0 and amp > 0 at V < 0, so `enh` is always False. A regression that fed enhanced fits into the drift fit would pass every test.
- `test_real_centres_table` checks the committed CSV, not the code.

**8. (Info) Block-16 errors rarely bind for compact bins.** I reimplemented the circular bootstrap independently on D1 B, MoS2_0044, trace:
- 0-0.5 nm: block SE 0.0130 vs row SE 0.0268.
- 10-10.5 nm: 0.0114 vs 0.0152.
- 25-25.5 nm: 0.0091 vs 0.0093.

A ratio statistic doesn't change when its rows are drawn more than once together. Also, the SE is conditional on the bin being drawn (31 % of block resamples miss the 0-0.5 nm bin). So `max(block, row)` plus the floor sets the errors, as notes_radial deviation 2 says. The placebo repeat-difference SD of about 1 supports the calibration. This is not a bug; record it.

**9. (Cosmetic)** `estimate_offset` sets `n_scans` to the number of distinct repeats, not scans (`audit.py:252`).

## Task 1: clean-environment rerun

- Setup: the git index (pre-decision-8) was exported to `%TEMP%`. A fresh venv was built from `requirements.txt`: numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2 and igor2 0.5.17, the same as the repo venv. The run used the index copy of `Datasets/` with no caches.
- Commands: `python -m defect_iv.tracking` (14 min 18 s, blob_fit rerun, n_boot 300), then `python -m defect_iv.radial` (3 min 48 s, full 2000 resamples).

| Output | Rows | Cells differing |
|---|---|---|
| tracking/dataset{1-4}_centres.csv | 162/164/82/82 | 0 |
| radial/dataset{1,2}_{A,B}_profiles.csv | 9720/9840 | 0 |
| radial/dataset{3,4}_C_profiles.csv | 23288 each | 0 |
| radial/half_contrast.csv, rings.csv, core_radius.csv | 980/980/6 | 0 |
| blob_fit and audit mask caches | — | byte-identical |

- pytest for io, audit, models and tracking passed on the fresh checkout (55). For radial, 2 tests fail before the audit cache exists (finding 4). All 74 pass after the run.
- The temp directory has been deleted.
- The lead's decision-8 change postdates my export, so my comparisons are against the pre-change CSVs.

## Task 2: hand recomputation (igor2 + numpy only)

The surface is the unclipped mean outside the dataset discs. Profiles use raw current with the same-row reference, weighted by the annulus pixel count per row. Values below are in nA.

| Quantity | Hand | CSV |
|---|---|---|
| D1 MoS2_0044 +1.0 V trace, surface | +0.816810 | +0.816810 |
| D1 MoS2_0045 +1.0 V retrace, surface | +0.738131 | +0.738131 |
| D1 MoS2_0084 −1.0 V trace, surface | −0.050730 | −0.050730 |
| D1 MoS2_0085 −1.0 V retrace, surface | −0.051034 | −0.051034 |
| D1 B, 0044 trace, bin 2.0-2.5 nm: I / S / ΔI | +0.376649 / +0.912741 / −0.536092 | identical |
| D1 B, 0105 (−2.0 V, enhanced centre), bin 2.0-2.5: ΔI | −0.015965 | −0.015965 |
| D1 B, 0084 retrace (interpolated centre), bin 3.0-3.5: ΔI | +0.000776 | +0.000776 |

All 8 surface points (both channels, both repeats at ±1 V) and 9 profile bins agree to the CSV's 6 significant figures, as do `n_px` and `n_rows`. There are no mismatches.

## Checked and OK

- Axis order: [row = slow, col = fast] with x = column, consistent across io, audit, tracking and radial. The test_io transpose check fails on a broken loader.
- Sign: positive surface current at +1 V and negative at −1 V. "Dark" is ΔI < 0.
- nm/px: sizes come from the note (86 nm and 10 nm), giving 0.336 and 0.039 nm per pixel.
- Bins: 60 bins of 0.5 nm to 30 nm. `searchsorted(side="right")` puts r into [lo, hi), and r = 30 nm is excluded.
- Trace and retrace are kept separate in radial. The tracking centre is the channel mean; the trace − retrace offset of 0.10-0.17 nm in x is negligible.
- Missing repeat: MoS2_0025 has `repeat = 1` and `has_repeat = False` in io, tracking and radial (120 vs 240 rows), and the repeat-0 map column is marked missing.
- Row timing: `t_s` follows the row formula (for example MoS2_0025 A: y = 56.1 nm gives 10.69 s), with the down-scan order reversed.
- Interpolated or rejected centres take the drift value, and the ring test refuses them.
- Clipping masks and the >5 % rule work. Since |I| ≤ 11.8 nA in all data, nothing is clipped.
- The adopted offset of 0 is subtracted and the maps use raw current.
- `models.py`: the model forms and degeneracies are correct.
