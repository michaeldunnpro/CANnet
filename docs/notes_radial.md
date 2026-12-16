# Notes: radial map (Feature 1, `defect_iv/radial.py`)

Every number below comes from `python -m defect_iv.radial` (outputs in `results/radial/`, machine summary
in `results/radial/summary.json`). Currents are **raw and signed, not offset-corrected** (the adopted
offset from `audit.load_offsets()`, which is 0, is subtracted). "Dark" = ΔI < 0 (more negative signed
current; at V < 0 that means a larger |I|). All radii are **apparent** radii.

## How to run

```
.venv/Scripts/python.exe -m defect_iv.radial              # all four datasets, about 2-3 min
.venv/Scripts/python.exe -m defect_iv.radial --datasets 1 --no-figures
.venv/Scripts/python.exe -m pytest -q tests/test_radial.py  # 19 tests, about 6 s (two need the raw data / results)
```

It reads the raw `.ibw` files, `results/tracking/dataset{N}_centres.csv`, the auditor's mask cache
(`results/cache/audit/mask_d{N}.json`, via `audit.mask_spec`) and `results/audit/offsets.csv`. The seeds
are fixed (bootstrap seed 0), so a rerun reproduces the CSVs exactly. `results/cache/radial/` holds only
scratch check scripts.

## What was built

- Contract functions: `radial_edges_nm`, `radial_profile`, `core_current`, `profiles_for_scans`,
  `half_contrast_radius`, `load_profiles`, `load_core_radius`. Extras: `analyse_defect` (profiles +
  half-contrast + ring test per scan and channel), `half_contrast`, `ring_test`, `map_arrays`,
  `centres_rows_from_truth(sweep)` (centre rows from `SimTruth`), `default_surface_mask`,
  `boot_weights`, `pixel_noise_nA`, plus the diagnostics `placebo_calibration`, `halo_sectors` and
  `flatness_test`.
- Everything runs unchanged on `SimSweep.scans`. Simulated scans (dataset ≥ 100) have no auditor mask,
  so the surface excludes discs of `mask_radius_nm` (default 15 nm, scalar or {label: r}) around every
  defect's per-scan centre. `mask_discs=[(x, y, r), ...]` replaces that, and `surface_mask=` passes any
  bool image. `clip_nA=` sets the rail for lowered-rail sims (`io.Scan.clipped` hard-codes 20 nA).
- `core_current(scan, channel, centre_nm, r_core_nm, *, exclude=(), n_boot=2000, seed=0, ...)`
  (the contract signature plus keyword options) returns: `I_nA` / `I_err_nA` (core mean, i.e. D),
  `I_surface_nA` / `I_surface_err_nA` (same-row surface weighted like the core, i.e. S), `dI_nA` /
  `dI_err_nA` (joint bootstrap), `n_px`, `n_rows`, `clipped_frac`, `cover_frac`, `surface_kind`,
  `valid`, `reason`, `z`, `block_rows` (16), `I_offset_nA` (0), `offset_corrected` (False), `x_nm`,
  `y_nm`, `r_core_nm`.

### Method

- **Bins:** 0.5 nm to 30 nm (D1/D2); 0.1 nm to the frame diagonal (D3/D4; bins outside the frame come
  out invalid).
- **Surface reference (`same_rows`):** for every bin, the per-row mean of the surface pixels is weighted by
  that bin's pixel count in the same row, so row streaks cancel exactly. Surface = unclipped pixels
  outside the auditor's dataset mask, outside a disc around each defect at its per-scan centre (the
  auditor's radius: 15 nm for A, 29 nm for B), and outside the other defect's disc. An annulus row with
  fewer than 8 surface pixels borrows the nearest covered row within 8 rows. If that fails, the bin
  falls back to `frame` (reason `surface_frame_fallback`). This never happened in D1/D2, where every row
  has ≥ 48 surface pixels. `frame_edge` is used when the frame has no valid surface (< 2000 px or
  < 32 rows): the reference is the outermost valid bin. In D3/D4 this applies to every scan.
- **Other defect:** its pixels are left out of the annuli and the surface. I implemented the prompt's
  wording ("mask the other defect, and mask bins with < 50 % angular coverage"), not the contract's
  "invalid when the bin overlaps the other defect's mask": see "Contract deviations" below.
- **Validity:** `cover_frac` = the fraction of 360 points on the bin's mid-radius circle that lie inside
  the frame and outside the excluded discs; invalid when < 0.5, when > 5 % of the pixels are clipped, or
  when the bin has no pixels.
- **Errors (user decision 1):** one joint circular block bootstrap over frame rows (block 16, 2000
  resamples, seed 0). Per-row sums and counts per bin (n_rows x n_bins) and the row-weight matrix
  (n_boot x n_rows, drawn once and cached) give every resample by matrix products. Annulus and surface
  are resampled together. Two additions (see "Thresholds"):
  1. Each SE is the larger of the 16-row block SE and the single-row SE from the same machinery. A
     16-row block bootstrap is degenerate for bins that span only a few rows: the 0-0.5 nm bin of an
     86 nm scan spans 3 rows, which fall inside one block and are always drawn together.
  2. Bins that span fewer than 8 rows also get a floor of noise_px / sqrt(n_px). noise_px is the
     robust std of the image minus its 3x3 local mean, times sqrt(9/8).
  `dI_err_block_nA`, `dI_err_row_nA`, `dI_err_floor_nA` and `block_rows` are in the profile CSVs.
- **Half-contrast radius:** amplitude A = mean ΔI of the two innermost bins. r_half = the first radius
  (bin centres, linear interpolation) where ΔI/A < 1/2, over the valid bins contiguous from the centre.
  Its error is the SD of r_half over the joint-bootstrap draws (the larger of the block and row sets).
  Status `ok` needs |A/err| ≥ 3; `unstable` if < 80 % of draws cross.
- **Core radius:** r_half at the scan and channel with the largest |amplitude z| (status ok), per
  defect and dataset (`core_radius.csv`). The extra columns give the same at the strongest
  negative-bias contrast.
- **Ring test:** for each candidate bin k beyond the two centre bins (out to 15 nm in D1/D2), ring =
  mean of bins k-1..k+1, centre = mean of bins 0-1, outside = mean of the valid bins k+2..k+7. For
  each sign s: z_c = s(ring − centre)/SE and z_o = s(ring − outside)/SE (joint-bootstrap SEs, with the
  floor). Score = max over (k, s) of min(z_c, z_o); **ring if score ≥ 5**. The test uses only
  differences within one profile, so it doesn't depend on the surface reference. Label: `same_sign`
  (the centre has the ring's sign or no significant contrast, i.e. a donut), `opposite_sign`
  (significant centre of the other sign, e.g. a dark core in a bright ring), `none`, or `untestable`.
  Only `status == "fitted"` centres are tested: otherwise `ring = untestable`, and `reason` keeps the
  unshifted verdict (`centre_interpolated;unshifted:none`). For a detected ring the profile is redone
  with the centre moved by ±1σ in x and in y (σ = max(tracking error, 1 px)). `survives_centre_shift`
  is True only if all 4 shifted profiles give the same ring label and sign (`n_shift_pass`).

### Local-annulus reference (sensitivity check, contract decision 6)

`core_current(..., surface="annulus", annulus_r_in_nm=..., annulus_r_out_nm=30.0)` (also on
`radial_profile`). The default `surface="same_rows"` is unchanged: a test reproduces the written
`dataset1_A_profiles.csv` exactly, so the figures were not regenerated.
- Reference pixels: annulus_r_in ≤ r < 30 nm around the same centre, outside the `exclude` discs (the
  other defect's mask), unclipped. The surface mask is ignored here: B's own 29 nm disc would remove
  its whole annulus.
- The annulus pixels go through the same row-by-row weighting as same_rows, so streaks still cancel.
  A bin whose rows lack annulus pixels uses the plain annulus mean (reason `annulus_mean_fallback`).
  Errors come from the same joint block-16 bootstrap, the return keys are the same, and
  `surface_kind = "annulus"`.
- **Inner radii** (`ANNULUS_R_IN_NM`, beyond the measured contrast extent): **A 15 nm, B 20 nm**.
  When the caller gives none, the default is 20 nm (`ANNULUS_R_IN_DEFAULT_NM`, safe for both).
  core_current doesn't know the defect label, so pass `annulus_r_in_nm=radial.ANNULUS_R_IN_NM[label]`.
- **10 nm scans:** raises `ValueError` (the annulus has < 2000 px / < 32 rows; it lies outside the
  frame). Their default reference stays `frame_edge`.
- Caveats:
  - Near the frame edge the annulus is one-sided. Only 66-86 % of B's 20-30 nm annulus (and 76-80 % of
    A's 15-30 nm one) is usable, outside the other defect's disc and inside the frame. A linear
    x-background then biases it too: in a simulated test with the defect at x = 25 nm this gave −2.4
    to −11 σ.
  - B's annulus contains its halo tail (about −0.02 to −0.05 of |S| at 20-30 nm), which makes |ΔI|
    smaller.
- First real numbers (core r = 3 nm, trace, repeat 1; same_rows → annulus, pA):
  - D1 B: −1 V +1.00 ± 0.52 → +0.27 ± 0.50 (the flat background offset is removed); +1 V
    −570 ± 28 → −489 ± 26 (−14 %); −2 V −13.4 → −13.3.
  - D2 B: −1 V +1.42 → +0.65; +1 V −99.9 → −90.7; −2 V −93.9 → −86.1.
  - A agrees within errors in both datasets (for example D1 +1 V −459 ± 21 vs −463 ± 29; D2 −2 V −13.4
    vs −14.4).
  So the reference matters for B at the 10 % level and for its small negative-bias contrasts. It
  hardly matters for A.

## Thresholds chosen and how they were checked

- **Error calibration on placebo profiles:** the same machinery, centred on 4 defect-free points per
  dataset (≥ 12 nm from the auditor's mask and the frame edge), bins to 8 nm, every scan and channel
  (648 / 656 profiles; `placebo_calibration.png`). z itself has SD 1.05-1.84 (D1) and 1.14-2.03 (D2),
  rising with r. But z at the same point and bias is 0.6-0.8 correlated between repeats, so most of this
  is **real static surface structure**, not noise. The noise test is (ΔI_rep0 − ΔI_rep1) /
  hypot(err0, err1): its SD per bin is 0.76-1.04 (D1) and 0.87-1.16 (D2), overall 0.97 and 1.05.
  Without the floor the innermost bin had SD 1.7 (and z SD 4.2). So the errors are calibrated for noise.
  **They do not cover static texture of about 1-2 σ on the surface itself.**
- **Ring threshold 5:** on the placebos the ring score never exceeds 2.3 (D1) / 2.4 (D2), and 0 of
  1304 profiles reach 3. I still chose 5, not 3-4, for two reasons. A Gaussian spot seen from a centre
  off by more than √2 σ gives a fake donut, and real spots are 1.2-1.5 nm wide at V < 0. Also, defects
  have non-circular structure that the placebos don't test. Values between 3.5 and 5 are reported in
  `rings.csv` (`ring_z`).
- Flatness (D3/D4): see below.

## Findings

### Core radius (`core_radius.csv`)

| dataset | defect | r_core_nm (max \|z\|) | picked at | z | r_half at strongest V < 0 |
|---|---|---|---|---|---|
| 1 | A | 2.71 ± 0.10 | +1.8 V, trace, rep 0 | −61.0 | 2.42 ± 0.33 (−0.3 V, retrace rep 1, z +7.8, bright) |
| 1 | B | 4.67 ± 0.24 | +1.3 V, trace, rep 0 | −43.5 | 6.41 ± 0.47 (−2.0 V, retrace rep 0, z −8.4) |
| 2 | A | 3.14 ± 0.12 | +2.0 V, retrace, rep 1 | −57.2 | 2.05 ± 0.17 (−2.0 V, trace rep 0, z −12.5) |
| 2 | B | 4.50 ± 0.22 | +2.0 V, retrace, rep 1 | −51.4 | 8.00 ± 0.25 (−2.0 V, trace rep 1, z −30.0) |
| 3 | C | 2.43 ± 0.18 (rel. frame edge) | +1.4 V, retrace, rep 0 | −30.4 | 1.49 ± 0.44 (−0.4 V, z +5.4, bright) |
| 4 | C | 1.68 ± 0.14 (rel. frame edge) | +1.3 V, trace, rep 1 | −13.6 | 1.74 ± 0.22 (−0.6 V, z +8.9, bright) |

As expected, the largest |z| always falls at +1.3 to +2.0 V, where the contrast is largest.

### Apparent radius against bias (median r_half_nm [IQR], status ok, both channels and repeats)

| dataset, defect | +1.0..+2.0 V | +0.2..+0.9 V | −0.7..−0.1 V (bright) | −2.0..−1.6 V |
|---|---|---|---|---|
| D1 A | 3.10 [3.01-3.37] n=42 | 4.24 [4.04-4.80] n=32 | 2.04 [1.66-2.55] n=14 | none (no fitted contrast) |
| D1 B | 4.79 [4.57-5.07] n=42 | 6.55 [6.14-7.12] n=32 | 3.30 [2.41-4.14] n=8 | 5.67 [5.62-6.41] n=5 |
| D2 A | 3.42 [3.21-3.69] n=44 | 4.32 [3.89-4.82] n=26 | 2.55 [1.68-2.81] n=19 | 2.18 [2.08-2.51] n=11 |
| D2 B | 5.01 [4.57-5.52] n=44 | 6.08 [5.67-8.45] n=23 | 4.19 [3.90-4.65] n=11 | 5.17 [4.51-5.87] n=16 |
| D3 C* | 3.00 [2.55-3.12] n=42 | 3.52 [3.30-3.69] n=17 | 2.31 [2.20-2.59] n=10 | none |
| D4 C* | 1.80 [1.73-1.88] n=13 | 0.95 n=2 | 1.88 [1.55-2.12] n=10 | 2.26 n=1 |

*relative to frame edge, so the radius is biased low (the reference still contains contrast).

- The apparent radius **grows as the bias drops from +2 V towards +0.2 V** (A: 3.1 → 4.2 nm; B:
  4.8 → 6.6 nm, D1) and is smallest in the bright window −0.7..−0.1 V (A about 2.0-2.6 nm). D1 and
  D2 agree within the IQRs, except at −2 V, where A's D1 contrast is too weak to measure.
- B at −2 V: the D1 r_half (5.7 nm) is pushed outward because the profile is a donut (below), so
  the amplitude from the two innermost bins is weaker than the ring.
- The bright window (ΔI > 0 at V < 0, i.e. smaller |I|) is clearly visible in every map: A at
  −0.5..−0.2 V (D1) and −0.7..−0.3 V (D2), B at −0.4..−0.3 V (D1) and −0.6..−0.4 V (D2), C at
  −0.4..−0.3 V (D3) and −0.7..−0.5 V (D4). I made no physics interpretation (Feature 2's job).

### Rings (`rings.csv`)

- **One scan passes z ≥ 5, and it does not survive the centre shift:** D1 B, −2.0 V, rep 0, trace:
  `same_sign` ring (dark annulus) at r = 2.25 ± 0.25 nm, score 5.7 (z vs centre 6.0, vs outside
  5.7), only 2 of 4 shifted centres pass.
- The same feature is in all four D1 B −2.0 V scan/channels: a dark annulus at r = 2.25 nm with a
  less-dark centre, scores 5.7 / 4.8 / 4.1 / 3.7. D2 B −2.0 V rep 1 is weaker: 4.8 (trace,
  r 2.75 nm) / 4.4 (retrace, 2.25 nm). D2 B rep 0 and −1.9..−1.6 V have a flat-bottomed dark core to
  about 3 nm (scores ≤ 3). By eye in the raw image (D1 MoS2_0104/0105) it is a dark ring of radius
  about 2.5 nm around a lighter centre. **So it is a consistent but individually marginal donut, not
  a significant ring by the stated rule.**
- **No opposite-sign ring anywhere.** The audit's "dark core inside a bright ring" for B at −2 V is not
  what the raw signed current shows. In raw current it is a dark (larger |I|) annulus with a less-dark
  centre, and ΔI stays negative out to 15 nm. The bright ring is probably an artefact of a flattened
  or contrast-normalised view.
- A (D1 −2.0 V), A (D2 −2.0..−1.8 V) and C: no ring (scores ≤ 2.9). Interpolated D1 centres
  (−1.8..−0.5 V) and the rejected D3 −2.0 V centres are `untestable`. Their unshifted verdict is `none`
  anyway.

### B's halo: real out to about 15-20 nm; beyond about 20 nm at the level of a frame-scale background

- Sector test (`halo_sectors.png`): the median of ΔI/ΔI(centre) over the strong-contrast scans
  (|amplitude z| ≥ 10, mostly V > 0, fitted centres) in the right, up, left and down quarters agrees
  within about 0.03 out to 30 nm: 0.25 at 10 nm, 0.12 at 20 nm, 0.05 at 28 nm in both D1 and D2.
  The same-row reference removes any y-gradient, and an x-gradient would make left and right differ.
  So the halo is **centred on B and isotropic**, not a surface gradient. A falls to < 0.02 by
  about 15 nm.
- There is also a frame-scale background. At −1.5..−0.7 V, where neither defect has contrast, ΔI
  around B is +1.0 pA (D1) and +1.3 pA (D2) at **every** radius from 1 to 29 nm and in every sector
  (left slightly larger than right). Around A it is −0.4..+0.5 pA. In ratio form that is ΔI/|S| ≈
  +0.02, i.e. about 2 % smaller |I| in B's lower-left part of the frame than on the same rows to the
  right. This flat offset is the uniform pale-red band in the B maps at negative bias.
- At V ≥ 1 V, B's ΔI/|S| is −0.088 / −0.050 / −0.029 / −0.018 (D1) and −0.131 / −0.078 / −0.046 /
  −0.031 (D2) at 10-15 / 15-20 / 20-25 / 25-30 nm, against the ~0.02 background (A: −0.02 at
  10-15 nm, about 0 beyond). **Verdict:** the halo is real to about 15-20 nm (3-6x the background). The
  part beyond about 20 nm is the same size as a 2 % multiplicative background, so the auditor's
  "26 nm extent" is partly background. The same-row reference does not remove such fast-axis
  (x-position) variations of the surface current.
- A's maps show weak positive ΔI beyond about 18 nm at V > +1 V (red in the ΔI panel; ΔI/|S| about
  +0.004, z mostly < 3). That size is consistent with the same background (part of A's same-row
  reference lies in B's lower-|I| region). I did not separate the two.

### Datasets 3 and 4: no clean surface; maps are relative to the frame edge

- Flatness test: for every scan and channel with |amplitude z| ≥ 5 (relative to the edge), I fitted
  ΔI = a + b·r by weighted least squares over the outermost 1 nm of valid bins. The profile counts as
  "flat" when |b/SE(b)| < 3 **and** |b|·1 nm < 10 % of the amplitude. Result: **D3: 4 of 57 flat
  (7 %); D4: 0 of 21.** Slopes are significant (z 4-10) at every positive-bias contrast, and the change
  over the last nm is 6-30 % (D3) and 20-70 % (D4) of the amplitude (`d3_d4_flatness.png`). The profile
  doesn't flatten before the frame edge, which agrees with D1/D2, where A still has about 30 % and B
  about 50 % of the centre contrast at r = 5 nm.
- So `surface_kind = frame_edge` everywhere in D3/D4. Every D3/D4 figure is labelled "relative to
  frame edge", and the ratio panel uses |I(edge annulus)|. **Don't use D3/D4 ΔI or radii as absolute
  numbers.** The reference annulus also moves with bias and coverage. Example: D3 rep 0 +1.8/+1.9 V
  show positive ΔI at 3-5.4 nm, which means only that the outermost valid bin is darker than that
  region in those two scans (I did not investigate why).
- Valid radius: about 4.5-5.5 nm in D3 (C at about (4.5, 3.6) nm). In D4, C drifts to the bottom edge
  (y = −1.5 to +1.8 nm): only 2.5-4 nm is valid, and above about +1.3 V (and at some biases from
  +0.8 V) every bin has < 50 % coverage, so those columns are blank. 36 D4 scan/channels have status
  `centre_invalid`.

### Reproducibility (`dataset{N}_{X}_repro.png`)

The trace − retrace difference / combined error has SD 0.83-0.93 (D1/D2) and 0.67-0.76 (D3/D4). The
two channels share the same rows, so this is not independent evidence, but it shows the errors are not
too small. The repeat 0 − repeat 1 difference has SD 1.22-1.28 (D1 A), 1.84-1.91 (D1 B), 1.36-1.38
(D2 A), 1.65-1.71 (D2 B), 1.71-1.82 (D3) and 1.03-1.10 (D4). The excess comes as whole bias columns at
+0.5..+1.5 V (contrast changing between the down and up scans, matching the auditor's 10 % surface
change at +1 V in D1). In D2 B there is also a −2..−1.8 V excess, where rep 1 is darker at all radii.
**Repeat-to-repeat changes are real and larger than the noise.** Keep the repeats separate.

## Contract deviations and things that turned out wrong

1. **Contract: "valid is False when the bin overlaps the other defect's mask".** Not implemented
   literally. That rule would truncate A's profile at about 13.5 nm (B's 29 nm disc lies 42.5 nm away)
   and B's at 27.5 nm. Instead the other defect's pixels are excluded and the bin is invalid only
   when the remaining angular coverage is < 50 % (the prompt's wording). Those bins carry
   `other_defect_masked` in `reason`. A disc that doesn't contain the centre can never block > 50 %.
2. **Decision 1 (16-row block bootstrap) is degenerate for bins that span fewer than about 2 blocks of
   rows.** The errors are max(block SE, row SE), plus the pixel-noise floor for < 8 rows (see above).
   This is my implementation choice and needs a lead or user confirmation.
3. **Audit / simulate notes: "B at −2 V: dark core inside a bright ring".** Not in raw signed current
   (see Rings).
4. **Prompt: "take the surface from the same rows so streaks cancel".** It does cancel row streaks, but
   it leaves fast-axis (x-position) background differences of about 2 % of |S| (about 1 pA at
   negative bias). These dominate B's map at no-contrast negative biases.
5. `io.Scan.clipped()` hard-codes the 20 nA rail (the simulator already flagged this). I worked around
   it with `clip_nA=`.

## Open questions / decisions for the user

- **Ring threshold:** 5 (chosen) against 4. At 4, three of the four D1 B −2.0 V scan/channels and one
  D2 B −2.0 V scan pass. The centre-shift survival would still have to be checked; the one passing
  scan survives only 2 of 4 shifts.
- **Core radius rule:** the contract rule (largest |z|) picks +1.3..+2.0 V radii (A 2.7-3.1 nm, B
  4.5-4.7 nm). The negative-bias radii differ: A about 2.0-2.4 nm, B 6.4-8.0 nm at −2 V. Feature 2
  uses one radius for all biases, so its 0.5x / 1.5x sensitivity check matters.
- **Error floor and max(block, row):** confirm, or prefer a different treatment of few-row bins.
- The fast-axis background (about 2 % of |S| near B) is now covered by the `surface="annulus"`
  sensitivity check (decision 6). It is not corrected in the primary same-row reference.
