# Notes: tracking (`defect_iv/tracking.py`)

Run: `.venv/Scripts/python.exe -m defect_iv.tracking` (about 1 min with the blob_fit cache in
`results/cache/tracking/`; `--no-cache` reruns blob_fit). Tests: `tests/test_tracking.py`.

## What was built

- `blob_fit_rows`: blob_fit in-process on `io.Scan` lists (real or simulated), typed rows, cached.
- Labels A/B (D1/D2) and C (D3/D4) from blob_fit tracks (`LABEL_REFS`, within 15 % of the scan size).
- Frames blob_fit did not detect are refitted (`blob_fit.fit_blob(forced=False)`) around the drift
  prediction on a line-flattened copy with the predicted defects masked (`refit_free`, or
  `refit_dark_core` at bias <= blob_fit's `--ring-bias` = -1.75 V).
- Per-channel good-fit checks (`Thresholds`: |amp|/err >= 5, FWHM range, centre error, centre not
  at bound, trace/retrace agreement). Trace and retrace are combined by inverse variance after
  inflating blob_fit's covariance errors (err^2 = (f sigma_cov)^2 + j^2, fitted by ML).
- Drift: Huber-IRLS Legendre polynomial in **acquisition time at the defect's row**, order by
  contiguous-block CV (1-SE rule), bootstrap band; A and B share one rigid curve plus a constant
  offset. Pass B adds the partner dataset's fitted centres as anchors (D1<->D2, D3<->D4).
- Status: `fitted` (centre = fit), `rejected` (fit > 4 sigma and > 1.5 px from the track; centre
  = drift), `interpolated` (no good fit; centre = drift). `reason` holds the source/why code.

## Decisions

- **Enhanced-|I| regime (user decision 2026-12-16).** A good fit whose amplitude sign equals the
  bias sign (the contrast *adds* |I|) keeps its own fitted centre (reason suffix
  `+enhanced_absI`) and is left out of the drift fit, the jump test and the partner anchors.
  It gets no outlier protection from the drift track; the per-channel checks still apply.
  Flagged frames: D1 A and B at -1.9/-2.0 V; D2 A at -1.8..-2.0 V and B at -1.6..-2.0 V; D3 C at -1.7 V.
- Centres downstream (radial map) use `x_nm, y_nm` as in the contract, so at these biases the
  map is centred on the feature visible at that bias.

## Findings

- Contrast signatures from the fit amplitudes (dark = negative amplitude on the flattened image):
  A: dark +2..+0.2 V, bright -0.2..-0.5 V (D2: -0.3..-0.7), dark at -2.0 V (D2: -1.8..-2.0).
  B: dark +2..+0.2 V, bright -0.2..-0.4 V (D2: -0.3..-0.6), dark -1.9..-2.0 V (D2: -1.6..-2.0).
  So **A also has a weak dark feature at -2 V**, not only B (the prompt says only B appears there).
- **The -2 V "displacement" is not one effect.** The B - A separation is drift-independent:
  - D1: -32.4 +- 0.2, -27.5 +- 0.4 nm (normal regime, n = 43) and -32.3, -27.5 nm at -2.0 V.
    No relative shift. Both A and B sit about +3.5 nm in x from the drift track at -2 V, so in
    D1 the track is wrong at the end of the sweep (it is extrapolated over acq 49-78, about 10 min,
    with no contrast to fit). **Interpolated D1 centres at -0.5..-1.8 V may be off by up to about
    3.5 nm in x although `drift_err_nm` says about 0.3 nm.** That matters little where there is no
    contrast, but the ring test must not lean on those centres.
  - D2: separation -29.7 +- 0.3 nm in x at -1.8..-2.0 V against -32.4 nm normally: a real
    relative shift of about 2.7 nm. Which defect's feature moved can't be told from this alone.
  - A's fitted x jumps about 3.5 nm between D1's last scan and D2's first (about 80 s apart, both
    -2.0 V) while B's moves < 1 nm. A rigid sample can't do that: either A's faint -2 V spot is
    another feature, or the tip changed. Open for the physics sceptic.
- D4: C drifts out of the 10 nm frame (9 frames `outside_frame`); only 21 of 82 frames are fitted.
- D3/D4 C lies within about 9 nm of B's extrapolated position under the x = +col, y = +row
  offset hypothesis (`summary.json` -> `identity_of_C`). Not proof that C = B.
- D3 C at -2.0 V: 2 fits rejected as jumps (the dark feature near (8, 2) nm the auditor saw).

## Open questions

- Is A's -2 V feature (D1) the same object as A? See above.
- Should the drift error be inflated in long extrapolated gaps? Not done; flagged instead.

## Decisions 8 and 11 (user, 2026-12-16): tried, then reverted, except the error floor

- **Tried:** anchoring A to B at D2 -2 V (physics review Q1). Then, after code review finding 1,
  using "rigid" enhanced fits (both defects agree on the normal separation) as drift points.
- **Why it was wrong:** the D1 and D2 tracks from normal-regime fits agree across the 80 s boundary
  (A 54.3 -> 54.7 nm, B 21.9 -> 22.3 nm in x). The -1.6..-2 V features sit +3.4 nm (D1, A and B)
  and +2.4..+3 nm (D2, B) in x from those sites. In D2, A's own fit (dark lobe) is on A's site,
  and over the next 7 min "B" moves 24.6 -> 20.8 nm while A moves 54.2 -> 53.3 nm. So the -2 V
  *features* are shifted (probably the tip: a second conducting apex), not the defects. Using
  them as drift points pulled the D1 track 1.3 nm the wrong way and gave 6 false jump rejections
  for A at -0.3..-0.5 V. The B-continuity argument for anchoring was not discriminating: B's
  shifted feature is itself continuous across the boundary.
- **Kept:** the feature's own fit for every enhanced frame (decision 4). The anchored alternative
  is in `results/tracking/dataset2_anchored_sensitivity.csv` (D2 A, -2.0..-1.8 V). The
  gap-length error floor (`calibrate_gap_floor`, decision 11) is also kept. Code-review finding
  1's "interpolated D1 centres off by up to 3.5 nm" assumed the -2 V fits mark the sites, which
  the boundary agreement contradicts. The smaller systematic lag it found (+0.4..+0.6 nm over
  the last fitted frames before the gap) is what the error floor covers.
