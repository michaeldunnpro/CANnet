# Physics sceptic review, Wave 4a

Independent check by an agent that wrote none of the analysis. Every number below comes from raw `.ibw` data or the
existing results, computed with the scratch scripts `results/cache/sceptic/s1_onsets.py` … `s8_radius_model.py`.
Figures and JSON outputs are in the same folder. Currents are raw and signed (nA). "Core" means r < 1 nm.

**Fact the earlier notes don't state:** D1 and D3 sweep +2 → -2 V, D2 and D4 sweep -2 → +2 V. The recording is
continuous: D1 ends at -2 V and D2 starts at -2 V about 80 s later. The surface I-V changes from dataset to dataset:

| | sweep | V where surface I is halfway to its -1 V value | V where surface I crosses 0 (positive side) | I_surf at +1 V (nA) |
|---|---|---|---|---|
| D1 | down | -0.31 V | +0.33 V | 0.78 |
| D2 | up | -0.51 V | +0.55 V | 0.14 |
| D3 | down | -0.43 V | +0.75 V | 0.05 (frame median) |
| D4 | up | -0.53 V | +1.02 V | ≈0 |

(`s1_onsets.json`, `s1_onsets_window.png`). The positive-side zero crossing rises steadily with time and the current at
+1 V collapses, so the tip/contact degrades on the positive branch. The negative-side onset depends on sweep direction
(D3 recovers part of the way).

## Q1. A's 3.5 nm x-jump across D1→D2: **artefact (centre fit), with a tip/junction change. Not a hop.**
- A-B separation (fitted centres): 32.43 ± 0.16 nm (D1, V > 0.5 V) and 32.36 ± 0.18 nm (D2), 32.5-32.8 nm in D2 at
  -0.6..-0.3 V. It falls to 29.3-30.2 nm **only** at D2 -2.0..-1.8 V. A therefore sits in the same place before and after.
- At D2 -2 V, A is a **dipole along x**: a dark lobe about 2 nm towards -x (-15 to -18 pA) and a bright spot (+4 to +11 pA)
  at A's expected position (`q1_A_jump_crops.png`). The `refit_dark_core` fit locks onto the dark lobe.
- The dipole is the same in trace and retrace, with the dark-lobe minimum at -1.8 to -2.4 nm in both
  (`q1_A_dipole_trace_retrace.png`). So it is not amplifier lag or feedback overshoot, which would flip with scan direction.
- At the same boundary, the -2 V surface current jumps from -0.0600 to -0.0747/-0.0808 nA (+25-35% in 80 s). It relaxes
  to -0.063 nA by -1.9 V. ZSensor is continuous (-829.9 → -828.5 nm) and the deflection is constant, so there was no
  re-engage and no load step (`aux_channels_timeline.png`). The tip-sample junction changed electrically.
- **REPORT:** A did not move. A's -2 V feature is composite: a less-dark or bright centre with a dark surround that is
  asymmetric towards -x. Its fitted "centre" moves with the junction state. The D2 A `r_core_negV` (2.05 nm, -2.0 V) and
  the D2 A -2 V map column describe the dark lobe, about 2.7 nm off A, not A itself (a side effect of contract
  decision 4).

## Q2. Window shift (D1 -0.5..-0.2 V vs D2 -0.7..-0.4 V): **artefact of the acquisition and junction state, not a defect hysteresis.**
- The window follows the surface onset. The surface's negative-side halfway voltage moves by -0.20 V (D1 → D2), and the
  core ΔI peak moves by -0.2 to -0.3 V (A: -0.35 → -0.6 V; B: -0.3 → -0.6 V). Measured from the surface onset, the peaks
  agree within about 0.1 V in all four datasets (C: D3 -0.35 V vs onset -0.43 V; D4 -0.6 V vs -0.53 V).
- D3/D4 repeat the pattern (up-sweep onset more negative). Junction hysteresis and tip evolution after time at -2 V can't
  be separated with one sweep per direction. Either way the surface shares the shift.
- **REPORT:** quote window positions relative to the surface onset. Do not claim defect hysteresis.

## Q3. About 1 pA position-dependent background: **real spatial effect, not offset, drift or scan direction. Source undecided.**
- Same-row column profile / |S| at -1.5..-0.8 V: a linear ramp from +0.020 (x = 0) to -0.012 (x = 86 nm). It is identical
  in trace and retrace (r = 0.82/0.88) and in D1 and D2 (`q3_q4_background_sectors.png`).
- The |I| deficit sits on the left at both polarities: L-R = +1.0 pA at -1 V and -17 to -96 pA at +1..+2 V. An offset
  would keep its sign in pA, so the ramp is **multiplicative** (a conductance gradient of 2-4%).
- Candidates: a load gradient (the deflection error is about 7 pm lower on the left; height has a constant 1.1 nm x-tilt)
  or series resistance to a distant contact.
- **REPORT:** B's reference lies only in the right-edge strip, so B's ΔI carries this gradient. Say "fast-axis
  conductance gradient of about 2-4%, not removed by the same-row reference". Prefer the annulus sensitivity check where
  |ΔI| is below about 2 pA.

## Q4. D2 -2 V contrast out to 30 nm: **artefact (transient junction state plus x-gradient). The near field is real.**
- The far field is present only in D2 acq 0/1 (the anomalous-current scans). In rows at least 42 nm from B, (I − mean)/|S|
  is -0.058/-0.086 at x < 10 nm, -0.010/-0.018 in B's own column and +0.019/+0.047 at x > 75 nm
  (`q4_far_rows_xprofile.png`). |I| peaks at the frame edge, not at B, so this is a gradient, not a B-centred halo. It is
  gone by -1.9 V (acq 2: -0.010/-0.001/-0.005).
- B's near field at D2 -2 V (core -73 to -94 pA, 5-10 nm -30 to -48 pA) is far above this background. Its *amplitude*,
  though, is 5-6x D1's (-13 pA) and changes with the junction state.
- **REPORT:** flag D2 acq 0/1 (-2.0 V) as anomalous. Don't claim long-range -2 V contrast.

## Q5. Is the -0.5..0 V feature just reduced transmission? **Not constant-T transmission, and not a new state either.**
- With the offset subtracted, T = (D − I0)/(S − I0) falls to 0.24-0.5 (A) and 0.4-0.6 (B) in the window. It is back to
  0.95-1.03 at -0.7..-1.6 V, where the surface still carries about -30 pA (offset-corrected). A constant T = 0.4 would give
  +18 pA there. The measured core ΔI is 0 ± 1.5 pA, and B's +1 pA is the Q3 background. So M1 is excluded.
- I inverted D = S(V') through the measured surface I-V, which needs no offset. This gives V'/V ≈ 0.55-0.7 for A on
  *both* branches (negative window: 0.54-0.69; positive +0.3..+2 V: 0.68-0.73) and about 0.7-0.85 for B. This is a rough
  check, not a fit.
- So one bias rescaling or gap widening (M3-like, α < 1) gives three things at once: the dark contrast at V > 0, the bright
  window at the negative onset, and no contrast in the negative saturation.
- **The -2 V darkening (larger |I|) is the one feature this cannot produce.** It is the only candidate for something
  beyond rescaling, and its amplitude depends on the junction state.
- **REPORT:** defer to the M0-M3 fits. Expect M3 (or M1+M3) rather than M1. Note that T in the window is very sensitive
  to the offset (S − I0 is a few pA), while the shift and α estimates are not.

## Q6. Rings at z ≥ 5: **none survive. Sub-threshold structure is undecided.**
- The only z ≥ 5 case (D1 B -2.0 V acq 79 trace, 5.68) already fails the centre shift (2 of 4). On a ±1 nm centre grid
  (0.5 nm steps) only 4-12% of D1 centres reach 5 (median 2.1-2.5). Centred on the darkest smoothed pixel the score is ≤ 0.
- With a free centre, D2 B acq 1 reaches z = 11.7-12.1 for a visibly non-circular, x-smeared feature. **Centre freedom
  produces fake rings**, so the fixed-centre rule is essential.
- What is real by eye (`q1_A_jump_crops.png`): at D1 -2 V, B is a dark annulus about 2.5 nm across with a lighter centre.
  A at its true position gives a weak donut (z 1.2-3.6).
- **REPORT:** "no ring meets the pre-registered criterion". Mention the -2 V "dark surround with a less-dark centre" of
  both A and B as a sub-threshold observation that depends on the tip state.

## Q7. Core radii and C = B: **B is not tip-limited (survives). A is near the limit. C's identity is undecided.**
- The same tip and frame give A 2.7-3.1 nm, A in the window 2.0-2.4 nm and B 4.5-4.7 nm. So the tip's point-spread
  half-width is at most about 2 nm. For Gaussian profiles B's intrinsic size is about √(4.6² − 2²) ≈ 4.1 nm. A's radius
  should be read as an upper bound.
- B at negative bias: D2's 8.0 nm comes from acq 1, the anomalous scan. With the far field subtracted it is 7.5 nm, and
  at -1.9/-1.8 V it is 4.7-5.6 nm. D1's 6.4 nm is pushed up by the donut (a weak centre amplitude).
  **Use the median over -2..-1.6 V (about 5.2 nm), not the max-|z| scan.**
- The radius growth towards +0.3 V **survives** a fixed-size test. A rigid shift with a constant σ, put through the
  measured surface I-V, predicts 3.0-3.6 nm (A) and 4.5-5.5 nm (B). The measured values are 4.0-4.5 and 5.8-7.0 nm.
- C vs B: referenced at 4.5-5.5 nm as in the 10 nm frame, A gives 2.43/2.63 nm, B 2.57/2.87 nm, D3 C 2.83 nm and D4 C
  1.76 nm. Contrast fractions at +1.2..+1.5 V: A -0.65/-0.71, B -0.33/-0.58, C -0.54. **Neither separates A from B**,
  and B's own value changes 2x between D1 and D2. The position match (9 nm) rests on a linear drift extrapolation over
  2.5 h (about 23 nm) with a quoted 0.6-0.7 nm error, which is clearly too small.
- **REPORT:** "C is probably B (position), not shown by signature". Don't pool C with B.

## Other artefact risks
1. **Tip/contact evolution confounds every comparison between datasets at fixed bias** (positive zero crossing
   0.33 → 1.02 V; +1 V current falls 15x). Compare in bias relative to the onset, or within a dataset.
2. D2 acq 0/1 (-2.0 V): anomalous junction state. Flag them in the mechanism and anomaly fits, or run with and without.
3. The D1 offset at 0 V lies on a sloped part of the I-V (-0.0228 / -0.0208 / -0.0165 nA at -0.1/0/+0.1 V). D2 has a
   flat plateau there. A small bias-voltage offset would bias D1's I0 by about 1 pA. That is inside the combined
   1.8 pA error, but the window T values depend on it.
4. Repeats differ beyond noise (SD up to 1.9) and trace/retrace are not independent: at most two semi-independent
   repeats per bias, and one at D1 +2.0 V.
