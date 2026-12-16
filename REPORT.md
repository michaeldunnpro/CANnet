# Defect contrast mechanism and radius-vs-bias maps (MoS2 conductive AFM)

A, B: Datasets 1–2 (86 nm); C: Datasets 3–4 (10 nm). D = core current, S = same-row surface current.

## Findings

1. **The −0.5..0 V bright feature is not ordinary reduced transmission.** In −0.7..−0.1 V, constant transmission
   (M1, D = T·S) fails for every defect, dataset and repeat, with Δχ² > 25 for any offset. Instead the core's
   negative-bias onset is displaced (M2, D = S(V − dV)). Core-mean dV at r_core: **A −0.078..−0.094 V (D1),
   −0.075..−0.091 V (D2); B −0.044..−0.045 V (D1), −0.064..−0.066 V (D2).**
   It is offset-independent, a model-free inversion agrees, and placebo discs never select M2. Systematics: ±0.005 V
   (interpolation), ≤ 0.01 V (gradient, B), and a factor 2.5 over 0.5×–1.5× r_core. D1 A's M2 vs M3 call is weak. The
   window was chosen after seeing the maps, so this is a characterisation, not a detection.
2. **No model fits the full −2..+2 V range** (χ²/n 6–12). The two branches shift in opposite directions, so the defect's
   onsets move *away* from 0 V on both sides. That is a local gap widening, not a rigid local potential. The size fits
   STM band-bending reports; the mechanism is not determined.
3. **The window follows the surface onset** (D1 −0.31 V, D2 −0.51 V), which points to a tip/junction change rather than
   defect hysteresis.
4. **The −2 V darkening (≥ 6σ below every model) is not claimed as a defect property:** both defects' features sit
   about +3 nm in x off the sites and the amplitude depends on the junction state, most likely the tip.
5. **Radius maps** (`results/radial/`): core radii (half-contrast radius at max |z|):

   | | A | B | C |
   |---|---|---|---|
   | first dataset (D1, or D3 for C) | 2.71 nm | 4.67 nm | 2.43 nm |
   | second dataset (D2, or D4 for C) | 3.14 nm | 4.50 nm | 1.68 nm |

   B is not tip-limited; A's value is an upper bound. The apparent radius grows towards +0.3 V beyond a fixed-size
   shift. **No ring meets the criterion** (z ≥ 5, surviving a centre shift). B's halo extends 15–20 nm. D3/D4 never
   flatten, so C is relative to the frame edge, with no absolute T, dV or α. C is probably B by position, but not shown
   by signature, and they are not pooled.
6. **Blind window scan** (per branch, against each branch's selected model). There are two candidate clusters, both at
   **−2.0..−1.3 V with enhanced |I|** (A z −10.5, B z −14.4). They sit in the valence branch, 1.1–1.6 V beyond the
   onset, not in the gap.
   D2 carries them; D1's exact windows are weak (z −0.6..−3.3), so **none passes the strict rule** (exact window, all
   series), and they sit where the tip shift occurs. **No candidate in −0.5..0 V.** The most in-gap-like residual
   (just below D2's onset) is D2-only and was rejected. The full-range candidates vanish per branch: model misfit.
7. **D1 vs D2:** differences are within systematics and flip with the parametrisation; the tip changed (onset −0.2 V,
   +1 V current about 15× lower from D1 to D4). No defect change is claimed.

## Limits

- **Offset:** gate (b) failed (35–41 % of |S| at −1 V). The maps are raw; the −0.0208 nA offset is subtracted only for
  the fits. T in the window depends on it; dV does not.
- **Excluded scans:** D2 acq 0/1 (−2.0 V, an anomalous junction state) are excluded from the main fits and the scan.
  Including them changes B's negative branch and makes the −2 V windows pass the strict rule.
- **Centres:** interpolated centres carry a gap-dependent error, up to 3.3 nm in D1 between −0.6 and −1.8 V. Moving them
  by ±1σ changes no conclusion.
- **Mechanism calibration** (320 synthetic defects, full branch only): 95 % coverage T 96.9 % (n = 323), dV 94.2 %
  (223), α 97.6 % (211), against core-averaged values; 8 of 640 selections wrong. Branch and window intervals are lower
  bounds.
- **Scan null:** held-out false candidates are 0.5 % of defects for the full range and 1 of 100 per branch (indicative,
  50 cases). On the negative branch 9.5 % of null series exceed z 4.248. At its own 95 % level (z 6.3) D1's −2 V
  windows would fail.
- **Repeats:** at most two semi-independent repeats per bias, and one at D1 +2.0 V. B's reference carries a 2–4 %
  fast-axis gradient.
- **Review coverage:** the anomaly and fingerprint code had no independent review; the clean-environment rerun covered
  tracking and radial only.

## Decisions and thresholds

User-confirmed (`docs/contract.md`): block-16 bootstrap plus repeat terms; 0.5 nm bins to 30 nm with the auditor masks;
ring z ≥ 5; core radius rule plus 0.5×, 1.5× and the negative-bias radius; same-row surface with an annulus check; the
feature's own fit at enhanced biases ("anchor A to B" and "−2 V drift points" were tried and reverted); ΔBIC 6; no
extrapolation of S; D2 acq 0/1 excluded; per-branch scan.

My own choices: window threshold z 4.248 (kept on both branches), the bright window −0.7..−0.1 V, the 1.5 nm anchoring
tolerance, and the gap-error estimator.

## Reproduce

```
python -m defect_iv          # every step from the raw .ibw files, in order (--list shows them)
python -m pytest -q tests
```

Figures: `results/radial/dataset*_map.png` (radius vs bias) and `results/mechanism/dataset*_fit*.png` (fits).
Tables: `results/fingerprints.csv` and `results/candidate_windows.csv`. Notes for each part: `docs/notes_*.md`.
