# Crossover: ideas from the solar magnetograms, tried on the AFM spots, colloids, dusty plasma and Ca2+ sparks

The predicted-magnetogram work (`beyond_afm/solar_magnetograms/`, branch `claude/project-thread-4khat8`) and rounds 8-12 of
the bright-point work made design choices that the older data sets never got. This folder tries them there.

## Plan, written before any run (24 Dec 2026)

| # | Solar decision | What it did there | Tried here on | Decisive test |
|---|---|---|---|---|
| 1 | GroupNorm nets predict in overlapping tiles of the training size | error 0.218 -> 0.197, no retraining | colloids (the video was predicted in whole frames) | synthetic 192 x 192 px frames with known particles: recall at 0.1 and 0.25 false per 64 x 64 px |
| 2 | Predict how strong, not whether | the whole predictor | dusty plasma, colloids, AFM | dusty: share of the top 4,000 marks per half frame that three other cameras confirm; AFM: 82 real Dataset 2 frames; colloids: synthetic tiles |
| 3 | Trees over hand features, neighbours, the net's score and the recording's header | +0.03 to +0.05 in precision at 30 | AFM (header = bias), dusty plasma, colloids | AFM: learn on Dataset 1's frames, test on Dataset 2's; dusty: learn on the left half, test on the right half of other frames |
| 4 | A second image of the same place (Ca II H beside the G band) | the largest single gain, 1.38x -> 1.22x | AFM (height, deflection, retrace current recorded with every frame) | as 3, with and without those features |
| 5 | All patches decided together by Monte Carlo, with a pull between neighbours that grows with the square root of their strengths | 0.83 of the flux right against 0.65 | sparks (class of touching pieces), AFM (same defect at the next bias), colloids and dusty plasma (two marks on one particle) | sparks: 43-movie cross-validation, one-to-one F1; the others as above |
| 6 | Train with images at uneven spacing | summed field 0.62 -> 0.94 at wide spacing | colloids | detections with the neighbour frames 1, 2, 4 and 8 frames away |

Rules: settings are chosen on training data only. Two training runs of every net. Intervals: bootstrap over tiles, frames or
movies. A gain counts if its 95 % interval lies above zero; anything else is reported as no gain. Real-data tests that have no
truth (the colloid video) are reported, not used to choose. The real test sets have been looked at in earlier rounds, so a win
on them is weaker evidence than a win on fresh data; where fresh data can be made (synthetic) new seeds are used.
