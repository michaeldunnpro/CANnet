# A global count first, then the precise detector

Michael's idea (24 Dec 2026): counting sparks by eye is almost as tedious as labelling them, so let a net estimate roughly how many
sparks a movie holds and hand that number to the detector. Round 17 (`../sparks_labels`) had shown what such a number is worth:
spark F1 0.575 -> 0.625 if exact, 0.612 if right within a factor of 1.5, 0.589 (not proven) within a factor of 2.

## Plan, written before any result of a count net (24 Dec 2026, 22:45 UTC)

**What was already known.** The detector's own count, at one cut for all movies, is within a factor of 1.5 of the labelled number in 23 of
43 movies and within 2 in 31 (spread of the log error 0.61; "right within 1.5" as simulated has a spread of 0.23). A count net has to
know something the detector does not. Round 17 could not predict the error of the count from the detector's own features (R2 +0.08 at
best), so the new estimates look at the raw movie.

**Counts** (every estimate for a training movie comes from models that did not see it, every one for a held-out movie from the training
movies only; the same 5 outer and 3 inner folds as before):
- `c_own`: number of sparks the detector finds with the common cut. The reference; handing it back changes nothing.
- `c_sum`: summed spark probability of the detector, calibrated on the training movies.
- `c_raw`: `c_sum` plus measurements of the raw recording that the detector never sees because it works in units of noise: brightness,
  noise, contrast, cell size, bleaching (ridge regression on the log count).
- `c_net`: a small 3D convolutional net that watches the whole movie, makes a density map of sparks and multiplies it with one factor
  for the whole movie, read from a movie-wide summary. Taught on where the labelled sparks are and on how many a stretch holds. 3 seeds.
- `c_mix`: ridge blend of the logs of the above, weights learned on the training movies.

**Handing over**
- `cut`: the spark cut of each movie is set so that the detector finds count^w x own^(1-w) sparks; w in 0, 0.25, 0.5, 0.75, 1 is chosen on
  the training movies. w = 0 is the common cut, so a useless count should do little harm.
- `feat`: the count joins the detector's inputs (the count, the candidate's rank within its movie divided by the count, the count over the summed
  probability), and the forest learns what to do with it. The same with the true count shows the ceiling.

**Scores.** Main number: `c_mix` handed over as `cut`, one-to-one spark F1 over the 43 held-out movies, original labels, against `lb_et`
(0.575), paired bootstrap over movies. A gain counts if the 95 % interval lies above zero. All other combinations are reported as side results. For
the counts: spread of the log error, movies within 1.5 and within 2. The 9 test movies once at the end.

## Second round, planned after the first results of the cut (24 Dec 2026, 23:58 UTC)

First round, main number: `c_mix` as `cut` 0.582, +0.007 [-0.002, +0.019], not proven. Looking further, half and half of the detector's own count and
the net's (w = 0.5 for all folds) gives +0.014 to +0.015 with intervals that touch zero, and `c_net` errs in other movies than the detector (correlation of
the log errors 0.36), mostly too high where there are waves. So one more version, and then stop:
- `c_net2`: `c_net` that also learns where waves and puffs are, ignores the regions the labellers left undefined, and trains 800 steps.
- Handed over at a fixed w = 0.5, no choice left. This w was picked after seeing the first round on the same movies, so an interval above
  zero would be encouraging and not a proof; the 9 test movies are looked at once.

## Results

**In short.** No proven gain. The better net, blended half and half with the detector's own count, gives 0.575 -> 0.595, +0.020 [-0.002, +0.039] on the 43 held-out
movies, and on the 9 test movies 0.519 -> 0.514, -0.006 [-0.031, +0.035]. The planned main number, `c_mix` as `cut`, is 0.582, +0.007 [-0.002, +0.019]. A perfect count would give 0.624. The count nets are
right within a factor of 1.5 in 23 to 25 of 43 movies, which the detector's own count already manages in 22.

**The counts** (43 held-out movies, 3 seeds; error = log((estimate + 1) / (labelled + 1)))

| count | spread of the error | within 1.5 | within 2 | correlation with the detector's error |
|---|---|---|---|---|
| `c_own`, the detector | 0.62 | 22 | 35 | 1 |
| `c_sum` | 0.74 | 18 | 27 | 0.59 |
| `c_raw` | 0.63 | 18 | 33 | 0.64 |
| `c_net` | 0.77 | 20 | 29 | 0.36 |
| `c_fix` | 0.77 | 19 | 31 | 0.48 |
| `c_mix` (first round) | 0.57 | 25 | 34 | 0.81 |
| `c_net2` (second round) | 0.68 | 23 | 31 | 0.46 |
| `c_net2` and `c_own`, half and half | 0.55 | 26 | 37 | |

(The plan quotes 23 and 31 movies for the detector's own count. That tally included detections on ignored regions, this one leaves them out.)

**Handed over as a cut** (one-to-one spark F1, against 0.575)

| count | w chosen on training movies | w = 0.5 | w = 1, count at face value |
|---|---|---|---|
| `c_mix` | **0.582, +0.007 [-0.002, +0.019]** | 0.591, +0.015 [-0.006, +0.036] | 0.578, +0.003 [-0.032, +0.033] |
| `c_net` | 0.582, +0.007 [-0.004, +0.021] | 0.590, +0.014 [-0.010, +0.036] | 0.540, -0.035 [-0.064, -0.006] |
| `c_fix` | 0.573, -0.002 [-0.006, -0.000] | 0.578, +0.002 [-0.022, +0.022] | 0.551, -0.024 [-0.070, +0.014] |
| `c_net2` | 0.583, +0.008 [-0.001, +0.020] | **0.595, +0.020 [-0.002, +0.039]** | 0.572, -0.004 [-0.031, +0.022] |
| true | 0.624, +0.049 [+0.030, +0.068] | 0.616, +0.041 [+0.025, +0.055] | 0.624, +0.048 [+0.028, +0.067] |

With `c_net2` at w = 0.5 precision goes from 0.52 to 0.59 and recall from 0.65 to 0.60: the count mostly makes the detector stricter where it was marking too much.

**Handed over as inputs of the forest** (against 0.576 for the same forest without): `c_mix` 0.580, +0.003 [-0.008, +0.011]; `c_net` 0.580, +0.004 [-0.010, +0.013]; the true
count 0.586, +0.009 [-0.000, +0.020]. This route is weak even with a perfect count.

**How good a count has to be** (`curve`: true count with simulated errors that have nothing to do with the detector's, blended with its own count)

| spread of the error | 0 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| F1 | 0.624 | 0.618 | 0.610 | 0.605 | 0.600 | 0.589 | 0.586 | 0.579 |

Even a count with a spread of 0.6 to 0.8 would help (+0.014 [+0.003, +0.024] at 0.6) if its errors were its own. Those of the nets are partly the
detector's (correlation 0.36 to 0.48 for `c_net`, `c_fix` and `c_net2`, 0.81 for the blend `c_mix`). `c_mix` gains less than the curve says for its spread, `c_net2` at w = 0.5 about as much. The
nets also hedge towards the average: `c_net2` finds about 1.9 times the labelled number in movies with up to 9 sparks and 0.8 times in movies with 30 or more. The detector's own count shows no such trend.

**The 9 test movies, looked at once.** The labels' own count lifts the score from 0.519 to 0.552, +0.033 [-0.024, +0.122]. None of the estimated counts does: `c_net2` at w = 0.5
0.514, -0.006 [-0.031, +0.035]; `c_mix` as `cut` 0.511, -0.008 [-0.028, +0.027]; the best of all variants 0.525 (`c_fix`, w = 0.5). Nine movies are too few to tell a gain of 0.02 from none.

**What it means.** The use of a count is real, the counts are not good enough yet. With 34 movies to learn from per fold, a net sees 34 counts. My reading, not tested: more
movies with a known number of sparks would help more than another net. A movie's count can be given without marking anything, so such labels are cheaper than a full labelling.

**Departures from the plan.** The first `c_net` learned nothing (the loss on the clip total drowned the map); its loss was reweighted before any count was handed over. `c_fix` (a net
that starts from the detector's own probability map and corrects it) and the curve were added after the plan. The w = 0.5 was picked after seeing round one on these movies.
