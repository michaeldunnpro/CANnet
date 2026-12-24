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
