# Raising the spark score when some labels are missing

Round 14 (`beyond_afm/physics`) found that most confident "false" sparks with no label nearby behave like real calcium
releases. No expert is available to check them, so this round works with published data only.

## What the yardstick (`gb_fccp`, 3 seeds, 43-movie cross-validation) gets wrong
Of 1,380 labelled sparks it finds 922. Of the 458 it misses, 295 score below the cut, 123 lie where it called a wave or puff,
33 overlap a candidate too little and 7 have no candidate. Perfect decisions on the same candidates would score 0.956, so the
deciding is what fails, not the finding. The score also swings from movie to movie (0.76 on movie 30, 0.33 on movie 12): the same
brightness is labelled in one movie and not in another.

## Published data
Searched Zenodo and the literature on 24 Dec 2026 for other spark recordings with expert labels. Found none besides
Dotti et al. 2024 (the 43 movies used here). SparkMaster 2 (Tomek et al. 2023) describes 30 synthetic line scans labelled by people,
but does not say that the annotations were released. Zenodo 18561819 has expert labels of synaptic calcium events, a different signal.

## Plan, written before any result (24 Dec 2026)

Two scores, never mixed:
- **Original labels** (main): one-to-one F1 for sparks over the 43 held-out movies, as in rounds 5 to 14.
- **Unlabelled set aside**: the same, but the 448 detections of `unlabelled_sparks_for_review.csv` count as neither right nor
  wrong. No expert has confirmed them. The list came from the yardstick's own scores, so it excuses the yardstick's mistakes more
  than a new system's.

| # | Idea | Why |
|---|---|---|
| 1 | **Missing labels in training.** Leave out of the "nothing" class the training candidates that score high out of fold, have no label nearby and score higher forwards than backwards in time | positive-unlabelled learning for cells (Zhao et al. 2021) and for synaptic calcium events |
| 2 | **Whole-movie context.** Resting level and recurrence at the site, coarse surroundings, and the place of a candidate among its movie's likely events, with the release, simulation and network features of round 14 | experts label some movies more strictly than others |
| 3 | **Second look.** A second model sees the first model's scores for the candidate, for its neighbours in space and time, and for the whole movie | same, and sparks taken for puffs |
| 4 | **Average of different models** (boosting, extremely randomised trees) | less variance |

Rules.
- Everything learned, the choice of what to leave out included, uses the training movies of a fold only.
- A gain counts if its 95 % interval (paired bootstrap over movies) lies above zero.
- Many variants are looked at, so the headline number comes from **automatic choice**: in each fold the variant with the best
  spark score on the training movies is applied to the held-out ones.
- The 9 test movies are scored once at the end, for the variant that the cross-validation picks.

## Results (24 Dec 2026)

One-to-one F1, 43 held-out movies, difference to the yardstick with its 95 % interval. All versions: `labels_table.csv`.

| Version | Sparks, original labels | Sparks, unlabelled set aside | Puffs | Waves |
|---|---|---|---|---|
| Yardstick (`gb_fccp`, 3 seeds) | 0.548 | 0.613 | 0.355 | 0.549 |
| 1. Likely missing labels left out (`lb_drop`) | 0.525, -0.022 [-0.037, -0.006] | 0.597, -0.017 [-0.031, +0.001] | 0.338 | 0.500 |
| 1. The same, counted less (`lb_soft`) | 0.540, -0.008 [-0.016, -0.000] | 0.608, -0.005 [-0.013, +0.004] | 0.315 | 0.506 |
| 2. Whole-movie context, boosting (`lb_ctx`, 3 seeds) | 0.569, +0.021 [-0.015, +0.055] | 0.630, +0.016 [-0.018, +0.051] | 0.410 | 0.525 |
| 2+4. The same, extremely randomised trees (`lb_et`) | 0.575, +0.028 [+0.002, +0.052] | 0.635, +0.022 [-0.006, +0.049] | 0.437, +0.082 [+0.017, +0.142] | 0.456 |
| 1+2+4. The same, likely missing labels left out (`lb_etdrop`) | 0.552, +0.005 [-0.018, +0.026] | 0.624, +0.011 [-0.013, +0.035] | 0.406 | 0.441 |
| 3. Second look (`lb_2nd`, 3 seeds) | 0.565, +0.017 [-0.025, +0.054] | 0.626, +0.013 [-0.032, +0.052] | 0.389 | 0.582 |
| 4. Average of 2, 3 and 4 | 0.575, +0.027 [-0.007, +0.058] | 0.640, +0.026 [-0.009, +0.059] | 0.423 | 0.554 |
| **Automatic choice** (headline) | **0.570, +0.022 [-0.009, +0.053]** | 0.630, +0.017 [-0.017, +0.050] | 0.433, +0.078 [+0.015, +0.136] | 0.494, -0.055 [-0.202, +0.140] |

Test movies, once, for `lb_et` (yardstick in brackets): sparks 0.519 (0.509), +0.010 [-0.021, +0.059]; puffs 0.472 (0.355),
+0.117 [+0.006, +0.207]; waves 0.769 (0.875); sparks with the unlabelled set aside 0.575 (0.575).

- **The spark score rose a little, within chance.** Only one version (`lb_et`) clears zero, and only just; with another random
  seed it does not (+0.027 [-0.002, +0.053]). The automatic choice does not clear it either.
- **Puffs improved** in cross-validation and on the test movies.
- **Leaving likely missing labels out of training hurt**, on both scores.
- **One cut does not suit all movies.** With each movie's own best cut, found on its own labels, `lb_et` would reach 0.645 instead
  of 0.575. This is a ceiling, not a method, and somewhat flattering, since the cut is fitted to the movie it is scored on.

Departures from the plan: position in the recording (`lb_etpos`, no gain) and the second seed of `lb_et` were added after the
first results. The test cuts are medians over folds that include the test movies (as in rounds 6, 7 and 14), so that test is not
fully clean. The network features and scores that feed all versions come from earlier rounds; those nets did not see the movie
they score, but some were trained with labels of movies held out here.

    python labels.py arrow; python labels.py fit --method lb_ctx lb_et; python labels.py score --methods lb_ctx lb_et; python labels.py table

# Setting the threshold on a short labelled stretch of each movie

## Plan, written before any result (24 Dec 2026, 17:00 UTC)

Question: someone labels the opening stretch of a new movie. Does a spark threshold set on it do better on the rest of that movie
than one threshold for all movies? The published labels stand in for that person.

- **Split.** The opening 25 % of a movie's frames is the labelled stretch, the rest is scored. A labelled event belongs to the side of its
  median frame; a candidate goes with the labelled event it overlaps, otherwise by its own peak.
- **Threshold.** `lb_et` scores, held-out movies of the same 5 folds. The spark cut is the one with the best one-to-one F1 on the stretch's
  counts plus the training movies' counts, scaled to stand for L events. L (0, 3, 10, 30, 100 or infinite = the common cut) is chosen on
  the training movies. Few labels should then move the cut only a little.
- **Compared with** the common cut, on the same remainder. Main number: spark F1, original labels, paired bootstrap over movies.
- **Controls.** (a) The stretch of another movie of the fold in place of the movie's own; it should not help. (b) The best cut on the
  remainder itself: the ceiling.
- **Length.** Stretches of 10, 25 and 50 %, all scored on the last half, so that they can be compared.
- **Second way to use the stretch.** Add it to the training movies (each candidate counted 5 times, fixed beforehand), keep the
  common cut; then also with the movie's own cut.
- Test movies once at the end, for the main version, with L the median over the folds.

## Results (24 Dec 2026, evening)

Spark F1, one-to-one, original labels, on the part of each movie after the stretch. Differences to the common cut, 95 % intervals.
All rows: `python stretch.py run` -> `stretch_table.txt`, `stretch_table_test.txt`.

| First 25 % labelled, the other 75 % scored (43 movies, 1,039 sparks) | Sparks | Difference |
|---|---|---|
| One cut for all movies | 0.576 | |
| Cut set on the movie's own stretch | 0.589 | +0.013 [-0.005, +0.030] |
| Control: cut set on another movie's stretch | 0.583 | +0.007 [-0.007, +0.018] |
| **Detector also taught with the movie's own stretch** | **0.621** | **+0.045 [+0.030, +0.065]** |
| Control: taught with another movie's stretch | 0.574 | -0.002 [-0.010, +0.007] |
| Taught, and cut set on the stretch | 0.612 | +0.036 [+0.011, +0.064] |
| Best cut on the scored part itself (ceiling) | 0.622 | +0.046 [-0.001, +0.084] |

| Taught detector, other checks | Common cut | Taught | Difference |
|---|---|---|---|
| Gap: scored from 35 % on | 0.572 | 0.614 | +0.042 [+0.025, +0.063] |
| First 25 % labelled, last half scored | 0.570 | 0.606 | +0.035 [+0.016, +0.055] |
| First 10 % labelled, last half scored | 0.570 | 0.590 | +0.020 [+0.002, +0.036] |
| 9 test movies, first 25 % labelled | 0.477 | 0.522 | +0.045 [+0.013, +0.077] |

- **Setting the cut does little; teaching the detector works.** A best cut found on one part of a movie does not carry over: with the first
  half labelled, the last half gains +0.005 [-0.025, +0.030]. So most of the 0.645 ceiling above was fitting a cut to its own score.
- Of the 33 movies with at least 5 sparks left to score, 21 got better and 7 worse. The 8 movies with no spark in their stretch
  gained too (0.667 to 0.703): the model also learns what was passed over.
- **Puffs** do not gain (+0.007 [-0.042, +0.048]), and with a 10 % stretch they get worse (-0.069 [-0.141, -0.013]). On the test movies
  they fall from 0.500 to 0.442 [-0.199, +0.005]. Waves: +0.116 [-0.033, +0.324].
- The stretch holds a median of 5 labelled sparks, and 25 % is a median of 250 frames. All events in it are labelled, puffs and waves too.

Departures from the plan: the gap, the control and the 10 % stretch for the taught detector were added after its first result; the test
movies were scored for every version, not only the main one. The test cuts are medians over folds that include the test movies.

# Adapting to an unseen movie without labels

## What the labelled stretch had taught

Comparing scores before and after teaching (`lb_et`, `lb_teach25`): the shift is mostly one per movie, up or down for all candidates, plus a
different importance of brightness. It is a matter of strictness: in movie 07 the detector expects 23 sparks in the stretch and 3 are
labelled. That surplus or shortage carries over from the stretch to the rest of the movie (correlation 0.64 over 43 movies).

## Plan, written before any result (24 Dec 2026, 19:20 UTC)

Question: can the detector pick this up from the new movie alone, with no labels? Whole held-out movies, same 5 folds, cuts chosen on
training movies that were adapted to in the same way (inner folds). Main number: spark F1, original labels.
The reference is `lb_et` (0.575). Each adapted version is also compared with its own unadapted base, which isolates the adaptation.

Trees (`a_*`, 150 extremely randomised trees):
- `a_self`: self-training. The movie's candidates that the base is sure of join the training set with the guessed class, counted 5 times.
- `a_selfarrow`: the same, but a guessed spark must also score higher forwards than backwards in time.
- `a_near`: training movies that look like the new one (summary of its likely events and of its feature distribution) count more.
- `a_back`: for each movie, a small model learns from that movie alone to tell its candidates from the same movie played backwards;
  its score joins the features. No labels are used, so it can be trained on the new movie.
- `a_rank`: every feature also as its rank within the movie.

Neural net (`n_*`, 3 seeds averaged) on the same candidate features:
- `n_base`: plain network. `n_ttt`: test-time training (Sun et al. 2020): the net also learns to fill in hidden features, and goes on doing
  that on the new movie before it decides. `n_self`: fine-tuning on its own confident guesses with noisy inputs and weights held near the
  start (as in SelfAdapt, Reith et al. 2025). `n_tent`: lowers the entropy of its answers by adjusting its normalisation layers only
  (Wang et al. 2021).
- `n_read`: a net that reads all candidates of the movie at once and sets its decision rule from them, trained on whole movies.
- Averages of the best net and the trees.

A gain counts if the 95 % interval over `lb_et` lies above zero. The headline is again the automatic choice per fold. Test movies once.
Expectation: self-training mostly repeats what the base already believes, so strictness may stay out of reach.

## Results (24 Dec 2026, night)

Spark F1, one-to-one, original labels, 43 movies, cuts chosen on training movies. `labels.py table --ref ...` gives every row.

| Adapted version | Sparks | Against its own unadapted base | Against `lb_et` (0.575) |
|---|---|---|---|
| Net, goes on filling in hidden features on the new movie (`n_ttt`) | 0.587 | +0.000 [-0.010, +0.009] | +0.011 [-0.012, +0.029] |
| Net, taught with its own confident guesses (`n_self`) | 0.547 | **-0.041 [-0.070, -0.008]** | -0.028 [-0.057, +0.003] |
| Net, made surer of itself (`n_tent`) | 0.591 | +0.003 [-0.002, +0.010] | +0.016 [-0.012, +0.041] |
| Net that reads the whole movie first (`n_read`) | 0.584 | -0.003 [-0.026, +0.020] | +0.009 [-0.024, +0.037] |
| Trees, taught with their own confident guesses (`a_self`) | 0.574 | +0.008 [-0.002, +0.019] | -0.001 [-0.018, +0.016] |
| Same, guessed sparks must win forwards (`a_selfarrow`) | 0.569 | +0.003 [-0.014, +0.018] | -0.006 [-0.027, +0.012] |
| Trees, similar movies count more (`a_near`) | 0.566 | -0.000 [-0.017, +0.015] | -0.010 [-0.029, +0.005] |
| Trees with a backwards model of the movie itself (`a_back`) | 0.581 | +0.015 [+0.001, +0.027] | +0.006 [-0.012, +0.020] |
| Trees with ranks within the movie (`a_rank`) | 0.591 | +0.025 [-0.002, +0.047] | +0.015 [-0.009, +0.036] |
| Average of trees and reading nets | 0.595 | | +0.020 [-0.007, +0.043] |
| **Automatic choice per fold** | **0.571** | | **-0.004 [-0.023, +0.012]** |

Test movies, once: `lb_et` 0.519, `a_rank` 0.521 (+0.002 [-0.064, +0.040]), average of trees and all nets 0.497 (-0.023 [-0.056, +0.006]),
plain nets 0.495, `n_tent` 0.496. The small lead of the nets in cross-validation does not hold there.

Only `a_back` beats its own base beyond chance, barely, and it is one of nine comparisons. No version beats `lb_et` beyond chance.

**Why** (`adapt.py strictness`, added after the first results). How far the expected number of sparks lies above the labelled number is
the movie's strictness. Guessed from what the movie looks like, by models taught on the other folds: rank correlation -0.12 to +0.32 in four
tries, R2 +0.08 at best. The movie itself hardly shows how strictly it was labelled, so there is little to adapt to.

**One number per movie is worth a lot** (same command). The cut of each movie is set so that the detector finds as many sparks as are labelled:

| The number is right within | Sparks, 43 movies | Difference to 0.575 | 9 test movies (0.519) |
|---|---|---|---|
| exactly | 0.625 | +0.050 [+0.029, +0.069] | 0.568 [-0.011, +0.155] |
| a factor of 1.5 | 0.612 | +0.037 [+0.020, +0.054] | 0.557 [-0.019, +0.127] |
| a factor of 2 | 0.589 | +0.014 [-0.006, +0.032] | 0.541 [-0.033, +0.101] |

On the average of trees and reading nets the exact number gives 0.595 -> 0.652 and a factor of 1.5 gives 0.630.

Limits: the count comes from the labels themselves, so it stands for the labeller's own idea of a spark; nobody has yet counted by eye. The error of the
count is simulated (evenly spread on a log scale, 50 draws). It is a different kind of result: a person gives one number for each movie.
The check was added after the results of the plan. The test cuts are medians over folds that include the test movies.
Departures: `n_joint` (the unadapted base of `n_ttt`) was not named in the plan; `n_tent` and two averages were scored on the test movies besides the
versions the automatic choice picked, and `a_near`, picked in one fold, was not.
