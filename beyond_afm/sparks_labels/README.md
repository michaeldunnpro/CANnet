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
