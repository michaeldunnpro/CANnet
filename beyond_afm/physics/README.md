# Physics inside the detector: calcium sparks and dusty plasma

Seven rounds of better classifiers moved the spark score little. Every one of them looked at the
fluorescence movie as a picture. This folder uses what makes the picture: calcium is released at a point,
then spreads by diffusion and is pumped away. What we want to find is the **release**, and the movie is
only its blurred, delayed trace.

## Plan, written before any result (24 Dec 2026)

Model: dF/dt = D lap F - k F + release(t, x) + noise, with D and k measured from the movies themselves.

| # | Idea | Where it comes from | Decisive test |
|---|---|---|---|
| 1 | **Release movie.** Undo diffusion and decay: find the smallest non-negative release movie that explains the data (sparse inversion, FISTA). Describe each candidate by its release (how much, how long, how wide, does it move) | release flux from sparks: Rios 1999, Soeller & Cannell 2002, Kong 2013; cells found by inverse diffusion: del Aguila Pla & Jalden 2017 | 43-movie cross-validation, one-to-one F1, with these features added to the chosen round-5 system |
| 2 | **Trial by simulation.** Fit every candidate with simulated events (a point source, also out of focus, open for 1 to 100 frames; a source that travels) and compare how well each explains the raw data | forward fits of Kong 2013; likelihood-ratio tests | same |
| 3 | **Arrow of time.** Diffusion cannot run backwards, noise can. Fit each candidate forwards and in reverse; the difference is a score for being a real release that needs no labels. It also asks how many of the "false" detections are real sparks nobody labelled | target-decoy counting in proteomics (Elias & Gygi 2007) | same; plus the share of unlabelled detections that are real |
| 4 | **A net whose hidden layer is the release.** A small 3D net proposes separate spark, puff and wave release movies; a fixed diffusion layer turns them back into fluorescence, which must match the movie | SpotNet (del Aguila Pla 2018), physics-informed nets | same; and against the same net with the physics switched off |
| 5 | Dusty plasma: **particles obey Newton.** Search along smooth paths through several frames before deciding, so a dim particle collects light over time | track-before-detect; Shake-the-Box (Schanz 2016) | share of the top 6,000 marks per half frame that three other cameras confirm |

Rules.
- Yardstick: `cv43.py`, boosting on foot+cnn+ctx+prop, 3 seeds averaged, learned merges, probability cuts by the bag
  rule. Main number: one-to-one F1 for sparks over the 43 movies. Puffs, waves and Dotti et al.'s own rule are reported beside it.
- A gain counts if its 95 % interval (paired bootstrap over movies) lies above zero. Ideas 1 to 4 are four looks at
  the same movies, so an interval that only just clears zero is called weak.
- D, k and the inversion's settings are fixed on physics (how well the next frames are predicted), not on detection scores.
- The 9 test movies have been looked at many times. They are scored once at the end, for the system the cross-validation picks.
- Idea 5: settings from frames and columns that are not scored.

## Results (24 Dec 2026)

**Short version.** None of the physics moved the spark score beyond chance: it stays near 0.55 whatever the features.
The physics did show why: about nine in ten confident "false" sparks with no label nearby behave like real calcium releases.

### Departures from the plan
- Idea 3's noise reference was to be the movies upside down (`arrow.py null`, `share`). It failed: dark dips have a
  shape of their own (their arrow of time is -0.26 to -0.64, not 0) and there are too few candidates. **Do not use the
  `share_real` numbers it prints.** Playing the movies backwards (`flip`, `both`) replaced it after that failure was seen.
- The networks of idea 4 were trained for 1,000 steps, not the 1,500 that are the default here, to save time.

### Ideas 1 and 2: release movie and trial by simulation
Constants measured from the movies: D = 8.8 and 4.9 um2/s along x and y, k = 8 /s. The model explains 0.78 of the next
frame's signal, 0.69 without spreading. One-to-one F1 over 43 movies, 3 seeds averaged (Dotti et al.'s rule in brackets):

| Method | Sparks | Waves | Puffs |
|---|---|---|---|
| `gb_fccp`, the yardstick | 0.548 (0.558) | 0.549 (0.643) | 0.355 (0.413) |
| `ph_rel`, + release | 0.552 (0.563) | 0.565 (0.650) | 0.327 (0.393) |
| `ph_sim`, + simulation | 0.549 (0.556) | 0.571 (0.680) | 0.358 (0.421) |
| `ph_relsim`, + both | 0.557 (0.568) | 0.602 (0.689) | 0.336 (0.406) |
| `ph_foot`, no CNN | 0.548 | 0.537 | 0.306 |
| `ph_footrs`, no CNN, + both | 0.547 (0.554) | 0.645 (0.670) | 0.344 (0.417) |

`ph_relsim` against the yardstick: sparks +0.009 [-0.01, +0.02], waves +0.053 [-0.02, +0.15], puffs -0.018 [-0.07, +0.03].

### Idea 3: played backwards
Share of candidates that score higher forwards than backwards; noise gives 50 %. Candidates are grouped by the better of the
two scores; "unlabelled" means no expert label of any kind within 15 frames and 10 px.

| Score | 0.02-0.1 | 0.1-0.3 | 0.3-0.5 | 0.5-0.7 | 0.7-0.9 | 0.9-1 |
|---|---|---|---|---|---|---|
| Unlabelled | 51.6 | 59.1 | 65.7 | 79.9 | 91.2 | 100 |
| Labelled sparks | 72.4 | 70.5 | 79.7 | 82.8 | 92.7 | 99.3 |

The yardstick marks 1,946 sparks in held-out movies: 905 on a labelled spark, 140 on a puff or wave, 54 undefined, 355
beside an event, 492 with no label nearby. Of those 492 about 91 % [83, 96] behave like real releases. Precision 0.465
[0.401, 0.554] becomes 0.695 [0.652, 0.752] if they count as right. No expert has checked them, and movie 33 has flicker
stripes that pass as sparks. `unlabelled.py rescore` writes the 448 to review (`unlabelled_sparks_for_review.csv`).

### Idea 5: dusty plasma
Share of the top 6,000 marks confirmed by the other cameras: 0.830 along paths, 0.827 without (+0.003 [+0.001, +0.005]).
Marks the other cameras do not confirm still persist in 7 of 8 neighbouring frames: 100 / 98.9 / 95.4 / 62 / 4.5 % for
ranks 1-2000 / 2001-4000 / 4001-5000 / 5001-6000 / 6001-8000 (chance 16 %). The stereo check misses real particles.

### Idea 4: the network with diffusion built in, against its twin without physics
Same scoring as the table above. `ph_net` adds the physics network's scores to the yardstick, `ph_plain` the twin's, `ph_all`
release + simulation + physics network.

| Method | Sparks | Waves | Puffs |
|---|---|---|---|
| `gb_fccp`, the yardstick | 0.548 (0.558) | 0.549 (0.643) | 0.355 (0.413) |
| `ph_net` | 0.558 (0.570) | 0.532 (0.583) | 0.347 (0.420) |
| `ph_plain` | 0.547 (0.558) | 0.389 (0.470) | 0.377 (0.446) |
| `ph_all` | 0.558 (0.570) | 0.558 (0.618) | 0.335 (0.425) |

`ph_net` against the yardstick: sparks +0.011 [-0.01, +0.03], waves -0.018 [-0.11, +0.06], puffs -0.007 [-0.04, +0.02].
Against `ph_plain`: sparks +0.011 [-0.01, +0.03], waves +0.143 [-0.09, +0.34], puffs -0.030 [-0.07, +0.01]. All within chance.

### The 9 test movies, once
`ph_net` has the best one-to-one spark score, so it is the pick. Pooled cuts, one-to-one (Dotti et al.'s rule), scored by `cv43.py score --final`:

| Method | Sparks | Waves | Puffs |
|---|---|---|---|
| `ph_net` | 0.506 (0.509) | 0.923 (0.923) | 0.364 (0.471) |
| `gb_fccp`, refitted the same day | 0.509 (0.512) | 0.875 (0.941) | 0.355 (0.426) |

No difference is beyond chance (9 movies, a handful of waves). The pooled cuts are medians over cross-validation folds that
include these 9 movies, so this compares two systems; it is not a clean test of either.
