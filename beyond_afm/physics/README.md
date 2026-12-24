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
