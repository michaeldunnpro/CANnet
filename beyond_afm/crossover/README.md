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

## Results (24 Dec 2026)

| Idea | AFM | Colloids | Dusty plasma | Sparks |
|---|---|---|---|---|
| 1. Tiles of the training size | | no difference | | |
| 2. Strength instead of yes/no | much worse | no better | better than yes/no, below plain LoG | |
| 3. Trees over scores, neighbours, header | no proven gain | not run | no gain | |
| 4. A second image | no gain | | | |
| 5. Deciding marks together (Monte Carlo) | **gain** | no better than merging | nothing | nothing |
| 6. Training on uneven frame spacing | | **gain when frames are 4 or more apart**, small loss at 1 | | |

Trees on the colloids were planned and not run: they had given nothing on the two datasets with real labels.

### 5. Deciding marks together: helps the AFM, nothing else

The AFM sees the same two defects in every bias image, so a mark's neighbours are the marks at the same place 0.1 and 0.2 V away. The
pull between them is a table learned on the other data set (`joint.py`), sampled by `gibbs.c`. Sightings found, by the
number of false marks allowed in all images of the test data set together:

| Test | Scores | Decided | 0 | 1 | 2 | 4 | 16 | marked at all | mean gain, 95 % interval |
|---|---|---|---|---|---|---|---|---|---|
| Dataset 2 | trees, hand features | one image at a time | 117 | 118 | 118 | 119 | 120 | 124 | |
| | | together | 124 | 124 | 124 | 124 | 124 | | +5.0 [+0.8, +10.6] |
| | LoG + CNN + U-Net map | one image at a time | 106 | 111 | 118 | 119 | 122 | | |
| | | together | | 122 | 122 | 122 | 124 | | +4.8 [+0.2, +11.4] |
| Dataset 1 | trees, hand features | one image at a time | 78 | 90 | 102 | 103 | 104 | 109 | |
| | | together | 105 | 105 | 105 | 108 | 109 | | +6.4 [+1.6, +18.0] |
| | LoG + CNN + U-Net map | one image at a time | 79 | 87 | 102 | 107 | 107 | | |
| | | together | | 105 | 105 | 107 | 107 | | +4.2 [0.0, +16.4] |

- **The first score was misleading.** The older rule counts a mark within 20 px of a defect as a hit. With 40 marks per image a noise mark
  lies that close about every second time, and the pull lifts such marks: of 9 to 11 sightings added on Dataset 2, only 1 to 5 lay within
  3 binned px (6 px) of the defect. The table uses a stricter rule, made after seeing this: a hit lies within 3 binned px of where the defect
  sits in the neighbouring images, everything else is a false mark, in training too (`--strict`).
- **What the added sightings are.** At 1 false mark, 15 on Dataset 1, all but one stronger than 95 % of the false marks, at biases from -0.5 to +0.5 V where the contrast changes sign. 6 on
  Dataset 2, three of them no stronger than an ordinary noise mark: 2 to 3 such marks are expected at a defect's place by chance.
- **Controls** (`joint.py afm_checks --strict`). All of it comes from the other biases. Every image moved at random: no gain. A plain
  average with the best mark nearby in the neighbouring images: nearly as good on Dataset 1 (105.8 against 107.0), no better than
  one image at a time on Dataset 2 (115.6 against 119.0; together 124.0).
- With trees that already hold the neighbouring images' contrast as features the gain is gone on Dataset 2 (-3.8 [-10.2, +2.8]).
- **Sparks**: touching pieces do share a class far more often than chance, but the class scores already know it. The training movies chose no pull at all in
  9 of 10 fits. **Colloids, dusty plasma** (synthetic): it learns to drop a second mark on the same particle, as well as the simple
  3 px merge does and no better (recall at 0.1 false per tile, LoG + CNN: 0.658 alone, 0.716 merged, 0.705 sampled, 0.718 both); nothing on heatmap marks or on dusty plasma.

### 1. Tiles of the training size: no difference

heat8 on 60 synthetic colloid frames of 192 x 192 px: recall at 1 / 0.5 / 0.25 / 0.1 false per 64 x 64 px is .897 / .870 / .839 / .795 in one pass and
.898 / .869 / .840 / .792 in tiles, each interval about zero. The solar images hold spots and network of very different strength; the
colloid frames look alike everywhere, so there is little for the normalisation to get wrong.

### 3 and 4. Trees and the second image: no proven gain on the AFM

Strict rule, mean over 1 to 16 false marks, against LoG + CNN + U-Net map (117.8 on Dataset 2, 102.0 on Dataset 1): trees on hand features 119.0 / 100.6, with
neighbouring biases 117.8 / 102.4, with the nets' scores 114.8 / 102.0, with the bias 117.0 / 104.8, with retrace 116.8 / 104.2, with
height and deflection 117.8 / 103.8. Every interval includes zero. Height and deflection alone find next to nothing (3.0 / 1.4): the defects
show in the current only. Trees on 15 hand features do match the CNN.

**Dusty plasma** (`real.py oof`, `trees`): share of the top 4,000 marks per half frame confirmed by the other cameras. Learned on 34,021 marks of the left half, tested on the
right half of other frames, intervals against plain LoG (0.9355):

| Method | top 4,000 confirmed | against LoG |
|---|---|---|
| plain LoG | 0.936 | |
| CNN taught by stereo (from scratch; started from the synthetic one: 0.933) | 0.925 | [-0.016, -0.006] |
| the same, four runs on half the data averaged | 0.934 | [-0.005, +0.001] |
| trees, 11 hand features | 0.937 | [-0.003, +0.002] |
| + frames before and after | 0.937 | [-0.002, +0.004] |
| + neighbouring marks | 0.935 | [-0.003, +0.003] |
| + scores of both CNNs | 0.934 | [-0.005, +0.001] |
| + place and background | 0.935 | [-0.004, +0.002] |

Everything that learned from this data ends at 0.93 to 0.94, so this looks like the limit of the test: the confirmed share is then set by which particles the other cameras resolve.
Averaging runs, another solar habit, does help the CNN (+0.009 [+0.006, +0.012] over one run trained on all of it).

### 2. Strength instead of yes/no: a little better than the same net on dusty plasma, much worse on the AFM

Each net was trained twice with each target (10 epochs, same tiles); the interval compares the two runs' average with the yes/no nets' average.

- **Dusty plasma, real images** (`real.py dusty`): top 4,000 marks confirmed .927 against .919 for yes/no, +.009 [+.005, +.013], and each strength run beats both yes/no
  runs. Plain LoG (.936) stays ahead of both ([-.011, -.005]). At 1,000, 2,000 and 6,000 marks there is no difference.
- **AFM, strict rule** (`real.py afm`): mean sightings 70.6 against 118.6 on Dataset 2 [-67.0, -28.4] and 77.8 against 96.4 on Dataset 1 [-39.0, -0.8]. The strength nets' false marks
  are background features 30 to 50 binned px from any defect (biases late in the sweep). They are rated as strong as a middling defect, above the faint ones. A yes/no net
  learns that a bright patch of the wrong shape is no defect; a strength net gives it a middle value. On the Sun strength was the question itself, here it is not.
- **Colloids, synthetic** (`real.py colloids`): recall at 1 / 0.1 false per tile .884 / .704 against .893 / .740; after merging marks closer than 3 px .885 / .723 against .890 / .739. Placing is a little finer
  (0.312 against 0.336 px). No intervals were worked out for these.

### 6. Training on uneven spacing: makes the colloid net robust to skipped frames

The colloid nets see the frames before and after. Two were trained with those frames 1 to 8 frames away (`strength.py train colloids --mode varied`), two with 1 frame as before.
Recall at 0.1 false per 64 x 64 px on 60 new synthetic frames, runs averaged (`tiles.py spacing`, `gaps`); right, the real video (`tiles.py realgaps`, 24 frames): share of the 15,174 marks of the four nets' mean map found again,
where each net may place as many marks.

| Neighbour frames | mixed | next door only | difference | real: mixed | real: next door only | difference |
|---|---|---|---|---|---|---|
| 1 frame away | .773 | .793 | -.021 [-.039, -.009] | .963 | .963 | .000 [-.003, +.004] |
| 2 | .757 | .750 | +.007 [-.008, +.019] | .953 | .948 | +.005 [+.002, +.008] |
| 4 | .734 | .682 | +.052 [+.035, +.070] | .943 | .922 | +.021 [+.017, +.025] |
| 8 | .698 | .571 | +.127 [+.109, +.146] | .931 | .869 | +.062 [+.058, +.066] |
| centre frame three times | .637 | .645 | -.008 [-.022, +.003] | .956 | .951 | +.005 [+.003, +.007] |

- The net trained on next-door frames does worse with frames 8 apart than with no neighbours at all (.571 against .645). The mixed one always gains from them on synthetic frames.
- The real-video reference is the nets' own marks at spacing 1, not truth. By it, repeating the centre frame is as good as frames 4 or more apart for both kinds of net, so there the mixed training protects from harm rather than adding particles.
- The magnetogram case was the same fault: images 2 to 3 minutes apart shown to nets that had learned from 1 minute.
