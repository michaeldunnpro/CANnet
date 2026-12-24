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
| 5. Deciding marks together (Monte Carlo) | 1 to 4 more sightings than the program's U-Net, not proven (corrected) | no better than merging | nothing | nothing |
| 6. Training on uneven frame spacing | | **gain when frames are 4 or more apart**, small loss at 1 | | |

Trees on the colloids were planned and not run: they had given nothing on the two datasets with real labels.

### 5. Deciding marks together: a small effect on the AFM, nothing elsewhere

**Correction.** The first version of this section gave gains of +5.0 [+0.8, +10.6] and +6.4 [+1.6, +18.0]. They were overstated. From -2 to -1.6 V the defects
look like rings whose marks sit 3 to 10 binned px off the defect's place. The first rule counted those as false marks although the program's U-Net rightly draws a
spot there. The strongest marks of the test were therefore "false", and every method that scores one image at a time looked poor. Marks 3 to 10 binned px off
where the U-Net itself draws a spot (34 on Dataset 1, 35 on Dataset 2) are now left out, in training and in the test. All AFM numbers in this file use that rule.

The AFM sees the same two defects in every bias image, so a mark's neighbours are the marks at the same place 0.1 and 0.2 V away. The
pull between them is a table learned on the other data set (`joint.py`), sampled by `gibbs.c`. Sightings found, by the
number of false marks allowed in all images of the test data set together (single frames; mean gain over 1 to 16 false marks):

| Test | Scores | Decided | 0 | 1 | 2 | 4 | 16 | mean gain over one at a time | over the U-Net |
|---|---|---|---|---|---|---|---|---|---|
| Dataset 2, 124 marked at all | the program's U-Net | one image at a time | 120 | 120 | 122 | 122 | 122 | | |
| | trees, hand features | one image at a time | 119 | 120 | 120 | 120 | 121 | | |
| | | together | 124 | 124 | 124 | 124 | 124 | +3.6 [0.0, +8.6] | +2.4 [0.0, +7.0] |
| | LoG + CNN + U-Net map | one image at a time | 111 | 118 | 118 | 119 | 122 | | |
| | | together | 123 | 123 | 123 | 123 | 124 | +3.4 [0.0, +9.0] | +1.6 [0.0, +5.4] |
| Dataset 1, 109 marked at all | the program's U-Net | one image at a time | 107 | 107 | 107 | 107 | 107 | | |
| | trees, hand features | one image at a time | 103 | 104 | 104 | 104 | 105 | | |
| | | together | 108 | 108 | 108 | 108 | 109 | +4.2 [+1.0, +8.4] | +1.4 [0.0, +4.0] |
| | LoG + CNN + U-Net map | one image at a time | 107 | 107 | 107 | 107 | 107 | | |
| | | together | 107 | 107 | 107 | 107 | 107 | 0 | 0 |

- By the plan's rule (interval above zero) only one of the four comparisons is a gain, and none is one over the U-Net that the program uses.
- **Three hit rules in all**, two of them made after seeing results. The older rule counts a mark within 20 px of a defect as a hit; with 40 marks per image a
  noise mark lies that close about every second time. The strict rule asks for 3 binned px (6 px) around where the defect sits in the neighbouring images
  (`--strict`). The last change is the correction above.
- **What the added sightings are.** At 1 false mark, 4 more than the U-Net on Dataset 2 (-1.6, -1.4, -1.4 and +0.2 V) and 1 on Dataset 1 (-1.7 V). Four of the
  five are ordinary in strength: 31 to 63 % of the false marks are weaker. In the two at -1.4 V (figure) there is nothing to see by eye. They count mostly because the defect stands
  there at the neighbouring biases, and 2 to 3 marks per data set are expected at a defect's place by chance.
- **Controls** (`joint.py afm_checks --strict`). Nearly all of it comes from the other biases. Every image moved at random: no gain. A plain average with the best mark
  nearby in the neighbouring images gets half of it or more (trees: 122.2 on Dataset 2, against 120.4 alone and 124.0 together; 107.0 on Dataset 1, against 104.2 and 108.4).
- With trees that already hold the neighbouring images' contrast as features: +2.2 [0.0, +6.4] and +1.6 [0.0, +4.0].
- **Sparks**: touching pieces do share a class far more often than chance, but the class scores already know it. The training movies chose no pull at all in
  9 of 10 fits. **Colloids, dusty plasma** (synthetic): it learns to drop a second mark on the same particle, as well as the simple
  3 px merge does and no better (recall at 0.1 false per tile, LoG + CNN: 0.658 alone, 0.716 merged, 0.705 sampled, 0.718 both); nothing on heatmap marks or on dusty plasma.

**In the program** (`python afm.py run <dataset> --joint`, off by default; `unet/joint.py`, settings and tests in `program.py`). A lighter version for NumPy and SciPy alone: six
numbers per mark in a logistic regression, the same kind of pull table, one setting for averaged and single images, a cut at a joint probability of 99 %
(fixed after the learned cuts had come out at 1.6 and 5.0 log-odds on the two data sets). Learned on one data set, tested on the other (`program.py cross`):

| Images | Test | U-Net alone, at 0 to 8 false marks | together | at the 99 % cut |
|---|---|---|---|---|
| averaged per bias (default) | Dataset 2, 59 marked | 58 | 59 | 59 found, 2 false |
| | Dataset 1, 55 marked | 53 | 54 | 53 found, 0 false |
| single frames | Dataset 2, 124 marked | 120 to 122 | 124 (none at 0) | 124 found, 4 false |
| | Dataset 1, 109 marked | 106 | 106 | 106 found, 0 false |

Every interval over the U-Net includes zero. Run in full, the option added 2 spots on Dataset 2 (both at -1.4 V) and none on Dataset 1; on single frames 6 and none. All 8 lie within
6 nm of a defect, at biases where the defect has next to no contrast, so their sizes mean little. Without the flag every table is
the same, byte for byte, as before the change. Datasets 3 and 4 (other pixel size) are turned down with a message.

### 1. Tiles of the training size: no difference

heat8 on 60 synthetic colloid frames of 192 x 192 px: recall at 1 / 0.5 / 0.25 / 0.1 false per 64 x 64 px is .897 / .870 / .839 / .795 in one pass and
.898 / .869 / .840 / .792 in tiles, each interval about zero. The solar images hold spots and network of very different strength; the
colloid frames look alike everywhere, so there is little for the normalisation to get wrong.

### 3 and 4. Trees and the second image: no proven gain on the AFM

Corrected rule, mean over 1 to 16 false marks, against LoG + CNN + U-Net map (119.8 on Dataset 2, 107.0 on Dataset 1; the program's U-Net alone 121.6 / 107.0): trees on
hand features 120.4 / 104.2, with neighbouring biases 121.8 / 107.4, with the nets' scores 119.8 / 107.0, with the bias 120.0 / 107.2, with retrace 119.6 / 107.0, with
height and deflection 119.8 / 107.0. Every interval includes zero. Height and deflection alone find next to nothing (2.4 / 2.0): the defects
show in the current only.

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
- **AFM** (`real.py afm`): mean sightings 73.6 against 121.8 on Dataset 2 [-67.6, -25.2] and 79.0 against 107.0 on Dataset 1 [-44.6, -10.0]. The strength nets' false marks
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
