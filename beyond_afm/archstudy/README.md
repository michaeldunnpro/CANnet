# Architecture study: "marking is easy, deciding is hard"

Same synthetic tiles, same matcher, different detector architectures, on three of the beyond-AFM
domains (colloids, dusty plasma, synthetic Ca2+ sparks), plus a backport to the conductive-AFM spots.
The real Ca2+ spark movies of Dotti et al. 2024 are in `../sparks_real/`.

Detectors compared (all scored as points, one-to-one within max(1.5 px, spot sigma), edges left out,
recall read at fixed false detections per tile on the 300 unseen `clf_val` tiles):

| Name | What it is | Parameters |
| --- | --- | --- |
| LoG | scale-normalised Laplacian of Gaussian maxima of the centre frame; one global threshold, or relative to the tile's strong marks (90th percentile of the top marks) | 0 |
| LoG + CNN | LoG marks (top 30-80 per tile), a 33 x 33 px crop of the 3 input frames around each, `reject/cascade.py`'s `SpotClassifier` (width 8) decides | 18.5k |
| + tile context | two constant extra channels: the mark's LoG response / the tile's 90th-percentile mark, and log of that level | 18.6k |
| + offset head | the same CNN also regresses the sub-pixel shift from the mark to the spot (3 outputs; flips and rotations applied to the offset too) | 18.6k |
| heatmap U-Net | the repo's U-Net (width 8) trained CenterNet-style: Gaussian bumps at the spots, penalty-reduced focal loss, peaks = detections | 487k |
| U-Net (+ classifier) | the prototype's segmentation U-Net and its own accept/reject CNN (`../prototype/`) | 487k (+18.5k) |

Training data: LoG + CNN learns on `clf_train` (3000 tiles, as the U-Net's classifier did), the
heatmap U-Net on `train` (2000 tiles, as the U-Net did).

## Results (recall at 1 / 0.5 / 0.25 / 0.1 false detections per tile)

| Domain | Best classical LoG | LoG + CNN + context + offset head | Heatmap U-Net | U-Net + classifier |
| --- | --- | --- | --- | --- |
| Dusty plasma | 0.89 / 0.81 / 0.64 / 0.23 | **0.95** / 0.92 / 0.87 / **0.77** | 0.93 / **0.93 / 0.89** / 0.74 | 0.94 / 0.92 / 0.81 / 0.61 |
| Colloids | 0.60 / 0.55 / 0.51 / 0.42 | 0.87 / 0.84 / 0.79 / 0.72 (duplicates merged) | **0.89 / 0.86** / 0.81 / **0.74** | 0.84 / 0.84 / **0.83** / 0.70 |
| Ca2+ sparks (synthetic) | 0.51 / 0.31 / 0.25 / 0.15 | **0.93 / 0.88 / 0.85 / 0.80** | 0.75 / 0.71 / 0.65 / 0.54 | 0.78 / 0.78 / 0.78 / 0.78 |

Faint recall at 0.5 false per tile (dusty / colloids / sparks): LoG + CNN 0.68 / 0.79 / 0.96, heatmap
U-Net 0.74 / 0.83 / 0.87, U-Net + classifier 0.72 / 0.79 / 0.91. Localisation error is lowest with the
offset head on dusty plasma (0.115 vs 0.13 px) and equal elsewhere (colloids 0.32-0.35 px).

Notes:
- Without the tile-context channels LoG + CNN loses on dusty plasma (0.83 / 0.69 / 0.53 / 0.39): a
  particle counts only if it lies in the laser sheet, i.e. is at least 0.61 of the tile's in-plane
  brightness, which a 16 px crop cannot know.
- The offset head improves localisation (dusty 0.14 -> 0.115 px; colloids 0.47 -> 0.33 px, which also
  raises recall there because the matching radius is tight).
- Merging accepted detections closer than 2 x the matching radius matters only for colloids (+0.02 to
  +0.06): defocused particles give several LoG maxima and the CNN never learned to reject a second
  mark on one particle (such marks are left out of training).
- The heatmap U-Net's peaks are scored by their logit. An earlier version of the scorer cut the score
  range at 200 even quantiles; with ~1000 peaks per tile that left almost no cuts among the real
  spots and made the heatmap nets look far worse (dusty 0.84 / 0.84 / 0.84 / 0.60). The scorer now
  adds a log-spaced grid over the top 5 % of scores.
- For synthetic sparks the prototype's classical baseline given the true resting fluorescence F0
  reached 0.62 / 0.43 / 0.15 at 1 / 0.5 / 0.25 (prototype README); the LoG rows here use no F0.

Full curves: `out/beyond_afm/archstudy/<domain>/eval.csv`, best rows `eval_best.csv`.

## Real colloid video (`colloid_video.py`)

trackpy's bulk_water video, 300 frames, each detector at its 0.25-false-per-synthetic-tile cut,
tracked and scored as `../colloids/run_video.py` does (Stokes-Einstein: D = 0.43-0.49 um^2/s).
Track hysteresis = link all detections above a loose cut, keep tracks that reach the strict cut.

| Detector | Detections per frame | Tracks of 25+ frames | Mean track length | Share in 25+ tracks | D (um^2/s) |
| --- | --- | --- | --- | --- | --- |
| trackpy walkthrough (d 11, minmass 20) | 484 | 1208 | 29.6 | 0.86 | 0.425 |
| U-Net + classifier | 645 | 1471 | 31.6 | 0.85 | 0.434 |
| U-Net + classifier, track hysteresis | 671 | 1581 | 35.4 | 0.85 | 0.435 |
| LoG + CNN + context | 628 | 1846 | 19.1 | 0.76 | 0.420 |
| LoG + CNN + context, duplicates merged (4 px) | 580 | 1255 | 27.5 | 0.85 | 0.437 |
| LoG + CNN + context, merged + track hysteresis (p >= 0.95 to start, 0.5 to continue) | 831 | **2243** | **58.4** | 0.90 | 0.432 |

Without merging, 11 % of LoG + CNN detections have a second one within 3 px (U-Net: none), which
breaks tracks. No ground truth exists for this video.

## CAFM backport (`cafm_backport.py`)

Multi-scale |LoG| marks (sigma 2.5-10 binned px, 40 per image) + `SpotClassifier` w8 on 6 channels
(3 frames, mark scale, 2 tile-context channels), trained on the 3000 synthetic `clf_sweep` images;
compared with the bundled core U-Net and its own classifier rebuilt on the same images.

| Detector | Synthetic recall at 1 / 0.25 / 0.1 / 0.05 false per image (faint at 0.05) | Real D2 frames: found of 164 / off-defect |
| --- | --- | --- |
| U-Net core | 0.90 / 0.88 / 0.84 / 0.78 (0.55) | 134 / 18 (cut 0.5), 133 / 10 (0.9) |
| U-Net core + its CNN | 0.92 / 0.91 / 0.86 / 0.80 (0.64) | 129 / 8 (0.5), 121 / 6 (0.9) |
| LoG + CNN + context | 0.93 / 0.91 / 0.89 / 0.87 (0.71) | 113 / 5 (0.9), 113 / 1 (0.97) |
| LoG + CNN, no context | 0.93 / 0.91 / 0.88 / 0.87 (0.71) | 115 / 8 (0.9), 114 / 2 (0.97) |

The tile context makes no difference here, on synthetic or real frames.

On real frames the misses are in deciding: with 200 marks per image every defect is marked, but the
hits stay at 113. Every defect LoG + CNN finds, U-Net + CNN finds too.

## 20 Dec follow-ups

**Second marks as negatives** (`clf --dup-neg`, colloids `reg8ctxdup`): synthetic recall at 0.1 false
per tile, offset head, unmerged 0.703 vs 0.658, merged 0.716 either way. Real video: 11 % of
detections still have a neighbour within 3 px (16 % with the offset head), and after merging +
hysteresis 2,330 tracks of 25+ frames (mean 56, D 0.431) vs 2,243 (58, 0.432). A per-crop decider
cannot tell which of two near-identical crops is the "second" mark; that needs a set-level step
(merging, Soft-NMS, learned NMS).

**Heatmap marks + CNN** (`cands --heat heat8 --top 45|30`, `clf --cands heatheat8_ --reg --ctx`,
6th crop channel = heat logit; eval rows are labelled "LoG + CNN heatreg8ctx" but the marks are heat
maxima). Recall at 1 / 0.25 / 0.1 false per tile, offset head merged 3 px:

| | Dusty plasma | Colloids |
| --- | --- | --- |
| heatmap U-Net heat8 alone | 0.926 / 0.885 / 0.743 | 0.890 / 0.811 / 0.738 |
| LoG + CNN, best variant | 0.951 / 0.870 / 0.773 | 0.874 / 0.809 / 0.716 |
| heat marks + CNN | **0.948 / 0.888 / 0.809** | **0.897 / 0.837 / 0.762** |

Heat marks: 45 per tile reach 95 % of dusty particles, 30 reach 87-90 % of colloids; 0.0 / 0.2 %
are second marks. On real data it does not hold: real dusty frames (`../dusty_real/`) 64 % of the
top 4,000 marks stereo-confirmed vs 80 % heat alone and 94 % LoG; colloid video 6 % near-duplicates
but after merging + hysteresis 1,894 long tracks (mean 44, D 0.424).

**CAFM** (`cafm_backport.py probcrops`, `clf --ctx --prob --name cnn8ctxprob`, `finetune --base
cnn8ctx[prob] --name ..._ftD1`; fine-tune = Dataset 1's 41 real frames, 66 positive marks, mixed with
synthetic marks). Dataset 2 real frames, found of 164 / off-defect at cut 0.97; synthetic recall at
0.1 / 0.05 false per image:

| Decider | Real D2 | Synthetic |
| --- | --- | --- |
| cnn8ctx (overnight) | 113 / 1 | 0.889 / 0.872 |
| + U-Net probability channel | 123 / 12 | 0.864 / 0.798 |
| + fine-tune on D1 real frames | 117 / 1 | 0.896 / 0.872 |
| + both | **125 / 7** | 0.836 / 0.701 |
| U-Net core + its CNN (cut 0.5) | 129 / 8 | 0.859 / 0.800 |

## Learned suppression of second marks (round 3, `setnms.py`)

A small transformer over each tile's marks (tokens: decider logit, tile-relative mark strength,
rank, offset; attends to the 12 nearest marks) rescores them so that one mark per particle survives
(Gnet-style learned NMS, Hosang et al. 2017). Targets: score-ordered matching as in the benchmark.
Trained on the 2,000 `train` tiles, which the decider never saw. Recall at 1 / 0.5 / 0.25 / 0.1
false per tile, 3 seeds (range at 0.1 in brackets):

| | Colloids | Dusty plasma |
| --- | --- | --- |
| LoG + CNN + merge 3 px | 0.869 / 0.844 / 0.785 / 0.716 | 0.950 / 0.916 / 0.870 / 0.765 |
| LoG + CNN + learned NMS | 0.876 / 0.847 / 0.811 / 0.747 (0.724-0.760) | **0.953 / 0.926 / 0.882 / 0.807** (0.800-0.812) |
| heat marks + CNN | 0.896 / 0.868 / 0.833 / 0.760 | 0.950 / 0.925 / 0.889 / 0.805 |
| heat marks + CNN + learned NMS | **0.897 / 0.869 / 0.844 / 0.772** (0.771-0.773) | 0.951 / 0.926 / 0.890 / 0.806 |

Real colloid video (`colloid_video.py --setnms PATH`): detections with a neighbour within 2 px drop
from 11.9 % to 1.6 % (3 px: 16.7 % to 7.0 %), but after merging 4 px + hysteresis there are 1,565
tracks of 25+ frames (mean 28) vs 2,243 (mean 58) for the tuned overnight run (different
hysteresis cut, 0.60 vs 0.95), so not yet better tracks.

    python beyond_afm/archstudy/setnms.py colloids --net reg8ctx --train train [--cands heatheat8_ --net heatreg8ctx] --seed 0
    python beyond_afm/archstudy/colloid_video.py --clf out/beyond_afm/archstudy/colloids/clf_reg8ctx.pt --setnms out/beyond_afm/archstudy/colloids/setnms_reg8ctx_train_s0.pt

## Commands

    python beyond_afm/archstudy/archstudy.py cands DOMAIN                      # LoG marks -> crops + labels
    python beyond_afm/archstudy/archstudy.py clf DOMAIN --name reg8ctx --reg --ctx
    python beyond_afm/archstudy/archstudy.py heat DOMAIN --name heat8
    python beyond_afm/archstudy/archstudy.py eval DOMAIN
    python beyond_afm/archstudy/colloid_video.py --clf out/beyond_afm/archstudy/colloids/clf_reg8ctx.pt
    python beyond_afm/archstudy/cafm_backport.py cands|clf --ctx|unetclf|eval

Needs the prototype shards (`python beyond_afm/prototype/run_domain.py DOMAIN --steps data,train,clf`;
colloids: `beyond_afm/colloids/`). Training crops are kept as float16 in memory (three jobs at
once otherwise exceed 15 GB). Colloid net inputs reach 5e4 noise units, so crops are clipped to
+-6e4 before float16.
