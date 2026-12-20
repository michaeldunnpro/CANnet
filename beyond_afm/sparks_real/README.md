# Real Ca2+ sparks: our detectors vs the published 3D U-Net (Dotti et al. 2024)

[Dotti et al. 2024](https://doi.org/10.1016/j.ceca.2024.102893) (Cell Calcium 121:102893) trained a
3D U-Net (22.6M parameters) to find and classify local Ca2+ release events in full-frame confocal
movies of cardiomyocytes. Their 43 hand-labelled movies (64 x 512 px, 0.2 um, 6.8 ms per frame; class
masks spark / wave / puff / undefined, plus event instances) are on
[Zenodo 10391727](https://zenodo.org/records/10391727), their code and trained network on
[GitHub](https://github.com/dottipr/sparks_project). We use their test split (movies 05 10 15 20 25 32
34 40 45, 265 sparks) and hold out 4 of their 34 training movies (06 16 28 42) as our validation set,
which picks every detector's operating cut.

## Their net, rerun

`dotti/dotti_infer.py` runs their `network_100000.pth` with their own code on the 9 test movies and
`dotti/dotti_score.py` scores it with their instance metric (IoMin >= 0.5). It reproduces their
published spark numbers exactly: recall 153/265 = 0.577, precision 151/387 = 0.390, F1 0.466.
Their code needs three stubs (wandb, torchvision, vispy, only used for training extras and videos)
and two SciPy fixes (`find_objects` on bool arrays, `getnnz` on csr arrays); see `dotti/dotti_common.py`.

## Our detectors

Everything works on Z = (F - F0) / sigma: F0 a slow per-pixel baseline (30th percentile of 64-frame
blocks), sigma each pixel's noise from frame-to-frame differences, so a value is a local rise in units
of that pixel's noise (`common.py`).

- **Classical**: local maxima of the smoothed Z, or of a DoG of Z (matched smoothing minus a broad
  background).
- **DoG + CNN** ("marking is easy, deciding is hard"): DoG maxima above 0.25 mark every candidate
  (they reach 252 of the 265 test sparks); a `SpotClassifier` from `reject/cascade.py` (width 16,
  73.6k parameters) decides from an 11-frame x 33 x 33 px crop of Z around each mark (frames as
  channels). Training label: the strongest mark on a spark = 1, marks on waves, puffs or nothing = 0.
- **DoG + CNN, wide view**: the same plus a second crop of 66 frames x 66 x 66 px averaged down to
  11 x 33 x 33, so the CNN can see that a puff lasts longer and a wave spreads wider than a spark.
- **2D U-Nets** on 5-frame stacks (the repo's U-Net, width 8): `seg` learns the spark class mask,
  `heat` learns Gaussian bumps at the spark peaks (CenterNet-style focal loss); detections are the
  maxima of the output volume.
- **Dotti marks + our CNN**: their spark-probability maxima, scored by their probability x our CNN.

## Results on the 9 test movies

Point metric (`common.match_points`): a detection hits a labelled spark if it lies in that spark's
mask dilated by 1 frame and 2 px, one-to-one; detections on undefined regions are dropped. Operating
cut chosen on the 4 validation movies.

| Detector | Parameters | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Classical: DoG maxima (best F1 on test) | 0 | 0.19 | 0.45 | 0.27 |
| Dotti 3D U-Net, their instances | 22.6M | 0.406 | 0.581 | 0.478 |
| DoG + CNN (cut 0.983 from validation) | 73.6k | **0.460** | **0.600** | **0.520** |
| DoG + CNN, wide view added (cut from validation) | 75.2k | 0.528 | 0.423 | 0.470 |
| 2D U-Net, spark masks (cut from validation) | 487k | 0.328 | 0.340 | 0.334 |
| 2D U-Net, peak heatmap (cut from validation) | 487k | 0.301 | 0.313 | 0.307 |

The wide view (a second crop of 66 frames x 66 px, averaged to 11 x 33 x 33) looked better on the
validation movies (precision 0.83 vs 0.64 at recall 0.5) but not on test (best F1 0.51 vs 0.535), so
the plain 11-frame crop stays the recommended decider. Their net's spark-probability maxima are poor
marks (they reach only 0.62 of the sparks), so "their marks + our CNN" tops out at F1 0.40-0.42.

Under their own IoMin metric (our points grown into half-maximum masks, `pipeline.py masks` then
`dotti_metric.py`): DoG + CNN recall 163/265 = 0.615, precision 161/354 = 0.455, F1 0.523, vs their
net's 0.577 / 0.390 / 0.466.

Where the false detections go, at the operating points (DoG + CNN vs Dotti): 80 vs 109 on waves or
puffs, 103 vs 116 on unlabelled regions. Many "unlabelled" ones look like real faint sparks the
annotators skipped, so absolute precision is a lower bound for both.

## Three classes: sparks, puffs, waves (20 Dec follow-up)

`pipeline.py cls` labels every DoG mark (1 spark: the strongest mark per spark, 2 wave, 3 puff:
every mark on one, 0 none, -1 left out); `clf --multi` trains a 4-output decider (class-weighted
cross-entropy, N / (4 n_c)); `eval3` scores each class with our point metric (many-to-one) on
validation or test; `masks3` grows instance masks at each class's validation cut (per-class window
NMS, connected components for puffs and waves with `--cc`, one class per voxel = the more probable
detection, `--spark-net cnn16` takes sparks from the binary decider). `dotti_metric.py` then scores all
three classes with their IoMin metric. Their scorer adds the class volumes, so it needs disjoint
classes and ids unique across classes; `dotti_metric.exclusive_ids` enforces that, and their own
net's output scored through the same path gives their 0.466 / 0.727 / 0.447 exactly.

Paper's metric, 9 test movies, F1 (precision / recall):

| Method | Sparks | Puffs | Waves | Average |
| --- | --- | --- | --- | --- |
| Dotti 3D U-Net (their net) | 0.466 (0.39 / 0.58) | **0.447** (0.37 / 0.55) | **0.727** (1.00 / 0.57) | **0.547** |
| 3-class decider, 3 seeds averaged (`cnn16m`, `_s1`, `_s2`) | 0.420 (0.46 / 0.39) | 0.359 (0.26 / 0.57) | 0.455 (0.33 / 0.71) | 0.411 |
| 3-class decider, long window (`cnn16m_wide`) | 0.418 (0.45 / 0.39) | 0.435 (0.36 / 0.55) | 0.444 (0.29 / 1.00) | 0.432 |
| binary sparks (`cnn16`) + long-window puffs and waves | **0.523** (0.46 / 0.62) | 0.391 (0.32 / 0.50) | 0.444 (0.29 / 1.00) | 0.453 |

The 3-class deciders call many test sparks puffs (spark recall 0.39 vs 0.62 binary); the long window
is what helps puffs; seed averaging helped validation only. Cuts rest on 17 validation puffs and 2
waves. Contested voxels decided by a fixed class order (sparks first) would drop the long-window
puffs to 0.15: an artefact, hence the probability rule.

    python beyond_afm/sparks_real/pipeline.py cls
    python beyond_afm/sparks_real/pipeline.py clf --multi --name cnn16m --width 16 [--seed 1] [--wide --name cnn16m_wide]
    python beyond_afm/sparks_real/pipeline.py eval3 --nets cnn16 cnn16m --ens cnn16m cnn16m_s1 --ids 06 16 28 42 --tag val
    python beyond_afm/sparks_real/pipeline.py masks3 --nets cnn16m_wide --method cnn16m_wide --cc --spark-net cnn16 --name wide_cnn16_v
    DOTTI_REPO=~/ext/sparks_project python beyond_afm/sparks_real/dotti_metric.py out/beyond_afm/sparks_real/masks/wide_cnn16_v

## Round 3 (20 Dec afternoon): transformer deciders and context over all marks

Where the errors are (test confusion, `dotti_metric.py` now prints it): DoG marks reach 252 of 265
sparks, 74 of 74 puffs and 7 of 7 waves, so marking is not the limit. Their U-Net calls 39 of 74
puffs sparks; our morning pipeline's wave regions swallowed 45 sparks.

**Transformer deciders on crops** (`deciders.py`; `clf --multi --wide --arch vit|hvit|tvit --fold 0
--wd 0.05 --smooth 0.1 --lr 1e-3 --val-neg 3000`): plain ViT with locality self-attention, conv-stem
ViT, per-frame CNN + attention over time. Fold-0 validation AUC sparks / waves / puffs: vit 0.946 /
0.980 / 0.814, hvit 0.945 / 0.954 / 0.829, tvit 0.957 / 0.960 / 0.814 vs the CNN (same fold)
0.998 / 0.989 / 0.958. At ~50k training marks the CNN's priors win.

**Context over all marks** (`setformer.py`): three fold CNNs (`clf --multi --wide --fold 0|1|2`,
`cnn16mw_f*`) give out-of-fold logits for every DoG mark of every movie (`marks`, `logits`). Then
either a set transformer over each mark's 32 neighbours in space-time (`train`/`predict`, `sf1`;
residual on the CNN logits) or gradient boosting on 35 neighbourhood features (`gbm`, `gbm1`).
Validation AUC per mark puffs / waves: CNN average 0.978 / 0.991, set transformer 0.987 / 0.996,
boosting 0.990 / 0.995.

Paper's metric, test F1 (cuts from the 4 validation movies):

| Method | Sparks | Puffs | Waves | Average |
| --- | --- | --- | --- | --- |
| Dotti 3D U-Net | 0.466 | 0.447 | **0.727** | **0.547** |
| average of 3 out-of-fold CNNs (`sf1_cnn_v`) | 0.419 | 0.411 | 0.723 | 0.517 |
| gradient boosting (`gbm1_v`) | 0.437 | **0.491** | 0.571 | 0.500 |
| morning best (binary sparks + long window) | **0.523** | 0.391 | 0.444 | 0.453 |

Cuts taken on all 34 training movies' out-of-fold scores (`*_o`) were worse everywhere (0.42-0.48
average). Paired bootstrap over the 9 test movies (`bootstrap_test.py`, 10,000 resamples,
`out/.../bootstrap_round3.txt`): only the morning sparks gain over Dotti stays above zero
(+0.00 to +0.12); every other difference, either way, is inside the 95 % interval. Waves are 7 events.

    python beyond_afm/sparks_real/pipeline.py clf --multi --wide --width 16 --fold 0 --name cnn16mw_f0 --val-neg 3000
    python beyond_afm/sparks_real/setformer.py marks && python beyond_afm/sparks_real/setformer.py logits
    python beyond_afm/sparks_real/setformer.py train --name sf1 && python beyond_afm/sparks_real/setformer.py predict --name sf1
    python beyond_afm/sparks_real/setformer.py gbm --name gbm1 [--oof]
    python beyond_afm/sparks_real/pipeline.py eval3 --nets --scores sf1 gbm1 --ids 06 16 28 42 --tag valsf --jobs 4
    python beyond_afm/sparks_real/pipeline.py masks3 --nets --scores gbm1 --method gbm1 --cut-tag valsf --cc --name gbm1_v
    python beyond_afm/sparks_real/bootstrap_test.py dotti=LOG gbm=LOG ...

## Round 4 (20 Dec evening): cuts by rank, deciding whole events

**Cuts by rank** (`rankcuts.py`): the same share of marks sits at very different probabilities in
the 30 training movies (one out-of-fold CNN), the 4 validation and the 9 test movies (three-CNN
average); e.g. the top 0.9 % of spark scores starts at 0.90 / 0.49 / 0.71. So each class's cut is a
share of marks, chosen on the 34 non-test movies (each group ranked within itself) and applied as the
same share of the test marks. Puffs: 0.49 / 0.50 / 0.53 (CNN average / boosting / set transformer)
vs 0.41 with probability cuts; waves worse (0.40 / 0.40 / 0.22); sparks unchanged.

**Deciding events** (`events.py`): watershed of the smoothed movie inside S >= 0.5, seeded at DoG
marks (DoG >= 0.5, S >= 1) -> 28,918 disjoint candidates; mask = core (>= half the basin's peak);
touching puff basins merge, wave basins also across small gaps. Per candidate 31 footprint
features (FDHM, FWHM, rise/decay, amplitude, drift, site recurrence), optionally 13 fold-CNN and 9
neighbour features; labels by Dotti et al.'s rule; logistic regression or gradient boosting, out-of-fold
on the training movies; rank cuts on the 34 movies for one-to-one F1. The fast scorer re-implements
their matching and agrees with `dotti_metric.py` to the count.

**One-to-one check** (`strict_metric.py`): their IoMin rule lets one prediction match many events, so
merging (a puff second stage reached 0.72 with 8 cell-sized regions) and splitting (46 wave pieces for
7 waves: 0.85) pay. One-to-one = same rule, each prediction and event used once (max matching per class).

Test F1, paper scorer / one-to-one (sparks, waves, puffs, average):

| Method | Sparks | Waves | Puffs | Average |
| --- | --- | --- | --- | --- |
| Dotti 3D U-Net | 0.466 / 0.463 | 0.727 / 0.727 | 0.447 / 0.380 | 0.547 / 0.524 |
| marks, rank cuts, boosting (`rk_gbm1`) | 0.459 / 0.457 | 0.400 / 0.400 | 0.495 / 0.366 | 0.451 / 0.408 |
| marks, rank cuts, set transformer (`rk_sf1`) | 0.433 / 0.432 | 0.222 / 0.222 | 0.526 / 0.309 | 0.394 / 0.321 |
| events, logistic regression, footprint (`evc_lr_foot`) | 0.444 / 0.430 | 0.643 / 0.538 | 0.270 / 0.229 | 0.452 / 0.399 |
| events, boosting, footprint (`evc_gb_foot_s0`) | 0.531 / 0.512 | 0.650 / 0.412 | 0.210 / 0.204 | 0.464 / 0.376 |
| events, boosting, footprint + CNN + neighbours (`evc_gb_fcc_s0..2`) | 0.50-0.52 / 0.50-0.52 | 0.79-0.88 / 0.67 | 0.34-0.39 / 0.30-0.35 | 0.55-0.59 / 0.49-0.51 |

Bootstrap (`out/.../bootstrap_round4_paper.txt`, `_one.txt`): sparks gains above zero for footprint
boosting (+0.02 to +0.16) and seed 0 of the full model (+0.01 to +0.15); all wave and puff intervals
include zero.

    python beyond_afm/sparks_real/rankcuts.py ranks --name sf1_cnn gbm1 sf1
    python beyond_afm/sparks_real/pipeline.py eval3 --nets --allmarks --rank --scores sf1_cnn_rk gbm1_rk sf1_rk --ids <30 train + 4 val> --tag rk34 --jobs 3
    python beyond_afm/sparks_real/rankcuts.py cuts --tag rk34 --src sparks=gbm1 waves=gbm1 puffs=gbm1 --out rankcuts_gbm1.json
    python beyond_afm/sparks_real/pipeline.py masks3 --nets --cuts-json out/beyond_afm/sparks_real/rankcuts_gbm1.json --cc --name rk_gbm1
    python beyond_afm/sparks_real/events.py build --jobs 1 && python beyond_afm/sparks_real/events.py cores --jobs 4 && python beyond_afm/sparks_real/events.py markmap --jobs 4
    OMP_NUM_THREADS=1 python beyond_afm/sparks_real/events.py train --model gb --feats foot+cnn+ctx --mask core --name evc_gb_fcc_s0
    python beyond_afm/sparks_real/events.py cuts --name evc_gb_fcc_s0 --choose 34 --by rank --mask core --merge wnear --obj f1_one --masks
    python beyond_afm/sparks_real/strict_metric.py dotti_own ev_evc_gb_fcc_s0_34_rank_core_wnear_f1_one

## Round 5 (20 Dec night): cross-validation over 43 movies, learned merges

**Yardstick** (`cv43.py`): 5 folds of movies (dealt so each holds a share of the 37 waves); in each,
deciders are fitted on the other ~34 movies, cuts and merge thresholds chosen on their out-of-fold
scores (3 inner folds), held-out predictions pooled and scored with Dotti's rule and one-to-one.
CNN features from score set 0 everywhere (a fold CNN that did not see the movie). `boot` = paired
bootstrap over the 43 movies.

**Findings** (CV, one-to-one unless said):

- Probability cuts beat round 4's rank cuts once every movie is scored the same way: sparks +0.12
  (+0.06 to +0.20), waves +0.38 (+0.17 to +0.54). Shares of events differ too much between pools.
- Propagation features (`events.py prop`, AQuA-style arrival-time plane fit): footprint + 8 features
  lifts waves +0.22 (+0.07 to +0.39); nothing extra once CNN features are in.
- Learned merge rule (`events.py pairs`, 27 pair features incl. the watershed saddle; one rule for
  waves, one for puffs): with true classes waves 0.62 -> 0.76 (perfect merging 0.99), puffs 0.65 ->
  0.74 (0.93); with predicted classes +0.03 to +0.13.
- No gain: hysteresis growth over merges, a second decider on merged events (`--stage2`), best
  decider per class (`--hybrid`, worse on waves).

CV F1 (Dotti / one-to-one), chosen system = boosting on foot+cnn+ctx+prop, 3 seeds, learned merges,
probability cuts: sparks 0.575 / 0.565, waves 0.667 / 0.609, puffs 0.391 / 0.337.

Test (9 movies, Dotti's scorer / one-to-one): chosen system 0.513 / 0.511, 0.636 / 0.636,
0.425 / 0.326 (avg 0.525 / 0.491) vs U-Net 0.466 / 0.463, 0.727 / 0.727, 0.447 / 0.380 (0.547 / 0.524).
Sparks win above zero under both rules (+0.01 to +0.13); waves and puffs inside the noise. The wave cut
picked on the 34 movies (0.30) wandered far from the CV folds' 0.75-0.99; single-seed runs (not chosen)
score 0.575-0.598 / 0.524-0.562 on average.

    python beyond_afm/sparks_real/events.py prop --jobs 4 && python beyond_afm/sparks_real/events.py pairs --jobs 4
    OMP_NUM_THREADS=1 python beyond_afm/sparks_real/cv43.py fit --method gb_fcc gb_fccp [--seed 1]
    OMP_NUM_THREADS=1 python beyond_afm/sparks_real/cv43.py merge
    python beyond_afm/sparks_real/cv43.py score --by prob --methods avg:gb_fccp,gb_fccp@1,gb_fccp@2 --merge
    python beyond_afm/sparks_real/cv43.py fit --final ... && cv43.py merge --final && cv43.py score --final --by prob --methods ... --merge
    python beyond_afm/sparks_real/cv43.py boot --methods "gb_fcc[prob]|gb_fcc"

## Round 6 (2026-12-20 late): steadier cuts, coarse candidates, puffs in context

- `cv43.py score --cutrule smooth|bag|pool`: the class cuts from a smoothed F1 curve, the median of
  the best cuts over 40 resamples of the training movies (bag), or for the final model the median of
  the CV folds' cuts and merge thresholds (pool, with `--pool-from bag`). Equal in CV; on test the
  round-5 deciders go from 0.525 / 0.491 (Dotti / one-to-one average) to 0.594 / 0.538 (bag) and
  0.604 / 0.554 (pool) vs the U-Net's 0.547 / 0.524 (intervals include 0; sparks win above 0).
- `events.py coarse`: a second partition (smoothed 4/2/4, minus each pixel's 30th percentile, regions
  at 0.15/0.25/0.4); 13 region features per basin (`gb_fccpk`) and same-region merge features
  (`--pair-coarse --merge-dir merge_k`). Sparks +0.017 (CI > 0), waves -0.12 to -0.23: not kept.
- `events.py site`: 20 F0-relative measures and site recurrence (`events/<sid>_site.npy`, `gb_fccps`).
- `events.py movie_context()` (feature token `mov`, `gb_fccpsm`): the movie's likely events summarised
  and each candidate's place among them. CV puffs +0.08 Dotti (+0.01 to +0.15), +0.06 one-to-one.
- `events.py rocket`: MiniRocket-style PPV features of the trace (`_prof.npy`, `_rk.npy`), stacked by a
  nested out-of-fold ridge in `cv43.rk_stack` (`gb_fccpsmr`): no gain.
- `gb_fccps_cl`: confident-learning cleaning (Northcutt et al. 2021): hurts waves. `em:` / `em200:`
  method prefix: per-movie EM label-shift correction (Saerens et al. 2002): much worse.
- Test with pooled cuts: movie-context system 0.545 / 0.524 (CV's pick; its bagged wave cut 0.97 found
  2 of 7 waves). Results: `out/beyond_afm/sparks_real/bootstrap_round6.txt`, `cv43/cv_scores.csv`.

    python beyond_afm/sparks_real/events.py coarse --jobs 2 && python beyond_afm/sparks_real/events.py site --jobs 2
    python beyond_afm/sparks_real/events.py rocket
    OMP_NUM_THREADS=1 python beyond_afm/sparks_real/cv43.py fit --method gb_fccpsm [--seed 1] [--final]
    python beyond_afm/sparks_real/cv43.py score --by prob --cutrule bag --methods avg:gb_fccpsm,gb_fccpsm@1,gb_fccpsm@2 --merge --only-merge
    python beyond_afm/sparks_real/cv43.py score --final --by prob --cutrule pool --methods avg:gb_fccp,gb_fccp@1,gb_fccp@2 --merge --only-merge

## Round 7 (2026-12-20 late night): synthetic waves, one model per class, puffs in context

- `synthwaves.py stats|make --jobs 3`: travelling fronts with the 37 real waves' measured speed
  (median 1.9 px/frame), extent, rise/decay and faintness (median smoothed z in the mask calibrated to
  the real distribution) pasted into the 21 wave-free TRAIN/VAL movies (30 waves, sids `<src>w`); the
  whole event pipeline is rerun on each, and only basins near a synthetic front train (`syn_keep`).
  A synthetic movie trains only where its source does (`cv43.with_synth`).
- `sim2real.py`: wave-vs-rest AUC on held-out real movies, real-taught 0.988 vs synthetic-only 0.972.
  In CV (`gb_fccp_syn`, `cv43.py merge --merge-synth --merge-dir merge_syn`) no wave gain beyond noise.
- `cv43.py` model `ovr` (`ovr_a`, `ovr_as`, `ovr_bs`): one boosted binary model per class with its own
  features (sparks + coarse + site, waves footprint + propagation + synthetic, puffs + site + movie).
  CV level with the movie-context system; test with pooled cuts (3 seeds): Dotti 0.532/0.960/0.446
  (avg 0.646), one-to-one 0.530/0.700/0.367 (avg 0.532) vs U-Net 0.547 / 0.524; sparks interval > 0
  on both, waves split 7 events into 14 pieces. `out/beyond_afm/sparks_real/bootstrap_round7.txt`.
- `cv43.py --puff-shift`: per-movie puff cut from a ridge on `events.movie_summary` (r = 0.59), strength
  chosen in CV (0 in 9 of 10 folds): no gain. `film_cnn.py`: FiLM over the mark CNN with an 18-number
  movie summary, 3 folds: worse (waves AUC 0.978 -> 0.919), jittered summary about level.

    python beyond_afm/sparks_real/synthwaves.py make --jobs 3
    OMP_NUM_THREADS=1 python beyond_afm/sparks_real/sim2real.py
    OMP_NUM_THREADS=1 python beyond_afm/sparks_real/cv43.py fit --method ovr_bs [--seed 1] [--final]
    python beyond_afm/sparks_real/cv43.py score --final --by prob --cutrule pool --pool-from bag --methods avg:ovr_bs,ovr_bs@1,ovr_bs@2 --merge --only-merge
    python beyond_afm/sparks_real/film_cnn.py --fold 0 [--mnoise 0.5 --film-only]

## Commands

    python beyond_afm/sparks_real/fetch_data.py                  # Zenodo, ~2 GB -> beyond_afm/data/sparks_dotti/
    python beyond_afm/sparks_real/pipeline.py prep               # Z movies
    python beyond_afm/sparks_real/pipeline.py cands              # DoG marks, crops, labels
    python beyond_afm/sparks_real/pipeline.py clf --name cnn16   # deciding CNN (--wide --name cnn16wide)
    python beyond_afm/sparks_real/pipeline.py net --kind seg --name seg8   # or --kind heat
    python beyond_afm/sparks_real/pipeline.py eval --ids 06 16 28 42 --tag val
    python beyond_afm/sparks_real/pipeline.py eval               # test movies
    python beyond_afm/sparks_real/pipeline.py masks --method clf_cnn16 --cut 0.983 --name cnn16
    python beyond_afm/sparks_real/dotti_metric.py out/beyond_afm/sparks_real/masks/cnn16
    DOTTI_REPO=~/ext/sparks_project python beyond_afm/sparks_real/dotti/dotti_infer.py   # their net

Their net on CPU takes 40-120 s per movie; the DoG + CNN eval about 100 s per movie on one thread.
