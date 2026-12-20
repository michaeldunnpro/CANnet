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
