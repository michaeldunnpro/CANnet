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

| Domain | Best classical LoG | LoG + CNN + context + offset head | U-Net + classifier |
| --- | --- | --- | --- |
| Dusty plasma | 0.89 / 0.81 / 0.64 / 0.23 | **0.95 / 0.92 / 0.87 / 0.77** | 0.94 / 0.92 / 0.81 / 0.61 |
| Colloids | 0.60 / 0.53 / 0.49 / 0.40 | 0.87 / 0.83 / 0.78 / 0.66 | 0.84 / **0.84 / 0.83 / 0.70** |
| Ca2+ sparks (synthetic) | 0.51 / 0.31 / 0.17 / 0.05 | **0.93 / 0.88 / 0.85 / 0.79** | 0.78 / 0.78 / 0.78 / 0.78 |

Without the tile-context channels LoG + CNN loses on dusty plasma (0.83 / 0.69 / 0.53 / 0.39): a
particle counts only if it lies in the laser sheet, i.e. is at least 0.61 of the tile's in-plane
brightness, which a 16 px crop cannot know. The offset head improves localisation (dusty 0.14 ->
0.115 px; colloids 0.47 -> 0.33 px, which also raises recall there because the matching radius is
tight). The heatmap U-Net was worse than the segmentation U-Net on dusty plasma (0.84 / 0.84 / 0.84 / 0.60).

Full curves: `out/beyond_afm/archstudy/<domain>/eval.csv`, best rows `eval_best.csv`.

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
