# Solar bright points: synthetic prototype, then real Hinode G-band (2026-12-19)

The synthetic prototype is described in [../prototype/README.md](../prototype/README.md). Here the
U-Net trained on it runs on real images.

    python beyond_afm/solar_bright_points/real_hinode.py fetch     # 30 G-band + Ca II H frames from JAXA DARTS
    python beyond_afm/solar_bright_points/real_hinode.py run
    cd beyond_afm/solar_bright_points && python ca_curve.py

The fetch needs `data.darts.isas.jaxa.jp` reachable (allowed in the cloud environment on 2026-12-19).

**Data:** Hinode SOT/BFI level 1, 2007-03-01 10:00-10:30 UT, G band 4305 A, 0.054 arcsec/px
(39 km), one frame per minute, with the Ca II H frame taken ~3 s after each. The field holds
sunspot NOAA 10944 near disc centre; only the quiet Sun around it (62 % of the field, sunspot
plus a 25 px margin masked) is scored.

**Checks without ground truth:**

| | per frame | Ca II H bright (> 5 % above surroundings) |
|---|---|---|
| U-Net (default threshold 0.5) | 810 | 35 % |
| LoG at its synthetic 0.25-false-per-tile cut | 642 | 38 % |
| LoG, same count as the U-Net | 810 | 36 % |
| random quiet-Sun points | | 15 % |

Ranking only the strongest detections does not separate them either: of the top 25 to 800 per
frame, 41-36 % (U-Net) vs 44-36 % (LoG) are bright in Ca II H.

- **Sizes:** half-max diameter 192 +- 58 km; Utz et al. 2009 found 166 +- 31 km on Hinode G band
  at the same sampling (with a region-growing segmentation, so not exactly the same border).
- **Motion:** 54 % of detections have one within 5 px in the next minute; their mean
  displacement is 1.6 km/s, inside the 1-2 km/s of Utz et al. 2010 (mean lifetime 2.5 min). Both
  are rough, nearest-neighbour numbers.

![real](figs/hinode_real.png)

**Verdict:** on real G-band images the synthetic-trained U-Net is no better than a LoG blob
detector. Its 2x lead on synthetic tiles came from the generator: real granulation has bright
granule edges, fragmenting granules and textured lanes that the Voronoi model lacks, and the U-Net
marks some of those. The C-AFM pipeline avoided this by pasting real spots onto real backgrounds.

**Next steps if we continue:** build training images from real G-band frames (bright points
masked using Ca II H plus G-band contrast, then synthetic ones pasted back, as `synthetic/` does
for AFM), or train on radiative MHD simulations (e.g. MURaM) where the magnetic field marks the
true bright points. The Ca II H agreement here is the score to beat.

## Round 2: real backgrounds, pasted bright points (`real_backgrounds.py`, domain `solar_real`)

Michael's suggestion: train on real G-band backgrounds with synthetic bright points pasted in,
with training and validation cleanly separated. Every role is a different Hinode observation:

| role | observation | tiles |
|---|---|---|
| U-Net training | 2007-09-10 12 UT, disc centre, 32 s cadence | 2,000 |
| classifier training | 2007-09-10 13 UT (an hour later: granules live ~10 min, so all new) | 3,000 |
| validation (checkpoint, classifier report) | 2007-12-05 17 UT, 270 arcsec from centre, 21 s cadence | 200 + 300 |
| test (scores only) | 2007-03-01 10 UT, quiet Sun around NOAA 10944, 61 s cadence | 300 |

Real bright points are removed where a small compact G-band brightening (top-hat > 60, <= 80 px)
is also bright in Ca II H (> 100 above its surroundings); they are filled with the local grey
opening. Uncertain ones (larger groups, or Ca II H 50-100) stay in the image but are left out of
the loss (`ignore`). The three frames are spaced ~60 s apart on every day, as in the test hour.
Synthetic bright points: Gaussians, sigma 1.1-2.0 px, up to 1.4:1 elongated, 8-50 % of the
quiet-Sun mean, placed in lanes, moving ~1.5 km/s.

    python beyond_afm/solar_bright_points/real_backgrounds.py fetch
    python beyond_afm/solar_bright_points/real_backgrounds.py build
    python beyond_afm/prototype/run_domain.py solar_real --steps train,clf,eval --eval-set test

**Pasted bright points on the held-out test day** (803 points, same scoring as the prototypes):

| | recall at 1 / 0.5 / 0.25 / 0.1 false per tile | position error |
|---|---|---|
| new U-Net + classifier (real backgrounds) | 0.88 / **0.87** / **0.85** / **0.77** | 0.17 px |
| new U-Net alone | 0.86 / never gets below ~0.8 false per tile | |
| old U-Net + classifier (synthetic granulation) | 0.78 / 0.67 / 0.56 / 0.45 | 0.31 px |
| best LoG | 0.70 / 0.59 / 0.42 / 0.31 | 0.42 px |

Here the classifier matters (validation AUC 0.97): real granulation gives the U-Net bright false
marks, as the AFM backgrounds did, and the classifier removes them.

![test](figs/real_backgrounds_test.png)

**Raw test hour, Ca II H check** (no pasted points; `real_hinode.py run --core ... --clf ...`):

| | per frame | Ca II H bright | size | speed |
|---|---|---|---|---|
| new U-Net alone (threshold 0.5) | 414 | 35 % | 154 +- 41 km | 1.8 km/s |
| new U-Net + classifier (cut 0.36) | 154 | 33 % | | 1.7 km/s |
| LoG, same count | 154 / 414 | 44 % / 40 % | | |
| random points | | 15 % | | |

Sizes now match Utz et al. 2009 (166 +- 31 km) instead of 192 km, but the Ca II H agreement did
not improve and stays below the LoG's.

![ca check](figs/real_backgrounds_ca_check.png)

**Reading:** with real backgrounds the net finds pasted points far better than before and than
the LoG, and the gain survives on a day it never saw. It still does not pick out more Ca II H
bright features among real candidates. The likely cause is that the bright points themselves are
still synthetic Gaussians: real bright points are often chains and sharp-edged knots, and the
removal step took exactly those (the Ca-confirmed ones) out of the backgrounds, so the net never
saw one. The AFM pipeline pastes real spot templates for this reason. Next step: cut templates
from the Ca-confirmed bright points on the training days and paste those instead of Gaussians.
The Ca II H check itself is only a proxy (the LoG's strongest 25 per frame reach just 43 %).
