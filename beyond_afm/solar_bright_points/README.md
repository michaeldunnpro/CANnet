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

## Round 3: the magnetogram as truth and as teacher

A magnetic bright point is a compact G-band brightening on strong magnetic flux. Hinode's
narrow-band imager took circular-polarisation (Stokes V) maps in the same hours as the G-band
frames, so the flux can be read off directly instead of guessed from Ca II H.

**Truth** (`magnetograms.py`): the V map nearest each G-band frame (8-10 s apart) is put on the
co-aligned G-band grid from the FITS pointing, plus a BFI-NFI offset of ~2 arcsec fitted per hour
by cross-correlating |V| with small-scale G-band brightness (peak 8-11 sigma). Shifting the map by
a few more px lowers the hit rate of bright features (0.48 at zero shift, 0.14-0.3 at 4-16 px), so
the alignment is right. Units: signal to noise of V after its large-scale level is removed.

| hour | V map | use |
|---|---|---|
| 2007-09-10 12 UT, quiet Sun at disc centre | Na I D1 5896 | training |
| 2007-09-10 13 UT, same field | Na I D1 5896 | left half: validation; right half: held-out test |
| 2007-02-27 13 UT, NOAA 10944 | Fe I 6302 | extra training hour (the test's sunspot region, two days earlier) |
| 2007-03-01 10 UT, NOAA 10944 moat | Fe I 6302 | test |

![V on G band](figs/magnetogram_on_gband_test.png)

**Benchmark** (`real_benchmark.py`): every detector ranks its detections and gives its k best per
frame. Precision = share within 2 px of |V| >= T. Recall = share of reference bright points found
within 3 px; reference = compact G-band brightenings (top-hat > 60, <= 80 px) on |V| >= T.
T = 10 below (5 and 20 in the CSVs). Only the quiet Sun covered by the V map is scored (23 % of a
test frame: the test V map is a 32 arcsec strip). "Best LoG" is the best of six LoG variants at
each k, picked on the scored data itself.

**What was tried** (code in this folder, nets and data in `out/beyond_afm/solar_real/`):

1. The round 1-2 nets (synthetic granulation; real backgrounds + Gaussian paste).
2. U-Net trained on real frames labelled by the magnetogram (`magnetic_sets.py`, kind `real`):
   compact brightenings on |V| >= 6 (Na D; 10 for Fe 6302) are bright points, those on |V| < 3
   (5) are not and stay in the image as hard negatives (granule fragments, bright rims), the rest
   is left out of the loss.
3. Real cut-out paste (kind `paste`): those magnetic bright points cut out of the frames and
   pasted into frames whose own magnetic points were removed.
4. LoG proposes, a CNN decides (`magnetic_rescore.py`): the brightest 1,500 LoG maxima
   (sigma 1.5 px) per frame, 32 x 32 px crops of the three frames, and `reject/cascade.py`'s
   SpotClassifier (width 16, 72k parameters) trained on magnetic vs not from the V map.
   Image-quality randomisation (contrast, blur, noise) changed nothing.
5. Items 2 and 4 again with the 27 February hour added to the training data.

**Test hour, 1 March** (T = 10):

| | precision at 30 / 75 / 150 per frame | recall at 150 |
|---|---|---|
| random points | 0.10 / 0.11 / 0.09 | 0.02 |
| best LoG | 0.58 / 0.58 / 0.54 | 0.31 |
| U-Net, Gaussian paste (round 2) | 0.31 / 0.31 / 0.33 | 0.19 |
| U-Net, real cut-out paste | 0.26 / 0.28 / 0.32 | 0.21 |
| U-Net, magnetogram labels | 0.48 / 0.51 / 0.48 | 0.28 |
| LoG + magnetogram CNN (2 seeds) | 0.59 / 0.55 / 0.52 | 0.26 |
| U-Net, magnetogram labels + 27 Feb | 0.66 / 0.64 / 0.53 | 0.32 |
| **LoG + magnetogram CNN + 27 Feb** (2 seeds) | **0.81 / 0.74 / 0.65** | **0.33** |

**Held-out half of 10 September 13 UT** (T = 10; no frame or place used in training or validation):

| | precision at 30 / 75 / 150 per frame | recall at 150 |
|---|---|---|
| random points | 0.04 / 0.03 / 0.03 | 0.01 |
| best LoG | 0.92 / 0.85 / 0.73 | 0.45 |
| U-Net, Gaussian paste (round 2) | 0.74 / 0.63 / 0.52 | 0.37 |
| U-Net, real cut-out paste | 0.49 / 0.43 / 0.39 | 0.31 |
| U-Net, magnetogram labels | 0.95 / 0.87 / 0.71 | 0.51 |
| **LoG + magnetogram CNN** (2 seeds) | **1.00 / 0.96 / 0.85** | **0.52** |
| LoG + magnetogram CNN + 27 Feb (2 seeds) | 1.00 / 0.96 / 0.81 | 0.50 |

On strong flux (T = 20) the gaps grow: at 30 per frame the CNN reaches 0.41 vs 0.12 for the best
LoG on the test hour (with 27 Feb), and 0.89 vs 0.69 on the held-out half.

![benchmark](figs/magnetic_benchmark_T10.png)

**Reading:**

- The magnetogram teaches what Gaussians could not: which compact brightenings are magnetic. On
  unseen frames of the training day both magnetogram-taught detectors beat every LoG, the CNN by
  most.
- Across days it depends on the kind of region. Trained only on the quiet disc-centre day, the
  nets at best tie the LoG on the 1 March sunspot moat (dense plage, a different V line). One
  extra hour of the same region two days earlier (every granule and bright point new) lifts the
  CNN to 0.81 vs 0.58. That is training data matched to the region type, not an independent
  region: what it shows is that one labelled hour of a similar region is enough.
- Proposing is easy, deciding is hard: a LoG plus a small CNN on its candidates beats the
  magnetogram-labelled U-Net. Same lesson as the AFM core + classifier work.
- Pasting real cut-outs made things worse than real labels on unedited frames. A guess: the net
  learns the traces of cutting and pasting rather than the points.
- At small counts the LoG keeps up on recall: the reference list (compact points <= 80 px) is
  what LoG ranks first, while the CNN puts larger magnetic features first.
- Caveats: the test hours below add two more, but only two sunspot regions in all. The V maps are blurrier than G band (~0.3 arcsec), so "on flux" is
  judged within 2 px. The CNNs are the mean of 2 seeds (with 27 Feb, test, 30 per frame: 0.83 and 0.79), the
  U-Nets 1 seed. U-Nets are scored at their last epoch: `unet/train.py`'s checkpoint rule (at
  most 0.5 false regions per image) picked a blank first epoch, because real frames hold
  unlabelled bright features.

### Two more test hours

Michael asked for a third sunspot day. Few Hinode hours have full-resolution G band about every
minute together with a Fe I 6302 V map; of 30-odd days scanned (Nov 2006 - Dec 2007), the
others with sunspots had half-resolution G band, G band every 5 min, or sat near the limb.

| hour | region | G band | scored area |
|---|---|---|---|
| 2007-03-02 08 UT | NOAA 10944 again, one day after the test hour | every 61 s, 1024 x 2048 px | 27 % of the frame (V strip) |
| 2006-11-16 20 UT | NOAA 10923, a different sunspot, 540 arcsec west | every 80 s | 11 % (the spot and penumbra fill the rest) |

On 16 November the sunspot fills most of the frame, so `quiet_mask` now takes the granulation
level from the 90th percentile of the smoothed frame when the median is below 85 % of it (no
other hour is affected). Both V maps line up at the same BFI-NFI offset as the other Fe I 6302
hours, within 3 px. Nothing was retrained or tuned on these hours.

Precision at 30 / 75 / 150 detections per frame (T = 10; T = 20 in brackets at 30 per frame) and recall at 150:

| | 2 March | 16 November |
|---|---|---|
| random points | 0.06 / 0.06 / 0.05 (0.01), 0.01 | 0.27 / 0.26 / 0.26 (0.11), 0.04 |
| best LoG (picked on the data) | 0.55 / 0.56 / 0.52 (0.15), 0.28 | 0.86 / 0.84 / 0.78 (0.50), 0.34 |
| U-Net, Gaussian paste (round 2) | 0.25 / 0.23 / 0.28 (0.04), 0.14 | 0.65 / 0.65 / 0.66 (0.28), 0.16 |
| U-Net, magnetogram labels | 0.50 / 0.49 / 0.44 (0.13), 0.25 | 0.84 / 0.81 / 0.76 (0.51), 0.34 |
| U-Net, magnetogram labels + 27 Feb | 0.64 / 0.59 / 0.52 (0.18), 0.30 | 0.86 / 0.81 / 0.79 (0.48), 0.34 |
| LoG + magnetogram CNN (2 seeds) | 0.57 / 0.54 / 0.50 (0.13), 0.24 | 0.81 / 0.75 / 0.69 (0.40), 0.27 |
| **LoG + magnetogram CNN + 27 Feb** (2 seeds) | **0.84 / 0.75 / 0.65 (0.29), 0.32** | **0.91 / 0.89 / 0.84 (0.60), 0.34** |

- 2 March repeats 1 March almost exactly: with the 27 February hour the CNN puts 84 % of its 30
  best per frame on flux vs 55 % for the best LoG; trained on the quiet day only it ties the LoG.
- 16 November is a sunspot the nets never saw, observed with a different V setup (shuttered,
  full field) and 540 arcsec off centre. The moat there is so magnetic that random points land
  on flux 27 % of the time and the LoG already reaches 0.86, so there is less room. The CNN with
  27 February still wins at every count (0.91 / 0.89 / 0.84; 0.60 vs 0.50 on strong flux) and
  ties on recall. Without 27 February it loses (0.81 vs 0.86): sunspot-region training data is
  what carries over, not the one region.
- Seeds agree within 0.01 on both hours (2 March 0.840 / 0.838, 16 November 0.911 / 0.917 at 30 per frame).

![all hours](figs/magnetic_benchmark_T10.png)

Reproduce (each training ~15-20 min on 4 CPUs):

    python beyond_afm/solar_bright_points/real_backgrounds.py fetch --only plage   # + train clf test from round 2
    python beyond_afm/solar_bright_points/magnetograms.py fetch
    python beyond_afm/solar_bright_points/magnetograms.py register
    python beyond_afm/solar_bright_points/real_benchmark.py                        # classical rows
    python beyond_afm/solar_bright_points/magnetic_rescore.py build
    python beyond_afm/solar_bright_points/magnetic_rescore.py train --plage [--seed 1]
    python beyond_afm/solar_bright_points/magnetic_rescore.py bench --plage [--seed 1]
    python beyond_afm/solar_bright_points/magnetic_sets.py build --kind real
    python beyond_afm/solar_bright_points/magnetic_sets.py train --variant real_plage
    python beyond_afm/solar_bright_points/real_benchmark.py --no-classical \
        --net "magnetic labels + plage day=out/beyond_afm/solar_real/mag_real_plage/unet/last.pt"
    python beyond_afm/solar_bright_points/real_benchmark.py --role clf --x-range 0.5 1 ...  # held-out half
    # extra test hours: fetch, register, `magnetic_rescore.py build --only test2 nov16`,
    # `bench ... --roles test2 nov16`, `real_benchmark.py --role test2|nov16 --net ...`
    python beyond_afm/solar_bright_points/magnetic_figure.py

## Round 4: lessons from the calcium sparks (`decide_more.py`, 2026-12-20)

Same LoG candidates, magnetogram labels and benchmark as round 3; only the decider changes.
Footprint boosting = gradient boosting on 32 numbers per candidate (radial profile, lane depth,
Crockett et al. 2009's lane-in-four-directions and four-orientation gradient tests, size and
elongation at half maximum, the spot a minute before and after); + context (neighbour counts and
LoG rank within 8-32 px); rank-normalised features (rank within the frame); tracks (mutual nearest
within 3 px frame to frame, second stage on the track's mean/max/min score); rank average with the CNN.

Precision at 30 / 75 / 150 per frame, T = 10, trained on 10 Sep 12 UT + 27 Feb 13 UT:

| | 1 Mar | 2 Mar | 16 Nov | 10 Sep held-out half |
|---|---|---|---|---|
| best LoG | 0.58 / 0.58 / 0.54 | 0.55 / 0.56 / 0.52 | 0.86 / 0.84 / 0.78 | 0.92 / 0.85 / 0.73 |
| CNN seed 0 / seed 1 (at 30) | 0.83 / 0.79 | 0.84 / 0.84 | 0.91 / 0.92 | 1.00 / 1.00 |
| footprint boosting | 0.87 / 0.79 / 0.68 | 0.82 / 0.75 / 0.64 | 0.94 / 0.91 / 0.85 | 1.00 / 0.96 / 0.79 |
| + context + tracks | 0.88 / 0.82 / 0.72 | 0.81 / 0.73 / 0.62 | 0.90 / 0.91 / 0.89 | 0.99 / 0.91 / 0.79 |

Trained on the quiet day only: footprint boosting 0.71 / 0.66 / 0.61 on 1 Mar (CNN 0.60 / 0.57 / 0.54,
best LoG 0.58), 0.67 on 2 Mar (0.56, 0.55), 0.91 on 16 Nov (0.80, 0.86) at 30 per frame: the first
quiet-day-trained decider that carries over to sunspot regions. Most important feature: the drop
from the central 3 x 3 px to the ring 2-3 px out. A 4-px duplicate removal changes nothing (<= 0.002).

    python beyond_afm/solar_bright_points/decide_more.py feats
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/decide_more.py run --seeds 2 --bench

## Round 6: more quiet-Sun hours, a new region, the CNN as a feature, frame context

New hours (`real_backgrounds.py fetch --only train11 quiet2 --no-ca`, `magnetograms.py fetch/register`,
`magnetic_rescore.py build`): 10 Sep 2007 11 UT (training day, an hour earlier) and 4 Jan 2007 05 UT
(quiet, 390" from centre, 3 % of candidates magnetic). `decide_more.py`:

- `cnnoof`: two CNNs, each trained on one half of the frames of 10 Sep 12 UT + 27 Feb, score the other
  half; other hours get their mean (`cnn_oof_<set>.npy`, nets `cnn_oof_net{0,1}.pt`). Feature token `cnn`.
- `frame_context` (token `mov`): per frame, the median of key footprint features over the 200
  strongest candidates, and each candidate's difference from it (the sparks' movie context).
- `run --train <hours> --tag <name>`: choose the training hours; `label_precision` scores any hour
  with magnetogram labels (top-k share labelled magnetic), for hours without a benchmark.

Precision at 30 / 75 / 150 per frame, T = 10 (1 Mar | 2 Mar | 16 Nov):

| | 1 Mar | 2 Mar | 16 Nov |
|---|---|---|---|
| boosting, round 5 (10 Sep + 27 Feb) | 0.87 / 0.82 / 0.71 | 0.83 / 0.74 / 0.63 | 0.93 / 0.91 / 0.87 |
| + CNN out of fold + frame context | 0.86 / 0.82 / 0.73 | 0.84 / 0.78 / 0.70 | 0.93 / 0.91 / 0.88 |
| same, + 4 Jan in training | 0.87 / 0.83 / 0.73 | 0.87 / 0.79 / 0.71 | 0.93 / 0.92 / 0.88 |
| quiet only, 10 Sep 12 UT | 0.71 / 0.66 / 0.61 | 0.68 / 0.63 / 0.56 | 0.88 / 0.86 / 0.81 |
| quiet only, 10 Sep 12 UT + 4 Jan | 0.86 / 0.79 / 0.69 | 0.84 / 0.75 / 0.63 | 0.93 / 0.91 / 0.87 |

A second quiet day matches the sunspot training hour; a second hour of the same day does not (label
precision at 30: 0.76 / 0.73 / 0.91). On 4 Jan held out (label precision at 30): LoG 0.28, boosting
0.72, CNN 0.76, rank average 0.77, frame context 0.68 (its frame medians are mostly granulation there).

    python beyond_afm/solar_bright_points/decide_more.py feats --only train11 quiet2
    python beyond_afm/solar_bright_points/decide_more.py cnnoof --threads 2
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/decide_more.py run --kinds hand+ctx hand+ctx+mov+cnn \
        --stage2 --cnn --train train plage quiet2 --tag r6b_pq --bench

## Round 7: a quiet day no model saw (`quiet3`, 2007-01-01 05 UT)

Third quiet hour with full-resolution Stokes V (481", -88"; 18 frames, 13% of candidates magnetic),
found by scanning the 2007-08 archive for G band + unbinned FGIV runs. `decide_more.py cnnoof --score-only`
scores new hours with the saved out-of-fold nets. Top-30 label precision on `quiet3`: LoG 0.55, CNN
0.90, booster trained on 10 Sep only 0.79, on 10 Sep + 4 Jan 0.97. Holding each quiet day out in turn
(`--tag r7_lo_*`, `r7_one_*`): one January day alone transfers to the other as well as two days
(4 Jan -> 1 Jan 0.97; 1 Jan -> 4 Jan 0.78 vs CNN 0.76); the 10 Sep hour (LoG top 30 99% magnetic)
teaches little about rejecting non-magnetic granules. Outputs: `out/beyond_afm/solar_real/decide_more/labelprec_r7_*.csv`.

    python beyond_afm/solar_bright_points/real_backgrounds.py fetch --only quiet3 --no-ca
    python beyond_afm/solar_bright_points/magnetograms.py fetch --only quiet3 && python beyond_afm/solar_bright_points/magnetograms.py register --only quiet3
    python beyond_afm/solar_bright_points/magnetic_rescore.py build --only quiet3 && python beyond_afm/solar_bright_points/decide_more.py feats --only quiet3
    python beyond_afm/solar_bright_points/decide_more.py cnnoof --score-only --only quiet3
    python beyond_afm/solar_bright_points/decide_more.py run --train train quiet2 --kinds hand+ctx hand+ctx+cnn --stage2 --cnn plain_plage --label-sets quiet3 quiet2 --tag r7_q

## Round 8: quiet-Sun and sunspot experts, and choosers (2026-12-21)

Michael asked for a "quiet Sun" net and a "sunspot" net with a classifier that weights or picks them.
`more_hours.py` scans the Hinode archive (`scan DAY0 DAY1`) for hours with G band at about one frame a
minute and NFI Stokes V, and fetches them (`fetch --only ROLE`): G cropped to a 1,024-px window (quietest
or most active), V cropped to match, both written under `beyond_afm/data/hinode_sets/ROLE/` and listed in
`hours_more.json`, which `real_backgrounds`, `magnetograms`, `magnetic_sets`, `magnetic_rescore` and
`decide_more` read. New hours: `quiet_jan02` (2 Jan 2007), `ar_nov10` (NOAA 10923), `ar_feb01`, `ar_feb24`;
`ar_may15` is marked `skip` (empty Stokes I plane, registration failed). `magnetograms.fit_offset` now
skips frames the V map does not cover.

- `experts.py run --kind hand+ctx --jobs 4`: leave one day out over the 11 days; boosted trees as a single
  model, quiet and sunspot experts, the right expert (oracle), pick / soft / local gates, stacking, nearest
  days, and the single model with the gate or a predicted magnetic share as a feature. -> `lodo_*.csv`.
- `experts.py curve --jobs 3`: trees trained on 1-3 days of the same kind, the other kind or any kind
  (region-mates of the held-out day left out). -> `curve_*.csv`.
- `expert_nets.py run --jobs 4 [--seed-list 1]`: the same SpotClassifier CNN as a single net, quiet and
  sunspot experts, their average, pick, soft weights, and an end-to-end mixture of experts (experts start
  from the two nets, a linear gate on frame summaries and neighbour features); four folds that hold out
  whole sunspot regions. -> `nets/lofo_nets.csv`, `nets/scores_fold*_seed*.pkl`.

Outputs in `out/beyond_afm/solar_real/experts/`. Result: no chooser beats the single model; the number of
training days matters and the kind of Sun does not (see the report, round 8).

    python beyond_afm/solar_bright_points/more_hours.py fetch --only quiet_jan02 ar_nov10 ar_feb01 ar_feb24
    R="quiet_jan02 ar_nov10 ar_feb01 ar_feb24"
    python beyond_afm/solar_bright_points/magnetograms.py register --only $R
    python beyond_afm/solar_bright_points/magnetic_rescore.py build --only $R
    python beyond_afm/solar_bright_points/decide_more.py feats --only $R
    python beyond_afm/solar_bright_points/decide_more.py cnnoof --score-only --only $R
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/experts.py run --kind hand+ctx --jobs 4
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/experts.py curve --kind hand+ctx --jobs 3
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/expert_nets.py run --jobs 4

## Round 9: more regions, the header as a chooser, one trunk with heads, the CNN score in the trees (2026-12-21)

`more_hours.py` now also reads FGMG (the single V/I map of later years), keeps the 1,024-px G window inside
the part the V map covers (`--min-files`, `_window(..., box=)`), and records the magnetogram line from the
V header. Sixteen hours fetched (the `r9_*` entries of `hours_more.json`), ten kept, six marked `skip` with
the reason. The set is 22 hours on 21 days in 15 groups (a sunspot region with all its days, or one quiet
day; `experts.REGION` lists the regions). `magnetograms._v_sigma` handles 2-D FGMG maps.

- `round9.py meta`: per-hour header facts (mu = cos of the angle from disc centre, Na D or Fe I, V pixel).
- `round9.py cnnr --dir <nets> --src <tag> --strategy U|heads|umeta --tag <feature>`: the CNN score of the
  fold that held each candidate's region out, saved per hour for the trees.
- `round9.py trees --extra <features> --tag <tag>`: leave one group out; single trees, + header (mu, V
  pixel), + each CNN feature with and without the header, centre/limb experts picked by mu, Fe I/Na D
  experts picked by the line. -> `r9/trees_<tag>.csv`.
- `round9.py gcurve --tag <tag>`: learning curve over the number of training groups (1, 3, 7, all), with
  and without the header. -> `r9/gcurve_<tag>.csv`.
- `trunk_heads.py run --folds-json r9/folds_big.json --tag <tag>`: one SpotClassifier trunk with one head
  per training group (each also trained to agree with the others' average), quiet/sunspot heads, and the
  single net with mu and V pixel fed to its last layer; seven folds that hold out whole regions.
  -> `r9/nets/lofo_<tag>.csv`, `r9/nets/<tag>_fold*_seed*.pkl`.

Result (p30, 21 days): single trees 0.835; + header 0.867; + header + CNN score 0.881 (best); CNN 0.839,
CNN + header 0.857; heads and hard pickers level or worse. The limb hours hurt a model that is not told mu.

    python beyond_afm/solar_bright_points/more_hours.py fetch --only r9_jan06 r9_nov30 ...   # see hours_more.json
    python beyond_afm/solar_bright_points/round9.py meta
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/trunk_heads.py run --jobs 4 --seed-list 0 --tag r9big \
        --folds-json out/beyond_afm/solar_real/experts/r9/folds_big.json
    D=out/beyond_afm/solar_real/experts/r9/nets
    python beyond_afm/solar_bright_points/round9.py cnnr --dir $D --src r9big --strategy U --tag cnnr_big
    python beyond_afm/solar_bright_points/round9.py cnnr --dir $D --src r9big --strategy heads --tag headsr
    python beyond_afm/solar_bright_points/round9.py cnnr --dir $D --src r9big --strategy umeta --tag umetar
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/round9.py trees --extra cnnr_big umetar headsr --tag r9big_cnn --jobs 3
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/round9.py gcurve --tag r9big --jobs 1

## Round 10: limb hours, limb-aware labels, the default model, a second CNN seed, a nested CNN feature (2026-12-21)

- `magnetograms.py register --check-i | --by-i`: registers the NFI Stokes I image on the G band, both divided
  by a wide smooth background (limb darkening out) and band-passed (`flat_hp`, `fit_offset_i`); `--by-i` then
  searches |V| only within 12 px of the I offset. Side result: the |V| - I offset grows toward the limb
  (0.9 + 5.0 sin(theta) px), i.e. near the limb the G-band point sits limbward of its field.
- `more_hours.py`: four `r10_*` hours (4 Mar and 9 Jan 2007 kept; 23 Apr 2007 quiet and field-free; 11 Nov
  2006 skipped, G outside V).
- `round10.py labels`: label variants per hour (`base`, `mu` = thresholds x mu with floors, `ell` = ellipse
  stretched toward the limb, `both`) -> `r10/labels/`.
- `round10.py trees --labels V --extra <features> --exclude <prefixes> --tag T`: leave one group out; single,
  + header, + each feature + header; every day scored with the old and the new labels; per-group scores saved
  for the figures -> `r10/trees_T.csv`, `r10/scores/`.
- `trunk_heads.py run --inner`: the inner nets of the nested CNN feature (outer fold o and one pair of other
  folds held out; 21 nets); `round10.py nested` assembles the feature (`r10/nest/`), and `trees --extra nest`
  uses it. `round9.py cnnr --seed-list 0 1` averages seeds.
- `round10.py default --tag T` fits THE DEFAULT MODEL: boosted trees on the hand + neighbour features plus mu and
  V pixel size, every usable hour; `round10.py score --tag T --hour H` ranks a new hour (run `round9.py meta`
  first). Choosers, quiet/sunspot experts and line experts (`experts.py`, round 9 pickers) are retired.
- `round10.py daytable` and `figdata`: per-day p30 of LoG, CNN and the tree models, and the crops for the picture
  of the five models on the same frames (drawn by `solar_round10_figures.py` in the project files).

Result (p30, 21 days): LoG 0.591, CNN (two seeds) 0.847, trees 0.835, trees + header 0.867, + two-seed CNN score
0.878 (+0.011 over the header model, 0.004 to 0.019). Limb-aware labels lift the plain trees (+0.017) but not
the header model. 24 days: header +0.042 over the plain trees.

    python beyond_afm/solar_bright_points/magnetograms.py register --by-i --only r10_mar04 r10_jan09
    python beyond_afm/solar_bright_points/round10.py labels
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/trunk_heads.py run --jobs 2 --seed-list 1 --nets U umeta \
        --tag r9big --folds-json out/beyond_afm/solar_real/experts/r9/folds_big.json
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/trunk_heads.py run --inner --jobs 2 --tag r9nest \
        --folds-json out/beyond_afm/solar_real/experts/r9/folds_big.json
    D=out/beyond_afm/solar_real/experts/r9/nets
    python beyond_afm/solar_bright_points/round9.py cnnr --dir $D --src r9big --strategy U --seed-list 0 1 --tag cnnr_s01
    python beyond_afm/solar_bright_points/round10.py nested --src r9big --inner r9nest --seed 0
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/round10.py trees --extra cnnr_s0 cnnr_s1 cnnr_s01 umetar_s01 \
        --exclude r10_ --tag final --jobs 2
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/round10.py trees --extra cnnr_s0 nest --exclude r10_ --tag nest_check
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/round10.py trees --labels both --tag big24_both
    python beyond_afm/solar_bright_points/round10.py default --tag hdr
    python beyond_afm/solar_bright_points/round10.py daytable --tag final --cnn cnnr_s01 --exclude r10_
    python beyond_afm/solar_bright_points/round10.py figdata --tag final --cnn cnnr_s01 --exclude r10_

## Round 11: the CNN joins the default, limb hours from the Spectro-Polarimeter (2026-12-22)

- `trunk_heads.py run --full --seed-list 0 1 --tag cnnfull`: one CNN on the 22 training hours, weights kept
  (`experts/r9/nets/full_cnnfull_seed*.pt`); `--score-only` scores hours added later. `--exclude` (default
  `r10_ sp_`) now keeps test hours out of fold and inner nets as well.
- `sp_hours.py scan|width|fetch|remap`: Hinode SP level-2 (HAO) maps as label sources for limb hours. The V file
  holds [continuum, V amplitude] resampled from the per-pixel coordinates, header NOISE = whole-map MAD.
  `magnetograms.py register` registers SP hours by cross-correlating the continuum with the G band over +-40"
  (SP pointing is off by 1 to 20"). Hours: sp_jan27, sp_dec07, sp_may15, sp_dec26, sp_dec17 (mu 0.22 to 0.71).
- `round11.py unseen`: LoG, the all-hours CNN, and the round-10 defaults on the 7 hours no model saw.
  `limbloo`: each new hour held out, trees trained on the 22 hours plus the other new hours.
  `final`: THE DEFAULT, `r10/default_cnn29.pkl` (trees + header + CNN score, 29 hours).
- `round10.py nested --seed 1` and `trees --extra nest nest_s1 nest01`: the nested CNN feature over two seeds.

Result (p30). Unseen 7 hours: LoG 0.414, CNN alone 0.608, trees + header 0.652, + CNN 0.675 (+0.023, CI over
hours -0.002 to +0.048, 5 of 7). New hours in training: +0.000 / +0.006. Nested two-seed CNN feature +0.013 over
the header model (0.007 to 0.019), nested minus plain +0.002 (CI includes 0).

    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/trunk_heads.py run --full --seed-list 0 1 --tag cnnfull
    python beyond_afm/solar_bright_points/sp_hours.py scan 2006-11-01 2007-12-31 && python beyond_afm/solar_bright_points/sp_hours.py width
    python beyond_afm/solar_bright_points/sp_hours.py fetch --role sp_jan27 --url <SP3D map url from sp_scan.csv>
    python beyond_afm/solar_bright_points/magnetograms.py register --only sp_jan27
    python beyond_afm/solar_bright_points/magnetic_rescore.py build --only sp_jan27
    python beyond_afm/solar_bright_points/decide_more.py feats --only sp_jan27 && python beyond_afm/solar_bright_points/round9.py meta
    python beyond_afm/solar_bright_points/trunk_heads.py run --full --score-only --seed-list 0 1 --tag cnnfull
    python beyond_afm/solar_bright_points/round10.py default --exclude r10_ sp_ --tag hdr22
    python beyond_afm/solar_bright_points/round10.py default --exclude r10_ sp_ --cnn cnnr_s01 --tag cnn22
    python beyond_afm/solar_bright_points/round11.py unseen && python beyond_afm/solar_bright_points/round11.py limbloo
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/trunk_heads.py run --inner --jobs 4 --seed-list 1 --tag r9nest \
        --folds-json out/beyond_afm/solar_real/experts/r9/folds_big.json
    python beyond_afm/solar_bright_points/round10.py nested --src r9big --inner r9nest --seed 1
    OMP_NUM_THREADS=1 python beyond_afm/solar_bright_points/round10.py trees --extra cnnr_s0 cnnr_s1 cnnr_s01 nest nest_s1 nest01 \
        --exclude r10_ sp_ --tag nest_s01 --jobs 4
    python beyond_afm/solar_bright_points/round11.py final

## Round 12: train on NFI hours only, label resolution, one more limb hour (2026-12-22)

- r10_apr23 (field-free) deleted with its derived files. New SP hour sp_dec06 (6 Dec 2007, mu 0.41), grouped with
  sp_dec07 (`experts.REGION`). Two south-polar SP maps (23 Nov, 19 Dec 2007) had one G frame each and were dropped.
- `round10.py labels --nobg --alt sp`: the NFI label after 2x2 binning (0.32", the SP pixel); `--alt agree`: the
  base label only where it equals the one-zero-level label. `trees --labels agree` trains on it (no gain).
- `round11.py limbloo --pool all|nfi`: held-out new hours with all other new hours, or only NFI ones, in training.
- `trunk_heads.py run --full --tag cnnfull29 --exclude r10_apr23`: the all-hours net on 29 hours (kept as an option).
- THE DEFAULT is now `r10/default_cnn24.pkl` (`round11.py final --hours r10_mar04 r10_jan09 --tag cnn24`): 24 NFI
  hours; SP hours are test hours only.

Result (p30, 8 new hours held out in turn): 22 hours 0.649 / 0.669 (header / + CNN); + all new hours 0.648 / 0.653;
+ NFI new hours only 0.645 / 0.678 (CNN over header +0.033, 0.018 to 0.051). At 0.32" labels every model gains 0.06
to 0.13 and the header and CNN gains shrink to +0.008 and +0.005.
