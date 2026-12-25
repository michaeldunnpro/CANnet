# Predicted magnetograms (2026-12-21)

Can the G-band image alone say what the magnetogram looks like? The input is three Hinode G-band frames a
minute apart; the target is the measured Stokes V map of the same patch of Sun (Hinode NFI, Fe I 6302 or Na D).

Every score is on a region of the Sun that the scored model never saw: 22 hours fall into 15 groups (a sunspot
region with all its days, or one quiet day), and six folds hold out whole groups.

- `pairs.py build`: image / magnetogram pairs. V is in percent of the intensity, with ONE zero level per frame.
  (The older bright-point labels subtract the local background, which carves holes of false opposite
  polarity into plage and sunspots; `pairs.py` does not.)
- `spot_maps.py feats | run`: the spot pipeline as a map maker. Same LoG candidates, footprint and neighbour
  features and boosted trees as `../solar_bright_points`, but the trees predict the field strength under each
  candidate, and each candidate is painted as a round blob of that strength.
- `calibrate.py fetch | fit`: puts the measured V of every filter setting on one scale, using the
  spectro-polarimeter's maps of the same regions (`calibration.json`; replaced by `sp_scale.py`, which reads its filter
  settings).
- `sp_scale.py scan | fetch | fit | shutterless | factors`: the scale in use, one factor per hour (`scale.json`), from
  SP and NFI maps of the same place within 200 s of each other. `common.load` applies it.
- `calcium.py fetch | build`: Ca II H images on the same grid. `region_net.py`: the nets that use them, and tiled prediction.
- `error_split.py`: how much of the strength error is one factor per hour, and how much is local.
- `extra_hours.py fetch | register`: training-only hours (`hours_extra.json`) whose target is an SP map: near-limb,
  plage and sunspot regions. Never used in a fold that holds out the same region.
- `active_hours.py fetch | check`: training-only windows of big sunspot regions, from binned G-band frames.
- `nets.py --arm unet | hybrid`: a U-Net from the frames to |V|; `hybrid` also gets the painted spot map.
  A second output is asked for the relative polarity, with a loss that ignores a global sign flip.
- `evaluate.py bright | score`: the brightness-only baseline, and all scores (`scores_hour.csv`, `summary.csv`).
- `demo_figure.py`, `scores_figure.py`, `strength_figure.py`, `scale_figure.py`: the figures.

Run order, from the repo root, after `more_hours.py fetch` / `real_backgrounds.py fetch` / `magnetograms.py fetch`
and `magnetograms.py register` (see `../solar_bright_points/README.md`):

    S=beyond_afm/solar_magnetograms
    python $S/pairs.py build
    python $S/calibrate.py fetch && python $S/calibrate.py fit
    python $S/spot_maps.py feats && python $S/spot_maps.py run
    python $S/evaluate.py bright
    python $S/nets.py --arm unet --folds 0 1 2 3 4 5      # about 20 min a fold on one core
    python $S/nets.py --arm hybrid --folds 0 1 2 3 4 5
    python $S/nets.py --arm unet --tag _cal --folds 0 1 2 3 4 5
    python $S/calibrate.py amp && python $S/extra_hours.py fetch && python $S/extra_hours.py register
    python $S/pairs.py build
    python $S/nets.py --arm unet --tag _more --extra --folds 0 1 2 3 4 5
    python $S/nets.py --arm unet --tag _more --predict-extra --folds 0 3 4      # also with --tag _cal
    python $S/evaluate.py score --extra --tag _extra --arms unet_cal_s0 unet_more_s0
    python $S/evaluate.py score --arms unet_s0 --raw --tag _raw       # the first pass, as measured
    python $S/evaluate.py score --arms bright spots hybrid_s0 unet_s0 unet_cal_s0 unet_cal_s0:mean unet_more_s0

The scale by date, then the current nets (the tables of the older sections were made before this step, on the older scale):

    python $S/sp_scale.py scan 2006-11-03 2007-05-05 && python $S/sp_scale.py fetch && python $S/sp_scale.py fit
    python $S/sp_scale.py shutterless && python $S/sp_scale.py factors && python $S/pairs.py build
    python $S/nets.py --arm unet --tag _scale --extra --folds 0 1 2 3 4 5
    python $S/nets.py --arm unet --tag _scale --extra --predict-extra --folds 0 3 4
    python $S/evaluate.py score --tag _v4 --arms unet_cal_s0 unet_more_s0 unet_scale_s0 unet_scale_s0:mean
    python $S/error_split.py --arm unet_scale_s0

Left out of the test: 24 Feb 2007, 4 Mar 2007 and 9 Jan 2007 (the only V map is more than 90 s from every usable G
frame; the last two are used for training, with the limit at 300 s).

## First pass, before the strength fix (one seed per net; mean over 15 held-out regions, 95 % interval from resampling regions)

Outside sunspots, against the measured |V|:

| map | correlation at 1 arcsec | of the N strongest-field pixels, share found among the N highest predicted |
|---|---|---|
| brightness, blurred | 0.39 (0.30 to 0.48) | 0.34 |
| spot pipeline, painted | 0.65 (0.57 to 0.72) | 0.60 |
| U-Net + painted spot map | 0.73 (0.65 to 0.80) | 0.66 |
| U-Net | 0.78 (0.71 to 0.84) | 0.69 |
| a second real magnetogram, minutes away | 0.86 (0.77 to 0.93) | 0.83 |

- The painted spot map does not help the U-Net: -0.05 (-0.11 to -0.01), almost half of it from the quiet Na D day.
- The sign is not recovered. Both nets give exactly the score of calling the whole frame one polarity
  (0.80 of the strong field has the frame's main sign).
- The strength scale was not reliable (see the next section): the U-Net's mean |V| is 0.28 to 6.5 times the measured one, worst on the
  Na D days (the line of only three groups). The pattern is right, the calibration is not.
- Weak spots: near the limb (27 Jan 2007, mu 0.50: 0.46; 6 Dec 2006, mu 0.45: 0.67) and fields with almost no flux.
- The global BFI-NFI shift of each hour is fitted on its own |V|, test hours included (two numbers per hour).

## Strength fix (2026-12-22)

Much of the error was in the MEASURED maps: the same field gives a different V in each filter setting. Hinode's
spectro-polarimeter (SP, HAO level-2 inversions) mapped the same regions, mostly within hours, and gives gauss:

| setting | Mx/cm2 per percent | factor to the usual setting | hours with a matching SP map |
|---|---|---|---|
| Fe I 6302, -120 mA, shuttered (usual) | 162 | 1 | 11 |
| Fe I 6302, -120 mA, shutterless | 302 | 1.87 | 2 |
| Na D, -188 mA | 114 | 0.71 | 2 (one day) |
| Na D, -172 mA | 105 | 0.65 | 1 |
| Na D, +284 mA | 659 | 4.07 | 1 |

Single hours scatter by 1.35x around their setting, so gauss values are good to about a third. The factors use
the measured maps only (held-out hours included); no prediction went into them. The U-Net was then retrained.

Predicted / measured |V| where the prediction is strongest (top 5 %, 1 arcsec), 22 held-out hours, typical
factor off = exp(rms of the log):

| | typical factor off | range | hours within 1.5x | correlation at 1 arcsec (15 regions) |
|---|---|---|---|---|
| first pass, as measured | 1.97 | 0.31 to 6.17 | 11 | 0.780 |
| the same net, measured maps on one scale | 1.68 | 0.31 to 3.37 | 12 | 0.784 |
| retrained (`unet_cal_s0`) | 1.57 | 0.57 to 4.25 | 17 | 0.788 |
| retrained, expected-V output (`unet_cal_s0:mean`) | 1.60 | 0.64 to 5.81 | 17 | 0.782 |

- 23 Apr 2007 holds almost no strong field (0.01 % of the area); without it the retrained net is 1.41x off, 0.57 to 1.99.
  Interval on the improvement (regions resampled, mean squared log): -0.25 (-0.65 to +0.02) with that hour,
  -0.29 (-0.71 to -0.02) without. A large part of it comes from the two strongly rescaled Na D hours.
- The output trained on the mean was meant to remove a low bias. It makes strong plage a little stronger (27 Dec
  2006: 0.64 against 0.59) but overshoots elsewhere (whole-field mean 1.26x), so it is not the default.
- Still off: strong plage and pores are predicted too weak (27 Dec 2006 0.59, 1 Feb 2007 0.57, 30 Nov 2006
  0.64); 27 Jan 2007 near the limb is too strong (1.99, first pass 1.15) and its pattern got worse (0.46 to
  0.38), as did 10 Nov 2006 (0.82 to 0.69).
- `spots` and `hybrid_s0` were not retrained on the new scale.

## More training regions (2026-12-22, `unet_more_s0`; on the older scale)

14 training-only hours were added: 12 whose target is a spectro-polarimeter (SP) map, and 4 Mar and 9 Jan 2007.
Nine are at mu 0.41 to 0.72 (five of them at 0.62 or less). A net never gets an extra hour of a region it is tested on, so each got
10 to 14 of them. SP's V amplitude is put on the usual scale with one factor (0.48 units per percent, from 8 hours that
both instruments saw, scatter 1.25x), and each G frame is paired only with the strip that the slit crossed within
200 s. The 22 test hours and the folds are unchanged; training length is unchanged too (2000 steps).

Typical factor off, strongest 5 %, as above:

| held-out hours | before (`unet_cal_s0`) | now | correlation at 1 arcsec |
|---|---|---|---|
| the 22 test hours | 1.57 | 1.39 | 0.788 to 0.787 (15 regions) |
| the same without field-free 23 Apr 2007 | 1.41 | 1.39 | |
| 7 more unseen hours (extra hours of held-out regions) | 1.63 | 1.48 | 0.765 to 0.794 (4 regions) |
| all 29, mu < 0.8 (9 hours) | 1.96 | 1.35 | 0.682 to 0.711 (hours) |
| all 29, mu >= 0.8 (20 hours) | 1.38 | 1.44 | 0.855 to 0.855 (hours) |

- The gain is near the limb. Second training runs of both versions on folds 0, 4 and 5 agree: over the 5 hours there at
  mu < 0.8 the old nets are 2.43x and 3.09x off, the new ones 1.25x and 1.31x (correlation 0.59, 0.54 to 0.62, 0.66).
  Over the 8 hours there at mu >= 0.8 nothing changes (1.40x, 1.44x to 1.42x, 1.46x).
- Over the 22 test hours the interval on the improvement (regions resampled, mean squared log) is -0.13 (-0.41 to
  +0.03), and hours within 1.5x stay at 17. The gain sits in few hours.
- Plage did not improve: 27 Dec 2006 0.59 to 0.48, 1 Feb 2007 0.57 to 0.57, 30 Nov 2006 0.64 to 0.62. Predictions
  are now low on average (0.84). This is not the measured scale: SP says the 27 Dec NFI map is only 14 % high, and
  against SP targets of the same region (26 to 28 Dec) the prediction is 0.57 to 0.72 too. The pattern there is right
  (0.92 to 0.97), so one factor per region is missing that the G-band image does not seem to give.
- Possible part of it: the two best-matching regions (r > 0.8) put the SP factor near 0.40, not 0.48, which would make
  the SP targets about 20 % too weak. Not changed, because it was noticed after seeing the test scores.
- Dropped: 13 and 15 Nov 2006 (sunspot fills the frame) and six hours with G frames minutes apart or off the SP map.

## Scale that follows the date (2026-12-22, `unet_scale_s0`)

The filter magnetograph (NFI) is not steady. Compared with SP maps whose slit crossed within 200 s of the NFI frame
(`sp_scale.py`, 37 rasters at the usual setting), the same field gave about half the V in May 2007 that it gave in early
November 2006. SP itself is steady, and the orbital velocity does not explain it. The constant factors above were
therefore wrong by date. Now `scale.json` holds one factor per hour, and SP targets are V amplitude / local continuum.

- A smooth curve in time predicts rasters more than a day away to 1.17x; one constant gives 1.27x.
- Shutterless frames (27 Feb, 1 and 2 Mar 2007): 0.895 of the shuttered percent, from NFI frames 1 to 19 minutes apart
  (7 comparisons with r > 0.9). The older factor 1.87 came with a brightness estimate that jumped by 26 % between frames; now
  about 1.30 with a constant brightness.
- Na D and the 2011 setting have one or two rasters each, from the same day as the hour itself.
- 1 percent is about 147 G. The factors use measured maps only, held-out hours included, and no prediction.

All nets below are compared with the SAME new measured maps, so the numbers differ from the tables above:

| typical factor off, strongest 5 % | `unet_cal_s0` | `unet_more_s0` | `unet_scale_s0` | second magnetogram |
|---|---|---|---|---|
| 22 test hours | 1.55 | 1.48 | 1.38 | 1.12 |
| the same, each net's mean factor taken out | 1.54 | 1.40 | 1.33 | 1.09 |
| hours within 1.5x | 14 | 14 | 18 | 22 |
| 7 more unseen hours | 1.56 | 1.48 | 1.36 | 1.08 (5 hours) |
| mean absolute error at 1 arcsec, percent (15 regions) | 0.225 | 0.223 | 0.202 | 0.088 |
| correlation at 1 arcsec (15 regions) | 0.783 | 0.782 | 0.789 | 0.854 |

- Against `unet_more_s0`, squared log error -0.047 (-0.077 to -0.019), mean absolute error -0.021 (-0.040 to -0.007).
  The older nets learned another unit; with each net's mean factor taken out the gain is -0.020 (-0.050 to +0.011).
- **A second training run does not confirm the gain.** Over the 10 hours of folds 0, 4 and 5, where both versions were trained
  twice, `unet_more` is 1.48x and 1.33x off and `unet_scale` 1.41x and 1.51x; with the two runs averaged 1.37x and 1.40x
  (mean absolute error 0.200 and 0.188). One hour's strength moves by 1.21x to 1.27x from run to run, most on
  nearly field-free hours. So the corrected scale makes the measured maps right, but a gain in precision is not shown.
- Plage is still too weak: 27 Dec 2006 0.51, 1 Feb 2007 0.55, 30 Nov 2006 0.70, 1 Jan 2007 0.72 (second run 0.60, 0.65, 0.77, 0.90).
- Neither the expected-V output (1.36x) nor one multiplier learned on the other regions (`evaluate.py gain`, 1.35x)
  helps much: they lift the weak hours and overshoot others.

Where the rest sits (`error_split.py`, median hour, places with |V| above 1 %, 1 arcsec): 37 % of the places are within 1.5x
of the measured strength. With each hour's one best factor given, 69 % are; a second magnetogram reaches 92 %. So
the largest part is one missing factor per region, and the rest is spread over single places. Simple frame-wide
brightness statistics (contrast, sharpness, spot cover, mu) follow that factor only weakly (rank correlation at most
0.26 over 22 hours). Whether the G band holds it at all is open.

## Whole-frame factor, tiles, and the Ca II H line (2026-12-22, `calcium_s0/s1/s2`)

All on the date-corrected scale, 22 unseen test hours; "two runs" is the mean of two trainings' maps:

| | strength, typical factor off | hours within 1.5x | mean abs. error (hours) | correlation at 1 arcsec (hours) |
|---|---|---|---|---|
| `unet_scale_s0`, as above | 1.38 | 18 | 0.218 | 0.802 |
| the same net predicting in tiles, run 1 / run 2 / two runs | 1.32 / 1.39 / 1.33 | 19 / 18 / 18 | 0.197 / 0.193 / 0.192 | 0.804 / 0.801 / 0.810 |
| `region`: one factor read from the whole frame, run 1 | 1.32 | 18 | 0.197 | 0.807 |
| **`calcium`: G band + Ca II H, run 1 / run 2 / two runs** | 1.26 / 1.24 / 1.25 | 20 / 20 / 20 | 0.179 / 0.183 / 0.179 | 0.823 / 0.818 / 0.825 |
| second magnetogram | 1.12 | 22 | 0.090 | 0.883 |

- **Tiles.** GroupNorm normalizes over whatever the net is shown: 14 arcsec in training, the whole frame in prediction.
  Predicting in overlapping training-sized tiles needs no retraining (`region_net.py tiled`).
- **Whole-frame factor: no consistent gain.** It settles within about 20 % of 1 on every unseen hour, also where 1.6x is missing.
  Run 1 equals the plain net; run 2 (14 hours, folds 0, 3, 4, 5) is 1.30x against 1.46x, mostly from nearly field-free hours.
- **Ca II H helps.** `calcium.py` fetches the frame nearest in time (20 of 22 test hours, 13 of 14 extra hours) and lines it
  up with the G band; the offset is (-6, -2) pixels within 2 for nearly every hour. Two runs against two runs, both in tiles, regions resampled:
  correlation +0.013 (0.006 to 0.022), average precision +0.028 (0.015 to 0.040), mean absolute error -0.011
  (-0.022 to -0.001), squared log strength error -0.025 (-0.047 to -0.006). Each run alone gains in correlation too.
- Plage: 27 Dec 2006 0.60 to 0.69 (0.51 before tiles), 1 Feb 2007 0.64 to 0.73 (0.55), 30 Nov 2006 0.80 to 0.93 (0.70).
  Still low: sunspot surroundings on 6 Jan 2007 (0.58).
- Places within 1.5x of the measured strength (`error_split.py`, median hour): 40 % to 57 %; second magnetogram 94 %.
- **The 7 extra hours agree only in part**: correlation 0.844 to 0.853, strength 1.25x to 1.28x (no gain).
- Inside dark umbrae the calcium net can leave false weak patches (6 Jan 2007). Spots are outside every score here.
- `calcium` also has a milder contrast jitter and a summed-strength loss. `region` has both too and did not gain, so the gain is
  from the calcium image. A net trained with those two and nothing else was not run.

    python $S/calcium.py fetch && python $S/calcium.py build
    python $S/region_net.py train --arm calcium --folds 0 1 2 3 4 5 --seed 0      # and --seed 1; about 23 min a fold
    python $S/region_net.py tiled --tag _scale --folds 0 1 2 3 4 5 --seed 0
    python $S/evaluate.py score --tag _v5 --arms unet_scale_tiled_mean region_s0 calcium_s0 calcium_s1 calcium_mean

## Several Ca II H images instead of one (2026-12-22, `calmean`; not adopted)

`calcium.py more` adds up to four Ca II H frames within 3 minutes of each G frame (none on 23 Apr 2007), `average` lines them
up and takes the mean. By itself the mean follows |V| better than one frame in all 19 test hours that have more frames
(correlation at 1 arcsec, e.g. 1 Feb 2007 0.84 to 0.88, 10 Sep 2007 0.47 to 0.65). As an extra input the U-Net gains nothing:

| 22 test hours | strength, typical factor off | mean abs. error | correlation at 1 arcsec |
|---|---|---|---|
| `calcium` runs 1, 2, 3 | 1.26, 1.24, 1.22 | 0.179, 0.183, 0.173 | 0.823, 0.818, 0.822 |
| `calmean` runs 1, 2 | 1.26, 1.25 | 0.183, 0.181 | 0.820, 0.820 |
| `calcium`, mean of three runs | 1.22, 21 hours within 1.5x | 0.175 | 0.829 |

- The third `calcium` run confirms the gain over G band alone (1.32, 1.39). The 7 extra hours still show none in strength (1.28x).
- Three quiet hours are already at the level of a second magnetogram (1 Jan 0.910 against 0.911, 8 Feb, 16 Apr 2007); what is left
  is in plage and around sunspots (27 Dec 2006 0.70, 6 Jan 2007 0.61, 1 Feb 2007 0.74, 27 Feb 2007 1.29).

## Fifty more hours of big sunspot regions (2026-12-22, `calcium_ar`)

**Current version: the average of all six runs**, `calcium&calcium_ar_mean` (three without and three with these hours).

The error left was strong plage, so `active_hours.py` adds training hours from NOAA 10930, 10953, 10956, 10960, 10961, 10963
(new) and 10978, 10940: 30 SP maps, 54 windows of 55 arcsec with the strongest field outside spots, all with Ca II H. Four are
left out because the G band is out of focus. The test hours, the folds and `calcium_s0/s1/s2` did not change. NOAA 10940 is in
the test, so its two new hours never train the net tested there and are two more unseen hours.

- These regions were recorded with the G band binned 2 x 2 (0.107 arcsec). `unbin` brings that to the usual pixels. The 22 test
  hours, binned on purpose and brought back, give the same scores (1.26x, 0.179, 0.823 for run 1; `active_hours.py check`).
- Scale: quick and normal SP maps of one region hours apart agree to 1 to 16 % (5 comparisons).
- NOAA 10930 is probably 10923 one solar rotation later; they are kept as two groups, 27 days apart.

| | without them (`calcium`, 3 runs) | with 50 hours (`calcium_ar`, 3 runs) | **all six runs** | second magnetogram |
|---|---|---|---|---|
| 22 test hours: strength, typical factor off | 1.222 | 1.220 | 1.203 | 1.12 |
| mean absolute error, percent | 0.175 | 0.174 | 0.171 | 0.090 |
| correlation at 1 arcsec | 0.829 | 0.823 | 0.828 | 0.883 |
| places measured at 4 to 8 %: predicted / measured | 0.56 | 0.65 | 0.60 | |
| 22 active hours (13 test, 9 extra): factor off | 1.32 | 1.23 | 1.27 | |
| 9 quiet test hours: factor off | 1.15 | 1.20 | 1.14 | |

- **Strong places are less underestimated**, in all 8 regions that have them: +0.12 in the ratio (0.05 to 0.20, regions resampled).
- **Overall precision did not change.** Single runs are 1.22, 1.24, 1.32 against 1.26, 1.24, 1.22; the intervals of every other
  difference between the two three-run means include 0, for the active hours too (squared log error -0.024, -0.058 to 0.005).
- What is lost: nearly field-free 23 Apr 2007 (1.0 to 1.65), and 1 Mar, 6 Dec and 16 Nov are now 1.16 to 1.24 too strong.
- All six runs averaged beat the current three in absolute error by 0.004 (0.001 to 0.008); part of that is just more runs.
- "Active" means measured |V| above 1 % on at least 5 % of the area, a split made after the training.
- The measured scale itself is known to about 1.17x where it comes from the date curve, so 1.2x is not far above what can be tested.

    python $S/active_hours.py fetch; python $S/extra_hours.py register --only ...; python $S/pairs.py build --only ...
    python $S/calcium.py fetch --only ... && python $S/calcium.py build --only ...
    python $S/region_net.py train --arm calcium --tag _ar --folds 0 1 2 3 4 5 --seed 0      # and 1, 2; about 21 min a fold
    python $S/evaluate.py score --tag _v7 --arms calcium_mean calcium_ar_mean "calcium&calcium_ar_mean"      # and --extra

## Twice as long training (2026-12-23, `calcium_ar4k`)

Same hours as `calcium_ar`, 4000 steps instead of 2000, two runs. Compared run against run and two-run mean against two-run mean
(regions resampled, 95 % interval):

| 22 test hours | 2000 steps: runs 1, 2, mean | 4000 steps: runs 1, 2, mean | six-run average (current) |
|---|---|---|---|
| strength, typical factor off | 1.22, 1.23, 1.21 | 1.20, 1.21, 1.20 | 1.20 |
| mean absolute error, percent | 0.177, 0.175, 0.173 | 0.170, 0.172, 0.169 | 0.171 |
| correlation at 1 arcsec | 0.823, 0.818, 0.824 | 0.831, 0.828, 0.833 | 0.828 |

- **The pattern gets a little better, in both runs**: correlation +0.009 (0.002 to 0.017) and +0.014 (0.003 to 0.032), higher in 13 of
  15 regions each time; average precision +0.024 and +0.012. The 9 extra hours agree (+0.005 for the means, 4 of 4 regions).
- **The strength does not**: squared log error -0.004 (-0.020 to 0.008) on the test hours, +0.011 (-0.012 to 0.043) on the extra ones.
- Two long runs do as well as the six-run average (absolute error -0.004, -0.011 to 0.001; correlation +0.007, 0.000 to 0.016).
- Tuning stopped here: 1.2x is close to how well the measured scale itself is known (about 1.17x from the date curve). A sharper
  test (SP maps as the truth for the test hours) should come before more training.

    python $S/region_net.py train --arm calcium --tag _ar4k --steps 4000 --every 500 --folds 0 1 2 3 4 5 --seed 0      # and 1; about 40 min a fold

## A test against spectro-polarimeter maps (2026-12-23)

The filter magnetograph's scale is known to about 1.17x, so its hours cannot show how good the strength really is. This test uses
SP level-2 maps, whose scale is steady, taken while the G band and Ca II H images were taken: 26 windows of 11 regions and quiet
areas (Nov 2006 to Feb 2010). Eight of them no network saw (AR 10981, 10988, 11029, 11040, 11045 and three quiet or weak-field days of Sep 2007);
the other three (10923, 30 Nov 2006, 6 Jan 2007) use the fold that held them out. Rule fixed before any prediction: in each map the
window with the most and the one with the least strong field, no more than half of it sunspot. Marked "test" in `hours_extra.json`; never trained on.

| 26 windows | six-run average (was current) | `calcium_ar` + `calcium_ar4k`, 5 runs (**current**) |
|---|---|---|
| strength, typical factor off | 1.43 (1.29 to 1.64) | **1.31 (1.20 to 1.41)** |
| predicted / measured, mean | 0.79 | 0.98 |
| within 1.5x | 22 | 24 |
| mean absolute error, percent | 0.364 | 0.327 |
| correlation at 1 arcsec | 0.767 | 0.782 |

- **The strength is really off by about 1.3x, not 1.2x** (1.31 in the 14 windows no network saw; 1.29 where at least 2 % of the area is strong).
  The measured scale is no longer the excuse. These windows are also harder than the 22 old ones: more images 2 to 5 minutes apart, 2x2 binned, later years.
- **The networks without the 50 extra hours (`calcium`) read 0.66 of the measured strength** (1.69x off, 12 of 26 within 1.5x).
  The cause is the time between images: they learned from triplets one minute apart. Same scene and same middle image with the
  neighbours about 2 or 3 minutes away (12 and 4 hours, 2 runs each): summed field 0.80 and 0.62 of what it was; for `calcium_ar` 0.97 and 0.94. The 22 old test hours are
  nearly all at one minute, so they never showed this.
- So the average no longer includes `calcium`. On the 22 old hours nothing is lost: 1.20x, 22 of 22 within 1.5x, error 0.162.
- Averaging all six folds for a region no fold saw: 1.28x against 1.31x, error 0.341 against 0.343. Use all six for new images.
- The "turned" row (prediction rotated by 180 degrees) has correlation 0, as it should.

Limits: 11 regions; the current networks learned mostly from SP maps too, which may help them here beyond the spacing; windows of one map are not independent (intervals resample regions).

    python $S/active_hours.py fetch --only t10981a ...      # TEST_RASTERS; then register, pairs.py build, calcium.py fetch and build as above
    python $S/region_net.py sp-test --arm calcium --tag=_ar --folds 0 1 2 3 4 5 --seed 0      # every net; sp-all: mean of the six folds
    python $S/evaluate.py score --sp --tag _sp_v9 --arms "calcium&calcium_ar_mean" "calcium_ar&calcium_ar4k_mean"
    python $S/image_spacing.py sp_t10988a1      # one hour with its neighbouring images moved further away

## More regions, images further apart (2026-12-23, `calcium_var`): no gain

18 more training windows of 12 regions and quiet days (`SPREAD_RASTERS`, May 2007 to Sep 2009, |V| from SP maps), and in half of
the training tiles the two neighbouring images are taken from up to 5.5 minutes away (`--spread 0.5`). 2000 steps, two runs. None of the test
windows or their new regions is trained on.

| | `calcium_ar`, runs 1, 2 | `calcium_var`, runs 1, 2 | current (5 runs) | `calcium_var`, 2 runs | all 7 |
|---|---|---|---|---|---|
| 26 SP windows: factor off | 1.36, 1.36 | 1.30, 1.35 | 1.31 | 1.31 | 1.30 |
| correlation at 1 arcsec | 0.766, 0.768 | 0.773, 0.779 | 0.782 | 0.781 | 0.784 |
| 22 old hours: factor off | 1.22, 1.23 | 1.25, 1.22 | 1.20 | 1.22 | 1.20 |
| mean absolute error, percent | 0.168, 0.165 | 0.170, 0.173 | 0.162 | 0.169 | 0.163 |

- Run against run the pattern is slightly better on the SP windows (+0.008, -0.001 to 0.017; +0.011, 0.002 to 0.021), the strength only in one of two runs, and neither on the old hours.
- Against the current average the two runs are no better in strength and slightly worse in average precision (-0.008, -0.011 to -0.004) and absolute error (+0.008, 0.001 to 0.016). The current version stays.
- Different trainings make nearly the same mistakes in the same windows (correlation of the log strength errors over the 26 windows 0.94), so more of the same data is unlikely to help.

    python $S/region_net.py train --arm calcium --tag _var --spread 0.5 --folds 0 1 2 3 4 5 --seed 0      # and 1

## One command (2026-12-23)

    pip install numpy scipy matplotlib astropy scikit-image torch
    python beyond_afm/solar_magnetograms/predict.py --g before.fits image.fits after.fits --ca calcium.fits --weights predictor_weights.pt --out field.fits

Calibrated Hinode G band and Ca II H images in, a FITS map of |Stokes V| (percent of the continuum) and a picture out. It uses the current
version, five networks times six folds. The weights (120 MB, too big for the repository) and an example are in the project files,
`predicted-magnetograms/predictor/`. `python predict.py --help` lists the limits.

Checked on one image of each of the 26 SP test windows, using only the fold that never saw the region:

| input | strength, typical factor off | predicted / measured | within 1.5x | correlation at 1 arcsec |
|---|---|---|---|---|
| tested version, same images | 1.33 | 0.98 | 23 | 0.788 |
| the command: three G band + Ca II H | 1.32 | 0.97 | 23 | 0.788 |
| **one G band + Ca II H** | 1.56 | 1.19 | 20 | 0.773 |
| one G band only | 2.27 | 1.40 | 18 | 0.700 |

So give it three G band images, up to about five minutes apart, when they exist. Polarity is not predicted, and the inside of sunspots was never scored.

Side finding for `../solar_bright_points`: of the candidates that sit on |V| >= 1 % of intensity, the older
background-subtracted labels call 0 to 29 % "not magnetic", most near the limb and around sunspots (27 Jan 2007
0.29, 6 Dec 2006 0.19, 2 Mar 2007 0.16, 27 Feb 2007 0.12). Part of that may be scattered sunspot light, which is
why the background was subtracted.

## Another telescope: the Dutch Open Telescope (2026-12-23, `dot.py`)

The Dutch Open Telescope (45 cm, La Palma) filmed the Sun in the G band and Ca II H every 20 to 30 s and never had a
polarimeter. On 15 October 2007 it watched quiet Sun at disk centre for 80 minutes while Hinode mapped the same place twice.
The networks were not retrained. Each Dutch image gets one filter that brings its power spectrum to that of Hinode's quiet
Sun; no magnetic data go into that. The film was lined up with the Hinode maps on the granulation (rotated by 26 degrees).

| Hinode map | r, pixel | r, 1" | r, 2.4" | strongest 5 %, predicted / measured | total |
|---|---|---|---|---|---|
| 09:05 | .731 | .851 | .920 | .85 | 1.18 |
| 09:15 | .740 | .861 | .922 | .77 | 1.20 |
| 09:05, without the filter | .661 | .777 | .838 | 1.37 | 1.6 |
| 09:15, without the filter | .704 | .825 | .876 | 1.18 | 1.65 |

For comparison: the two measured maps, 10 minutes apart, .826 at 1"; the Ca II H brightness alone .53 and .46; the prediction
turned by 180 degrees -.05. Change of the field between the two maps, predicted against measured: r .55 (1,222 pixels with
field). One quiet day at disk centre, six networks, weak field (mean |V| .08 %): not a test for sunspots or near the limb.

`dot.py fetch`, `dot.py predict`, `dot_film.py out.mp4`. Images: Dutch Open Telescope, Utrecht (dotdb.strw.leidenuniv.nl).

## A third filter: blue continuum (2026-12-23, `--arm blue`): no gain worth adopting

Of Hinode's other filters only the blue continuum (4504 A) was running often enough: 8 of the 26 SP test windows, 8 with
Na I, 2 red, 1 green. `blue.py` fetches the image nearest the middle G-band image and lines it up on the granulation.
Arm `calcium` and arm `blue` (the same plus the blue contrast and a mask) were trained on identical tiles, two runs each,
with 30 windows (10 regions) that have the blue image, each region held out by one fold (`--hold-blue --tag _b`).
Averages of the two runs, regions resampled:

| tested on | r at 1", without -> with | average precision, without -> with | strongest 5 % off by |
|---|---|---|---|
| 30 held-out windows, all with blue | .719 -> .729 (+.010 [-.002, .026]) | .640 -> .664 (+.024 [.010, .044]) | 1.42x -> 1.38x |
| 26 SP test windows (8 with blue) | .775 -> .778 (+.003 [-.005, .015]) | .755 -> .755 | 1.28x -> 1.28x |
| of these, the 8 with blue (4 regions) | .775 -> .787 (+.012 [-.007, .039]) | .775 -> .785 (+.010 [-.008, .035]) | 1.36x -> 1.33x |
| of these, the 18 without | .770 -> .769 | .743 -> .736 (-.006 [-.013, -.002]) | 1.24x -> 1.26x |
| 22 old hours (`_v11`) | .810 -> .808 | .777 -> .782 | 1.21x -> 1.23x |

A blue image finds strong places slightly better where there is one and does nothing for the strength. The version in use
(five `calcium_ar`/`calcium_ar4k` runs) stays. These runs hold out more regions than it does, so compare only the two arms.

## Sunspot regions on the Dutch telescope (2026-12-23, `dot_regions.py`)

Same networks, unchanged. The sharpness filter now comes from the calm patches only, against Hinode images at the same
distance from the disk centre. Images and maps were lined up on visible light; the angles found (-22.0, -22.1, 20.0, 25.9,
26.0) are the tilt of the Sun on those days. Everything outside spots; correlation of asinh |V|.

| Day, region | slit to nearest frame | r, 0.5" | r, 1" | r, 2.4" | strongest 5 % of the prediction / measured there | total | Ca II H alone, r at 1" |
|---|---|---|---|---|---|---|---|
| 12 May 2007, AR 10955 | under 1 min | .909 | .937 | .967 | 1.20 | 1.21 | .783 |
| 13 May 2007, AR 10955 | 5 to 24 min | .877 | .915 | .960 | 1.18 | 1.20 | .767 |
| 27 Aug 2007, AR 10969 | 19 to 39 min | .749 | .805 | .899 | 1.32 | 1.02 | .594 |
| 15 Oct 2008 | 18 to 39 min | .821 | .867 | .928 | 1.20 | 1.16 | .691 |
| 15 Oct 2007, quiet (check of the new filter) | under 1 min | .793 | .854 | .922 | 1.01 | 1.24 | .513 |

AR 10955 is in the networks' training one and two days later (other images, not these); the last two regions are not. On the
days with a gap part of the disagreement is the field's own change, and the size of that part was not measured. All four regions
lie within 30 degrees of the disk centre (mu .87 and up). Without the filter r at 1" falls by .01 to .03 in the regions and
.09 in the quiet Sun, and the total rises to 1.3 to 1.6. Dropped before any prediction: 4 Nov 2008 (the telescopes looked at
different places) and 20 Sep 2010 (no clear match on visible light).

## Can physics give the polarity? A first Monte Carlo (2026-12-23, `polarity_mc.py`, `polarity_test.py`): promising on one region

The networks give strength without sign. Reversing the whole field changes nothing in an image, so the overall sign can never
come from images; which patches are opposite to which might. The Monte Carlo gives every patch of the map a sign so that (1) a
linear force-free field above them runs along the threads in H-alpha and (2) near neighbours tend to agree (fitted on 134 Hinode
maps of 36 other regions), with each dark sunspot kept as one polarity. Tested on the four Dutch telescope days with Hinode's
signed maps (three regions). Share of the field with the right sign, best-scoring chain of six, after the better overall sign:

| Day | all one polarity | strengths predicted from images | with Hinode's strengths | predicted, H-alpha turned round (control) |
|---|---|---|---|---|
| 27 Aug 2007 (well mixed) | .64 | .97 | .96 | .64 |
| 12 May 2007 | .96 | .80 | .92 | .95 |
| 13 May 2007 | .98 | .98 | .98 | .92 |
| 15 Oct 2008 | .89 | .91 | .91 | .89 |

- So far this is one success, and mostly one decision: is the spot opposite to the plage around it. The runs do not settle
  reliably either (3 of 6 found the good answer; it did score highest), and with Hinode's strengths two of three turned-round
  control runs landed on it too, though not with the best score.
- The rule for sunspots was added after the first version split the 27 Aug spot in two (.63 from predicted strengths, .95 from
  Hinode's), so that day is not an untouched test of it. Double weight on the threads also gave .99 there, chosen afterwards.
- On the nearly one-sided days there is nothing to gain and a minority can be invented (12 May). Twist did not matter clearly.
- Strength (`strength_physics.py`): a limit on the strongest field, as pressure balance suggests, corrected the predicted
  strength from 1.29x to 1.24x off on the 22 SP test windows with strong field but worsened the older test (16 windows) from
  1.26x to 1.32x. The strongest places measured differ by 1.4 to 1.6x between windows, so there is no constant to lean on.

## The frozen polarity method on 21 new regions (2026-12-23, `dot_mdi_list.py`, `dot_mdi.py`): not good enough yet

Protocol and code were committed (header of `dot_mdi.py`) before any map or score was seen. The Dutch archive has 22 active
regions of 2004 to 2006 with G band, Ca II H and H-alpha within 50 minutes of a SOHO/MDI magnetogram at mu .7 and up; one was
dropped (H-alpha only in the line wing). One change after the first pass: MDI maps taken while SOHO flew upside down were
refused by the code and are now turned; no polarity had been scored by then.

- Strength: the predicted map, lined up by strength alone, matches MDI's unsigned field at r .86 to .97 (median .93; square
  root of the strengths, about 3 arcsec, spots included, place and tilt fitted). The tilts found are the Sun's.
- Polarity, share of flux with the right sign (best-scoring of six chains, better overall sign):

| Regions | method | all one polarity | H-alpha turned round | gain over one polarity, 95 % interval |
|---|---|---|---|---|
| 6 mixed (20 % or more in the lesser polarity) | .698 | .647 | .626 | +.05 (-.05 to +.17) |
| 15 nearly one polarity | .969 | .962 | .910 | +.01 (-.01 to +.03) |

  Mixed ones: AR10870 .86 (one polarity .55), 10879 .64 (.53), 10882 .66 (.64), 10900 .75 (.75), 10910 .73 (.73), 10786 .55 (.69).
- Why (`polarity_why.py`, looked at afterwards): the threads score the measured signs above one polarity in 5 of the 6 mixed
  regions, but the neighbour rule scores one polarity higher in all of them and outweighs the threads. It counts every patch
  alike, however weak. So the threads carry the information; the rule around them is wrong. Any repair now needs
  leave-one-region-out testing, since these regions have been seen.

## Mended neighbour rule (2026-12-23, `polarity_fix.py`): the polarity comes out on mixed regions

The pull between two patches is now `r J(distance) (w_i w_j)^g`, scaled by its mean, w the predicted flux: strong patches count
more, and the whole rule weighs less against the threads. 47 films of the same 21 regions (extra days added; three dropped
because Ca II H could not be placed, one because MDI could not, r .47). The two settings for each region were chosen on the
other regions (nearly always g .5, r .2), then run afresh. Best-scoring of six chains, better overall sign, films averaged within regions:

| Films | mended | all one polarity | H-alpha turned round | gain over one polarity, 95 % interval over regions |
|---|---|---|---|---|
| mixed (18 films, 7 regions) | .834 | .645 | .688 | +.19 (+.09 to +.29) |
| nearly one polarity (29 films, 18 regions) | .961 | .959 | .910 | +.00 (-.01 to +.02) |

- Works in 5 of the 7 mixed regions (.89 to .98 on the first film of each); AR10910 stays one polarity and AR10879 is missed. AR10899 loses (.73 against .92).
- Against the turned image the gain is +.15 (+.03 to +.27); in AR10870 the turned image did as well.
- The four Hinode days, not used for the settings (g .5, r .2, best of three chains): 27 Aug 2007 .95 (one polarity .64), 12 May .94 (.96), 13 May .98
  (.98), 15 Oct 2008 .91 (.89).
- Limits: the idea for the new rule came from looking at these regions, only the settings were chosen on others; seven mixed
  regions; the overall sign is still not known from images.
- To use: `polarity_fix.rule(problem, .5, .2)`, six chains, best score.

## Untouched places, and which side is plus (`polarity_fresh.py`)

Rule and test were committed before any score. Of the Dutch telescope films with G band, calcium and H-alpha from 2004
to 2009 (plus four from 2010) that had played no part, 10 films of 9 places held enough field and matched SOHO.

**Frozen mended rule.** Share of the flux with the right sign (after the better overall sign), regions weighted alike:

| | found | all one polarity | image turned round |
|---|---|---|---|
| mixed, 7 films, 6 places | .779 | .634 | .699 |
| nearly one polarity, 3 films, 3 places | .988 | .972 | .778 |

Mixed places: +.146 [+.047, +.256] over one polarity, better in 6 of 6. Over the turned image only +.080 [-.041, +.211]:
on these places alone it is not shown that the threads, rather than the neighbour rule, bring the gain.
Three of the seven films are poor (.60 to .64), with 11 and 23 Aug 2007 hardly above one polarity.

**Hale's law for plus and minus.** The western polarity is plus in the north and minus in the south in cycle 23, reversed
in cycle 24. Share with the right absolute sign, regions weighted alike:

| films | regions | share right | best possible | all called leading | side right |
|---|---|---|---|---|---|
| both polarities found, new | 6 | .824 | .824 | .578 | 6 of 6 |
| both polarities found, earlier | 10 | .793 | .883 | .646 | 8 of 10 |
| both polarities found, all | 16 | .805 | .861 | .620 | 14 of 16 |
| one polarity found, all | 21 | .634 | .915 | .635 | 13 of 21 |

So it works where both polarities are found and is close to a coin toss where only one is: one polarity in the film can
be either half of a region. A film can move a region between the rows, so regions can appear in both.
Two of the six new places are right by a small margin (.60, .61). The earlier regions had been seen when the rule was written.

## A wider view (`hinode_wide_list.py`, `hinode_wide.py`)

Hinode images of 220 x 110 arcsec in G band, Ca II H and H-alpha, 17 films of 11 active places from 2007 to 2010 (all that 332 days
with H-alpha offer near a SOHO magnetogram). The rule stayed frozen; test committed before any score. Places weighted alike.

**Relative signs** (after the better overall sign), 12 mixed films of 9 places: .833 right, against .616 for one polarity
(+.217 [+.112, +.318], better in 7 places, worse in 0) and .582 with the H-alpha image turned round (+.251 [+.137, +.351], better in 9 of 9).
So here the threads themselves carry the answer. In the 2 places with nearly one polarity it is worse than one polarity
(-.126 [-.225, -.028]): it invents a minority.

**Plus and minus by Hale's law**: the side is right in 9 of 11 places from the wide view, 6 of 11 from a cut of 85 x 68 arcsec.
Share of the cut's flux with the right plus or minus: .736 from the wide view, .571 from the cut alone, +.164 [-.011, +.362], better in 3 places,
worse in 4: a likely gain, not a proven one. Where both polarities were found in the wide view: 9 of 11 films, 6 of 7 places. The films that fail: 24 Apr 2007
(the polarities are 94 % right and the sides swapped), 6 July 2007 and 5 May 2010. In the cut the more westerly half is often missing, so
"what is seen leads" fails there.

Caveats: some networks were trained on some of these regions (strength only), and the neighbour rule came from Hinode maps that may include them.
From 2009 on most views have one G band frame. An air bubble spoils part of the H-alpha image in 2007.

## Images to a signed map in one command (`signed.py`)

`signed.py --g ... --ca ... --ha ...` joins `predict.py` (strength) with the frozen polarity rule and Hale's law. Field of 0.8 % and more within
5 arcsec of a patch goes with the nearest patch (right for .80 of its flux on the 17 wide views; inside the patches .85). It warns when only one polarity was found.
Hale's law is carried on to cycle 25 (from 2020), which is untested.

## Refined physics for views where one polarity is missed (`polarity_refine.py`): not confirmed

In 9 of the mixed views the rule above finds one polarity only. In their pictures a dark filament or a border lies between the two sides, and the
true pattern scores worse than the one found, so the score was at fault, not the search. Three terms were tried: a filament should have as much
plus as minus around it (measured net share around filaments .42 to .62, elsewhere .81), a wide view should be roughly balanced, and threads within
8 arcsec of a filament, where the field is sheared, may be left out. The neighbour pull was tuned again with them.

**Regions held out in turn**, all 74 films of 41 regions, which had been seen before: .921 right against .885 (+.036 [+.011, +.064]); mixed films
.873 against .826; wide views .900 against .820; mixed views where one polarity was found .787 against .621 (+.167 [+.063, +.275], 7 regions).

**Fresh places** (setting and test committed first; Hinode 110 arcsec views, 11 films of 6 places): .830 against .891, -.060 [-.212, +.039];
plus and minus .589 against .636. It does not hold. Where both polarities had been found it helps a little (3 films, 2 places: .961 against .892).
Where one had been found, it added a second one in two films, both wrongly: 27 Mar 2011 .94 to .53, truly almost one polarity, with H-alpha over
part of the view only; 18 May 2007 .89 to .74. The mixed one-sided films 19 May 2007 and 25 Feb 2010 stay as they were (.66).

All 85 films together: +.023 [-.007, +.054]. So the earlier rule stays the default; `signed.py --refined` gives the other answer as a second
opinion. Run through the command, whose
strength map differs by a hair from the tested one, 28 Apr 2007 gets one polarity again (.66 instead of .91): the right pattern scores only 4 units
(316.9 against 312.5) above one polarity and one or two of the twelve runs find it, so part of the gain above hangs on chance. A view alone hardly tells "truly one polarity" from "second one missed": the balance term guesses, and it guessed wrong on new places.

## The rest of the region from a full-disk image (`full_disk.py`, `full_disk_net.py`, `full_disk_views.py`): one-sided views settled more often

A narrow view hardly tells "one polarity" from "second one missed". A full-disk H-alpha image of the same day shows the whole region. Images: Kanzelhöhe
Observatory (University of Graz, Austria; their policy asks to be named, and to be contacted before use), 1 megapixel, 2.2 arcsec per pixel, 2000 to 2010.

**Network.** U-Net (0.5 million weights) on 460 arcsec of H-alpha, 4.8 arcsec output: how likely the field has the leading sign of its cycle and hemisphere (Hale);
the south is mirrored to the north. Taught with SOHO/MDI on 484 days of 2000 to 2010, none within 14 days of any view used here; 109 other days (every fifth 28-day stretch)
held out: .776 of the field with the right plus or minus, .521 if all is called leading. More days helped (.734 with half of them). Two runs averaged.

**On the 81 views** with an image within 1.4 days (45 places, never used in teaching; comparisons and settings of the joint way written down first).
Share of the measured flux with the right plus or minus, places weighted alike:

| views | places | threads + Hale | network alone | old sides, network's plus | both in one Monte Carlo |
|---|---|---|---|---|---|
| all, 81 | 45 | .712 | .869 | .844 | .874 |
| threads found one polarity, 45 | 28 | .632 | .901 | .844 | .899 |
| ... and both are there, 13 | 10 | .501 | .695 | .556 | .680 |
| threads found both, 36 | 25 | .796 | .784 | .803 | .800 |

Network minus threads: all +.156 [+.059, +.264]; one polarity missed +.195 [+.016, +.358] (grouping into sides alone: .814 against .650, +.164 [+.057, +.263]);
both found -.012 [-.123, +.111], so no gain there. Joining the two adds nothing over the network, so `signed.py --disk` uses the network alone.
Control, all pixels with predicted field: .856; H-alpha blanked .549; H-alpha mirrored east to west .438. So the image carries it.

*(This was the first network, taught on 484 days. The current one follows.)* It failed in places: AR10786 (July 2005) comes out as a whole reversed or mixed, 19 May 2007 and 11 Aug 2007 reversed. Places of the views come from the match with
MDI's unsigned field; in the command they come from the headers: 7 July 2009 .95 (threads .52), 28 Apr 2007 .90 (.65), field around the patches included.

### Taught on many more days: 1996 to 2026

The observatory also keeps one good image per day, 1973 to today (`hafilm/FITS/synoptic`, `halpha3s/FITS/synoptic`). `full_disk.py every` takes every day of 2000 to
October 2010 (1,554 usable of 2,705), `full_disk.py more` every third day of 1996 to 1999 and November 2010 to 2026 (1,474 of 1,909; field from SOHO/MDI, then SDO/HMI).
Together 3,028 days, none within 14 days of a view. Stricter check: the middle 14 days of every fifth 28-day stretch, 14 days or more from any day taught.
Share of the field with the right plus or minus, stretches weighted alike:

| network, two runs averaged | days taught | 2000 to 2010, 142 days | other years, 159 days |
|---|---|---|---|
| all called leading | | .550 | .532 |
| first network | 484 | .796 | .762 |
| every day of 2000 to 2010 | 1,113 | .811 | |
| ... turned and stretched copies as well | 1,113 | .810 | .786 |
| all years, turned and stretched copies | 2,129 | .823 | .801 |
| ... mean of nine tiles shifted by up to 77 arcsec (**current**) | 2,129 | **.833** | **.812** |

Current minus first: +.037 [+.027, +.047], better in 17 of 18 stretches; other years +.050 [+.038, +.061], 42 of 46. Half the days (556) or half the regions (550)
cost .016 and .010 against 1,113 (single runs), so each doubling brings about one point in a hundred, whichever way. Turned copies: +.006 [+.001, +.013] for one
run, none for two averaged; kept, since longer training otherwise starts to memorise. The network knows when it is unsure: where it gives 90 % or more (54 % of the
field) it is right for 95 %. The errors are mostly in weak, scattered field.

The same 81 views (second use; the network had been chosen on the unseen days above):

| views | places | threads + Hale | first network | current |
|---|---|---|---|---|
| all, 81 | 45 | .712 | .869 | .889 |
| both polarities there, 42 | 25 | .711 | .795 | .827 |
| threads found both, 36 | 25 | .796 | .784 | .863 |
| threads found one, both are there, 13 | 10 | .501 | .695 | .690 |

Current minus first: all +.020 [-.015, +.055]; threads found both +.079 [+.014, +.158]; the missed-polarity views did not gain. 24 Sep 2006 and 7 July 2007 now come out
right; 19 May 2007 and parts of AR10786 still do not, and AR10789 (one polarity, had been right) is now reversed. From the command, headers alone for the pointing: 7 July 2009 .949, 28 Apr 2007 .896.

### The whole Sun from one image (`full_disk_map.py`)

The network laid over the disk in overlapping tiles, for a day chosen by rule before any score: the latest one at least 14 days from every day taught, 1 November 2026,
12:48 UTC (17 days). Input: Kanzelhöhe's H-alpha image alone. Check: SDO/HMI at the same time, inside .95 solar radii, field over 30 G (MDI's scale).
Right plus or minus for .896 of the measured field; .631 if all is called leading. Where the network is 90 % sure or more (53 % of the field): .996.
It was one of the better days: over 133 unseen days after 2010 the same score is .817 on average (median .835, 10 to 90 % of days .709 to .898; all leading .537),
and .965 where the network is 90 % sure (47 % of the field). Strength on the map is only the usual field at that H-alpha brightness (r .44 with the measured one).

### Through a day, image by image (`full_disk_film.py`)

Kanzelhöhe opened its H-alpha series of 2000 to 2010, about an image a minute (`halpha1a`, `halpha2a`; from late 2001 to 2005 mixed with images of the line's wings, told only by
`FILTER` in the header); SOHO measured the field every 96 minutes. The later fast series (`halpha3a`) is closed, and SDO has a map every 45 s. All days are held out.

- 18 days, one per 28-day stretch and 26 October 2003, 1,363 images: between images a minute apart 5.0 % of the strong field changes sign on the network's map, 7.5 % over 96 minutes, 8.9 % over
  4.8 hours. On SOHO's own maps: .002 % and .04 %. So changes of sign are flicker, and a fast series is no film of the field of old regions.
- Averaging the images of about an hour: .812 -> .823 right, +.011 [+.006, +.016], better on 17 of 18 days. The whole day adds nothing more (.824).
- Births: patches with hardly any field on SOHO's first map of the day and 2e20 Mx more on the last one, ten on 83 days. Plus and minus right for .83 of their field on average (all called
  leading .53). On 26 October 2003 (NOAA 10488, 1.1e21 Mx) the first lasting brightening is at 9:43 UT, between SOHO's maps of 9:35 and 11:11; helioseismologists with
  one-minute data saw first field at about 9:40 and plenty at about 10:10 (arXiv 0901.4585). The nine smaller ones (2.6 to 4.8e20 Mx) hardly pass the same brightness limit (1.12): two
  end the day bright, one of them within SOHO's window. The day was looked at first because it is known; its two old regions, the great ones of that month, come out no better than chance (.51).
- New lasting bright spots away from known field, 17 days: three; two had new field, one had none.

### Do the regions it gets wrong flare more? (`full_disk_flares.py`)

It knows ordinary regions, so a miss marks an odd one. 1,096 regions on 282 held-out days, 63 with a flare of M1 or more in the next 24 hours (today's scale). Among the 326 large
ones: 31 % of the third it gets most wrong flare, 4 % of the third it gets most right. But the field near the border of strong plus and minus says that already: skill (area under the curve,
stretches held out) .926 with it and flux, .925 with the miss added. From H-alpha alone .81, sunspot area .90, both .90. Not worth pursuing.

### Old film

Unseen days, whole disk: scans of photographic film, 1996 to 1999, .771 right (26 days; all leading .511), electronic cameras 2000 to 2010 .826 (141), 2011 to 2026 .817 (133);
where the network is 90 % sure .964, .963, .965. The film archive goes back to 1973 with an image a day.

### Film of 1974 to 1993 (`full_disk_old_film.py`)

The network knows 1996 to 2026 only. Check: Kitt Peak's daily magnetograms (512-channel magnetograph, 1 arcsec pixels, February 1974 to April 1993, `nispdata.nso.edu/ftp/512_cdrom`),
2,878 days with a film image as well. One day per 28-day stretch; days, scoring and the rule for the leading sign were committed before any score (8dbd0b4). 206 of 234 stretches
have a day with enough activity to lay the measured field on the film (the film is turned by 1 to 2 degrees on most days, at times by 10; laid by unsigned field alone).

| | days | right | all called leading | where 90 % sure |
|---|---|---|---|---|
| **1974 to 1993** | 206 | **.776** [.761, .791] | .521 | .943 |
| 1974 to 1976 | 13 | .751 | .502 | |
| 1977 to 1986 | 122 | .765 | .519 | |
| 1987 to 1993 | 71 | .800 | .530 | |

Over half right on 202 of 206 days; .525 against the next stretch's field. Rulers: 14 film days of 1996 to 1999 score .801 with SOHO and .805 with Kitt Peak, laid the same way, and the two give the same sign at .96 of the
strong places (median). Laying SOHO's field raises the 1996 to 1999 film days from .772 to .792 (26 days, 10 stretches), the number to compare .776 with. The years when the sunspot cycle turns over (1976, 1986, 1987)
are weaker, .692 against .787: on 7 March 1987 the main group, 0 to 10 degrees north, comes out reversed, most likely a last one of the old cycle that the rule by date took for new. Not mended here, since it was seen in the test.
Bright or dark edges of the film make false field near the Sun's edge. Strength is, as before, only the usual field at that brightness.
NSO/Kitt Peak data used here are produced cooperatively by NSF/NOAO, NASA/GSFC, and NOAA/SEL.

### Film of 1957 to 1973, checked with sunspots (`full_disk_before_1974.py`)

Before 1974 nobody kept daily magnetograms, but Mount Wilson measured plus or minus in each sunspot and wrote it on the day's drawing. H-alpha: film from Mitaka, Tokyo. 25 days, two a
year by a fixed rule (`before_1974_days.md`); 562 polarities read by eye off the drawings (`before_1974_spots.txt`) and the scoring committed before any score (4e4f472); 541 spots count.
The network is the same as above. `full_disk_net.cycle` now also knows cycle 19 (nothing changes from 1966 on).

| share of spots with the measured sign | all 541 | mean of leading and following | sure 70 % (445) | sure 90 % (265) |
|---|---|---|---|---|
| **network, from H-alpha alone** | **.730** [.657, .794] | .728 | .771 | .868 |
| all called leading (Hale's law) | .519 [.478, .564] | .500 | .515 | .555 |
| each group of the drawing cut in half, west leading, east following | .791 [.758, .821] | .790 | .796 | .838 |

So it holds on film 23 to 39 years older than anything it was taught on, .731 before 1963 and .730 after 1965, but at the spots themselves the plain rule does better (network minus rule
-.061 [-.136, -.002]). The rule needs people to draw and group the spots, and says nothing about the field between them. These shares are of spots and not of the field, so they cannot be
set beside the .776 of 1974 to 1993: spots of both signs stand close together in a group, and the drawing's own places are good to about .01 solar radii.
Worst day: 19 October 1971, .30 of 30 spots; the network gave the whole large group one sign, the known failure. Reversed groups (14 October 1973) go wrong for network and rule alike, as
both take the usual leading sign. Scratched or unevenly lit film makes false field, mostly near the Sun's edge.
The film is lined up by how far H-alpha is from its usual brightness at the spots, up or down. First tried with brightness alone, which left four days turned by 2.5 to 8.5 degrees;
changed before any score. The place on the full circle is then found within 2.5 degrees of upright on 23 days; 19 October 1971 is turned by 19, and 17 April 1967 (4 spots) is not clear.
H-alpha credit: NAOJ. The polarities are from the synoptic program at the 150-Foot Solar Tower, operated by UCLA with funding from NASA, ONR and NSF, under agreement with the Mt. Wilson
Institute.

### Which commonly available data helps (`full_disk_tokyo.py`, `full_disk_extra.py`, `full_disk_days.py`)

Mitaka (Tokyo) keeps, openly and for the same days, H-alpha, its wing (+0.5 angstrom), calcium K, white light (530 nm) and infrared magnetic maps. So every kind of extra data can be tried on the
same days with no hand work. 202 days of 2015 to 2026 in 28 stretches that neither the first teaching nor this one has seen; 287 days to teach on (276 of them with enough field). Rules
committed before any score (2f693cf). Share of the field (over 30 gauss, inside .9 radii) with the right plus or minus, mean of the stretches:

| | right | gain |
|---|---|---|
| current network (Kanzelhoehe 1996 to 2026), one H-alpha image from Tokyo | .736 [.706, .764] | |
| the same, mean of the maps of all days within 5 days | .774 | +.037 [+.027, +.048] |
| taught on with Tokyo's H-alpha | .767 [.734, .797] | +.030 [+.018, +.043] |
| the same, mean within 4 days | .787 | |

Inputs added to the last network (same start, days and steps; two runs each), against H-alpha alone (.767):

| added | right | gain | gain with the mean over days (only days with all pictures, within 3 days) |
|---|---|---|---|
| nothing | .767 | | +.015 [+.009, +.022] |
| calcium K | .772 | +.005 [+.001, +.010] | +.019 |
| white light | .773 | +.006 [+.002, +.009] | +.019 |
| H-alpha wing | .780 | +.013 [+.010, +.017] | +.025 |
| all three | .783 | +.016 [+.012, +.021] | **+.028** [+.022, +.034], .795; since 2021 .827 |
| the measured sign of every sunspot, scored further than .04 radii from any spot | .764 against .762 | +.003 [-.000, +.007] | |

- **Averaging over days is the cheapest gain**: no new kind of data, no teaching. It stops growing at 4 to 5 days on either side. The step from 3 to 7 days was looked at after the first score.
- **Sunspot signs do not carry over to the rest of the field**, even when all are given and without mistakes. So the digitised Mount Wilson polarities (1917 to 2016, Pevtsov et al. 2019) would settle
  the spots and little else, at least fed in like this.
- The wing was taken a minute or two from the line centre, so part of its gain may be that of a second image of the same moment.
- The infrared maps are another ruler than SOHO and SDO, and some of the gain from teaching on Tokyo may be the network getting used to them.
- Film of 1957 to 1973, the 541 sunspots again: mean within 3 days (1 to 6 images, lined up by H-alpha patterns alone) .739 against .730, +.009 [-.023, +.047]. The network taught on
  today's Tokyo images .704 there, -.026 [-.073, +.029]: that teaching does not carry over to Tokyo's old film. Keep `full_disk_net` for film.
- Trap: Tokyo's magnetic maps have the sky's north up, all its other pictures the Sun's. White is plus. One step of grey is about one gauss, full at 127.

Credit: NAOJ.

### Taught on with old film (`full_disk_teach_film.py`): better on film of the same telescope

Tokyo's H-alpha film of 1974 to 1992 against Kitt Peak's daily magnetograms: 454 days to teach on (968 images), 89 days in 37 stretches of 28 days kept aside (every fifth stretch, a week on either
side unused). 164 files came from a list (`kitt_peak_downloads.md`), 598 more days were added before any day kept aside was scored. Days, laying, the choice of the way to teach (on teaching days alone, by folds)
and the score were committed first. Weights: `data/full_disk_film/more_bend_s0.pt`, `s1.pt` (2,500 steps from the current network, tiles bent). Share of the field over 30 gauss with the right plus or minus:

| 1974 to 1992, days kept aside | right | gain | where 90 % sure |
|---|---|---|---|
| current network, one image | .721 [.687, .751] | | .882 |
| current network, mean of the maps within 3 days | .737 | +.016 [+.009, +.025] | .930 |
| **film-taught, one image** (main comparison) | **.740** [.706, .770] | **+.019** [+.010, +.028], better in 29 of 37 | .938 |
| film-taught, mean within 3 days | .757 [.720, .786] | +.036 [+.025, +.048], better in 32 of 37 | .954 |

- All called leading: .525. The gain by period, looked at afterwards: 1974 to 1981 +.018, 1982 to 1986 -.003 [-.019, +.013], 1987 to 1992 +.037 [+.028, +.046].
- The folds had promised more (+.038 [+.027, +.050] on 50 teaching days); the gain on days kept aside is half of that. More days helped the folds (+.020 over 126 days of teaching).
- **The 541 sunspots of 1957 to 1973** (no teaching there): .767 [.732, .804] against .730, +.037 [-.004, +.094], so not shown. Two thirds of that gain is one day, 19 October 1971 (.30 to .73). With the mean over days
  .760. The plain rule on groups drawn by hand still has .791 (film-taught minus rule -.024 [-.057, +.010]; before it was -.061 [-.136, -.002]).
- **Two of Kitt Peak's files have plus and minus swapped: 1 and 2 July 1983** (`830701MA.Z`, `830702MA.Z`). 2 July was kept aside and came out .147, and .007 where the network was sure. Turned with the Sun, the signed
  fields of 30 June and 1 July go together at -.80, 1 and 2 July at +.78, 2 and 3 July at -.77, and all other neighbours from 27 June to 5 July at +.46 to +.77. The table keeps the file as it is; with its sign
  mended: .730, .750 for one image (+.019 [+.011, +.028]), .766 film-taught with the mean over days (+.036). The days taught on were not all checked for this.
- 7 March 1987 (the reversed day under "Film of 1974 to 1993") is no such file: it agrees with 9 March (+.55). There the network, or its rule for the change of cycle, is wrong.
- Use the film-taught weights for Tokyo's film. They were not tried on Kanzelhoehe's film or on today's images; keep `full_disk_net` there.

H-alpha credit: NAOJ. NSO/Kitt Peak data used here are produced cooperatively by NSF/NOAO, NASA/GSFC, and NOAA/SEL.

### Both observatories' film together, and how strong the field is (`full_disk_two_films.py`, `full_disk_strength.py`, `full_disk_align.py`): 81 to 82 % of the signs right

Asked for: plus and minus right for more than 80 % on the film days of 1974 to 1992, and region areas that fit. Choices were made on 125 teaching days, each mapped by a network that had not been taught on its stretch;
the rules were committed (70317bb) before any day kept aside was mapped with these networks. Scored once:

| days kept aside | field with the right sign | in regions / outside | overlap of active regions | predicted / measured area |
|---|---|---|---|---|
| **57 days never scored before**, 33 stretches (main score) | **.822 [.794, .847]** | .886 / .733 | .695 [.659, .729] | .93 |
| the 89 days of the section above, 37 stretches | .814 [.794, .832] | .869 / .729 | .694 [.651, .732] | .87 |
| those 89 days as the section above left them | .766 [.737, .791] | | .381 [.329, .430] | 1.4 |

- Above .8 on both sets, but the lower ends of the intervals are just under it, so "above .8" is not shown by the rule set beforehand. On the 89 days the gain is +.048 [+.033, +.066], better in 34 of 37
  stretches. Days at .8 or more: 44 % before, 66 % now, 77 % of the fresh ones.
- **Areas**: overlap (Dice) of regions where the mean strength over about 40 arcsec is above 40 G. Until now the strength was read off the brightness; the network's second answer (Poisson loss on the strength) nearly doubles the
  overlap, better in every stretch. With as much area drawn as measured the median day has .77 against .47.
- What gave how much, on teaching days: Kanzelhoehe's film as the main image instead of Mitaka's about +6 points with the same network (full_disk_net); mean over both films and 3 days either side +1.7 to 2; teaching on both films +1.2;
  laying the field once more by the strength that the network sees (one shift for the disk; the sign is never used) +1.0 there but +.2 at most on the days kept aside; teaching on with the pairs so laid +.4; counting each
  place by how squarely it was seen +.2.
- What gave nothing: the map of a month earlier carried forward (+.1, though the measured one would give +1.5); a second network that sees the whole disk at once, on 104 x 104 points (+.1 on its own teaching days; removed);
  shifting the maps of other days region by region before the mean.
- The cycle rule was wrong round a minimum: for 1.3 years after it, regions within 14 degrees of the equator still belong to the old cycle (`leading`, on 268 regions of teaching days). This explains 7 March 1987.
- The 828 Kitt Peak files here by then were set against their neighbours within 5 days (all 2,470 in the next section): two have plus and minus swapped, 2 July 1983 (known) and **15 August 1989** (-.88 with 13 August, -.84 with 17 August). Their signs are turned over
  in these scores; none is among the teaching days (days without two neighbours that near could not be checked so).
- Weakest: 14 September 1974 (.47), and days near the minimum, when there is little field (.78 on the quietest third, .85 on the most active).
- For today's images keep `full_disk_net` for the sign (1 November 2026: .895 against .881 with these weights); the strength answer looks better there too (overlap .66 against .44), on that single day.

Weights: `data/full_disk_two_films/fold1_sharp_s0.pt` to `fold4`. Film from Kanzelhoehe Observatory, University of Graz, Austria (2,005 images, one a day, two files at a time) and NAOJ. NSO/Kitt Peak data used here are produced
cooperatively by NSF/NOAO, NASA/GSFC, and NOAA/SEL.

### Taught on more of Kitt Peak's archive (`full_disk_two_films.py`, networks "more"): a small gain, 83 % on days never scored before

Asked for: keep training, on the Kitt Peak days not used so far. 1,535 more magnetograms and 830 more images of Kanzelhoehe were fetched, two at a time; Kanzelhoehe's film now covers 1,482 teaching days instead of 413.
The four networks of the section above were taught on for 4,000 steps with them. The rules were committed before: first the 125 teaching days, each mapped by a network not taught on its stretch, then once all days kept aside.

| days kept aside | networks | field with the right sign | in regions / outside | overlap of active regions |
|---|---|---|---|---|
| **99 days never scored before**, 33 stretches | **more days** | **.833 [.812, .853]** | .887 / .751 | .727 [.693, .759] |
| | section above | .827 [.806, .846] | .882 / .739 | .717 [.683, .748] |
| all 245 days, 42 stretches | more days | .816 [.793, .837] | .877 / .737 | .703 [.670, .735] |
| | section above | .811 [.789, .830] | .875 / .728 | .695 [.661, .726] |

- Gain on all days +.006 [+.003, +.008], better in 36 of 42 stretches: real, and small. It comes from outside the regions (+.009 [+.005, +.013]); inside it is +.002 [-.003, +.006]. Overlap +.008 [+.001, +.016].
  On teaching days .828 to .833 and .694 to .716.
- On the 99 fresh days the whole interval is above .8. They are easier days than the 146 scored before (the older networks also do better there), and over all days together the interval still reaches .793.
- 3.6 times as many days of Kanzelhoehe's film gave half a point, so more days of the same kind are not what is missing.
- 75 % of all days are at .8 or more (72 % before). Quietest third of the days .79, most active third .86. Weakest: 14 September 1974 (.47), 9 December 1986 (.51).

**Magnetograms with plus and minus swapped** (`full_disk_two_films.py swaps`, `kitt_peak_swapped.csv`): the 2,333 of 2,470 magnetograms with two others within 5 days were compared with these, turned to the same time. Ten contradict their
neighbours: 26 July 1974, 28 April 1975, 2 August 1978, 30 July 1980, 1 and 2 July 1983, 18 August 1986, 22 July 1988, 20 December 1988 and 15 August 1989. 28 April 1975, 2 August 1978 and 18 August 1986 are less sure: the
first two contradict less strongly, and the third agrees weakly with the magnetograms 4 and 5 days later. This is what the comparison shows; the observatory was not asked.

Weights: `data/full_disk_two_films/fold1_more_s0.pt` to `fold4`; scores of every day: `full_disk_two_films_more.csv`. Credits as above.

### How strong the field is, on today's images as well (`full_disk_today.py`): region areas right for 80 % instead of 67 %

The networks taught on film answer the strength too; for today's camera the strength was still read off the brightness. Two versions were taught on with 460 days of November 2010 to 2026 (Kanzelhoehe's
image of the day against SDO/HMI at the same time, 3,000 steps, two networks each): "disk" goes on from `full_disk_net.py`'s networks, "film" from those taught on film. Rules committed first; "film"
was chosen on 43 days in 12 stretches, then scored once on 90 days in the 24 other stretches kept aside, 14 days or more from any day taught. Both columns: mean over the images up to 3 days either side.

| 90 test days, 24 stretches | before (`full_disk_net.py`, brightness) | **"film", taught on here** | difference |
|---|---|---|---|
| overlap of active regions | .673 [.639, .705] | **.803 [.777, .827]** | +.130 [+.110, +.150], better in 23 of 24 |
| predicted / measured area | .80 | .99 | |
| strength against the measured one, r | .676 | .881 | +.205 [+.180, +.228] |
| field with the right sign | .836 [.818, .854] | **.848 [.829, .866]** | +.012 [+.008, +.016], better in 21 of 24 |
| ... in regions / outside | .918 / .748 | .925 / .768 | +.006 / +.021 |
| one image alone: sign, overlap | .826, .642 | .837, .793 | +.011, +.152 |

- By the rule set beforehand both answers are adopted for images since November 2010: `full_disk_today.py sun YYYYMMDD` makes the map of a day from the images alone. `full_disk_net.py` and its weights are left as they were.
- Going on from the film networks was better than from the modern ones (.815 / .792 against .810 / .777 for sign and overlap on the days for choosing), so the film years taught something that holds today.
  As they are, without modern days, the film networks draw half the area (their scale is Kitt Peak's), with as much area drawn as measured they overlap by .80.
- The days had been used before to score the older network's sign, never the strength. Not checked: images of 2000 to 2010, other telescopes, and 2018 to 2020, when there was hardly a sunspot.
- Weakest days: sign 23 March 2017 (.66), 27 February 2014 and 22 March 2022 (.68); overlap 30 April 2015 (.53).

Weights: `data/full_disk_today_net/film_s0.pt`, `film_s1.pt` (and `disk_*`); scores of every day: `full_disk_today.csv`. H-alpha: Kanzelhoehe Observatory, University of Graz, Austria. Field: courtesy of
NASA/SDO and the HMI science team.

### How much better could it get? (`full_disk_limits.py`)

On the 43 days for choosing (overall .815), not on the test days:

- Two real magnetographs, SOHO/MDI and SDO/HMI on 14 days of 2010 and 2011: same sign for .989 of the field, regions overlap by .931. The network's .79 to .80 for the areas is not at a limit; .83 of the wrong area lies
  within 3 pixels of the measured outline.
- Of the .185 of the field with the wrong sign, .111 lies in patches of one sign smaller than 9 pixels (about 10,000 km across), .047 in larger patches wrong as a whole, .028 in parts of larger ones.
- A real magnetogram of 2 or 3 days before, turned to the day, has the right sign for .852 of the field it saw; the network .822 there from images alone, both together .866 (whole disk .816 to .846). Of 4 to 6 days before: .752.
- On the surest .7 of the field the network is right for .904, on the surest half .953.
- Images blurred by .7 pixels (2.4 arcsec each) score the same, by 1.2 pixels .010 less, by 2 pixels .056 less (one image, one network): sharper images alone promise little.

### Three additions tried: certainty, calcium, an older magnetogram (`full_disk_added.py`)

Rules written down before anything was taught or scored, choices made on the 12 stretches for choosing, then one score on the 24 test stretches. The numbers below are those of 90 fresh days
whose magnetograms were fetched for this and had never been looked at; with the 90 test days used before the picture is the same (`full_disk_added.csv`, `full_disk_added_older.csv`,
`full_disk_added_both.csv`, `full_disk_added_sure.csv`). Means over stretches, 95 % intervals from drawing stretches again.

| | field with the right plus or minus | overlap of regions |
|---|---|---|
| network in use so far (`full_disk_today.py`) | .846 [.821, .868] | .775 [.722, .819] |
| taught 2,000 steps further, nothing added (the control) | .850 | .780 |
| with calcium K and white light | .851, +.001 [-.001, +.002] | .816, +.035 [+.019, +.054] |
| the same, with a magnetogram 1 day old | .861 to .942 | .831 to .839 |
| 2 to 3 days old | .851 to .924, +.073 [+.062, +.085], better in 24 of 24 stretches | .831 to .838, +.007 [-.001, +.016] |
| 4 to 6 days old | .848 to .893, +.045 [+.036, +.054] | .814 to .812 |
| 7 to 10 days old | .857 to .864, +.007 [-.000, +.013] | .822 to .820 |

- **Certainty.** The network's own odds, capped at .975, are honest: places called 80 % sure or more hold .65 of the field and are right for .955 [.939, .968] of it; those called 90 % sure hold .55 and
  are right for .971. With a magnetogram 2 to 3 days old it is .80 of the field, right for .978, and the network is then a little too modest. `sun` writes the certainty of every place.
- **Calcium and white light** come from Kanzelhöhe itself, daily since the end of July 2010; no archive but this one is needed. They say nothing new about plus and minus, but where field is and how
  strong: correlation of the strength .883 to .907. Nearly all of it is calcium (40 days for choosing, one image, overlap without either .706, with white light .718, with calcium .823, with both .829;
  the first is low as this network counts on calcium). Bringing the changing contrast of the calcium camera to one scale changed nothing. Without a calcium image the network without it stands in.
- **An older magnetogram**, turned to the day, is a fourth kind of input; the map is then no longer made from images alone. By itself it is right for .946, .888, .831 and .848 at the four ages (with
  the network where it had not seen the Sun): a day later it needs no help, after 2 to 6 days the two together are clearly better than either, after a week most of what it saw has turned away.
  Where it did see the Sun, the two together are right for .92 after 4 to 6 days and .90 after 7 to 10, against .83 and .82 from images alone.
- Mitaka's archive, the one with H-alpha wings (+.013 on an older network), is switched off until 4 January 2027, so the wings were not tried here.

`python beyond_afm/solar_magnetograms/full_disk_added.py sun 20261219 20261216` draws the map of a day, here with SDO's magnetogram of three days before; without the second date, from images alone. Weights:
`data/full_disk_added_net` (plain, light, older, both; two of each).

What comes after this network, a second model that follows the Sun through a week of its maps, is in [`../solar_evolution/`](../solar_evolution/README.md). The network itself stays at one H-alpha image, optical light only.

### Neighbouring patches together (`full_disk_pairs.py`): the image shows which patches are alike, not which way round they are

Asked for on 25 December 2026: instead of plus or minus place by place, say for neighbouring places whether they have the SAME sign, then solve the whole Sun at once. The same network, from the same start and on the
same images (528 days), got a third answer: log odds that a place and 32 others round it, 10,000 to 49,000 km away, are alike. Rules were committed before any score. Pairs: patches of measured field less than 50,000 km
apart of which today's best map (`../solar_evolution`, a week of images) is less than 80 % sure; share of opposite pairs right when as many alike pairs are right as today (86 % below, 78 % above 20,000 km).

| | 127 days for choosing, 12 stretches | 258 test days, 24 stretches |
|---|---|---|
| opposite pairs right, today (one image) | .434 | .412 |
| with the pairs, one image | .716 (+.282 [+.247, +.315]) | .696 (+.284 [+.247, +.325]) |
| with the pairs, week averaged | .768 (+.334 [+.305, +.366]) | .742 (+.330 [+.262, +.378]) |
| from the distance alone | .201 | .205 |
| whole Sun solved, field right | .823 -> .830 (+.0065 [+.0029, +.0104]) | .861 -> .865 (+.0036 [+.0014, +.0060]) |

The test days had been used before for other questions, never for this one; the one setting for them (relations averaged over the week, gain 4, lean 0) was chosen and committed first.

Why so much better pairs move the map so little (`groups`): clear relations tie 64 % of the unsure field into groups. Inside a group 91 % would be right if its way round were known (today's map: 82 %), but only 72 % of the
groups are the right way round, so 68 % of that field is right today and hardly more afterwards. Putting one patch of an opposite pair right turns the other one wrong as often as not. In light alone plus and minus look the
same; only the sunspot cycle's rule tells them apart, and that rule is what fails for these groups. Knowing the way round of every group would be worth about 2.5 points of all field on the test days. Even so, relations that were always right,
on the same links, would lift 21 of the days for choosing from .863 to only .886 (patches as measured).

So: use the relations where only the dividing lines between plus and minus matter. For the sign they add a third of a point by themselves, and nearly a point once the past two months have put more groups the right
way round (`../solar_evolution/history.py`). More detail in the light (H-alpha wings, a whole line profile) would mostly sharpen
relations too, which are no longer what is missing; that is an expectation, not a test.

### The lines between plus and minus (`full_disk_lines.py`): 77 % found, 94 % of the strong ones

Filaments lie on the lines where the field changes from plus to minus, and many flares start there. Such a line does not depend on which side is plus, so here the pairs help. Rules were committed before any line was scored;
the setting was chosen on 127 days (12 stretches) and went to the 258 test days (24 stretches) once. Measured: SDO's field blurred by 7,000 km changes sign with more than 20 G on both sides (strong lines: 100 G). A line
counts as found, or as true, if the other one runs within 10,000 km.

| 258 test days | measured line found | drawn line true | F | strong lines found |
|---|---|---|---|---|
| today's map alone, its own best limit (45 G on both sides) | .730 | .738 | .732 | .946 |
| the same map, 30 G, and the pairs say at least .65 "opposite" across the line | .772 | .787 | **.778** (+.046 [+.035, +.056]) | .939 (-.006 [-.011, -.002]) |
| the lines of another day, by chance | | | .029 | |

(127 days for choosing: .700 -> .755, one image alone .630.) The pairs strike out lines that are not there, so weaker lines can be let in. A typical day: `lines.png` in the project folder.
Use: `full_disk_pairs.py maps` and `mean` for a day, then `line(sign times strength, 30) & (across(pairs) >= .65)`.

### Images beside the centre of the H-alpha line (`full_disk_wings.py`): 1.1 points more of plus and minus

From 2003 to 2005 Kanzelhoehe's camera also took images a little to both sides of the line, within seconds of one in its centre. Two sets of networks, three folds each so that every stretch is scored by one that never saw it,
same start, days, steps and seed; one sees the centre alone, the other all three. Rules committed before any was taught. 376 days, 206 of them scored, 27 stretches, against SOHO's magnetograms:

| | centre alone | with both sides | gain |
|---|---|---|---|
| field with the right plus or minus | .811 | .822 | +.011 [+.007, +.016], better in 24 of 27 |
| inside active regions | .872 | .880 | +.009 [+.004, +.014] |
| outside | .705 | .717 | +.012 [+.005, +.019] |
| where the centre alone is unsure | .615 | .645 | +.030 [+.020, +.041] |
| overlap of regions | .791 | .787 | -.004 [-.009, +.002] |

About what the same test gave on Tokyo's images and an older network (+.013). Whether three images in the centre would do some of the same (less noise) is not told apart. Kanzelhoehe's open archive has no such images for
today's days; Tokyo's archive has them (switched off until 4 January 2027).
