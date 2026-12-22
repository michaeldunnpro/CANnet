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
  spectro-polarimeter's maps of the same regions (`calibration.json`, applied when pairs are loaded).
- `extra_hours.py fetch | register`: training-only hours (`hours_extra.json`) whose target is an SP map: near-limb,
  plage and sunspot regions. Never used in a fold that holds out the same region.
- `nets.py --arm unet | hybrid`: a U-Net from the frames to |V|; `hybrid` also gets the painted spot map.
  A second output is asked for the relative polarity, with a loss that ignores a global sign flip.
- `evaluate.py bright | score`: the brightness-only baseline, and all scores (`scores_hour.csv`, `summary.csv`).
- `demo_figure.py`, `scores_figure.py`, `strength_figure.py`: the figures.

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

## More training regions (2026-12-22, `unet_more_s0`, the current version)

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

Side finding for `../solar_bright_points`: of the candidates that sit on |V| >= 1 % of intensity, the older
background-subtracted labels call 0 to 29 % "not magnetic", most near the limb and around sunspots (27 Jan 2007
0.29, 6 Dec 2006 0.19, 2 Mar 2007 0.16, 27 Feb 2007 0.12). Part of that may be scattered sunspot light, which is
why the background was subtracted.
