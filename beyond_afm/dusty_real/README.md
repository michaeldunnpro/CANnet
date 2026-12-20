# Real dusty plasma: four-camera stereo images, scored by stereo confirmation

Everything earlier in `beyond_afm/` on dusty plasma was synthetic. These are real images:
the Greifswald group's (Melzer, Knapek, Maier, Mohr, Schütt) four-camera stereoscopic recordings
of a 3D dust cloud under weightlessness on DLR parabolic flights, published on Zenodo under CC BY 4.0:

| set | Zenodo | flight | paper |
| --- | --- | --- | --- |
| `may2023` | [15294730](https://zenodo.org/records/15294730) | May 2023, day 1, parabola 25 | Melzer et al., Phys. Rev. E 111, 045214 (2025) |
| `sep2024` | [15672864](https://zenodo.org/records/15672864) | September 2024, day 2, parabola 25 | (data paper only) |

Each set: 51 frames at 200 fps from 4 synchronised cameras (2056 x 1000 px of data, 2 x 2 binned),
plus each camera's pinhole calibration (focal lengths, principal point, radial and tangential
distortion, rotation and translation).

    python beyond_afm/dusty_real/fetch_data.py                                  # 314 MB into beyond_afm/data/dusty_real/
    python beyond_afm/dusty_real/stereo.py selfcal --set may2023                # self-calibration (frame 0)
    python beyond_afm/dusty_real/real_eval.py dets --set may2023 --frames 10 25 40   # every detector, camera 1
    python beyond_afm/dusty_real/real_eval.py stereo_cands --set may2023 --frames 3 17 32 47
    python beyond_afm/dusty_real/real_eval.py stereo_train --name cnn8init --init reg8ctx --lr 1e-3
    python beyond_afm/dusty_real/real_eval.py stereo_eval
    python beyond_afm/dusty_real/real_eval.py score --set may2023 --cols right

## The check: does another camera see the same particle?

No particle is labelled, but a real particle seen by camera 1 at (u, v) lies on that pixel's line
of sight, and at one depth along it cameras 2, 3 and 4 must each see a particle where the point
projects. Noise, hot pixels and ghosts have no such partners. A camera-1 detection is
**stereo-confirmed** if, at one depth inside the cloud, all three other cameras have a candidate
(scale-normalised LoG maximum above 3 x noise, sub-pixel) within 1 px. Chance level = the same test
for the detections moved by (17, 23) px: 4%.

The ground calibration is off by about 2 px in flight, with smooth trends across the image. As in
volume self-calibration for tomographic PIV (Wieneke 2008), `stereo.py selfcal` fits an affine
correction of each other camera's image on bright particles that three views confirm, tightening the
tolerance 2.5 -> 1.5 -> 1.0 px on frame 0. After it, 1,529 of the 2,000 brightest camera-1 marks are
confirmed within 1 px (median residuals 0.5-0.9 px), and the cloud sits at camera-1 depth 321.5-325 mm.
The September 2024 calibration did not converge this way (its file also has a lost decimal point in
camera 4's focal length, fixed in `calib`), so only `may2023` is scored.

## Result (frames 4910, 4925, 4940; camera 1's right half, columns >= 1032)

About 5,720 stereo-confirmed reference particles per half frame (camera-1 candidates that all four
views confirm). Per detector, its strongest k marks per half frame (mean of the 3 frames):

| detector | confirmed @2000 | @4000 | @6000 | @8000 | recall of reference @6000 |
| --- | --- | --- | --- | --- | --- |
| LoG + CNN, stereo-taught (from the synthetic decider) | 0.961 | 0.933 | 0.848 | 0.660 | 0.893 |
| LoG + CNN, stereo-taught (from scratch) | 0.954 | 0.925 | 0.847 | 0.659 | 0.892 |
| LoG, sigma 0.8 x 1.2 px (classical) | 0.965 | 0.935 | 0.846 | 0.658 | 0.887 |
| trackpy, diameter 5, ranked by mass | 0.962 | 0.930 | 0.839 | - | 0.888 |
| LoG + CNN reg8ctx (synthetic-trained, archstudy) | 0.963 | 0.930 | 0.799 | 0.643 | 0.842 |
| heatmap U-Net heat8 (synthetic-trained) | 0.956 | 0.803 | 0.555 | 0.426 | 0.573 |
| heatmap marks + CNN heatreg8ctx (synthetic-trained, offset, merged 3 px) | 0.791 | 0.643 | 0.507 | 0.426 | - |
| U-Net + classifier (prototype, synthetic) | only ~1,900 marks; 0.974 at 1000 | | | | |

- Every detector's top 2,000 marks are 95-97% confirmed; the ranking below that separates them.
- The synthetic-trained nets trail plain LoG: their generator is a 2D laser-sheet layer whose dim,
  out-of-layer particles are *not* spots, while these cameras see a 3D cloud where dim particles are
  real. The prototype U-Net learned exactly that rule and keeps only ~1,900 bright particles per half.
- The stereo-taught decider (`stereo_train`: SpotClassifier w8 on 5-channel crops, labels 1 = three
  other views confirm, 0 = at most one does, two left out; learns on columns < 1028 of frames 4903,
  4917, 4932, 4947 only) climbs back to LoG's level, not above it: its held-out AUC is 0.985 against
  0.977 for the LoG response alone. The stereo label is mostly "bright enough to be seen four times",
  which a LoG response already measures.

Caveats: the reference set is built from LoG candidates (recall favours LoG-like marks; the
confirmed share does not); one flight, one camera as the test view; adjacent frames see the same
particles, so the split is spatial (left/right half), not by flight.
