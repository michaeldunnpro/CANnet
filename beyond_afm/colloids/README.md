# Colloids in water: the spot pipeline vs trackpy (experimental, 2026-12-19)

Data: trackpy's `bulk_water` example, 300 brightfield frames (640 x 424 px, 24 fps) of 1 um
latex spheres diffusing in water, 2.85 px per um. Particles are dark dots about 3.8 px across
(FWHM), ~470 per frame by trackpy's own walkthrough settings, with out-of-focus blurs, a static
fibre and JPEG/MPEG block artefacts. No labels exist.

## What changed from the AFM pipeline

Nothing in `unet/` or `reject/`: only the input data.

- **Grid:** frames are inverted (particles bright) and upsampled 2x, so a particle covers about
  as many U-Net pixels as an AFM spot.
- **Three frames:** the U-Net's three input channels are frames t-1, t, t+1 instead of three
  neighbouring biases.
- **Synthetic data** (`make_synthetic.py`): Gaussian particles with the size and brightness
  trackpy measures on the real frames, Brownian steps between frames, the video's own smoothed
  median as illumination, unlabelled distractors (out-of-focus blurs, sometimes ringed; static
  streaks like the fibre) and a JPEG round trip. Labels are half-max regions, as for AFM spots.
  Its high-pass noise (0.39 grey levels) matches the real video's (0.37).
- **Training:** `unet/train.py` defaults (width 8, 486k params, 20 epochs one-cycle, ~9 min on 4
  CPU threads) on 2,000 synthetic images; the classifier (`reject/cascade.py`, CNN width 8) on
  candidates from 3,000 more (validation AUC 0.93; it was 0.985 for AFM).

## Results

**Synthetic tiles with known positions** (`synth_eval.py`, 300 unseen tiles, 1,332 particles).
At 0.25 false detections per 64 x 64 tile:

| | recall | faint (4-8 x noise) | bright (16+) | position error |
|---|---|---|---|---|
| U-Net + classifier | **0.81** | **0.76** | 0.97 | 0.46 px |
| U-Net alone | 0.80 | 0.73 | 0.96 | 0.46 px |
| trackpy, diameter 5 (best) | 0.38 | 0.06 | 0.97 | 0.32 px |
| trackpy, diameter 7 | 0.31 | 0.04 | 0.91 | 0.22 px |
| trackpy, diameter 11 (walkthrough) | 0.18 | 0.01 | 0.65 | 0.27 px |

![synthetic](figs/fig1_synthetic_recall.png)

Caveat: these tiles come from the same generator the U-Net learned from, so the gap is an upper
bound. trackpy ranks by integrated brightness, so the wide, faint out-of-focus blurs (which we
call "not a particle") rank above faint in-focus particles; that is most of its loss.

**Real video** (`run_video.py`; each method at its 0.25-false-per-tile cut from above, plus
trackpy's walkthrough settings). Tracks: `trackpy.link`, search 5 px, memory 3, then
tracks of at least 25 frames, drift removed, D from a line fit to the MSD up to 1 s:

| | detections / frame | tracks >= 25 frames | D (um^2/s) |
|---|---|---|---|
| U-Net + classifier | 645 | **1,471** | 0.434 |
| U-Net alone | 597 | 1,399 | 0.435 |
| trackpy walkthrough (d 11, minmass 20) | 484 | 1,208 | 0.425 |
| trackpy d 5 (minmass 10) | 516 | 1,046 | 0.448 |
| trackpy d 7 (minmass 33) | 501 | 1,054 | 0.439 |

Stokes-Einstein for 1 um spheres in water at 20-25 C: 0.43-0.49 um^2/s.

![video](figs/fig2_video_tracking.png)
![frame 100](figs/fig3_frame100_overlay.png)

- Every method gets the physics right, so the extra U-Net detections are mostly particles that
  move like the rest (static false spots would pull D down).
- The U-Net gives 22 % more long tracks than the walkthrough, but also more short fragments
  (6,128 tracks of any length vs 4,896). trackpy at d 5-7 makes fewer, longer tracks.
- 73 % of the walkthrough's particles are among the U-Net's detections; 55 % the other way round.
  The U-Net's extras are faint and slightly defocused particles (frame 100 overlay).
- The classifier adds little here (0.81 vs 0.80 recall). It mattered for AFM because AFM false
  marks were bright background features; here the hard cases are faint particles.
- Localisation is the U-Net's weak point: region centroids are 0.46 px off vs 0.2-0.3 px for
  trackpy's sub-pixel centroid. Refining U-Net positions with trackpy (`trackpy.refine_com`)
  would combine the two.

## Run

    pip install trackpy torch scikit-image pandas matplotlib
    python beyond_afm/colloids/fetch_data.py                       # 300 PNGs -> beyond_afm/data/ (git-ignored)
    S=out/beyond_afm/colloids/synthetic; M=beyond_afm/colloids/make_synthetic.py
    python $M --n 2000 --seed 0 --out $S/train --preview
    python $M --n 200  --seed 1 --out $S/val
    python $M --n 3000 --seed 2 --out $S/clf_train
    python $M --n 300  --seed 3 --out $S/clf_val
    python unet/train.py --train $S/train --val $S/val --out out/beyond_afm/colloids/unet_s0 --device cpu
    W=out/beyond_afm/colloids/unet_s0/weights.pt; C=out/beyond_afm/colloids/clf
    python reject/cascade.py build --core $W --shards $S/clf_train --seed-thr 0.3 --out $C/cand_03.npz
    python reject/cascade.py build --core $W --shards $S/clf_train --seed-thr 0.2 --out $C/cand_02.npz
    python reject/cascade.py build --core $W --shards $S/clf_val   --seed-thr 0.3 --out $C/cand_val.npz
    python reject/cascade.py train --train $C/cand_03.npz $C/cand_02.npz --val $C/cand_val.npz --out $C/clf_cnn8.pt
    python beyond_afm/colloids/synth_eval.py --core $W --clf $C/clf_cnn8.pt
    python beyond_afm/colloids/run_video.py  --core $W --clf $C/clf_cnn8.pt    # ~15 min on 4 CPU threads
    python beyond_afm/colloids/figures.py

All from the repo root. One seed only.
