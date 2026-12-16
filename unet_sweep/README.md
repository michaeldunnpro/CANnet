# Neighbouring-bias ("sweep") U-Net

A U-Net that sees each image together with the frames at the neighbouring biases of the same
sweep: bias − 0.1 V, bias and bias + 0.1 V as three input channels. The defects do not move
between biases, so the neighbours add evidence at faint biases. On held-out D2 it finds the two
defects in 126–129 of 164 single frames, against 115–118 for the single-frame model, at the cost
of looser borders and a few more stray regions (see the "Follow-up" section of the architecture
study doc).

This is the repository's U-Net: training, prediction and the trained weights all live in this
folder. It uses `synthetic/` to make the training data and `blob_fit.py` / `synthetic/common.py`
to read the `.ibw` files. (The earlier numpy U-Net and the single-frame PyTorch U-Net were removed;
they are in the git history before this change.)

## Train

```bash
./train_sweep.sh                                   # packages, data (once) and training
FP_WEIGHT=10 SEED=1 ./train_sweep.sh               # with the false-spot penalty, another seed
EPOCHS=40 DEVICE=mps ./train_sweep.sh --batch 32   # extra flags go to unet_sweep/train.py
```

`train_sweep.sh` (repo root) installs missing packages, runs `synthetic/sort_spots.py` and
`synthetic/make_synthetic.py --sweep 3` once (D2 held out for validation), then trains into
`unet_output/sweep_k3_fp<weight>_s<seed>/`. Settings it reads from the environment: `EPOCHS`,
`SEED`, `FP_WEIGHT`, `DEVICE`, `N_TRAIN`, `N_VAL`, `SWEEP_K`, `OUT`, `FORCE_DATA=1`, `PYTHON`.

Check that it is the sweep model: training prints `unet: 1,942,577 parameters, 3 input channel(s)`
(the single-frame model has 1), and `--sweep` data is required, so it cannot fall back silently.

## Predict

```bash
python unet_sweep/predict.py 2                                   # bundled weights
python unet_sweep/predict.py 2 --weights unet_output/sweep_k3_fp0_s0/weights.pt --per-frame
```

The neighbouring frames are found in the dataset automatically. Output, in
`unet_output/sweep_predictions/`:

- `spots.csv`: one row per spot with `image`, `source`, `bias`, `track_id`, `x_nm`, `y_nm`, `area_nm2`,
  `eq_diam_nm` (diameter of the circle with the same area), `mean_current_nA`, `unc_total_nA`,
  and the image's `background_nA`, `unc_total_background_nA`.
- `background.csv`: one row per image, also images without spots: the mean current outside all
  detected spots (each spot grown by `--bg-margin-px`, default 3, to leave out its tails), its
  total uncertainty, and the fraction of the image it covers.
- Uncertainties: each `unc_total` is two components added in quadrature,
  `sqrt(noise² + repeat²)`. *Noise* is pixel noise and scan-line streaks within the image,
  measured on the half Trace − Retrace map (spots: the region moved to 64 random places;
  background: each scan line one independent sample). *Repeat* is the frame-to-frame
  repeatability: the same mean taken in each of the frames at that bias (two runs), standard
  error `std / sqrt(n)`, i.e. half their difference for two frames. Repeat is 0 with
  `--per-frame`. Only the total is written.
- `tracks.csv`: one row per track (the same defect followed through the sweep): `source`,
  `track_id`, number of images it was detected in, bias range, median position and size.
- Tracking (`tracking.py`): images are taken in bias order; a spot joins a track if its circle
  (radius `eq_diam_nm / 2`) overlaps the circle of the track's last detection, and among those
  pairs the closest win (Hungarian assignment). Tracks stay open through biases where the spot
  was not detected (near 0 V). Options `--track-gate-scale` (default 1: circles touch) and
  `--track-max-gap` (default: no limit). Re-track an existing file with
  `python unet_sweep/tracking.py unet_output/sweep_predictions/spots.csv`. Ids are per dataset.
- overlays per image and per dataset.

## Files

| File | Contents |
|---|---|
| `config.py` | device, data folders, `SWEEP_K`, `FP_WEIGHT`, `FP_WINDOW`, training and prediction settings |
| `train.py` | training (always sweep input; `--fp-weight`, `--fp-window`, `--sweep-k`, `--seed`, ...) |
| `losses.py` | BCE + Dice, Tversky, and `false_spot_penalty` |
| `predict.py` | inference on real sweeps with neighbour lookup, overlays, `spots.csv` |
| `data.py`, `model.py`, `archs.py` | shard loading, U-Net, save / load |
| `weights/unet_spots_sweep.pt` | trained 3-frame model (20 epochs, no penalty) |

## False-spot penalty

`--fp-weight W` adds `W x false_spot_penalty` to the loss. The image is cut into
`--fp-window` px tiles (16 by default, on the 128 px binned input). Pixels within 3 px of a true
spot are masked, and the highest probability left in each tile is averaged. A small, faint false
blob covers few pixels, so per-pixel BCE barely notices it; this term charges it as much as a large
one. On a trained model the term is about 0.02 against about 0.3 for BCE + Dice, so useful weights
are roughly 1–20.
