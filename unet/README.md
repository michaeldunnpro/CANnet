# Neighbouring-bias ("sweep") U-Net

A U-Net that sees each image together with the frames at the neighbouring biases of the same
sweep: bias − 0.1 V, bias and bias + 0.1 V as three input channels. The defects do not move
between biases, so the neighbours add evidence at faint biases. On held-out D2 the bundled model
finds the two defects in 135 of 164 single frames, against 115–118 for the single-frame model.

Since 2026-12-17 the network is half as wide as before (channels 8-16-32-64-128, 486,553
parameters instead of 1,942,577) and trains with a one-cycle learning rate (peak 6e-3, no
false-spot penalty). In the compact U-Net study (3 seeds per setting, 1 CPU thread) this trained
in 16 min instead of 39.5 min with the same accuracy within seed noise: faint-spot recall at 0.25
false spots per image 0.762 vs 0.768, D2 single-frame hits 134 vs 131 of 164, D2 border IoU 0.85
vs 0.88. The bundled weights are seed 0 of that setting, trained with the study's trainer
(`unet_lite/train.py`, branch `claude/unet-lite`: same data, loss and schedule as `train.py` here). Against the previous bundled weights on
`python afm.py run`: both defects tracked at 31/30 (was 29/29) of 41 biases in D1 and 35/35 (was 33/32)
in D2; median IoU with the half-max spots 0.851 / 0.855 (was 0.786 / 0.782). The old model:
`--base 16 --sched cosine --lr 2e-3`.

This is the repository's U-Net: training, prediction and the trained weights all live in this
folder. It uses `synthetic/` to make the training data and `gaussian/gaussian_fit.py` /
`synthetic/common.py` to read the `.ibw` files. (The earlier numpy U-Net and the single-frame PyTorch U-Net were removed;
they are in the git history before this change.)

## Train

```bash
python afm.py train                                      # packages, data (once) and training
python afm.py train --fp-weight 10 --seed 1              # with the false-spot penalty, another seed
python afm.py train --epochs 40 --device mps --batch 32  # other flags go to unet/train.py
python afm.py train --base 16 --sched cosine --lr 2e-3   # the earlier, full-width model
```

`python afm.py train` (repo root) installs missing packages, runs `synthetic/sort_spots.py` and
`synthetic/make_synthetic.py --sweep 3` once into `out/train/synthetic/` (D2 held out for
validation), then trains into `out/train/unet_k3_fp<weight>_s<seed>/`. Settings, as flags or
environment variables: `--epochs`/`EPOCHS`, `--seed`/`SEED`, `--fp-weight`/`FP_WEIGHT`, `--device`/`DEVICE`, `--n-train`/`N_TRAIN`, `--n-val`/`N_VAL`, `--sweep-k`/`SWEEP_K`, `--force-data`/`FORCE_DATA=1`,
`PYTHON`.

Check that it is the sweep model: training prints `unet: 486,553 parameters, 3 input channel(s)`
(the single-frame model has 1), and `--sweep` data is required, so it cannot fall back silently.
`config.py` holds the defaults: `BASE_CHANNELS = 8`, `LR = 6e-3`, `LR_SCHEDULE = "onecycle"`
(30 % linear warm-up, then cosine down to 1/1000 of the peak), 20 epochs, batch 16.

## Predict

```bash
python afm.py run "Dataset 2"                                   # bundled weights, numpy
python afm.py run 2 --per-frame --weights out/train/unet_k3_fp0_s0/weights.npz
python afm.py run 2 --torch --device mps                        # PyTorch on Apple Metal
python unet/predict.py 2                                   # the same as python afm.py run 2
```

Prediction backends (`--backend`, default `numpy`):

- `numpy`: `numpy_unet.py` runs the forward pass with numpy alone, from `.npz` weights
  (`weights/unet_spots_sweep.npz` is the bundled model). No PyTorch needed. On Datasets 1 and 2
  its probability maps differ from PyTorch's by at most 1.4e-6, and `spots.csv`,
  `background.csv` and `tracks.csv` are identical.
- `torch`: the PyTorch model from `.pt` weights, on CPU, CUDA or Apple Metal (`--device`).

`python unet/export_numpy.py <weights.pt> --check` converts trained weights to `.npz` (and
compares both outputs); `python afm.py train` does this after training, and the numpy backend also
converts a `.pt` you pass with `--weights` if PyTorch is installed.

The neighbouring frames are found in the dataset automatically. Output, in
`out/<dataset>/` (CSV files in `quant/`, figures in `images/`):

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
  `python unet/tracking.py out/Dataset_1/quant/spots.csv`. Ids are per dataset.
- overlays per image and per dataset.

## Files

| File | Contents |
|---|---|
| `config.py` | device, data folders, `SWEEP_K`, `FP_WEIGHT`, `FP_WINDOW`, training and prediction settings |
| `train.py` | training (always sweep input; `--fp-weight`, `--fp-window`, `--sweep-k`, `--seed`, ...) |
| `losses.py` | BCE + Dice, Tversky, and `false_spot_penalty` |
| `predict.py` | inference on real sweeps with neighbour lookup, overlays, `spots.csv` |
| `data.py`, `model.py`, `archs.py` | shard loading, U-Net, save / load |
| `weights/unet_spots_sweep.pt` | trained 3-frame model (half width, 20 epochs one-cycle, no penalty, seed 0); `.npz` = numpy export |

## False-spot penalty

`--fp-weight W` adds `W x false_spot_penalty` to the loss. The image is cut into
`--fp-window` px tiles (16 by default, on the 128 px binned input). Pixels within 3 px of a true
spot are masked, and the highest probability left in each tile is averaged. A small, faint false
blob covers few pixels, so per-pixel BCE barely notices it; this term charges it as much as a large
one. On a trained model the term is about 0.02 against about 0.3 for BCE + Dice, so useful weights
are roughly 1–20.
