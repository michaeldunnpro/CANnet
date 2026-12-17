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
python afm.py train --target halo                        # the halo model (see below)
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
  (`weights/unet_spots_sweep.npz` is the bundled model). No PyTorch needed. On datasets 1 and 2
  its probability maps differ from PyTorch's by at most 1.4e-6, and `spots.csv`,
  `background.csv` and `tracks.csv` are identical.
- `torch`: the PyTorch model from `.pt` weights, on CPU, CUDA or Apple Metal (`--device`).

`python unet/export_numpy.py <weights.pt> --check` converts trained weights to `.npz` (and
compares both outputs); `python afm.py train` does this after training, and the numpy backend also
converts a `.pt` you pass with `--weights` if PyTorch is installed.

The neighbouring frames are found in the dataset automatically. Output, in
`out/<dataset>/` (CSV files in `quant/`, figures in `images/`):

- `spots.csv`: one row per spot with `image`, `source`, `bias`, `track_id`, `x_nm`, `y_nm`, `area_nm2`,
  `eq_diam_nm` (diameter of the circle with the same area), `halo_eq_diam_nm` (the same for its
  halo, with the halo model), `mean_current_nA`, `unc_total_nA`, and the image's `background_nA`,
  `unc_total_background_nA`.
- `background.csv`: one row per image, also images without spots: the mean current outside all
  detected spots (each spot grown by `--bg-margin-px`, default 3) and all halo regions, its
  total uncertainty, the fraction of the image it covers, and `n_rejected` (spots dropped for
  lack of halo support).
- Uncertainties: each `unc_total` is two components added in quadrature,
  `sqrt(noise² + repeat²)`. *Noise* is pixel noise and scan-line streaks within the image,
  measured on the half Trace − Retrace map (spots: the region moved to 64 random places;
  background: each scan line one independent sample). *Repeat* is the frame-to-frame
  repeatability: the same mean taken in each of the frames at that bias (two runs), standard
  error `std / sqrt(n)`, i.e. half their difference for two frames. Repeat is 0 with
  `--per-frame`. Only the total is written.
- `tracks.csv`: one row per track (the same defect followed through the sweep): `source`,
  `track_id`, number of images it was detected in, bias range, median position and size.
- Tracking (`tracking.py`), per dataset. First a baseline: the images whose spots agree best
  with each other (spots agree when their circles of radius `eq_diam_nm / 2` overlap) fix the
  number of defects and where they are; the most typical of them is the starting point. Walking
  out from it in bias, each spot is paired with a defect (circles overlap, closest pairs win by
  Hungarian assignment); a left-over spot within 2 x (r_spot + r_defect) of a defect is a piece
  of it (a defect that comes out split, such as the ring at -2 V on a close-up) and gets its
  track id, so one defect can have several rows in an image. Other spots become a new defect only
  if they persist in a quarter of the images with spots; otherwise they get `track_id` 0 (not a
  defect). Datasets 3 and 4 give one track each (were 4 and 5), Datasets 1 and 2 two each (one
  stray spot at +0.7 V in D2 is now 0). `--track-mode sequential` gives the old step-by-step
  linker; `--track-gate-scale` (default 1: circles touch) and `--track-max-gap` as before.
  Re-track an existing file with `python unet/tracking.py out/Dataset_1/quant/spots.csv`
  (`--merge-scale`, `--new-min-frac`, `--mode`). Ids are per dataset.
- overlays per image and per dataset.

## Core and halo models

Two U-Nets of the same design run side by side on every image (since 2026-12-17, branch
`claude/core-halo`):

- the **core** model (`weights/unet_spots_sweep.*`): the half-max region of each spot, as before;
- the **halo** model (`weights/unet_halo_sweep.npz`, `train.py --target halo`): the wider region
  where a spot's current is still at least 10 % of its peak contrast (current less than 90 % of
  the way back to the background), from the `halos` labels of `make_synthetic.py --halo-level 0.1`.

`predict.py` combines them in two ways:

1. **False-spot rejection.** A core region is kept only if at least `--halo-support` (default 0.9;
   0.5 in the first version) of its pixels lie inside a halo region. Rejected regions are drawn orange in the overlays and
   counted per image in `background.csv` (`n_rejected`).
2. **Background current.** Every halo region is left out of `background_nA`, besides each spot
   grown by `--bg-margin-px`, so the spot tails no longer pull the background towards the spot
   current. `spots.csv` gains `halo_eq_diam_nm` (equivalent diameter of the halo around the spot).

`--no-halo` runs the core model alone (old output); `--halo-support 0` keeps every spot but still
leaves the halos out of the background; `--halo-weights` takes your own halo model.

The bundled halo model was trained on exactly the images of the bundled core model (the halo
labels do not change the images), 20 epochs one-cycle, seed 0, best validation Dice (epoch 11:
halo Dice 0.81). Brief first run, one seed; `python unet/halo_eval.py --halo <weights>` scores a
halo model with the core model (`out/train/halo/halo_eval_support.csv` on the training machine):

| | core alone | core + halo, support 0.9 (default) | support 0.5 |
|---|---|---|---|
| synthetic D2 validation: false regions per image | 0.30 | 0.073 | 0.12 |
| recall / faint recall (depth < 4) | 0.896 / 0.755 | 0.873 / 0.706 | 0.878 / 0.715 |
| faint recall at 0.25 / 0.1 false regions per image | 0.748 / never reached | 0.706 / 0.706 | 0.724 / 0.708 |
| spot-tail pixels (10–50 % of peak) counted as background | 72 % | 15 % | 15 % |
| 82 single D2 frames: defect hits of 164 / regions off the defects | 135 / 17 | 130 / 4 | 130 / 7 |
| same, core alone with the seed threshold raised to 0.8–0.95 | 132–134 / 10 | | |
| Dataset 1 / 2 per bias: hits of 82, off-defect regions | 61 / 0, 69 / 8 | 60 / 0, 68 / 1 | 61 / 0, 68 / 3 |

So on synthetic data the filter mostly moves the operating point (faint recall at 0.25 false per
image is within seed noise of the core alone), but it reaches false-alarm rates the core model
cannot reach at any threshold, and on the real D2 frames it removes confident false regions that
a higher threshold keeps. With support 0.9, `python afm.py run 2` drops 8 of 77 spots: all four
detections of the stray in the bright upper-right region (−2.0 to −1.8 V and +0.3 V; 0.5 kept
two), 2 tiny regions at +1.8/+2.0 V, a 34 nm blob at +0.1 V, and defect A at +0.1 V (contrast
nearly zero there); in Dataset 1 it drops one detection of defect A, at −0.6 V. Leaving the halos out raises the +V background current by a
median 12 pA (D1) / 4 pA (D2), up to 54 pA, against a background uncertainty of about 30 pA.
Median halo diameter on the real defects: A 24.7–26.2 nm, B 15.3–16.6 nm (cores 10 and 7 nm); the
real 10 % contour from the radial profile is 29–32 nm (A) and 18–19 nm (B), so the halo is
somewhat small for real tails (the real-spot templates are cut out too tightly, see
`synthetic/README.md`). A 25 % halo model was also tried: about the same rejection (D2 frames 132
hits, 6 off) with smaller halos (median 14 nm over both defects, against 17–18 nm).

## Files

| File | Contents |
|---|---|
| `config.py` | device, data folders, `SWEEP_K`, `FP_WEIGHT`, `FP_WINDOW`, training and prediction settings |
| `train.py` | training (always sweep input; `--fp-weight`, `--fp-window`, `--sweep-k`, `--seed`, ...) |
| `losses.py` | BCE + Dice, Tversky, and `false_spot_penalty` |
| `predict.py` | inference on real sweeps with neighbour lookup, core + halo models, overlays, `spots.csv` |
| `halo_eval.py` | scores a halo model together with the core model (synthetic validation, Dataset 1/2, D2 frames) |
| `data.py`, `model.py`, `archs.py` | shard loading, U-Net, save / load |
| `weights/unet_spots_sweep.pt` | trained 3-frame model (half width, 20 epochs one-cycle, no penalty, seed 0); `.npz` = numpy export |
| `weights/unet_halo_sweep.npz` | halo model (`--target halo`, 10 % level, same data and settings, epoch 11 of 20); numpy format, also loads with `--torch` |

## False-spot penalty

`--fp-weight W` adds `W x false_spot_penalty` to the loss. The image is cut into
`--fp-window` px tiles (16 by default, on the 128 px binned input). Pixels within 3 px of a true
spot are masked, and the highest probability left in each tile is averaged. A small, faint false
blob covers few pixels, so per-pixel BCE barely notices it; this term charges it as much as a large
one. On a trained model the term is about 0.02 against about 0.3 for BCE + Dice, so useful weights
are roughly 1–20.
