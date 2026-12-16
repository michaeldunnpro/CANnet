# U-Net spot segmentation in PyTorch

A PyTorch port of the numpy U-Net in [`unet/`](../unet/README.md). It uses the same architecture,
the same input normalisation (imported from `unet/data.py`) and the same outputs, plus options to
make it more sensitive to faint spots. It runs on CUDA, Apple Metal (MPS) or CPU.

All settings, including the device, are in **[`config.py`](config.py)**:

```python
DEVICE = "auto"   # "cuda", "cuda:1", "mps" (Apple Silicon) or "cpu"; auto picks CUDA > MPS > CPU
```

```bash
pip install -r requirements.txt   # plus torch: https://pytorch.org/get-started/locally/

# Data, as for the numpy version (D2 held out for validation)
python synthetic/sort_spots.py 1 2 3 4
python synthetic/make_synthetic.py --n 2000 --exclude D2 --out synthetic_output/train
python synthetic/make_synthetic.py --n 200 --include D2 --seed 1 --out synthetic_output/val

python unet_torch/train.py                      # settings from config.py
python unet_torch/train.py --device cuda --epochs 40 --batch 32
python unet_torch/predict.py 1 --bias 1.0       # bundled weights unless you trained your own
python unet_torch/predict.py 3 --bin 4          # 10 nm zooms
```

| File | Contents |
|---|---|
| `config.py` | device, paths, model size, training and sensitivity settings |
| `model.py` | `UNet`, layer for layer the same as `unet/model.py`; `load_numpy_weights` loads the numpy `.npz` |
| `losses.py` | BCE + Dice (as in numpy) and BCE + Tversky (favours recall) |
| `data.py` | shard loading, faint-spot oversampling weights, flips and noise augmentation, per-spot recall by depth |
| `train.py` | AdamW, warm-up and cosine schedule, mixed precision on CUDA, checkpointing, logs and curves |
| `predict.py` | inference on `.ibw` images with flip averaging and hysteresis thresholds, overlays and the half-max comparison |
| `weights/unet_spots_v2.pt`, `weights/unet_spots_v2_sensitive.pt` | trained weights, plain and sensitivity-tuned (see Results) |

### Current in each region

`predict.py` writes one row per predicted region to `spots.csv`, including a current read-off
(all in nA, from the raw current map, Trace and Retrace averaged):

| Column | Meaning |
|---|---|
| `mean_current_nA` | mean current over the region |
| `unc_repeat_nA` | standard error from the repeated scans that were averaged (Trace and Retrace of each frame: 4 per bias, 2 with `--per-frame`); catches drift between scans |
| `unc_noise_nA` | noise of a mean over this region's shape: the region is placed at 64 random spots on the half Trace − Retrace map and the spread of those means is taken; catches correlated noise and scan-line streaks |
| `unc_border_nA` | half the change in the mean when the border moves out or in by 1 px |
| `unc_total_nA` | the larger of the first two, added in quadrature to the border term |
| `std_in_region_nA` | pixel spread inside the region (how uneven the spot is, not an error) |
| `background_nA`, `contrast_nA`, `unc_contrast_nA` | mean in a ring 3–8 px outside the region (other spots excluded), the region minus that, and its uncertainty |
| `current_density_A_cm2`, `unc_density_A_cm2` | only with `--tip-radius-nm R`: mean current over the tip contact area πR² |

The absolute current can drift between frames at the same bias (up to ~0.4 nA at +1.5 V in D1),
which shows up in `unc_repeat_nA`; the contrast against the local background is much steadier.

The numpy weights load unchanged. `predict.py --weights unet/weights/unet_spots_v1.npz` reproduces
the numpy model's output: logits agree to 2e-6, and on D2 both give the same 63 spots and a median
IoU of 0.728. `train.py --init unet/weights/unet_spots_v1.npz` fine-tunes from them.

## Sensitivity to faint spots

The validation set reports **recall by spot depth**. Depth is in units of the background pixel
noise, and a spot counts as found when at least 30 % of its pixels are above the threshold. For the
numpy model, the misses are almost all faint spots: 37 % recall below 1.5x the noise, 60 to 67 %
between 1.5x and 4x, and 88 % or more above 4x.

Levers in `config.py`. `train.py --sensitive` switches on the first four together
(`config.SENSITIVE`):

| Lever | Setting | Effect |
|---|---|---|
| Recall-weighted loss | `LOSS = "bce_tversky"`, `TVERSKY_BETA = 0.7 > TVERSKY_ALPHA = 0.3` | A missed spot pixel costs more than a false one ([Tversky loss, Salehi et al. 2017](https://arxiv.org/abs/1706.05721)). |
| Faint-spot oversampling | `FAINT_OVERSAMPLE = 3` | Images that contain a spot shallower than `FAINT_DEPTH` (4 times the noise) are drawn 3 times as often. |
| Noise augmentation | `NOISE_AUG_PROB = 0.3`, `NOISE_AUG_MAX = 0.7` | Adds white and scan-line noise while keeping the labels, which makes every spot relatively fainter. |
| Checkpoint choice | `SELECT_BY = "faint_recall"`, `MAX_FALSE_REGIONS = 0.5` | Keeps the epoch with the best faint-spot recall among epochs with few false regions. |
| More faint training data | `make_synthetic.py --faint-fraction 0.4 --faint-max 4` | 40 % of spots get depths of 1 to 4 times the noise. Not used for the bundled weights. |
| Flip averaging at prediction | `TTA_FLIPS = True` (on by default) | Averages the four flips, which steadies faint, noisy probabilities. |
| Hysteresis threshold | `THRESHOLD = 0.5`, `THRESHOLD_LOW = 0.3` (default) | A spot needs a seed above 0.5 and then covers every connected pixel above 0.3. Lower both, for example `--threshold 0.4 --threshold-low 0.2`, for more recall. |

Each lever trades a little precision, meaning more false regions, for recall. `train.py` prints
both, so the trade-off stays visible.

Further ideas not implemented here:

- Feed Trace and Retrace as two input channels instead of their average. The network can then
  require agreement between them, which separates faint real spots from single-scan streaks.
- Add the bias as an input channel.
- Hard-example mining: regenerate or oversample the synthetic images whose spots the current model
  misses.

## Results

Both bundled models were trained for 20 epochs on CPU (about 15 min each) on the same 2000
synthetic images without D2. The plain model uses the defaults; the sensitive one uses
`--sensitive`. The numpy model from `unet/` is listed for comparison.

**Synthetic validation** (200 images built only from D2). Spot recall is shown by depth, in units of
the pixel noise. "False" is the number of predicted regions per image that overlap no spot.

| Model | Prediction | Recall | Depth < 4 | Depth < 1.5 | False / image | Pixel Dice |
|---|---|---|---|---|---|---|
| numpy v1 (8 epochs) | threshold 0.5 | 0.79 | 0.54 | 0.37 | 0.20 | 0.72 |
| numpy v1 | flips, 0.5 / 0.3 | 0.81 | 0.57 | 0.38 | 0.12 | 0.72 |
| torch plain | flips, 0.5 / 0.3 | 0.87 | 0.71 | 0.51 | 0.23 | 0.73 |
| torch plain | flips, 0.4 / 0.2 | 0.89 | 0.73 | 0.56 | 0.29 | 0.71 |
| torch sensitive | flips, 0.5 / 0.3 | 0.89 | 0.75 | 0.57 | 0.28 | 0.65 |
| torch sensitive | flips, 0.4 / 0.2 | 0.90 | 0.77 | 0.59 | 0.36 | 0.62 |

**Real data** (default prediction settings). This is the median IoU with the half-max region of the
sorter's good spots. No good spot was missed by any model.

| Model | D1 (41 spots) | D2, held out (46 spots) | Predicted regions in D2 |
|---|---|---|---|
| numpy v1 | 0.78 | 0.73 | 63 |
| torch plain | 0.87 | 0.85 | 63 |
| torch sensitive | 0.76 | 0.74 | 65 |

What this shows:

- Most of the gain for faint spots came from longer training: 20 epochs with batch 16, against
  8 epochs with batch 8. Recall below 4 times the noise rose from 0.54 to 0.71, and the borders
  also improved.
- The sensitivity levers add another 3 to 6 points of faint-spot recall, but they make every
  region larger. That lowers the Dice and the real-data IoU.
- The plain model is therefore the default, and `predict.py --sensitive` loads the sensitive
  one when finding faint spots matters more than exact borders.
- A practical combination: detect with `--sensitive` and take the borders from the plain model.

On the real sweeps, both models outline faint spots that the classical detector misses (for
example D2 at -0.7, -1.6 and +0.2 V). Neither finds anything between about -1.5 and -0.8 V, where
the spots may simply be below the noise in these scans.


## Architecture comparison

Other architectures, losses and inputs can be trained with the same script and scored on the same
metrics. The full write-up, with a literature survey, is the project doc "Faint-spot segmentation:
architecture study"; the raw numbers are in [`results/architecture_benchmark.csv`](results/architecture_benchmark.csv).

```bash
# data with the Trace - Retrace channel (images identical to before)
python synthetic/sort_spots.py 1 2 3 4
python synthetic/make_synthetic.py --n 2000 --exclude D2 --out synthetic_output/train2
python synthetic/make_synthetic.py --n 200 --include D2 --seed 1 --out synthetic_output/val2

python unet_torch/train.py --train synthetic_output/train2 --val synthetic_output/val2 \
    --arch attn --seed 1 --epochs 20 --out runs/attn_s1      # unet | attn | unetpp | resse | aspp
python unet_torch/train.py ... --two-channel                  # image + Trace - Retrace difference
python unet_torch/train.py ... --loss bce_dice_img            # see losses.LOSSES
python unet_torch/pretrain_n2n.py --out runs/n2n              # Noise2Noise on Trace/Retrace (D1, D3, D4)
python unet_torch/train.py ... --init-encoder runs/n2n/weights.pt

python unet_torch/benchmark.py runs/*/weights.pt --out runs/benchmark.csv
python unet_torch/benchmark.py a.pt+b.pt+c.pt                 # ensemble (averaged logits)
python unet_torch/benchmark.py --matched-filter               # classical reference
```

`benchmark.py` reports faint-spot recall at an equal false-alarm rate (0.25 and 0.1 false regions per
image), which separates real sensitivity from a threshold shift, plus border IoU on the synthetic
labels, the half-max IoU on real D1 and held-out D2, and hits on the two fixed D2 defect positions.

Results of 23 CPU runs (20 epochs unless noted, 3 seeds where a range is shown):

| Model | Faint recall @ 0.25 false/img | D2 half-max IoU |
|---|---|---|
| plain U-Net (baseline) | 0.69 (0.68-0.71) | 0.82 (0.80-0.83) |
| plain U-Net, 40 epochs | 0.69 | 0.92 |
| attention U-Net | 0.70 (0.68-0.72) | 0.84 (0.76-0.91) |
| Noise2Noise-pretrained U-Net | 0.69 (0.66-0.71) | 0.82 (0.77-0.87) |
| UNet++ / residual-SE / double width | 0.70 / 0.68 / 0.68 | 0.82 / 0.81 / 0.85 |
| ASPP bottleneck | 0.59 | 0.73 |
| Trace - Retrace second channel | 0.69 | 0.84 |
| focal + Dice / BCE + per-image Dice / BCE + focal Tversky | 0.70 / 0.71 / 0.68 | 0.86 / 0.84 / 0.77 |
| matched filter (classical) | 0.02 | - |

No variant beats the plain U-Net on faint recall by more than its own seed-to-seed spread. Longer
training is the one change that clearly improved borders. Recall-weighted losses and faint-heavy data
only move the operating point: the plain model with `--threshold 0.4 --threshold-low 0.2` reaches the
same faint recall as the `--sensitive` model with fewer false regions and tighter borders.

## Sweep input, self-training and broader backgrounds

Three follow-ups to the comparison above, scored with `benchmark.py --frames`, which adds hits on the
two D2 defects in all 82 single D2 frames (`D2f_hits`, out of 164) and regions away from them
(`D2f_off`). Raw numbers: [`results/followup_benchmark.csv`](results/followup_benchmark.csv).

```bash
# 1. sweep input: the frames at the neighbouring biases (-0.1, 0, +0.1 V) as 3 channels
python synthetic/make_synthetic.py --n 2000 --exclude D2 --sweep 3 --out synthetic_output/train_sweep
python synthetic/make_synthetic.py --n 200 --include D2 --seed 1 --sweep 3 --out synthetic_output/val_sweep
python unet_torch/train.py --sweep --train synthetic_output/train_sweep --val synthetic_output/val_sweep --out runs/sweep
python unet_torch/predict.py 2 --weights unet_torch/weights/unet_spots_sweep.pt   # bundled; neighbours found automatically

# 2. self-training: pseudo-label real D1/D3/D4 frames, keep spots that recur at neighbouring biases
python unet_torch/pseudo_label.py --teacher runs/epochs40/weights.pt+runs/epochs40_seed1/weights.pt
python unet_torch/train.py --train synthetic_output/train2 synthetic_output/pseudo --val synthetic_output/val2 --out runs/selftrain

# 3. broader backgrounds: per-frame D1 backgrounds plus lattice, rescaling, undulation, noise, steps, drift
python synthetic/sort_spots.py 1 --per-frame --out synthetic_output/library_pf
python synthetic/make_synthetic.py --n 2000 --exclude D2 --broad --extra-backgrounds synthetic_output/library_pf \
    --out synthetic_output/train_broad          # --broad-parts lattice,correlated,step for a subset

python unet_torch/benchmark.py runs/*/weights.pt --frames --val synthetic_output/val_sweep --out runs/bench_next.csv
```

Sweep input is the only one of the three that finds more of the real D2 defects, on both seeds; it
costs border accuracy and adds a few off-defect regions. Self-training and broader backgrounds gave
no gain beyond seed-to-seed spread. See the project doc for the table and the per-bias breakdown.
