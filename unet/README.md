# U-Nets: training, prediction and tracking

Two U-Nets of the same design run on every image. Each sees the image together with the frames
at the neighbouring biases of the same sweep (bias − 0.1 V, bias, bias + 0.1 V). The defects
do not move between biases, so the neighbours add evidence where a spot is faint.

- The **core** model (`weights/unet_spots_sweep.*`) segments each spot's half-max region.
- The **halo** model (`weights/unet_halo_sweep.npz`) segments the wider region where the spot's
  profile is still at least 10 % of its peak.

Both are trained only on synthetic data (see [synthetic/README.md](../synthetic/README.md)) and
run in numpy at prediction time, so PyTorch is needed only for training.

## Architecture (`model.py`, mirrored in `numpy_unet.py`)

```mermaid
flowchart LR
    X["input 3×128×128<br/>frames at V−0.1, V, V+0.1"] --> E0
    subgraph enc [encoder: conv block, then 2×2 max-pool]
        direction TB
        E0["8×128×128"] --> E1["16×64×64"] --> E2["32×32×32"] --> E3["64×16×16"]
    end
    E3 --> B["bottleneck<br/>128×8×8"] --> D3
    subgraph dec [decoder: 2×2 up-conv, concat skip, conv block]
        direction BT
        D3["64×16×16"] --> D2["32×32×32"] --> D1["16×64×64"] --> D0["8×128×128"]
    end
    D0 --> H["1×1 conv<br/>logits 1×128×128"]
    E0 -. skip .-> D0
    E1 -. skip .-> D1
    E2 -. skip .-> D2
    E3 -. skip .-> D3
```

- **Conv block:** two rounds of 3×3 conv (no bias) → GroupNorm(8) → LeakyReLU(0.01).
- **Down and up:** 2×2 max-pool down; 2×2 stride-2 transposed conv up; skips are concatenated.
- **Size:** widths 8-16-32-64-128 (`BASE_CHANNELS = 8`, `DEPTH = 4` in `config.py`), 486,553
  parameters.
- **Input:** a 256 px scan is 2×2-binned to 128 px (`BIN = 2`). Each frame has its median
  subtracted and is divided by its pixel noise.
- **Core vs halo:** identical networks. Only the training labels and the use of their output
  differ.

## Train

```bash
python afm.py train                                      # synthetic data (once), then training
python afm.py train --target halo                        # the halo model
python afm.py train --epochs 40 --seed 1 --device mps    # other flags go to unet/train.py
python unet/train.py --train <dir> --val <dir>           # data already made
```

`python afm.py train` installs missing packages, builds the synthetic data in
`out/train/synthetic/` and trains into `out/train/unet_k3_fp0_s<seed>/` (`unet_halo_...` for the
halo model). It then exports the weights to numpy with `export_numpy.py --check`. Settings, as
flags or environment variables:

- `--epochs`/`EPOCHS`, `--seed`/`SEED`, `--device`/`DEVICE`
- `--n-train`/`N_TRAIN`, `--n-val`/`N_VAL`, `--sweep-k`/`SWEEP_K`
- `--target`/`TARGET`, `--force-data`/`FORCE_DATA=1` (rebuild the synthetic data)

Defaults live in `config.py`:

- 20 epochs × 125 steps, batch 16.
- Loss: BCE (spot pixels weighted 2) + soft Dice.
- Optimiser: AdamW with a one-cycle learning rate (30 % warm-up to 6e-3, then cosine down to
  1/1000).
- `weights.pt` is the epoch with the best validation Dice among epochs with ≤ 0.5 false
  regions per validation image.

Training prints `unet: 486,553 parameters, 3 input channel(s)`. It needs `--sweep` data, so it
cannot silently fall back to single frames.

## Predict

```bash
python afm.py run "Dataset 2"                                    # bundled weights, numpy
python afm.py run 2 --per-frame --weights out/train/unet_k3_fp0_s0/weights.npz
python afm.py run 2 --torch --device mps                         # PyTorch, e.g. on Apple Metal
python afm.py run 2 --no-halo                                    # core model alone
python afm.py run 2 --joint                                      # also keep faint spots backed up by neighbouring biases
```

`afm.py run` calls `predict.py`. For each bias it:

1. Averages Trace, Retrace and both frames, then line-flattens the result (`--per-frame` keeps
   the frames separate).
2. Stacks the image with its neighbouring biases, bins it and normalises it. It averages the
   prediction over 4 flips, then upsamples it ×2.
3. Takes spots from the core probability by hysteresis: a seed pixel ≥ 0.5, grown over pixels
   ≥ 0.3, at least 20 px.
4. Keeps a spot only if at least 90 % of it lies inside a halo region (`--halo-support`). Rejected
   spots are drawn orange.
5. Measures each spot's size, position and mean current.
6. Measures the background current outside every spot (grown by `--bg-margin-px`, default 3) and
   every halo.
7. Tracks the spots across biases (below).

**Uncertainties.** `unc_total = sqrt(noise² + repeat²)`, made of two parts:

- *Noise:* pixel noise and line streaks, measured on half the Trace − Retrace map.
- *Repeat:* the standard error of the same mean over the frames at that bias. It is 0 with
  `--per-frame`.

**`--joint` (off by default, on trial).** After the steps above, `joint.py` looks at the whole sweep
once more. A faint mark counts as a spot if the marks at the same place 0.1 and 0.2 V away back it
up, to a joint probability of 99 %. The method is a small Monte Carlo with a fixed seed.

- It only adds spots, before the background is measured. The other spots stay as they are. Added
  spots have `joint` = 1 in `spots.csv`.
- It adds little, because the U-Net already finds nearly everything. With the settings learned on the
  other dataset it added 2 spots to Dataset 2 and none to Dataset 1. With `--per-frame` it added 6
  and none. All 8 sit within 6 nm of a defect.
- The added spots sit where the defect hardly differs from the background. Use them to say
  that a defect is there and to keep its track whole. Do not read a size from them.
- It was learned on two defects per dataset, at 0.34 nm per pixel. It leaves itself out, and says so,
  for other pixel sizes (Datasets 3 and 4) and for sweeps of fewer than three biases.
- `beyond_afm/crossover/program.py` learns and tests the settings.

**Backends.** `--backend numpy` (default) runs `numpy_unet.py` on `.npz` weights.
`--torch` uses PyTorch on CPU, CUDA or Metal. The two differ by ≤ 1.4e-6 in probability and give
identical CSVs. `export_numpy.py <weights.pt> --check` converts a `.pt` file to `.npz`. The numpy
backend also does this itself when PyTorch is installed.

Outputs (`spots.csv`, `background.csv`, `tracks.csv`, figures) are described in
[out/README.md](../out/README.md).

### What the halo model adds

`halo_eval.py` scores a halo model together with the core model. The bundled pair gives:

| | core alone | core + halo (support 0.9) |
|---|---|---|
| synthetic validation: false regions per image | 0.30 | 0.073 |
| 82 single D2 frames: defect hits of 164 / regions off the defects | 135 / 17 | 130 / 4 |
| spot-tail pixels (10–50 % of peak) counted as background | 72 % | 15 % |

The core alone cannot reach that false-alarm rate at any threshold. Halos are somewhat small for
real tails: 25–26 nm for defect A, where the real 10 % contour is 29–32 nm.

### Joint core + halo net (experimental)

`python afm.py train --target both` trains one U-Net with two output channels (0 core, 1 halo; the
BCE + Dice loss per channel, summed). `afm.py run --weights <joint>.npz` uses both channels, and
`halo_eval.py --joint <joint>.pt` scores it. Same data, 3 seeds, 20 epochs, last epoch
(2026-12-18): its core output matches the separate core model (faint recall at 0.25 false/img 0.79
vs 0.80) and its halo output keeps tails out of the background as well (8 % vs 8 %), but its halo
never rejects a false spot (0 of ~560 core regions lack halo support, vs ~7 % for a separate halo
net): false regions per image 0.41 (joint) vs 0.24 (separate pair). The shared features make the
halo agree with the core, so the separate halo net stays the default.

## Tracking (`tracking.py`)

`predict.py` gives every spot a `track_id`, so that one defect can be followed through the sweep.
Each dataset is tracked on its own, and each spot is treated as a circle with the spot's area.

1. **Baseline.** Two images agree on a spot when their circles overlap. Spots are paired one to
   one by Hungarian assignment. The image that agrees best with all the others, together with
   the images that agree with it fully, fixes the number of defects and their median position
   and size. Images with split or false spots agree poorly and drop out by themselves.
2. **Walk out in bias.** Starting at that image, each image's spots are paired with the defects.
   A defect follows its spot (slow drift) only when that spot is alone, of similar size and close
   by. A left-over spot within 2 × (r_spot + r_defect) of a defect is a *piece* of it and gets
   its id, so one defect can have several rows in one image.
3. **Everything else** becomes a new defect only if it is seen in at least a quarter of the
   images with spots. Otherwise it gets `track_id` 0 (not a defect).

Datasets 1 and 2 give two defects each, and Datasets 3 and 4 give one. Options:

- `--track-mode sequential` uses the older step-by-step linker.
- `--track-gate-scale` and `--track-max-gap` tune the matching.
- `python unet/tracking.py out/Dataset_1/quant/spots.csv` re-tracks an existing file, with
  `--merge-scale`, `--new-min-frac` and `--mode`.

Tracking across frames of a whole session, with a drift model, is in
[defect_map/README.md](../defect_map/README.md).

## Files

| File | Contents |
|---|---|
| `config.py` | device, data folders, model, training and prediction defaults |
| `model.py` | the U-Net, build / save / load |
| `numpy_unet.py` | the same forward pass in numpy, for `.npz` weights |
| `data.py` | shard loading, binning, normalisation, flips |
| `losses.py` | BCE + Dice and Tversky losses |
| `train.py` | training (`--target core\|halo`, `--epochs`, `--seed`, ...) |
| `export_numpy.py` | `.pt` → `.npz`, with `--check` |
| `predict.py` | prediction on real sweeps: both models, currents, overlays, CSVs |
| `tracking.py` | track ids across biases; also re-tracks a `spots.csv` |
| `halo_eval.py` | scores a halo model together with the core model |
| `weights/unet_spots_sweep.{pt,npz}` | bundled core model (20 epochs, seed 0) |
| `weights/unet_halo_sweep.npz` | bundled halo model (epoch 11 of 20, same data); also loads with `--torch` |
