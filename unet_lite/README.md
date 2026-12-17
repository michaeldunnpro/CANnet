# unet_lite: a compact sweep U-Net that trains fast

A study of how far the sweep U-Net of `unet/` can be shrunk to train quickly on
little compute, without losing accuracy. Training here uses BCE + soft Dice only:
the false-spot penalty is left out (it slows convergence).

**Result:** the same U-Net at half width (channels 8-16-32-64-128 instead of
16-...-256), trained 20 epochs with a one-cycle learning rate (peak 6e-3), matches
the baseline within seed noise in 41 % of the training time (16.1 vs 39.5 min on
one CPU thread), with 4x fewer parameters (0.49 M) and multiply-adds (191 M per
128 px image). Full report with figures: the "Compact U-Net for fast training" doc
in the project.

## Files

| File | What it does |
| --- | --- |
| `model.py` | `LiteUNet`: the baseline U-Net and its variants from switches (widths/depth, `dense`/`ds`/`ghost` convolutions, convolutions per block, `group`/`batch`/`none` norm, `concat`/`add`/`half` decoder, `transpose`/`bilinear` upsampling). Loads `unet/` checkpoints too (the bundled baseline converts exactly). |
| `train.py` | Trainer: same data and input normalisation as `unet/` (imports `unet/data.py`), BCE (spot pixels x2) + soft Dice, in-memory batches with flips, `--sched cosine` (baseline) or `onecycle`, `--crop`, `--channels-last`, `--device auto/cpu/mps/cuda`. Writes `last.pt`, `weights.pt` (best Dice with <= 0.5 false spots/img), `log.csv`, `summary.json`. |
| `speed.py` | Median time of one training step (forward + backward + AdamW) for each variant on random data; `--extra` adds 64 px crops and channels-last. |
| `benchmark.py` | Scores checkpoints on the metrics of the earlier architecture study (synthetic recall at equal false-alarm rate, IoU, Dataset 1/2 defect hits and false regions, D2 single frames). |
| `export_baseline.py` | Converts a plain compact model (dense, 2 convs/block, GroupNorm, concat skips, doubling widths) to the `unet/` checkpoint format, so `unet/export_numpy.py` and `./afm.sh run` use it. |
| `study/` | The study itself: `make_data.sh` (synthetic data), `run_jobs.sh` + `jobs_A/B/C.txt` (all 55 runs), `bench_new.sh` (scores finished runs into `out/train/lite/bench.csv`). |

## Train and use the recommended model

```bash
./unet_lite/study/make_data.sh        # out/train/lite/{train_sweep,val_sweep}; needs the library from ./afm.sh train
python unet_lite/train.py --widths 8,16,32,64,128 --sched onecycle --lr 6e-3 --out out/train/lite/runs/w8_oc
python unet_lite/export_baseline.py out/train/lite/runs/w8_oc/last.pt out/train/lite/w8_oc.pt
python unet/export_numpy.py out/train/lite/w8_oc.pt --check
WEIGHTS=out/train/lite/w8_oc.npz ./afm.sh run 2
```

- `--device auto` (default) picks CUDA, then Apple MPS, then CPU. On a CPU, `--channels-last` gives ~15 % more speed and the same results.
- Quick setting: `--epochs 10` (half the time; detection holds, borders get worse). Smallest model that keeps accuracy: `--widths 8,16,32,64` (depth 3, 121 k parameters).
- `unet/train.py --base 8` (penalty off) trains the same architecture with the cosine schedule.

## Results (means of 3 seeds; 1 CPU thread per run, 4 runs in parallel)

Recall = faint-spot recall at 0.25 false spots per synthetic validation image (D2
backgrounds). Hits / off = defect hits and false regions on the 82 single Dataset 2
frames (164 defect sightings). IoU = median IoU with the half-max regions on Dataset 2.

| Configuration | Params | MMACs | Train min | Recall | Hits | Off | D2 IoU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline 16-256, 20 ep cosine | 1.94 M | 758 | 39.5 | 0.768 | 131.0 | 17.0 | 0.875 |
| **Half width 8-128, 20 ep one-cycle** | 0.49 M | 191 | 16.1 | 0.762 | 134.3 | 16.3 | 0.854 |
| Half width, 20 ep cosine | 0.49 M | 191 | 17.2 | 0.760 | 131.0 | 16.0 | 0.869 |
| Half width, depth 3, 20 ep | 0.12 M | 147 | 14.7 | 0.755 | 131.7 | 19.7 | 0.874 |
| Quarter width 4-64, 20 ep | 0.12 M | 49 | 10.2 | 0.743 | 128.0 | 18.0 | 0.821 |
| Quarter width 4-64, 20 ep one-cycle * | 0.12 M | 49 | 9.8 | 0.749 | 131.0 | 18.7 | 0.821 |
| Eighth width 2-32, 20 ep * | 0.03 M | 13 | 6.5 | 0.641 | 126.0 | 50.0 | 0.620 |
| Eighth width 2-32, 20 ep one-cycle * | 0.03 M | 13 | 6.6 | 0.690 | 130.3 | 40.3 | 0.764 |
| Half width, 1 conv/block | 0.24 M | 106 | 9.5 | 0.715 | 128.0 | 18.7 | 0.861 |
| Half-UNet, 16 ch everywhere | 0.03 M | 146 | 19.8 | 0.701 | 129.0 | 26.7 | 0.818 |
| Half width, BatchNorm | 0.49 M | 191 | 17.2 | 0.770 | 118.7 | 35.3 | 0.882 |
| Baseline, 10 ep one-cycle | 1.94 M | 758 | 19.7 | 0.726 | 133.0 | 17.0 | 0.791 |
| Half width, 10 ep one-cycle | 0.49 M | 191 | 8.4 | 0.748 | 134.3 | 20.7 | 0.804 |
| Half width, 10 ep cosine | 0.49 M | 191 | 8.4 | 0.733 | 129.7 | 18.3 | 0.733 |
| Half width, 10 ep, batch 8 | 0.49 M | 191 | 8.0 | 0.744 | 132.7 | 17.7 | 0.783 |
| Half width, depth 3, 10 ep one-cycle | 0.12 M | 147 | 6.9 | 0.729 | 134.7 | 35.7 | 0.823 |
| Half width, 5 ep one-cycle | 0.49 M | 191 | 3.9 | 0.651 | 130.3 | 33.7 | 0.664 |
| Half width, 64 px crops (GroupNorm) | 0.49 M | 191 | 3.9 | never 0.25 fp | 126.0 | 60.3 | 0.592 |
| Bundled `unet/` model (no penalty, best-Dice epoch 11) | 1.94 M | 758 | | 0.766 | 129 | 14 | 0.782 |

\* Added 2026-12-17 (`study/jobs_D.txt`) on a slower machine; their minutes are scaled by 0.853, the ratio
for an identical rerun of the quarter-width seed 0 (10.1 vs 11.8 min, bit-identical results). Eighth width
breaks down: low recall with a wide seed spread (0.56-0.73) and many false regions on real frames.

Training-step time at 4 threads (batch 16, 128 px; `speed.py --extra`), ms:

| Variant | Default | Channels-last | 64 px crop |
| --- | --- | --- | --- |
| Baseline 16-256 | 289 | 231 | 65 |
| Half width 8-128 | 125 | 106 | 38 |
| Half width, depth 3 | 117 | 87 | 31 |
| Quarter width 4-64 | 90 | 65 | 34 |
| Eighth width 2-32 (re-timed on the slower machine: baseline 374, half 154, quarter 98) | 81 | 52 | 30 |
| Baseline, depthwise-separable | 276 | 168 | 60 |
| Baseline, ghost modules | 262 | 234 | 91 |
| Half width, depthwise-separable | 150 | 94 | 46 |
| Half width, ghost modules | 169 | 137 | 58 |
| Half-UNet 16 ch | 132 | 93 | 37 |

## What we learnt

- On a CPU, step time follows the width of the full-resolution layers, not FLOPs:
  depthwise-separable and ghost convolutions cut FLOPs 2-5x but are not faster
  (ShuffleNet V2's warning, Ma et al. 2018).
- Fewer epochs cost accuracy for every model; one-cycle recovers part of it.
- Quarter width (4-64) is the knee: ~10 min, detection kept, borders a bit worse (D2 IoU 0.82).
  Eighth width (2-32) loses accuracy and saves little time (fixed per-layer costs dominate).
- 64 px crops break GroupNorm models (statistics differ between crops and whole
  frames); BatchNorm over-detects on real frames (running statistics from
  synthetic data).
- None of these 20-epoch models (scored at their last epoch) gets down to 0.1 false
  spots per image at any threshold; the bundled model, also trained without the
  penalty but picked at its best-Dice epoch (11), does. The cause was not tested.

## Caveats

CPU timings only (4-core cloud machine); MPS is wired in but untested. Train
minutes are 1-thread times with 4 runs sharing the machine. Seed spread is as
large as most differences between the top configurations. One validation set,
built on Dataset 2 backgrounds.
