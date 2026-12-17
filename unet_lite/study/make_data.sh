#!/bin/bash
# Synthetic 3-frame sweep stacks used by the unet_lite study (written to out/train/lite/).
# Needs the spot library from `./afm.sh train` (out/train/synthetic/library).
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-python3}
lib=out/train/synthetic/library
$PYTHON synthetic/make_synthetic.py --library "$lib" --n 2000 --exclude D2 --sweep 3 --out out/train/lite/train_sweep
$PYTHON synthetic/make_synthetic.py --library "$lib" --n 300 --include D2 --seed 1 --sweep 3 --out out/train/lite/val_sweep
