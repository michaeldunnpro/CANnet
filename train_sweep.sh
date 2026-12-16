#!/usr/bin/env bash
# Train the neighbouring-bias ("sweep") U-Net in unet_sweep/ from scratch:
#   1. installs any missing Python packages,
#   2. builds the spot library and backgrounds from Datasets/ (once),
#   3. makes 3-frame synthetic training and validation stacks (once; D2 held out),
#   4. trains with PyTorch (CUDA, Apple Metal or CPU, picked automatically).
#
# Usage, from anywhere:
#   ./train_sweep.sh
#   FP_WEIGHT=10 SEED=1 ./train_sweep.sh                 # false-spot penalty, another seed
#   EPOCHS=40 DEVICE=mps ./train_sweep.sh --batch 32     # extra flags go to unet_sweep/train.py
#   FORCE_DATA=1 ./train_sweep.sh                        # rebuild the library and the stacks
#
# Then:  python unet_sweep/predict.py 2 --weights <OUT>/weights.pt
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3}
SWEEP_K=${SWEEP_K:-3}          # frames per stack: bias - 0.1 V, bias, bias + 0.1 V
EPOCHS=${EPOCHS:-20}
SEED=${SEED:-0}
FP_WEIGHT=${FP_WEIGHT:-0}      # false-spot penalty weight (0 = off; try 2-20)
DEVICE=${DEVICE:-auto}         # auto | mps | cuda | cpu
N_TRAIN=${N_TRAIN:-2000}
N_VAL=${N_VAL:-200}
FORCE_DATA=${FORCE_DATA:-0}
TRAIN_DIR=${TRAIN_DIR:-synthetic_output/train_sweep$([ "$SWEEP_K" = 3 ] || echo "_k$SWEEP_K")}
VAL_DIR=${VAL_DIR:-synthetic_output/val_sweep$([ "$SWEEP_K" = 3 ] || echo "_k$SWEEP_K")}
OUT=${OUT:-unet_output/sweep_k${SWEEP_K}_fp${FP_WEIGHT}_s${SEED}}

echo "== 1/4 Python packages"
missing=$("$PYTHON" - <<'EOF'
import importlib.util
need = {"numpy": "numpy", "scipy": "scipy", "matplotlib": "matplotlib", "igor2": "igor2", "torch": "torch"}
print(" ".join(pkg for mod, pkg in need.items() if importlib.util.find_spec(mod) is None))
EOF
)
if [ -n "$missing" ]; then
  echo "installing: $missing"
  "$PYTHON" -m pip install $missing
else
  echo "all present"
fi

echo "== 2/4 spot library and backgrounds (synthetic_output/library)"
if [ "$FORCE_DATA" = 1 ] || [ ! -d synthetic_output/library/backgrounds ]; then
  "$PYTHON" synthetic/sort_spots.py 1 2 3 4
else
  echo "exists, skipping (FORCE_DATA=1 to rebuild)"
fi

echo "== 3/4 synthetic $SWEEP_K-frame stacks"
if [ "$FORCE_DATA" = 1 ] || [ ! -f "$TRAIN_DIR/shard_000.npz" ]; then
  "$PYTHON" synthetic/make_synthetic.py --n "$N_TRAIN" --exclude D2 --sweep "$SWEEP_K" --out "$TRAIN_DIR"
else
  echo "$TRAIN_DIR exists, skipping"
fi
if [ "$FORCE_DATA" = 1 ] || [ ! -f "$VAL_DIR/shard_000.npz" ]; then
  "$PYTHON" synthetic/make_synthetic.py --n "$N_VAL" --include D2 --seed 1 --sweep "$SWEEP_K" --out "$VAL_DIR"
else
  echo "$VAL_DIR exists, skipping"
fi

echo "== 4/4 training -> $OUT (should report $SWEEP_K input channel(s))"
"$PYTHON" unet_sweep/train.py --sweep-k "$SWEEP_K" --epochs "$EPOCHS" --seed "$SEED" \
  --fp-weight "$FP_WEIGHT" --device "$DEVICE" --train "$TRAIN_DIR" --val "$VAL_DIR" --out "$OUT" "$@"

echo "done: $OUT/weights.pt"
echo "try:  $PYTHON unet_sweep/predict.py 2 --weights $OUT/weights.pt"
