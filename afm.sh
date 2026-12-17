#!/usr/bin/env bash
# One entry point for the project. Run from anywhere:
#
#   ./afm.sh run "Dataset 1"          # U-Net spots for Datasets/Dataset 1 (numpy, no PyTorch needed)
#   ./afm.sh run 1                    # same (a dataset number works too)
#   ./afm.sh run 1 --gaussian         # also the full Gaussian fits (slower: ~30 s more per dataset)
#   ./afm.sh run 1 --torch            # predict with PyTorch instead (GPU / Metal: add --device mps)
#   ./afm.sh run "Dataset 2" --per-frame --threshold 0.6   # extra flags go to unet/predict.py
#   WEIGHTS=out/train/unet_k3_fp10_s0/weights.npz ./afm.sh run "Dataset 2"   # your own weights
#   ./afm.sh map 1 2                  # one drift model + "true" defect areas for datasets recorded
#                                     # on the same scan window (Dataset 1 + 2) -> out/defect_map/
#   ./afm.sh train                    # synthetic data (once) + U-Net training
#   FP_WEIGHT=10 SEED=1 EPOCHS=40 DEVICE=mps ./afm.sh train --batch 32
#   ./afm.sh clean "Dataset 1"        # delete out/Dataset_1
#   ./afm.sh clean                    # delete every dataset's results (keeps out/train)
#   ./afm.sh clean --all              # also delete out/train (synthetic data, trained models)
#
# Layout of out/:
#   out/<dataset>/images/   figures: U-Net overlay per bias (with the half-max comparison
#                           contours), overview_*.png; gaussian_*.png with --gaussian
#   out/<dataset>/quant/    numbers: spots.csv, background.csv, tracks.csv (U-Net);
#                           gaussian_fits.csv with --gaussian
#   out/train/              synthetic training data and trained U-Net runs
#   out/defect_map/<Dataset_1+Dataset_2>/{images,quant}   from `map` (see defect_map/README.md)
# <dataset> is the folder name in Datasets/ with spaces as underscores ("Dataset 1" -> Dataset_1).
#
# Settings read from the environment:
#   all     PYTHON (default python3)
#   run     WEIGHTS (default: bundled unet/weights/unet_spots_sweep.npz; a .pt is exported to
#           .npz automatically when PyTorch is installed), GAUSSIAN=1 (same as --gaussian)
#   train   EPOCHS (20), SEED (0), FP_WEIGHT (0 = off; 10 recommended), DEVICE (auto|mps|cuda|cpu),
#           SWEEP_K (3), N_TRAIN (2000), N_VAL (200), FORCE_DATA=1 to rebuild the synthetic data
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3}

usage() {
  sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
  echo
  echo "Datasets found:"
  for d in Datasets/*/; do [ -d "$d" ] && echo "  $(basename "$d")"; done
  exit "${1:-0}"
}

check_packages() {  # install any missing Python package; pass "torch" to also need PyTorch
  local missing
  missing=$(NEED_TORCH="${1:-}" "$PYTHON" - <<'EOF'
import importlib.util, os
need = {"numpy": "numpy", "scipy": "scipy", "matplotlib": "matplotlib", "igor2": "igor2"}
if os.environ.get("NEED_TORCH") == "torch":
    need["torch"] = "torch"
print(" ".join(pkg for mod, pkg in need.items() if importlib.util.find_spec(mod) is None))
EOF
)
  if [ -n "$missing" ]; then
    echo "installing: $missing"
    "$PYTHON" -m pip install $missing
  fi
}

dataset_dir() {  # "Dataset 1" or 1 -> Datasets/Dataset 1
  local name=$1
  if [ -d "Datasets/$name" ]; then echo "Datasets/$name"
  elif [ -d "Datasets/Dataset $name" ]; then echo "Datasets/Dataset $name"
  else
    echo "No folder '$name' in Datasets/" >&2
    usage 1 >&2
  fi
}

cmd_run() {
  [ $# -ge 1 ] || usage 1
  local dir name out
  dir=$(dataset_dir "$1"); shift
  name=$(basename "$dir"); name=${name// /_}
  out="out/$name"
  # our own flags; everything else goes to unet/predict.py
  local gaussian=${GAUSSIAN:-0} backend=numpy rest=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --gaussian) gaussian=1 ;;
      --torch) backend=torch ;;
      --backend) backend=$2; shift ;;
      --backend=*) backend=${1#--backend=} ;;
      *) rest+=("$1") ;;
    esac
    shift
  done
  if [ "$backend" = torch ]; then check_packages torch; else check_packages; fi
  echo "== U-Net spots ($backend): $dir -> $out"
  local weights=()
  [ -n "${WEIGHTS:-}" ] && weights=(--weights "$WEIGHTS")
  "$PYTHON" unet/predict.py "$dir" --out "$out" --max-figures 1000 --backend "$backend" \
    ${weights[@]+"${weights[@]}"} ${rest[@]+"${rest[@]}"}
  if [ "$gaussian" != 0 ]; then
    echo "== Gaussian fits: $dir -> $out"
    "$PYTHON" gaussian/gaussian_fit.py "$dir" --outdir "$out"
  fi
  echo "done: figures in $out/images, numbers in $out/quant"
}

cmd_map() {
  [ $# -ge 1 ] || usage 1
  local dirs=() rest=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --*) rest+=("$@"); break ;;
      *) dirs+=("$(dataset_dir "$1")") ;;
    esac
    shift
  done
  check_packages
  echo "== defect map: ${dirs[*]}"
  "$PYTHON" defect_map/run_map.py "${dirs[@]}" ${rest[@]+"${rest[@]}"}
}

cmd_train() {
  local SWEEP_K=${SWEEP_K:-3} EPOCHS=${EPOCHS:-20} SEED=${SEED:-0} FP_WEIGHT=${FP_WEIGHT:-0}
  local DEVICE=${DEVICE:-auto} N_TRAIN=${N_TRAIN:-2000} N_VAL=${N_VAL:-200} FORCE_DATA=${FORCE_DATA:-0}
  local syn=out/train/synthetic
  local suffix; suffix=$([ "$SWEEP_K" = 3 ] || echo "_k$SWEEP_K")
  local train_dir=$syn/train_sweep$suffix val_dir=$syn/val_sweep$suffix
  local run_dir=out/train/unet_k${SWEEP_K}_fp${FP_WEIGHT}_s${SEED}

  echo "== 1/4 Python packages"
  check_packages torch
  echo "== 2/4 spot library and backgrounds ($syn/library)"
  if [ "$FORCE_DATA" = 1 ] || [ ! -d "$syn/library/backgrounds" ]; then
    "$PYTHON" synthetic/sort_spots.py 1 2 3 4 --out "$syn/library"
  else
    echo "exists, skipping (FORCE_DATA=1 to rebuild)"
  fi
  echo "== 3/4 synthetic $SWEEP_K-frame stacks"
  if [ "$FORCE_DATA" = 1 ] || [ ! -f "$train_dir/shard_000.npz" ]; then
    "$PYTHON" synthetic/make_synthetic.py --library "$syn/library" --n "$N_TRAIN" --exclude D2 \
      --sweep "$SWEEP_K" --out "$train_dir"
  else
    echo "$train_dir exists, skipping"
  fi
  if [ "$FORCE_DATA" = 1 ] || [ ! -f "$val_dir/shard_000.npz" ]; then
    "$PYTHON" synthetic/make_synthetic.py --library "$syn/library" --n "$N_VAL" --include D2 --seed 1 \
      --sweep "$SWEEP_K" --out "$val_dir"
  else
    echo "$val_dir exists, skipping"
  fi
  echo "== 4/4 training -> $run_dir"
  "$PYTHON" unet/train.py --sweep-k "$SWEEP_K" --epochs "$EPOCHS" --seed "$SEED" \
    --fp-weight "$FP_WEIGHT" --device "$DEVICE" --train "$train_dir" --val "$val_dir" --out "$run_dir" "$@"
  "$PYTHON" unet/export_numpy.py "$run_dir/weights.pt" --check
  echo "done: $run_dir/weights.pt (PyTorch) and $run_dir/weights.npz (numpy)"
  echo "use:  WEIGHTS=$run_dir/weights.npz ./afm.sh run \"Dataset 2\""
}

cmd_clean() {
  if [ "${1:-}" = "--all" ]; then
    echo "removing out/ contents (results, synthetic data, trained models)"
    find out -mindepth 1 -maxdepth 1 ! -name .gitkeep -exec rm -rf {} +
    find . -name __pycache__ -type d -not -path "./Datasets/*" -prune -exec rm -rf {} +
  elif [ $# -ge 1 ]; then
    local dir name
    dir=$(dataset_dir "$1")
    name=$(basename "$dir"); name=${name// /_}
    echo "removing out/$name"
    rm -rf "out/$name"
  else
    echo "removing every dataset's results in out/ (out/train kept; --all removes it too)"
    find out -mindepth 1 -maxdepth 1 ! -name .gitkeep ! -name train -exec rm -rf {} +
  fi
}

mkdir -p out
case "${1:-}" in
  run) shift; cmd_run "$@" ;;
  map) shift; cmd_map "$@" ;;
  train) shift; cmd_train "$@" ;;
  clean) shift; cmd_clean "$@" ;;
  -h|--help|help|"") usage 0 ;;
  *) echo "unknown command: $1" >&2; usage 1 >&2 ;;
esac
