#!/bin/bash
# Run one stage of the study: run_jobs.sh <jobs file> <prefix> [parallel jobs, default 4]
# Each line of the jobs file: <name> <seed> <train.py flags...>; output goes to
# out/train/lite/runs/<prefix>_<name>_s<seed>/ and finished runs are skipped.
# Each job uses one CPU thread, so the timings of the study are 1-thread times
# with 4 jobs sharing a 4-core machine.
cd "$(dirname "$0")/../.."
P=${3:-4}
grep -v '^\s*$' "$1" | while read -r name seed flags; do echo "$name|$seed|$flags"; done | \
xargs -P "$P" -I{} bash -c 'IFS="|" read -r name seed flags <<< "{}"; out=out/train/lite/runs/'"$2"'_${name}_s${seed}; \
  [ -f "$out/summary.json" ] && exit 0; mkdir -p "$out"; \
  ${PYTHON:-python3} unet_lite/train.py --device cpu --threads 1 --seed "$seed" $flags --out "$out" > "$out/train.log" 2>&1; echo "done $out"'
