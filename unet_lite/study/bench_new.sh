#!/bin/bash
# Benchmark every finished run (last.pt) that is not yet in out/train/lite/bench.csv.
cd "$(dirname "$0")/../.."
for s in out/train/lite/runs/*/summary.json; do
  d=$(dirname "$s"); w="$d/last.pt"
  grep -q "^$w," out/train/lite/bench.csv 2>/dev/null && continue
  ${PYTHON:-python3} unet_lite/benchmark.py "$w" --threads 1 --out out/train/lite/bench.csv 2>&1 | tail -1 | cut -c1-400
done
