#!/usr/bin/env bash
# Full baseline: for each dataset download (if needed), prepare tiles, train + evaluate both U-Nets,
# one job at a time on one GPU.
# Usage: bash scripts/pipeline.sh [gpu] [datasets...]     e.g. bash scripts/pipeline.sh 0 mass whu
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$HERE/scripts/env.local.sh" ] && source "$HERE/scripts/env.local.sh"
GPU=${1:-0}; shift || true
DATASETS=${*:-mass whu inria}
DATA=${DATA:-$HERE/data}; RUNS=${RUNS:-$HERE/runs}; LOGS=${LOGS:-$HERE/logs}; LOW=${LOW:-}
mkdir -p "$LOGS"
cd "$HERE"

for DS in $DATASETS; do
  echo "=== $DS $(date)"
  if [ ! -d "$DATA/tiles/$DS/test" ]; then
    [ -d "$DATA/raw/$DS" ] || bash scripts/download.sh "$DATA" "$DS"
    NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES="" $LOW python -m bseg.prepare --root "$DATA" --dataset "$DS"
  fi
  for ARCH in unet_r34 unet; do
    [ -f "$RUNS/${DS}_${ARCH}/eval_test_last.json" ] && continue
    echo "--- $DS $ARCH $(date)"
    bash scripts/run.sh "$DS" "$ARCH" "$GPU" > "$LOGS/${DS}_${ARCH}.log" 2>&1
    grep -E "^(mass|whu|inria) test" "$LOGS/${DS}_${ARCH}.log"
  done
done
echo "=== all done $(date)"
