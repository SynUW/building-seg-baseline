#!/usr/bin/env bash
# Run a list of jobs one after another on one GPU. Each job is <dataset>:<arch>.
# Tiles are prepared on first use; a lock lets several queues (one per GPU) share datasets.
# Usage: bash scripts/queue.sh <gpu> whu:unet_r34 inria:unet_r34
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$HERE/scripts/env.local.sh" ] && source "$HERE/scripts/env.local.sh"
GPU=${1:?gpu}; shift
DATA=${DATA:-$HERE/data}; RUNS=${RUNS:-$HERE/runs}; LOGS=${LOGS:-$HERE/logs}; LOW=${LOW:-}
mkdir -p "$LOGS" "$DATA/tiles"
cd "$HERE"

ensure_tiles() {
  local ds=$1 lock="$DATA/tiles/.lock_$1"
  until [ -f "$DATA/tiles/$ds/.done" ]; do
    if mkdir "$lock" 2>/dev/null; then
      [ -d "$DATA/raw/$ds" ] || bash scripts/download.sh "$DATA" "$ds"
      NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES="" $LOW python -m bseg.prepare --root "$DATA" --dataset "$ds" \
        || { rmdir "$lock"; return 1; }
      rmdir "$lock"
    else
      sleep 60  # another queue is preparing this dataset
    fi
  done
}

for JOB in "$@"; do
  DS=${JOB%%:*}; ARCH=${JOB##*:}
  [ -f "$RUNS/${DS}_${ARCH}/eval_test_last.json" ] && { echo "skip $JOB (done)"; continue; }
  ensure_tiles "$DS" || { echo "skip $JOB (tile preparation failed)"; continue; }
  echo "--- GPU$GPU $DS $ARCH $(date)"
  bash scripts/run.sh "$DS" "$ARCH" "$GPU" > "$LOGS/${DS}_${ARCH}.log" 2>&1 \
    || echo "FAILED $JOB, see $LOGS/${DS}_${ARCH}.log"
  grep -E "^(mass|whu|inria) test" "$LOGS/${DS}_${ARCH}.log" || true
done
echo "=== GPU$GPU queue done $(date)"
