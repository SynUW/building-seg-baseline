#!/usr/bin/env bash
# Full baseline on one GPU: both U-Nets on each dataset (downloaded and tiled on first use).
# Usage: bash scripts/pipeline.sh [gpu] [datasets...]     e.g. bash scripts/pipeline.sh 0 mass whu
# To use several GPUs, run scripts/queue.sh once per GPU with different job lists.
set -euo pipefail
GPU=${1:-0}; shift || true
JOBS=()
for DS in ${*:-mass whu inria}; do JOBS+=("$DS:unet_r34" "$DS:unet"); done
bash "$(dirname "$0")/queue.sh" "$GPU" "${JOBS[@]}"
