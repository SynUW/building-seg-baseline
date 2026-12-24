#!/usr/bin/env bash
# Train + evaluate one dataset with one architecture on one GPU.
# Usage: bash scripts/run.sh <dataset> [arch] [gpu] [extra train args...]
# TAG=s43 in the environment writes to runs/<dataset>_<arch>_s43 instead of runs/<dataset>_<arch>.
# Optional scripts/env.local.sh (not tracked) may set DATA, RUNS, LOW (command prefix, e.g. nice)
# and activate an environment.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$HERE/scripts/env.local.sh" ] && source "$HERE/scripts/env.local.sh"
DS=${1:?dataset}; ARCH=${2:-unet_r34}; GPU=${3:-0}; shift $(( $# < 3 ? $# : 3 ))
DATA=${DATA:-$HERE/data}; RUNS=${RUNS:-$HERE/runs}; LOW=${LOW:-}
export CUDA_VISIBLE_DEVICES=$GPU NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$HERE"
$LOW python -m bseg.train --data "$DATA" --dataset "$DS" --arch "$ARCH" --out "$RUNS" --tag "${TAG:=}" "$@"
RUN="$RUNS/${DS}_${ARCH}${TAG:+_$TAG}"
$LOW python -m bseg.evaluate --data "$DATA" --run "$RUN" --split test --ckpt best.pt
$LOW python -m bseg.evaluate --data "$DATA" --run "$RUN" --split test --ckpt last.pt --n-vis 0
$LOW python -m bseg.plot_scenes --data "$DATA" --run "$RUN" --split test --ckpt best.pt
