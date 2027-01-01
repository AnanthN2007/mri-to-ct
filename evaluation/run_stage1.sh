#!/bin/bash
# Stage 1: everything that uses finished checkpoints. Safe to run again: finished work is skipped.
#   bash run_stage1.sh            existing checkpoints, 36 cases with a real CT
#   bash run_stage1.sh holdout    held-out models from Stage 2; also makes the SynthRAD upload zips
# Choose the GPU first:  export CUDA_VISIBLE_DEVICES=0
TAG=${1:-original}
cd "$(dirname "$0")" || exit 1
OUT=$(python -c "import config; print(config.OUT)") || exit 1
LOG="$OUT/logs"; mkdir -p "$LOG"; FAILED=""

step() {   # step <name> <command...>
  local name=$1; shift
  echo; echo "=== $name  ($(date '+%d %b %H:%M'))"
  "$@" 2>&1 | tee "$LOG/${TAG}_$name.log"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then FAILED="$FAILED $name"; echo "!!! $name FAILED, see $LOG/${TAG}_$name.log"; return 1; fi
}

step 00_check python 00_check_setup.py || { echo "Fix the setup first."; exit 1; }
[ -f "$OUT/benchmark.csv" ] || step 03_benchmark python 03_benchmark.py
if step 01_volumes python 01_make_volumes.py --split test36 --tag "$TAG"; then
  step 02_ensemble python 02_make_ensemble.py --split test36 --tag "$TAG"
  step 04_metrics  python 04_image_metrics.py --tag "$TAG"
fi
if [ "$TAG" != "original" ]; then
  step 01_val python 01_make_volumes.py --split val --tag "$TAG" --zip &&
  step 02_val python 02_make_ensemble.py --split val --tag "$TAG" --zip
fi
step 05_dice      python 05_dice_hd95.py --tag "$TAG"
step 06_diffusion python 06_diffusion_study.py --tag "$TAG"
step 07_tables    python 07_stats_tables.py
step 08_figures   python 08_figures.py --tag "$TAG"
echo; if [ -z "$FAILED" ]; then echo "STAGE 1 ($TAG) FINISHED"; else echo "FINISHED WITH FAILURES:$FAILED"; fi
