#!/bin/bash
# Stage 2: train all three models again without the 36 test patients, one model per GPU.
#   bash run_stage2.sh 0 1 2      GPU for pix2pix, cyclegan, diffusion
# Each model gets its own tmux session. Run the same command again after a crash or reboot:
# running sessions are left alone and stopped ones resume from the last finished epoch.
cd "$(dirname "$0")" || exit 1
[ $# -eq 3 ] || { echo "Usage: bash run_stage2.sh <gpu pix2pix> <gpu cyclegan> <gpu diffusion>"; exit 1; }
PY=$(command -v python)
OUT=$($PY -c "import config; print(config.OUT)") || exit 1
mkdir -p "$OUT/logs"
i=0
for M in pix2pix cyclegan diffusion; do
  i=$((i+1)); G=${!i}
  if tmux has-session -t "train_$M" 2>/dev/null; then echo "train_$M is already running"; continue; fi
  tmux new-session -d -s "train_$M" "cd '$PWD' && CUDA_VISIBLE_DEVICES=$G '$PY' 09_train.py --model $M --tag holdout 2>&1 | tee -a '$OUT/logs/train_$M.log'"
  echo "started train_$M on GPU $G   log: $OUT/logs/train_$M.log"
done
echo; echo "Progress:  tail -n 3 $OUT/logs/train_*.log"
