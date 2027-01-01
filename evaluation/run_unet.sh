#!/bin/bash
# Trial run -> U-Net training -> all tests -> comparison -> download folder. Uses GPU 2 only.
# Start inside tmux. Safe to start again: finished work is skipped.
ROOT=${SVARA_ROOT:-/media/rvcse22/CSERV/SVARA}
cd "$(dirname "$(readlink -f "$0")")" || exit 1
[ -z "$NO_VENV" ] && source $ROOT/.venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset UNET_TRY
mkdir -p $ROOT/journal_results/logs $ROOT/journal_results/_tmp $ROOT/journal_results/unet
export TMPDIR=$ROOT/journal_results/_tmp
exec 9>$ROOT/journal_results/unet/.lock
flock -n 9 || { echo "This job is already running in another window."; exit 1; }
LOG=$ROOT/journal_results/logs/unet_job.log
STATUS=$ROOT/journal_results/unet/STATUS.txt
exec > >(tee -a "$LOG") 2>&1
P=${PAUSE:-120}
say() { echo "[$(date '+%d %b %H:%M')] $*"; }
stages="volumes metrics regions path head dice curve speed data compare pictures bundle"

gpu_wait() {   # needs $1 MB free on GPU 2
  while :; do
    f=$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)
    [ -z "$f" ] && return; [ "$f" -ge "$1" ] && return
    say "GPU 2 has only $f MB free, waiting for $1 MB"; sleep 300
  done
}

say "=== U-NET JOB START, GPU 2 only"
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv 2>/dev/null
df -h $ROOT | tail -1; free -g | sed -n 2p
free_gb=$(df -BG --output=avail $ROOT | tail -1 | tr -dc 0-9)
[ "$free_gb" -lt 15 ] && { say "STOPPED: less than 15 GB of disk space left"; exit 1; }

if [ ! -f $ROOT/journal_results/unet_try/.passed ]; then
  say "TRIAL: every step on a few patients with an untrained network"
  rm -rf $ROOT/journal_results/unet_try $ROOT/journal_results/external/unet_try
  T=$ROOT/journal_results/unet_try/training
  gpu_wait 9000
  ok=1
  python 18_train_unet.py --limit 320 --epochs 2 --short 2 --keep_every 1 --run $T || ok=0
  for s in $stages; do
    [ $ok = 1 ] || break
    UNET_TRY=1 UNET_RUN=$T python 19_unet_tests.py $s || { say "TRIAL FAILED at: $s"; ok=0; }
  done
  if [ $ok = 0 ]; then
    say "############ TRIAL FAILED. Nothing was trained. Send the last 40 lines to Claude. ############"; exit 1
  fi
  touch $ROOT/journal_results/unet_try/.passed
fi
echo; echo "  ############################################################"
echo   "  #   TRIAL PASSED. Training starts now. You can leave.      #"
echo   "  #   Detach with Ctrl+B, then D. Do not close with exit.    #"
echo   "  ############################################################"; echo

TR=$ROOT/journal_results/training/unet_clean/unet
for k in $(seq 60); do
  [ -f $TR/finished.json ] && break
  gpu_wait 18000
  python 18_train_unet.py && break
  say "training stopped (try $k), continuing from the last finished epoch in $P s"; sleep $P
done

: > $STATUS
if [ -f $TR/finished.json ]; then echo "OK      training  $(cat $TR/finished.json | tr -d '\n')" >> $STATUS
else echo "FAILED  training" >> $STATUS; fi
for s in $stages; do
  if [ ! -f $TR/finished.json ]; then break; fi
  done_=0
  for k in 1 2 3 4; do
    case $s in volumes|dice|curve|speed) gpu_wait 9000;; esac
    say "test: $s"
    if python 19_unet_tests.py $s; then done_=1; break; fi
    say "$s failed (try $k)"; sleep $P
  done
  [ $done_ = 1 ] && echo "OK      $s" >> $STATUS || echo "FAILED  $s" >> $STATUS
done
mkdir -p ~/svara_unet_results
if grep -q FAILED $STATUS; then echo "SOME STEPS FAILED" >> $STATUS; else echo "ALL STEPS FINISHED" >> $STATUS; fi
date >> $STATUS
cp $STATUS $LOG ~/svara_unet_results/
cat $STATUS
say "=== U-NET JOB DONE. Download the folder: svara_unet_results"
