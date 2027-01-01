#!/bin/bash
# Unattended queue: finish download -> prepare -> wait for the step-budget run -> models -> scores -> Dice.
# Start it inside tmux. Safe to start again: finished work is skipped.
ROOT=/media/rvcse22/CSERV/SVARA
LOG=$ROOT/journal_results/logs/external.log
source $ROOT/.venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1
mkdir -p $ROOT/journal_results/_tmp && export TMPDIR=$ROOT/journal_results/_tmp
exec > >(tee -a "$LOG") 2>&1
say() { echo "[$(date '+%d %b %H:%M')] $*"; }
stop() { say "=== EXTERNAL STOPPED at: $*"; exit 1; }
retry() { local n=$1; shift; for k in $(seq "$n"); do "$@" && return 0; say "attempt $k of $n failed: $*"; sleep 120; done; return 1; }

cd $ROOT/external || stop "external folder"
say "1/6 waiting for the downloads"
for f in meningioma vestibular-schwannoma cerebrovascular-disease; do
  tries=0
  until unzip -tq $f.zip >/dev/null 2>&1; do
    if pgrep -f "^wget .*17486320/files" >/dev/null; then sleep 60; continue; fi
    sleep 30; pgrep -f "^wget .*17486320/files" >/dev/null && continue      # the other session may be between two files
    tries=$((tries+1)); [ $tries -gt 40 ] && stop "download of $f"
    say "downloading $f"; wget -nv -c --tries=20 --waitretry=30 -O $f.zip "https://zenodo.org/records/17486320/files/$f.zip?download=1" || sleep 120
  done
  say "$f.zip is complete"
  mkdir -p raw/$f && unzip -qn $f.zip -d raw/$f -x '__MACOSX/*' '*.DS_Store' || say "unzip note for $f"
done

cd $ROOT/SVARA_journal || stop "journal folder"
say "2/6 preparing patients"
retry 2 python 11_external.py prepare || stop "prepare"
say "3/6 waiting for the step-budget run"
while pgrep -f "^[^ ]*python[0-9.]* 10_step_budget.py" >/dev/null; do sleep 60; done
retry 3 python 10_step_budget.py || say "step budget incomplete, continuing"
say "4/6 running the models"
retry 3 python 11_external.py run || say "some runs failed, continuing with the rest"
say "5/6 scoring"
retry 2 python 11_external.py score || say "scoring failed, continuing"
say "6/6 Dice"
retry 2 python 11_external.py dice || say "some segmentations failed"
tar -czf ~/svara_external_results.tar.gz -C $ROOT/journal_results external/qc external/qc.csv external/metrics.csv external/dice_hd95.csv step_budget/runs.csv logs/external.log logs/budget.log
say "=== EXTERNAL DONE"
