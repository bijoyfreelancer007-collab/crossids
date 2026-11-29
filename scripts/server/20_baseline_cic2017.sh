#!/usr/bin/env bash
# CrossIDS - Phase 4: within-dataset baseline on CIC-IDS2017 (improved).
# Runs detached from the terminal; roughly 30-60 minutes on 6 cores.
#   Start:    bash ~/crossids/scripts/server/20_baseline_cic2017.sh
#   Progress: tail -n 5 /data/crossids/logs/baseline_cic2017.log
set -euo pipefail
CODE="$HOME/crossids"
OUT=/data/crossids/results/baseline_cic2017
LOG=/data/crossids/logs/baseline_cic2017.log
mkdir -p "$OUT"
setsid -f bash -c "
  cd '$CODE' && PYTHONPATH=src '$HOME/crossids-venv/bin/python' -u -W ignore -m crossids.baseline \
    --flows /data/crossids/flows/cic2017_improved --out '$OUT' --name cic2017_improved
" > "$LOG" 2>&1 < /dev/null
sleep 20
echo "Started. First lines of the log:"
cat "$LOG"
echo "Progress later: tail -n 5 $LOG"
