#!/usr/bin/env bash
# CrossIDS - Phase 5: cross-dataset ML between CIC-IDS2017 and CSE-CIC-IDS2018 (improved).
# Runs detached. If the CSE-CIC-IDS2018 conversion (40_prepare_cse2018.sh) is still
# running, waits for it to finish first.
#   Start:    bash ~/crossids/scripts/server/41_cross_cic.sh
#   Progress: tail -n 5 /data/crossids/logs/cross_cic.log
#   Direction A: train CSE-CIC-IDS2018 -> test CIC-IDS2017 (per-flow predictions kept)
#   Direction B: train CIC-IDS2017     -> test CSE-CIC-IDS2018
set -euo pipefail
F=/data/crossids/flows
R=/data/crossids/results
LOG=/data/crossids/logs/cross_cic.log
PY="$HOME/crossids-venv/bin/python"

if [ "${1:-}" != "--worker" ]; then
  setsid -f bash "$0" --worker > "$LOG" 2>&1 < /dev/null
  sleep 5; echo "Started (detached). Log so far:"; cat "$LOG"
  echo "Progress later: tail -n 5 $LOG"
  exit 0
fi

cd "$HOME/crossids"; export PYTHONPATH=src
"$PY" tests/test_crossds.py
while pgrep -f "crossids.prepare_cic2017" > /dev/null; do
  echo "$(date -u +%H:%M) waiting for the CSE-CIC-IDS2018 conversion to finish..."; sleep 300
done
[ -s "$F/cse2018_improved/label_counts.csv" ] || { echo "CSE-CIC-IDS2018 conversion did not finish (no label_counts.csv)"; exit 1; }
echo "=== A: train cse2018 -> test cic2017 ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.crossds --train "cse2018=$F/cse2018_improved" \
  --test "cic2017=$F/cic2017_improved" --save-flows cic2017 --within --out "$R/cross_cse2018_to_cic2017"
echo "=== B: train cic2017 -> test cse2018 ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.crossds --train "cic2017=$F/cic2017_improved" \
  --test "cse2018=$F/cse2018_improved" --within --out "$R/cross_cic2017_to_cse2018"
echo "ALL_CROSS_DONE $(date -u +%H:%M) UTC"
