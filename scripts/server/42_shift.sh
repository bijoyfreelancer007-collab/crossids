#!/usr/bin/env bash
# CrossIDS - Phase 7: how different is the same attack in CIC-IDS2017 and CSE-CIC-IDS2018?
# Runs detached (about 10-20 min).
#   Start:    bash ~/crossids/scripts/server/42_shift.sh
#   Progress: tail -n 5 /data/crossids/logs/shift.log
set -euo pipefail
LOG=/data/crossids/logs/shift.log
if [ "${1:-}" != "--worker" ]; then
  setsid -f bash "$0" --worker > "$LOG" 2>&1 < /dev/null; echo "Started (detached). Progress: tail -n 5 $LOG"; exit 0
fi
cd "$HOME/crossids"; export PYTHONPATH=src; PY="$HOME/crossids-venv/bin/python"
"$PY" tests/test_shift.py
"$PY" -u -W ignore -m crossids.shift --a cic2017=/data/crossids/flows/cic2017_improved \
  --b cse2018=/data/crossids/flows/cse2018_improved --out /data/crossids/results/shift_cic2017_cse2018
