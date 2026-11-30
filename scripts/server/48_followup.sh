#!/usr/bin/env bash
# CrossIDS - Phase 7f (reviewer follow-ups, approved 29 Nov):
#   (c) within-dataset scores at natural prevalence, connection-disjoint vs flow-level split, and the
#       cross-dataset model scored on the SAME test flows (crossids.within), CIC-IDS2017 and CSE-CIC-IDS2018
#   (b) several temporal cuts (25/50/75% of target days) with class-matched label draws (crossids.followup)
#   (a) self-training baseline on the unlabelled target pool (crossids.followup, condition selftrain)
# Seeds 1-5, all three models. Runs detached; roughly 8-12 h in total.
# RESUMABLE: after a power cut just start it again (finished runs are kept).
#   Start / resume:  bash ~/crossids/scripts/server/48_followup.sh
#   Start from zero: bash ~/crossids/scripts/server/48_followup.sh --fresh
#   Progress:        tail -n 5 /data/crossids/logs/followup.log
set -euo pipefail
F=/data/crossids/flows
R=/data/crossids/results
LOG=/data/crossids/logs/followup.log
PY="$HOME/crossids-venv/bin/python"

if [ "${1:-}" != "--worker" ]; then
  if pgrep -f "crossids.(adapt|robust|mitigate|crossds|within|followup)" > /dev/null; then
    echo "Another CrossIDS run is still going. Check: pgrep -af crossids"; exit 1
  fi
  [ -f "$LOG" ] && mv -f "$LOG" "$LOG.prev"
  setsid -f bash "$0" --worker "${1:-}" > "$LOG" 2>&1 < /dev/null
  sleep 5; echo "Started (detached). Log so far:"; cat "$LOG"
  echo "Progress later: tail -n 5 $LOG"
  exit 0
fi

FRESH=""; [ "${2:-}" = "--fresh" ] && FRESH="--fresh"
cd "$HOME/crossids"; export PYTHONPATH=src
"$PY" -W ignore tests/test_followup.py
A17="cic2017=$F/cic2017_improved"; A18="cse2018=$F/cse2018_improved"

echo "=== (c1) within cic2017, cross model cse2018 ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.within --data "$A17" --cross "$A18" --out "$R/within_cic2017" $FRESH
echo "=== (c2) within cse2018, cross model cic2017 ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.within --data "$A18" --cross "$A17" --score-frac 0.33 --out "$R/within_cse2018" $FRESH
echo "=== (b+a) followup cse2018 -> cic2017 ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.followup --train "$A18" --test "$A17" --out "$R/followup_cse2018_to_cic2017" $FRESH
echo "=== (b+a) followup cic2017 -> cse2018 ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.followup --train "$A17" --test "$A18" --test-frac 0.1 \
  --out "$R/followup_cic2017_to_cse2018" $FRESH

cd "$R" && tar czf followup_results.tgz --exclude='cache' \
  within_cic2017 within_cse2018 followup_cse2018_to_cic2017 followup_cic2017_to_cse2018
echo "Results packed: $R/followup_results.tgz ($(du -h followup_results.tgz | cut -f1))"
echo "ALL_FOLLOWUP_DONE $(date -u +%H:%M) UTC"
