#!/usr/bin/env bash
# CrossIDS - Phase 7b: can simple fixes recover cross-dataset detection? (crossids.mitigate)
# Both directions, 8 variants x 3 models x 3 seeds each. Runs detached, about 4-5 h in total.
# RESUMABLE: after a power cut just start it again; finished runs are skipped.
#   Start / resume:  bash ~/crossids/scripts/server/43_mitigate.sh
#   Start from zero: bash ~/crossids/scripts/server/43_mitigate.sh --fresh
#   Progress:        tail -n 5 /data/crossids/logs/mitigate.log
#   A: train CSE-CIC-IDS2018 -> test CIC-IDS2017 (all test flows)
#   B: train CIC-IDS2017     -> test CSE-CIC-IDS2018 (20% of connections, chosen by hash)
set -euo pipefail
F=/data/crossids/flows
R=/data/crossids/results
LOG=/data/crossids/logs/mitigate.log
PY="$HOME/crossids-venv/bin/python"

if [ "${1:-}" != "--worker" ]; then
  if pgrep -f "crossids.mitigate" > /dev/null; then
    echo "A mitigate run is already going. Progress: tail -n 5 $LOG"; exit 1
  fi
  [ -f "$LOG" ] && mv -f "$LOG" "$LOG.prev"
  setsid -f bash "$0" --worker "${1:-}" > "$LOG" 2>&1 < /dev/null
  sleep 5; echo "Started (detached). Log so far:"; cat "$LOG"
  echo "Progress later: tail -n 5 $LOG"
  exit 0
fi

FRESH=""; [ "${2:-}" = "--fresh" ] && FRESH="--fresh"
cd "$HOME/crossids"; export PYTHONPATH=src
"$PY" tests/test_mitigate.py
echo "=== A: train cse2018 -> test cic2017 ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.mitigate --train "cse2018=$F/cse2018_improved" \
  --test "cic2017=$F/cic2017_improved" --out "$R/mitigate_cse2018_to_cic2017" $FRESH
echo "=== B: train cic2017 -> test cse2018 ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.mitigate --train "cic2017=$F/cic2017_improved" \
  --test "cse2018=$F/cse2018_improved" --test-frac 0.2 --out "$R/mitigate_cic2017_to_cse2018" $FRESH
cd "$R" && tar czf mitigate_results.tgz --exclude='cache' mitigate_cse2018_to_cic2017 mitigate_cic2017_to_cse2018
echo "Results packed: $R/mitigate_results.tgz"
echo "ALL_MITIGATE_DONE $(date -u +%H:%M) UTC"
