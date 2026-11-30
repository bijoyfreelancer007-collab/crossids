#!/usr/bin/env bash
# CrossIDS - Phase 7e (review weakness 7): does the 82 -> 77 feature cut explain the UNSW gap?
# Re-runs the CIC pair with only the 77 features shared with CIC-UNSW-NB15 (crossids.robust
# --features-like), conditions source and fewshot_1000 (+ derived threshold re-tuning), seeds 1-10.
# Same target pool/test split as 44_robust.sh, so results compare directly with robust_*.
# Runs detached; roughly 2-4 h in total. RESUMABLE: after a power cut just start it again.
#   Start / resume:  bash ~/crossids/scripts/server/46_features77.sh
#   Start from zero: bash ~/crossids/scripts/server/46_features77.sh --fresh
#   Progress:        tail -n 5 /data/crossids/logs/features77.log
set -euo pipefail
F=/data/crossids/flows
R=/data/crossids/results
LOG=/data/crossids/logs/features77.log
PY="$HOME/crossids-venv/bin/python"

if [ "${1:-}" != "--worker" ]; then
  if pgrep -f "crossids.(adapt|robust|mitigate|crossds)" > /dev/null; then
    echo "Another CrossIDS run is still going. Check: pgrep -af crossids"; exit 1
  fi
  [ -d "$F/cic_unsw" ] || { echo "Missing $F/cic_unsw (run 50_cic_unsw.sh first)"; exit 1; }
  [ -f "$LOG" ] && mv -f "$LOG" "$LOG.prev"
  setsid -f bash "$0" --worker "${1:-}" > "$LOG" 2>&1 < /dev/null
  sleep 5; echo "Started (detached). Log so far:"; cat "$LOG"
  echo "Progress later: tail -n 5 $LOG"
  exit 0
fi

FRESH=""; [ "${2:-}" = "--fresh" ] && FRESH="--fresh"
cd "$HOME/crossids"; export PYTHONPATH=src
"$PY" -W ignore tests/test_robust.py
COMMON=(--features-like "$F/cic_unsw" --conditions source fewshot_1000 --curve 1000 $FRESH)
echo "=== A: train cse2018 -> test cic2017, 77 features ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.robust --train "cse2018=$F/cse2018_improved" \
  --test "cic2017=$F/cic2017_improved" --out "$R/robust77_cse2018_to_cic2017" "${COMMON[@]}"
echo "=== B: train cic2017 -> test cse2018, 77 features ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.robust --train "cic2017=$F/cic2017_improved" \
  --test "cse2018=$F/cse2018_improved" --test-frac 0.1 --out "$R/robust77_cic2017_to_cse2018" "${COMMON[@]}"
cd "$R" && tar czf robust77_results.tgz --exclude='cache' --exclude='runs/*.parquet' \
  robust77_cse2018_to_cic2017 robust77_cic2017_to_cse2018
echo "Results packed: $R/robust77_results.tgz ($(du -h robust77_results.tgz | cut -f1))"
echo "ALL_FEATURES77_DONE $(date -u +%H:%M) UTC"
