#!/usr/bin/env bash
# CrossIDS - Phase 7c: reviewer controls (crossids.robust).
#   * score histograms -> ROC-AUC, PR-AUC, any threshold; threshold re-tuned on target labels
#   * target-only training; label budgets 100/250/500/1000; early-day labels scored on later days
#   * 10 seeds, flow-level and seed-level bootstrap CIs, Wilcoxon signed-rank tests
# Both directions. Runs detached; roughly 10-14 h in total (A is much faster than B).
# RESUMABLE: after a power cut just start it again; finished runs are skipped.
#   Start / resume:  bash ~/crossids/scripts/server/44_robust.sh
#   Start from zero: bash ~/crossids/scripts/server/44_robust.sh --fresh
#   Progress:        tail -n 5 /data/crossids/logs/robust.log
#   A: train CSE-CIC-IDS2018 -> test CIC-IDS2017 (all test flows)
#   B: train CIC-IDS2017     -> test CSE-CIC-IDS2018 (10% of connections, chosen by hash)
set -euo pipefail
F=/data/crossids/flows
R=/data/crossids/results
LOG=/data/crossids/logs/robust.log
PY="$HOME/crossids-venv/bin/python"

if [ "${1:-}" != "--worker" ]; then
  if pgrep -f "crossids.(robust|mitigate|crossds)" > /dev/null; then
    echo "Another CrossIDS run is still going (robust, mitigate or crossds). Check: pgrep -af crossids"; exit 1
  fi
  [ -f "$LOG" ] && mv -f "$LOG" "$LOG.prev"
  setsid -f bash "$0" --worker "${1:-}" > "$LOG" 2>&1 < /dev/null
  sleep 5; echo "Started (detached). Log so far:"; cat "$LOG"
  echo "Progress later: tail -n 5 $LOG"
  exit 0
fi

FRESH=""; [ "${2:-}" = "--fresh" ] && FRESH="--fresh"
cd "$HOME/crossids"; export PYTHONPATH=src
"$PY" -W ignore tests/test_robust.py
echo "=== A: train cse2018 -> test cic2017 ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.robust --train "cse2018=$F/cse2018_improved" \
  --test "cic2017=$F/cic2017_improved" --out "$R/robust_cse2018_to_cic2017" $FRESH
echo "=== B: train cic2017 -> test cse2018 ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.robust --train "cic2017=$F/cic2017_improved" \
  --test "cse2018=$F/cse2018_improved" --test-frac 0.1 --out "$R/robust_cic2017_to_cse2018" $FRESH
cd "$R" && tar czf robust_results.tgz --exclude='cache' robust_cse2018_to_cic2017 robust_cic2017_to_cse2018
echo "Results packed: $R/robust_results.tgz ($(du -h robust_results.tgz | cut -f1))"
echo "ALL_ROBUST_DONE $(date -u +%H:%M) UTC"
