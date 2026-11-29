#!/usr/bin/env bash
# CrossIDS - Phase 7d: stronger label-free domain-adaptation baselines (crossids.adapt).
#   * KS feature selection at 0.1 and 0.2, per-dataset standardisation (z-score),
#     importance weighting (domain classifier), BBSE label-shift correction (+ oracle prior)
#   * 5 seeds, score histograms (ROC-AUC, PR-AUC), bootstrap CIs, Wilcoxon tests vs source
# Both directions; reuses the target split of 44_robust.sh (same pool and test flows).
# Runs detached; roughly 4-6 h in total. RESUMABLE: after a power cut just start it again.
#   Start / resume:  bash ~/crossids/scripts/server/45_adapt.sh
#   Start from zero: bash ~/crossids/scripts/server/45_adapt.sh --fresh
#   Progress:        tail -n 5 /data/crossids/logs/adapt.log
set -euo pipefail
F=/data/crossids/flows
R=/data/crossids/results
LOG=/data/crossids/logs/adapt.log
PY="$HOME/crossids-venv/bin/python"

if [ "${1:-}" != "--worker" ]; then
  if pgrep -f "crossids.(adapt|robust|mitigate|crossds)" > /dev/null; then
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
"$PY" -W ignore tests/test_adapt.py
cache_arg() { [ -d "$R/$1/cache" ] && echo "--cache $R/$1/cache" || echo ""; }
echo "=== A: train cse2018 -> test cic2017 ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.adapt --train "cse2018=$F/cse2018_improved" \
  --test "cic2017=$F/cic2017_improved" --out "$R/adapt_cse2018_to_cic2017" \
  $(cache_arg robust_cse2018_to_cic2017) $FRESH
echo "=== B: train cic2017 -> test cse2018 ($(date -u +%H:%M) UTC) ==="
"$PY" -u -W ignore -m crossids.adapt --train "cic2017=$F/cic2017_improved" \
  --test "cse2018=$F/cse2018_improved" --test-frac 0.1 --out "$R/adapt_cic2017_to_cse2018" \
  $(cache_arg robust_cic2017_to_cse2018) $FRESH
cd "$R" && tar czf adapt_results.tgz --exclude='cache' adapt_cse2018_to_cic2017 adapt_cic2017_to_cse2018
echo "Results packed: $R/adapt_results.tgz ($(du -h adapt_results.tgz | cut -f1))"
echo "ALL_ADAPT_DONE $(date -u +%H:%M) UTC"
