#!/usr/bin/env bash
# CrossIDS - Phase 8: third dataset, CIC-UNSW-NB15 (CICFlowMeter features of UNSW-NB15).
# Needs /data/crossids/raw/cic_unsw/CICFlowMeter_out.csv (copied from the PC).
# Waits until a running mitigate job (43_mitigate.sh) has finished, then:
#   0. converts the CSV to Parquet (crossids.prepare_cic_unsw)      about 5-10 min
#   1. train UNSW -> test CIC-IDS2017 and CSE-CIC-IDS2018 (+ within-UNSW reference)
#   2. train CIC-IDS2017     -> test UNSW
#   3. train CSE-CIC-IDS2018 -> test UNSW
# All on the 77 features the three datasets share (--common-features). About 2-3 h.
# RESUMABLE: steps that finished are skipped on a rerun; an unfinished step is redone
# from scratch (its old output is deleted first).
#   Start / resume:  bash ~/crossids/scripts/server/50_cic_unsw.sh
#   Start from zero: bash ~/crossids/scripts/server/50_cic_unsw.sh --fresh
#   Progress:        tail -n 5 /data/crossids/logs/cic_unsw.log
set -euo pipefail
F=/data/crossids/flows
R=/data/crossids/results
RAW=/data/crossids/raw/cic_unsw/CICFlowMeter_out.csv
LOG=/data/crossids/logs/cic_unsw.log
PY="$HOME/crossids-venv/bin/python"

if [ "${1:-}" != "--worker" ]; then
  [ -s "$RAW" ] || { echo "Missing $RAW - copy CICFlowMeter_out.csv from the PC first."; exit 1; }
  if pgrep -f "crossids.prepare_cic_unsw|crossids.crossds" > /dev/null; then
    echo "A conversion or cross run is already going. Progress: tail -n 5 $LOG"; exit 1
  fi
  [ -f "$LOG" ] && mv -f "$LOG" "$LOG.prev"
  setsid -f bash "$0" --worker "${1:-}" > "$LOG" 2>&1 < /dev/null
  sleep 5; echo "Started (detached). Log so far:"; cat "$LOG"
  echo "Progress later: tail -n 5 $LOG"
  exit 0
fi

cd "$HOME/crossids"; export PYTHONPATH=src
if [ "${2:-}" = "--fresh" ]; then
  echo "--fresh: deleting earlier UNSW outputs"
  rm -rf "$F/cic_unsw" "$R/cross_unsw_to_cic" "$R/cross_cic2017_to_unsw" "$R/cross_cse2018_to_unsw"
fi
"$PY" tests/test_cic_unsw.py
while pgrep -f "crossids.mitigate|43_mitigate.sh" > /dev/null; do
  echo "$(date -u +%H:%M) waiting for the mitigate job to finish..."; sleep 300
done

if [ -s "$F/cic_unsw/label_counts.csv" ]; then
  echo "=== 0. conversion already done ==="
else
  echo "=== 0. convert CIC-UNSW-NB15 ($(date -u +%H:%M) UTC) ==="
  sha256sum "$RAW" | tee -a /data/crossids/logs/checksums.txt
  "$PY" -u -W ignore -m crossids.prepare_cic_unsw --csv "$RAW" --out "$F/cic_unsw.tmp"
  rm -rf "$F/cic_unsw"; mv "$F/cic_unsw.tmp" "$F/cic_unsw"
fi

run() {   # run NAME ARGS... : skip if NAME finished before, otherwise redo from scratch
  local name=$1; shift
  if [ -f "$R/$name/DONE" ]; then echo "=== $name already done ==="; return; fi
  echo "=== $name ($(date -u +%H:%M) UTC) ==="
  rm -rf "$R/$name"
  "$PY" -u -W ignore -m crossids.crossds "$@" --common-features --out "$R/$name"
  touch "$R/$name/DONE"
}
run cross_unsw_to_cic --train "unsw=$F/cic_unsw" --test "cic2017=$F/cic2017_improved" \
  --test "cse2018=$F/cse2018_improved" --within
run cross_cic2017_to_unsw --train "cic2017=$F/cic2017_improved" --test "unsw=$F/cic_unsw"
run cross_cse2018_to_unsw --train "cse2018=$F/cse2018_improved" --test "unsw=$F/cic_unsw"

cd "$R" && tar czf cic_unsw_results.tgz cross_unsw_to_cic cross_cic2017_to_unsw cross_cse2018_to_unsw \
  -C "$F" cic_unsw/label_counts.csv cic_unsw/label_counts_by_day.csv
echo "Results packed: $R/cic_unsw_results.tgz"
echo "ALL_UNSW_DONE $(date -u +%H:%M) UTC"
