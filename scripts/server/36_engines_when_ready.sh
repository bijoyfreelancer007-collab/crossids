#!/usr/bin/env bash
# CrossIDS - overnight helper: whenever one of the given CIC-IDS2017 days has finished
# downloading, run both engines and the comparison for it (35_engines_day.sh). Days are
# processed in the order they become ready, one at a time. A failed download is not
# given up: the download watchdog (12) may still complete it. Stops after LIMIT_H hours.
#   Start:    bash ~/crossids/scripts/server/36_engines_when_ready.sh tuesday thursday friday
#   Progress: cat /data/crossids/logs/engines_when_ready.log
set -euo pipefail
D="${DATA_ROOT:-/data/crossids}"; S="${SCRIPTS:-$HOME/crossids/scripts/server}"
LOG=$D/logs/engines_when_ready.log
if [ "${1:-}" != "--worker" ]; then
  [ $# -gt 0 ] || { echo "give days, e.g. tuesday thursday friday"; exit 1; }
  # stop an earlier copy of this helper so that no day is processed twice
  if pkill -f "36_engines_when_ready.sh --worker"; then echo "Stopped an earlier copy of this helper."; sleep 1; fi
  setsid -f bash "$0" --worker "$@" > "$LOG" 2>&1 < /dev/null
  echo "Started (detached). Progress: cat $LOG"; exit 0
fi
shift
pending=("$@")
END=$(( $(date +%s) + ${LIMIT_H:-24} * 3600 ))
while [ ${#pending[@]} -gt 0 ] && [ "$(date +%s)" -lt "$END" ]; do
  still=()
  for DAY in "${pending[@]}"; do
    f=$(ls "$D/pcap/cic-ids2017" | grep -i "^$DAY" | grep -v -e '\.partial' -e '\.bad' | head -n 1 || true)
    if [ -n "$f" ] && grep -qs "FINISHED $f " "$D"/logs/cic2017_*.log; then
      echo "$(date -u +%H:%M) running engines for $DAY"
      bash "$S/35_engines_day.sh" "$DAY" --worker || echo "$(date -u +%H:%M) engines for $DAY FAILED - see $D/logs/*_$DAY.log"
    else
      still+=("$DAY")
    fi
  done
  pending=("${still[@]+"${still[@]}"}")
  [ ${#pending[@]} -gt 0 ] && { echo "$(date -u +%H:%M) waiting for: ${pending[*]}"; sleep "${POLL:-300}"; }
done
[ ${#pending[@]} -eq 0 ] && echo "ALL_DAYS_DONE $(date -u +%H:%M)" || echo "TIMEOUT, not processed: ${pending[*]}"
