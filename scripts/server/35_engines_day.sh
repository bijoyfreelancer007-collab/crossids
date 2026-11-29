#!/usr/bin/env bash
# CrossIDS - run Suricata and Snort 3 on one CIC-IDS2017 day, one after the other, then
# re-match both and compare. Runs detached. Needs the day's capture file to be complete.
#   Start:    bash ~/crossids/scripts/server/35_engines_day.sh monday
#   Progress: tail -n 3 /data/crossids/logs/engines_monday.log
set -euo pipefail
DAY="${1:?give a day, e.g. monday}"
D=/data/crossids; S="$HOME/crossids/scripts/server"
LOG=$D/logs/engines_$DAY.log
if [ "${2:-}" != "--worker" ]; then
  f=$(ls "$D/pcap/cic-ids2017" | grep -i "^$DAY" | head -n 1 || true)
  grep -qs "FINISHED $f " "$D"/logs/cic2017_*.log || [ "$DAY" = wednesday ] || { echo "Capture for $DAY is not finished yet."; exit 1; }
  setsid -f bash "$0" "$DAY" --worker > "$LOG" 2>&1 < /dev/null
  echo "Started (detached). Progress: tail -n 3 $LOG"; exit 0
fi
mkdir -p "$D/alerts/suricata/cic2017/$DAY" "$D/alerts/snort3/cic2017/$DAY"
echo "suricata start $(date -u +%H:%M)"
bash "$S/30_suricata_cic2017.sh" "$DAY" --worker > "$D/logs/suricata_cic2017_$DAY.log" 2>&1
echo "snort3 start $(date -u +%H:%M)"
bash "$S/33_snort3_cic2017.sh" "$DAY" --worker > "$D/logs/snort3_cic2017_$DAY.log" 2>&1
echo "compare start $(date -u +%H:%M)"
bash "$S/34_rematch_compare.sh" "$DAY" > "$D/logs/compare_$DAY.log" 2>&1
echo "ENGINES_DONE $DAY $(date -u +%H:%M)"
