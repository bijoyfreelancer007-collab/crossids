#!/usr/bin/env bash
# CrossIDS - review weakness 6: complete the signature -> attack-family map for all five
# CIC-IDS2017 days and re-match every day's Suricata and Snort 3 alerts with it.
#   1) re-drafts configs/signature_attack_map.csv from the threat signatures that fired on ANY day
#      (rows with status=reviewed are kept unchanged), via 34_rematch_compare.sh per day;
#   2) packs the map and the per-day evidence into /data/crossids/results/sigmap_review.tgz.
# After you have reviewed the map (status=reviewed in every row), copy it back to
# ~/crossids/configs/signature_attack_map.csv and run this script once more: the final T1on
# numbers then use only reviewed rows.
# Runs detached; usually under 1 h.
#   Start:     bash ~/crossids/scripts/server/47_sigmap_review.sh
#   Progress:  tail -n 5 /data/crossids/logs/sigmap.log
set -euo pipefail
DATA="${DATA_ROOT:-/data/crossids}"
LOG=$DATA/logs/sigmap.log
CODE="$HOME/crossids"

if [ "${1:-}" != "--worker" ]; then
  if pgrep -f "crossids.(match_alerts|draft_signature_map)" > /dev/null; then
    echo "Alert matching is already running. Check: pgrep -af crossids"; exit 1
  fi
  [ -f "$LOG" ] && mv -f "$LOG" "$LOG.prev"
  setsid -f bash "$0" --worker > "$LOG" 2>&1 < /dev/null
  sleep 5; echo "Started (detached). Log so far:"; cat "$LOG"
  echo "Progress later: tail -n 5 $LOG"
  exit 0
fi

DAYS=()
for d in monday tuesday wednesday thursday friday; do
  if [ -f "$DATA/alerts/suricata/cic2017/$d/alerts.jsonl" ] && [ -f "$DATA/alerts/snort3/cic2017/$d/alerts.jsonl" ]; then
    DAYS+=("$d")
  else
    echo "skip $d: alerts of one engine are missing"
  fi
done
# pass 1 drafts the map from every day's matched/ folder; pass 2 re-matches all days with the full map
for pass in 1 2; do
  for d in "${DAYS[@]}"; do
    echo "=== pass $pass: $d ($(date -u +%H:%M) UTC) ==="
    bash "$CODE/scripts/server/34_rematch_compare.sh" "$d" | grep -E "Signature map|matched:|COMPARE_DONE"
  done
done

ST=$DATA/results/sigmap_review; rm -rf "$ST"; mkdir -p "$ST"
cp "$CODE/configs/signature_attack_map.csv" "$ST/"
for d in "${DAYS[@]}"; do
  cp -r "$DATA/results/engines_cic2017_$d" "$ST/engines_$d"
  for e in suricata snort3; do
    m=$DATA/alerts/$e/cic2017/$d/matched; o=$ST/matched/$e/$d; mkdir -p "$o"
    for f in signatures_by_label signature_tiers unmapped_threat_signatures detection_by_label_connection \
             detection_by_episode alert_matching_by_tier; do
      [ -f "$m/$f.csv" ] && cp "$m/$f.csv" "$o/"
    done
  done
done
cd "$DATA/results" && tar czf sigmap_review.tgz sigmap_review
echo "Packed: $DATA/results/sigmap_review.tgz ($(du -h sigmap_review.tgz | cut -f1))"
grep -c ",draft," "$ST/signature_attack_map.csv" | xargs echo "draft rows still to review:"
echo "ALL_SIGMAP_DONE $(date -u +%H:%M) UTC"
