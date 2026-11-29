#!/usr/bin/env bash
# CrossIDS - Phase 6: run Suricata offline on one CIC-IDS2017 day and summarise alerts.
#   Start:    bash ~/crossids/scripts/server/30_suricata_cic2017.sh wednesday
#   Progress: tail -n 5 /data/crossids/logs/suricata_cic2017_wednesday.log
#
# HOME_NET is set to the victim network of this dataset (192.168.10.0/24). With
# Suricata's default HOME_NET (all private ranges) the attacker address 172.16.0.1
# would count as internal, and rules written as EXTERNAL_NET -> HOME_NET could not fire.
# -k none: do not drop packets with bad checksums (normal for captured traffic).
set -euo pipefail
DAY="${1:-wednesday}"
PCAPDIR=/data/crossids/pcap/cic-ids2017
OUT=/data/crossids/alerts/suricata/cic2017/$DAY
LOG=/data/crossids/logs/suricata_cic2017_$DAY.log
HOME_NET='[192.168.10.0/24]'
RULES=/var/lib/suricata/rules/suricata.rules

if [ "${2:-}" != "--worker" ]; then
  PCAP=$(ls "$PCAPDIR" | grep -i "^$DAY" | head -n 1 || true)
  [ -n "$PCAP" ] && [ -s "$PCAPDIR/$PCAP" ] || { echo "No capture file for '$DAY' in $PCAPDIR"; exit 1; }
  mkdir -p "$OUT"
  setsid -f bash "$0" "$DAY" --worker > "$LOG" 2>&1 < /dev/null
  sleep 25
  echo "Started. Log so far:"; cat "$LOG"
  echo "Progress later: tail -n 5 $LOG"
  exit 0
fi

# ---------------- worker (detached) ----------------
PCAP="$PCAPDIR/$(ls "$PCAPDIR" | grep -i "^$DAY" | head -n 1)"
echo "Capture: $PCAP ($(stat -c %s "$PCAP") bytes)"
suricata -V
echo "Rules file: $RULES, modified $(date -u -r "$RULES" +%Y-%m-%dT%H:%MZ), $(grep -c '^alert' "$RULES") active alert rules"
echo "HOME_NET: $HOME_NET"
START=$(date +%s)
suricata -r "$PCAP" -l "$OUT" -k none -c /etc/suricata/suricata.yaml \
  --set "vars.address-groups.HOME_NET=$HOME_NET"
echo "Suricata finished in $(( $(date +%s) - START )) seconds"
ls -lh "$OUT"
grep -F '"event_type":"alert"' "$OUT/eve.json" > "$OUT/alerts.jsonl" || true
echo "alerts.jsonl: $(wc -l < "$OUT/alerts.jsonl") lines"
head -n 1 "$OUT/alerts.jsonl" | cut -c1-900
echo "--- stats ---"
grep -E 'decoder.pkts |decoder.bytes |capture.kernel_drops|detect.alert |flow.total ' "$OUT/stats.log" | tail -n 5 || true
echo "--- summary ---"
cd "$HOME/crossids" && PYTHONPATH=src "$HOME/crossids-venv/bin/python" -u -W ignore -m crossids.alerts_summary \
  --alerts "$OUT/alerts.jsonl" --out "$OUT/summary" --flows "/data/crossids/flows/cic2017_improved/$DAY.parquet"
echo DONE
