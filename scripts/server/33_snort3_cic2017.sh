#!/usr/bin/env bash
# CrossIDS - Phase 6: run Snort 3 offline on one CIC-IDS2017 day, convert its alerts,
# summarise them and match them to the labelled flows.
#   Start:    bash ~/crossids/scripts/server/33_snort3_cic2017.sh wednesday
#   Progress: tail -n 5 /data/crossids/logs/snort3_cic2017_wednesday.log
#
# Rules: Snort 3 Community ruleset (Talos, free, no registration), downloaded once and
# kept with its SHA-256 and download date. Rules that Talos ships commented out stay off.
# Built-in decoder/inspector rules are enabled, as Suricata's engine events are.
# HOME_NET = 192.168.10.0/24, EXTERNAL_NET = !HOME_NET, set in a private copy of the
# installed configuration so that all derived variables (HTTP_SERVERS etc.) follow.
# -k none: do not drop packets with bad checksums (same as the Suricata runs).
set -euo pipefail
DAY="${1:-wednesday}"
DATA="${DATA_ROOT:-/data/crossids}"
CONF_SRC="${SNORT_CONF_SRC:-/usr/local/etc/snort}"
SNORT="${SNORT_BIN:-snort}"
CODE="$HOME/crossids"
PY="$HOME/crossids-venv/bin/python"
PCAPDIR=$DATA/pcap/cic-ids2017
OUT=$DATA/alerts/snort3/cic2017/$DAY
LOG=$DATA/logs/snort3_cic2017_$DAY.log
RULEDIR=$DATA/rules/snort3-community
RULES=$RULEDIR/snort3-community-rules/snort3-community.rules
CONF=$CODE/snort_conf
NET='192.168.10.0/24'
RULES_URL=https://www.snort.org/downloads/community/snort3-community-rules.tar.gz

if [ "${2:-}" != "--worker" ]; then
  PCAP=$(ls "$PCAPDIR" | grep -i "^$DAY" | head -n 1 || true)
  [ -n "$PCAP" ] && [ -s "$PCAPDIR/$PCAP" ] || { echo "No capture file for '$DAY' in $PCAPDIR"; exit 1; }

  # --- rules, once ---
  if [ ! -s "$RULES" ]; then
    mkdir -p "$RULEDIR"
    echo "Downloading Snort 3 community rules..."
    wget -q -O "$RULEDIR/snort3-community-rules.tar.gz" "$RULES_URL"
    tar -xzf "$RULEDIR/snort3-community-rules.tar.gz" -C "$RULEDIR"
    { echo "source: $RULES_URL"; echo "downloaded_utc: $(date -u +%Y-%m-%dT%H:%MZ)";
      sha256sum "$RULEDIR/snort3-community-rules.tar.gz"; } > "$RULEDIR/SOURCE.txt"
  fi
  [ -s "$RULES" ] || { echo "Rules file not found: $RULES"; ls -R "$RULEDIR" | head; exit 1; }

  # --- private configuration copy with HOME_NET set ---
  if [ ! -f "$CONF/snort.lua" ]; then
    mkdir -p "$CONF"; cp -r "$CONF_SRC"/. "$CONF"/
    sed -i -E "s#^HOME_NET *= *'any'#HOME_NET = '$NET'#; s#^EXTERNAL_NET *= *'any'#EXTERNAL_NET = '!$NET'#" "$CONF/snort.lua"
  fi
  if ! grep -qE "^HOME_NET *= *'$NET'" "$CONF/snort.lua" || ! grep -qE "^EXTERNAL_NET *= *'!$NET'" "$CONF/snort.lua"; then
    echo "Could not set HOME_NET/EXTERNAL_NET in $CONF/snort.lua. Relevant lines:"
    grep -nE '^(HOME_NET|EXTERNAL_NET)' "$CONF/snort.lua" || true
    exit 1
  fi

  # --- configuration test ---
  if ! "$SNORT" -c "$CONF/snort.lua" -R "$RULES" --lua 'ips.enable_builtin_rules = true' -T > "$LOG.configtest" 2>&1; then
    echo "Snort configuration test FAILED. Last lines:"; tail -n 25 "$LOG.configtest"; exit 1
  fi
  echo "Configuration test passed."
  grep -iE 'rules loaded|text rules|builtin|option chains' "$LOG.configtest" | head -n 6 || true

  mkdir -p "$OUT" "$(dirname "$LOG")"
  setsid -f bash "$0" "$DAY" --worker > "$LOG" 2>&1 < /dev/null
  sleep 20
  echo "Started. Log so far:"; cat "$LOG"
  echo "Progress later: tail -n 5 $LOG"
  exit 0
fi

# ---------------- worker (detached) ----------------
PCAP="$PCAPDIR/$(ls "$PCAPDIR" | grep -i "^$DAY" | head -n 1)"
cd "$CODE"; export PYTHONPATH=src
FIELDS=$("$PY" -c 'from crossids.snort_to_eve import FIELDS; print(FIELDS)')
echo "Capture: $PCAP ($(stat -c %s "$PCAP") bytes)"
"$SNORT" -V 2>&1 | grep -E 'Version|DAQ|LuaJIT' || true
cat "$RULEDIR/SOURCE.txt"
echo "Rules file: $(grep -c '^alert' "$RULES") enabled text rules, $(grep -c '^# *alert' "$RULES") shipped disabled"
echo "HOME_NET: $NET"
rm -f "$OUT"/alert_json.txt*
START=$(date +%s)
"$SNORT" -c "$CONF/snort.lua" -R "$RULES" -r "$PCAP" -k none -A alert_json -l "$OUT" \
  --lua "ips.enable_builtin_rules = true; alert_json = { file = true, fields = '$FIELDS' }"
echo "Snort finished in $(( $(date +%s) - START )) seconds"
ls -lh "$OUT"
echo "--- first alert line ---"
head -n 1 "$OUT/alert_json.txt" | cut -c1-600
echo "--- conversion ---"
"$PY" -u -W ignore -m crossids.snort_to_eve --snort "$OUT/alert_json.txt" --out "$OUT/alerts.jsonl"
echo "--- summary ---"
"$PY" -u -W ignore -m crossids.alerts_summary --alerts "$OUT/alerts.jsonl" --out "$OUT/summary" \
  --flows "$DATA/flows/cic2017_improved/$DAY.parquet"
echo "--- matching ---"
"$PY" -u -W ignore -m crossids.match_alerts --alerts "$OUT/alerts.jsonl" \
  --flows "$DATA/flows/cic2017_improved/$DAY.parquet" --out "$OUT/matched"
echo DONE
