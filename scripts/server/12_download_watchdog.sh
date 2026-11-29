#!/usr/bin/env bash
# CrossIDS - keep the CIC-IDS2017 PCAP download going until all five files are finished.
# Every 10 minutes: if no download is running and files are still missing, it restarts
# 11_download_cic2017_pcap.sh, which skips finished files and resumes partial ones. It
# never touches a download that is running.
#
# Run interactively once:  ssh -t user@server "bash ~/crossids/scripts/server/12_download_watchdog.sh"
#   (asks for the CIC "Token" cookie value; run it again later to replace an expired one)
# Progress:                cat /data/crossids/logs/download_watchdog.log
#
# The cookie value is kept in ~/.cic_token (readable only by you) while the watchdog
# runs, and deleted when all files are finished or the time limit is reached.
set -euo pipefail
D="${DATA_ROOT:-/data/crossids}"
S="${SCRIPTS:-$HOME/crossids/scripts/server}"
TOKEN_FILE="${TOKEN_FILE:-$HOME/.cic_token}"
LOG=$D/logs/download_watchdog.log
PIDFILE=$D/logs/download_watchdog.pid
POLL="${POLL:-600}"
LIMIT_H="${LIMIT_H:-20}"
FILES="Monday-WorkingHours.pcap Tuesday-WorkingHours.pcap Wednesday-workingHours.pcap Thursday-WorkingHours.pcap Friday-WorkingHours.pcap"

if [ "${1:-}" != "--worker" ]; then
  read -r -p "CIC cookie value (Token): " v
  v=$(printf '%s' "$v" | tr -d ' \r\n'); v=${v#Token=}
  [ -n "$v" ] || { echo "Nothing pasted."; exit 1; }
  ( umask 077; printf '%s' "$v" > "$TOKEN_FILE" )
  echo "Token saved (${#v} characters) to $TOKEN_FILE, readable only by $(id -un)."
  if [ -s "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "Watchdog already running; it will use the new token at its next restart."; exit 0
  fi
  mkdir -p "$D/logs"
  setsid -f bash "$0" --worker > "$LOG" 2>&1 < /dev/null
  sleep 2; echo "Watchdog started. Progress: cat $LOG"; exit 0
fi

echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"' EXIT
finished() { grep -qs "FINISHED $1 " "$D"/logs/cic2017_*.log; }
END=$(( $(date +%s) + LIMIT_H * 3600 ))
while [ "$(date +%s)" -lt "$END" ]; do
  missing=""
  for f in $FILES; do finished "$f" || missing="$missing $f"; done
  if [ -z "$missing" ]; then
    rm -f "$TOKEN_FILE"; echo "$(date -u +%H:%M) WATCHDOG_DONE: all files finished; token deleted"; exit 0
  fi
  if pgrep -f "cicresearch.ca/CICDataset" > /dev/null; then
    echo "$(date -u +%H:%M) download running; still missing:$missing"
  else
    echo "$(date -u +%H:%M) no download running; missing:$missing -> restarting"
    if CIC_COOKIE_FILE="$TOKEN_FILE" DATA_ROOT="$D" bash "$S/11_download_cic2017_pcap.sh" > "$D/logs/watchdog_restart.log" 2>&1; then
      echo "$(date -u +%H:%M) restarted: $(grep -m1 -e 'Pre-check' "$D/logs/watchdog_restart.log")"
    else
      echo "$(date -u +%H:%M) RESTART FAILED: $(grep -m1 -e 'Pre-check' -e 'Server said' "$D/logs/watchdog_restart.log" || tail -n 1 "$D/logs/watchdog_restart.log")"
      echo "      If the token expired: fill in the CIC form again and re-run 12_download_watchdog.sh"
    fi
  fi
  sleep "$POLL"
done
rm -f "$TOKEN_FILE"; echo "$(date -u +%H:%M) WATCHDOG_TIMEOUT after ${LIMIT_H} h; token deleted"
