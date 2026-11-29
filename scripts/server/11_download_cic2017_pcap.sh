#!/usr/bin/env bash
# CrossIDS - download the five CIC-IDS2017 PCAP files (about 52 GB) from the official
# CIC server. The server only serves files to a browser session that has submitted the
# registration form, so this script asks for that session's cookie value (cookie name: Token).
#
# Run interactively:  ssh -t user@server "bash ~/11_download_cic2017_pcap.sh"
# Progress:           grep -h FINISHED /data/crossids/logs/cic2017_*.log; ls -lh /data/crossids/pcap/cic-ids2017
#
# Non-interactive use (by 12_download_watchdog.sh): set CIC_COOKIE_FILE to a file that
# holds the cookie value; it is then read from there instead of being asked for.
# Files are downloaded one after another in a single background job.
set -euo pipefail

BASE="https://cicresearch.ca/CICDataset/CIC-IDS-2017/download.php?file=CIC-IDS-2017%2FPCAPs%2F"
D="${DATA_ROOT:-/data/crossids}"
DEST=$D/pcap/cic-ids2017
LOGDIR=$D/logs
SUMS=$LOGDIR/checksums.txt
FILES="Monday-WorkingHours.pcap Tuesday-WorkingHours.pcap Wednesday-workingHours.pcap Thursday-WorkingHours.pcap Friday-WorkingHours.pcap"
mkdir -p "$DEST"

if [ -n "${CIC_COOKIE_FILE:-}" ] && [ -r "$CIC_COOKIE_FILE" ]; then
  CIC_VALUE=$(cat "$CIC_COOKIE_FILE")
else
  echo "Paste the cookie VALUE from the browser (the Value column only) and press Enter."
  read -r -p "Cookie value: " CIC_VALUE
fi
CIC_VALUE=$(printf '%s' "$CIC_VALUE" | tr -d ' \r\n')
[ -n "$CIC_VALUE" ] || { echo "Nothing was pasted. Try right-click or Ctrl+Shift+V to paste."; exit 1; }
# The CIC server names its session cookie "Token". A full name=value string also works.
case "$CIC_VALUE" in *=*) CIC_COOKIE="$CIC_VALUE" ;; *) CIC_COOKIE="Token=$CIC_VALUE" ;; esac
CIC_NAME=${CIC_COOKIE%%=*}; CIC_VAL=${CIC_COOKIE#*=}
echo "Using cookie '$CIC_NAME' with a value of ${#CIC_VAL} characters."

# --- pre-check: first 4 bytes must be a pcap / pcapng magic number ---
magic=$( (curl -sL -m 60 -H "Cookie: $CIC_COOKIE" "${BASE}Monday-WorkingHours.pcap" || true) | head -c 4 | od -An -tx1 | tr -d ' \n')
case "$magic" in
  d4c3b2a1|a1b2c3d4|4d3cb2a1|a1b23c4d|0a0d0d0a) echo "Pre-check OK: server returns a capture file (magic $magic)." ;;
  *) echo "Pre-check FAILED (first bytes: '$magic'). Server said:"
     (curl -sL -m 30 -H "Cookie: $CIC_COOKIE" "${BASE}Monday-WorkingHours.pcap" || true) | head -c 300; echo
     echo "Nothing downloaded."
     exit 1 ;;
esac

export CIC_COOKIE
# The CIC server serves one file per session at a time; parallel requests end in
# "504 Gateway Timeout". So: ONE detached job that downloads the files one after
# another, skipping any file already logged as FINISHED.
SEQLOG="$LOGDIR/cic2017_sequential.log"
setsid -f bash -c "
  cd '$DEST'
  for f in $FILES; do
    if grep -qs \"FINISHED \$f \" '$LOGDIR'/cic2017_*.log; then echo \"SKIP \$f (already finished)\"; continue; fi
    ok=0
    for attempt in 1 2 3 4 5 6; do
      echo \"START \$f attempt \$attempt \$(date -u +%H:%M:%S)\"
      if wget -c --tries=3 --waitretry=60 --progress=dot:giga --header=\"Cookie: \$CIC_COOKIE\" -O \"\$f\" '${BASE}'\"\$f\"; then ok=1; break; fi
      if tail -n 40 '$SEQLOG' | grep -q 'does not support continued downloads'; then
        echo \"RESUME REFUSED \$f - keeping partial as \$f.partial and starting again\"; [ -f \"\$f\" ] && mv \"\$f\" \"\$f.partial\"
      fi
      if tail -n 40 '$SEQLOG' | grep -q 'ERROR 403'; then echo \"HTTP 403 for \$f - the CIC session (Token) may have expired\"; fi
      sleep 120
    done
    if [ \$ok = 1 ]; then
      m=\$(head -c 4 \"\$f\" | od -An -tx1 | tr -d ' \n')
      case \"\$m\" in d4c3b2a1|a1b2c3d4|4d3cb2a1|a1b23c4d|0a0d0d0a) ;;
        *) echo \"NOT A CAPTURE FILE \$f (first bytes \$m) - moved to \$f.bad\"; mv \"\$f\" \"\$f.bad\"; ok=0 ;; esac
    fi
    if [ \$ok = 1 ]; then
      echo \"FINISHED \$f magic=\$m size=\$(stat -c %s \"\$f\") \$(date -u +%H:%M:%S)\"
      { sha256sum \"\$f\"; md5sum \"\$f\"; } >> '$SUMS'
    else
      echo \"FAILED \$f\"
    fi
  done
  echo ALL_DONE
" >> "$SEQLOG" 2>&1 < /dev/null

echo "Waiting 15 seconds to confirm the download is running..."
sleep 15
grep -h -e SKIP -e START "$SEQLOG" | tail -n 6
ls -lh "$DEST"
echo "wget processes running: $(pgrep -c wget || true)"
echo "Progress later: grep -h -e START -e FINISHED -e FAILED -e ALL_DONE $SEQLOG; ls -lh $DEST"
