#!/usr/bin/env bash
# CrossIDS - download ONE CIC-IDS2017 capture in parallel with the running sequential
# download, using a SECOND CIC registration (a second "Token"). The CIC server serves
# one file at a time per session, so a second session can roughly double throughput if
# the bottleneck is the single long-distance connection.
#
# Run interactively:  ssh -t user@server "bash ~/crossids/scripts/server/13_download_parallel.sh Friday-WorkingHours.pcap"
# Progress:           tail -n 3 /data/crossids/logs/cic2017_alt.log; ls -lh /data/crossids/pcap/cic-ids2017
#
# The file is written as <name>.alt. When complete and verified it is logged as FINISHED
# (so the sequential job and the watchdog skip it), moved into place, and any sequential
# wget that has meanwhile started on the same file is stopped. The second token is kept
# in ~/.cic_token2 (mode 600) and deleted at the end.
set -euo pipefail
F="${1:?give the file name, e.g. Friday-WorkingHours.pcap}"
D="${DATA_ROOT:-/data/crossids}"
DEST=$D/pcap/cic-ids2017; LOGDIR=$D/logs; LOG=$LOGDIR/cic2017_alt.log; SUMS=$LOGDIR/checksums.txt
BASE="https://cicresearch.ca/CICDataset/CIC-IDS-2017/download.php?file=CIC-IDS-2017%2FPCAPs%2F"
TOK2="${TOKEN2_FILE:-$HOME/.cic_token2}"
MAGICS="d4c3b2a1 a1b2c3d4 4d3cb2a1 a1b23c4d 0a0d0d0a"

if [ "${2:-}" != "--worker" ]; then
  grep -qs "FINISHED $F " "$LOGDIR"/cic2017_*.log && { echo "$F is already finished."; exit 0; }
  read -r -p "SECOND CIC cookie value (Token from a new registration): " v
  v=$(printf '%s' "$v" | tr -d ' \r\n'); v=${v#Token=}
  [ -n "$v" ] || { echo "Nothing pasted."; exit 1; }
  if [ -r "$HOME/.cic_token" ] && [ "$v" = "$(cat "$HOME/.cic_token")" ]; then
    echo "This is the SAME token as the running download; the server would queue it. Register again in a private/incognito browser window and use that token."; exit 1
  fi
  t0=$(date +%s)
  magic=$( (curl -sL -m 45 -H "Cookie: Token=$v" "${BASE}$F" || true) | head -c 4 | od -An -tx1 | tr -d ' \n')
  case " $MAGICS " in *" $magic "*) echo "Pre-check OK in $(( $(date +%s) - t0 )) s: second session is served in parallel." ;;
    *) echo "Pre-check FAILED (first bytes '$magic' after $(( $(date +%s) - t0 )) s). Either the token is not valid or the server does not serve a second session in parallel. Nothing started."; exit 1 ;; esac
  ( umask 077; printf '%s' "$v" > "$TOK2" )
  setsid -f bash "$0" "$F" --worker >> "$LOG" 2>&1 < /dev/null
  sleep 15; echo "Started. $(ls -lh "$DEST/$F.alt" 2>/dev/null | awk '{print $5, $9}')"
  echo "Progress: tail -n 3 $LOG"; exit 0
fi

# ---------------- worker ----------------
trap 'rm -f "$TOK2"' EXIT
cd "$DEST"
CK="Token=$(cat "$TOK2")"
ok=0
for attempt in 1 2 3 4 5 6; do
  echo "ALT START $F attempt $attempt $(date -u +%H:%M:%S)"
  if wget -c --tries=3 --waitretry=60 --progress=dot:giga --header="Cookie: $CK" -O "$F.alt" "${BASE}$F"; then ok=1; break; fi
  sleep 120
done
[ $ok = 1 ] || { echo "ALT FAILED $F - the sequential download will fetch it as usual"; exit 1; }
m=$(head -c 4 "$F.alt" | od -An -tx1 | tr -d ' \n')
case " $MAGICS " in *" $m "*) ;; *) echo "ALT NOT A CAPTURE FILE (first bytes $m) - moved to $F.alt.bad"; mv "$F.alt" "$F.alt.bad"; exit 1 ;; esac
size=$(stat -c %s "$F.alt")
{ sha256sum "$F.alt" | sed "s/$F.alt/$F/"; md5sum "$F.alt" | sed "s/$F.alt/$F/"; } >> "$SUMS"
echo "FINISHED $F magic=$m size=$size $(date -u +%H:%M:%S) (parallel session)"
mv -f "$F.alt" "$F"
if pkill -f "^wget .*PCAPs%2F$F"; then echo "stopped the sequential wget that had started on $F; it will find the file complete"; fi
echo "ALT_DONE $F"
