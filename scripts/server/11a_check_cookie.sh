#!/usr/bin/env bash
# CrossIDS - diagnose why the CIC server refuses the download. Downloads nothing.
# Run interactively:  ssh -t user@server "bash ~/11a_check_cookie.sh"
# The output contains no cookie value and is safe to share.
set -uo pipefail
ROOT="https://cicresearch.ca/CICDataset/CIC-IDS-2017"
read -r -s -p "Cookie (hidden): " C; echo
echo "Cookie length: ${#C} characters; name part: '${C%%=*}'; contains '=': $([[ $C == *=* ]] && echo yes || echo NO)"

echo "--- 1. browse.php with the cookie ---"
curl -s -m 30 -o /tmp/cic_browse.html -w "HTTP %{http_code}, %{size_download} bytes\n" -H "Cookie: $C" "$ROOT/browse.php"
sed -e 's/<[^>]*>/ /g' /tmp/cic_browse.html | tr -s ' \n' ' ' | head -c 300; echo

echo "--- 2. download.php response headers (no body) ---"
curl -s -m 30 -o /dev/null -D - -r 0-3 -H "Cookie: $C" \
  "$ROOT/download.php?file=CIC-IDS-2017%2FPCAPs%2FMonday-WorkingHours.pcap" \
  | sed -E 's/^([Ss]et-[Cc]ookie: [^=]*=).*/\1<hidden>/' | head -n 20
rm -f /tmp/cic_browse.html
