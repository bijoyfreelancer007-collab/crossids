#!/usr/bin/env bash
# CrossIDS - look at how Suricata timestamps its alerts. Read-only.
#   Run: bash ~/crossids/scripts/server/32_inspect_alert_fields.sh wednesday
set -uo pipefail
DAY="${1:-wednesday}"
A=/data/crossids/alerts/suricata/cic2017/$DAY/alerts.jsonl
echo "=== pkt_src values over all alerts ==="
grep -o '"pkt_src":"[^"]*"' "$A" | sort | uniq -c | sort -rn
echo
echo "=== pkt_src for selected signatures ==="
for SID in 2014103 2018377 2221036 2221035 2221010 2210044 2200074; do
  printf '%s: ' "$SID"
  grep -F "\"signature_id\":$SID," "$A" | grep -o '"pkt_src":"[^"]*"' | sort | uniq -c | sort -rn | tr '\n' ' '
  echo
done
echo
echo "=== all alerts of sid 2014103 (DoS tool rule), payload fields removed ==="
grep -F '"signature_id":2014103,' "$A" | "$HOME/crossids-venv/bin/python" -c '
import json, sys
for line in sys.stdin:
    e = json.loads(line)
    f = e.get("flow", {})
    print(json.dumps({"alert_time": e.get("timestamp"), "pkt_src": e.get("pkt_src"),
                      "src": "%s:%s" % (e.get("src_ip"), e.get("src_port")),
                      "dst": "%s:%s" % (e.get("dest_ip"), e.get("dest_port")),
                      "flow_id": e.get("flow_id"), "flow_start": f.get("start"),
                      "flow_keys": sorted(f.keys()), "top_keys": sorted(e.keys())}))
'
echo
echo "=== one alert of sid 2221036, same reduction ==="
grep -F -m 3 '"signature_id":2221036,' "$A" | "$HOME/crossids-venv/bin/python" -c '
import json, sys
for line in sys.stdin:
    e = json.loads(line); f = e.get("flow", {})
    print(json.dumps({"alert_time": e.get("timestamp"), "pkt_src": e.get("pkt_src"),
                      "flow_start": f.get("start"), "flow_id": e.get("flow_id")}))
'
echo INSPECT_DONE
