#!/usr/bin/env bash
# CrossIDS - re-match Suricata and Snort 3 alerts for one day with the current code and
# the signature map, then print a side-by-side comparison.
#   Run: bash ~/crossids/scripts/server/34_rematch_compare.sh wednesday
# The signature map lives in ~/crossids/configs/signature_attack_map.csv. Rows marked
# status=reviewed are kept; all others are re-drafted from the signatures that fired.
set -euo pipefail
DAY="${1:-wednesday}"
DATA="${DATA_ROOT:-/data/crossids}"
CODE="$HOME/crossids"; PY="$HOME/crossids-venv/bin/python"
cd "$CODE"; export PYTHONPATH=src
FLOWS=$DATA/flows/cic2017_improved/$DAY.parquet
S=$DATA/alerts/suricata/cic2017/$DAY
N=$DATA/alerts/snort3/cic2017/$DAY
MAP=$CODE/configs/signature_attack_map.csv
RES=$DATA/results/engines_cic2017_$DAY
mkdir -p "$RES" "$(dirname "$MAP")"

"$PY" tests/test_match_alerts.py
"$PY" tests/test_snort_to_eve.py

echo "=== Signature map ==="
MATCHED_ARGS=()
for d in "$DATA"/alerts/suricata/cic2017/*/matched; do [ -f "$d/signature_tiers.csv" ] && MATCHED_ARGS+=(--matched "suricata=$d"); done
for d in "$DATA"/alerts/snort3/cic2017/*/matched;   do [ -f "$d/signature_tiers.csv" ] && MATCHED_ARGS+=(--matched "snort3=$d"); done
"$PY" -u -W ignore -m crossids.draft_signature_map "${MATCHED_ARGS[@]}" --out "$MAP"

for X in "$S" "$N"; do
  "$PY" -u -W ignore -m crossids.match_alerts --alerts "$X/alerts.jsonl" --flows "$FLOWS" \
    --out "$X/matched" --signature-map "$MAP" > "$X/match_final.txt"
  echo "matched: $X ($(grep -m1 'Signature map' "$X/match_final.txt"))"
done

echo
echo "=== Suricata vs Snort 3, $DAY ==="
"$PY" - "$S/matched" "$N/matched" "$RES" <<'PYEOF'
import sys
import pandas as pd
s_dir, n_dir, res = sys.argv[1:4]
pd.set_option("display.width", 250)
def load(d, name):
    c = pd.read_csv(f"{d}/detection_by_label_connection.csv").set_index("Label")
    e = pd.read_csv(f"{d}/detection_by_episode.csv")
    e = e[e["episode"] == 1].set_index("Label")
    out = pd.DataFrame({f"{name} T1on": c["T1on"], f"{name} T1": c["T1"], f"{name} T2": c["T2"]})
    delay = pd.DataFrame({f"{name} first T1on (s)": e["T1on_delay_s"], f"{name} first T2 (s)": e["T2_delay_s"]})
    return c["connections"], out, delay
conns, s, sd = load(s_dir, "Suricata")
_, n, nd = load(n_dir, "Snort")
tab = pd.concat([conns, s, n], axis=1).sort_values("connections", ascending=False)
tab.to_csv(f"{res}/connections_detected.csv")
pct = tab.copy()
for c in tab.columns[1:]:
    pct[c] = (100 * tab[c] / tab["connections"]).round(2)
pct.to_csv(f"{res}/connections_detected_pct.csv")
print("Connections with at least one alert (count):")
print(tab.to_string())
print("\nThe same as % of connections (BENIGN row = false-alarm rate):")
print(pct.to_string())
d = pd.concat([sd, nd], axis=1)
d.to_csv(f"{res}/first_alert_delay.csv")
print("\nSeconds from the start of each attack episode to the first alert:")
print(d.to_string())
PYEOF
echo COMPARE_DONE
