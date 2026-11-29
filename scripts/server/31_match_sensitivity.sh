#!/usr/bin/env bash
# CrossIDS - how much do the matching results depend on the time tolerance?
# Re-runs the alert-to-flow matching for several tolerances and prints a comparison.
#   Run: bash ~/crossids/scripts/server/31_match_sensitivity.sh wednesday
set -euo pipefail
DAY="${1:-wednesday}"
BASE=/data/crossids/alerts/suricata/cic2017/$DAY
FLOWS=/data/crossids/flows/cic2017_improved/$DAY.parquet
PY="$HOME/crossids-venv/bin/python"
cd "$HOME/crossids"; export PYTHONPATH=src

for TOL in 0 5 60; do
  "$PY" -u -W ignore -m crossids.match_alerts --alerts "$BASE/alerts.jsonl" --flows "$FLOWS" \
     --out "$BASE/matched_tol$TOL" --tolerance "$TOL" > "$BASE/matched_tol$TOL.txt"
  echo "tolerance $TOL s done"
done

echo
echo "=== Comparison across tolerances ==="
"$PY" - "$BASE" <<'PYEOF'
import sys
import pandas as pd
base = sys.argv[1]
runs = {"0": "matched_tol0", "1": "matched", "5": "matched_tol5", "60": "matched_tol60"}
rows, per = [], {}
for tol, d in runs.items():
    acc = pd.read_csv(f"{base}/{d}/alert_matching_by_tier.csv").set_index("tier")
    rows.append({"tolerance_s": tol, **{f"unmatched_{t}": int(acc.loc[t, "unmatched"]) for t in acc.index}})
    det = pd.read_csv(f"{base}/{d}/detection_by_label.csv").set_index("Label")
    per[tol] = det
print("Unmatched alerts by tier:")
print(pd.DataFrame(rows).to_string(index=False))
for level in ("T1", "T2", "T3"):
    tab = pd.DataFrame({f"tol {t}s": per[t][level] for t in runs})
    tab.insert(0, "flows", per["1"]["flows"])
    print(f"\nFlows detected at {level}, by tolerance:")
    print(tab.sort_values("flows", ascending=False).to_string())
PYEOF
echo SENSITIVITY_DONE
