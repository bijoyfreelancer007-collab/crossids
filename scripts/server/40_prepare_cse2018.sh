#!/usr/bin/env bash
# CrossIDS - Phase 5 prep: convert the improved CSE-CIC-IDS2018 release to Parquet.
# First prints the zip contents and checks that its columns equal those of the improved
# CIC-IDS2017 data (same corrected CICFlowMeter), then converts in the background.
#   Start:    bash ~/crossids/scripts/server/40_prepare_cse2018.sh
#   Progress: cat /data/crossids/logs/prepare_cse2018.log
set -euo pipefail
ZIP=/data/crossids/raw/corrected/CSECICIDS2018_improved.zip
OUT=/data/crossids/flows/cse2018_improved
LOG=/data/crossids/logs/prepare_cse2018.log
REF=/data/crossids/flows/cic2017_improved/monday.parquet
PY="$HOME/crossids-venv/bin/python"
cd "$HOME/crossids"; export PYTHONPATH=src

echo "=== zip contents ==="
unzip -l "$ZIP" | sed -n '1,40p'
echo "=== column check against CIC-IDS2017 improved ==="
"$PY" - "$ZIP" "$REF" <<'PYEOF'
import io, sys, zipfile
import pyarrow.parquet as pq
zp, ref = sys.argv[1:3]
with zipfile.ZipFile(zp) as z:
    first = sorted(m for m in z.namelist() if m.lower().endswith(".csv"))[0]
    with z.open(first) as fh:
        head = io.TextIOWrapper(fh, encoding="utf-8").readline().strip().split(",")
head = [c.strip() for c in head]
ref_cols = pq.ParquetFile(ref).schema_arrow.names
print(f"first CSV: {first}; {len(head)} columns (CIC-IDS2017 improved: {len(ref_cols)})")
print("missing compared with 2017:", [c for c in ref_cols if c not in head] or "none")
print("extra compared with 2017:  ", [c for c in head if c not in ref_cols] or "none")
print("same order:", head == ref_cols)
PYEOF
df -h /data | tail -n 1
mkdir -p "$OUT"
setsid -f "$PY" -u -W ignore -m crossids.prepare_cic2017 --zip "$ZIP" --out "$OUT" > "$LOG" 2>&1 < /dev/null
sleep 30
echo "=== started; log so far ==="
cat "$LOG"
echo "Progress later: cat $LOG"
