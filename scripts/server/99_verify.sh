#!/usr/bin/env bash
# CrossIDS - print the version of every tool. Changes nothing.
# Run: bash 99_verify.sh
echo "== Python packages =="
"$HOME/crossids-venv/bin/python" - <<'PY'
import importlib
for m in ("numpy","pandas","pyarrow","sklearn","xgboost","lightgbm","matplotlib"):
    try:
        print(f"{m:12s} {importlib.import_module(m).__version__}")
    except Exception as e:
        print(f"{m:12s} MISSING ({e})")
PY
echo "== Suricata =="; (command -v suricata >/dev/null && suricata -V) || echo "not installed"
echo "== Snort 3 ==";  ([ -x /usr/local/bin/snort ] && /usr/local/bin/snort -V 2>&1 | grep -E 'Version|DAQ') || echo "not installed"
echo "== Zeek ==";     ([ -x /opt/zeek/bin/zeek ] && /opt/zeek/bin/zeek --version) || echo "not installed"
echo "== Disk ==";     df -h --output=size,avail,target / | tail -n 1
