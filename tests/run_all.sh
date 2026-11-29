#!/usr/bin/env bash
# Run every test on synthetic data (about 1-2 minutes). Usage: bash tests/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/crossids-venv/bin/python}"; [ -x "$PY" ] || PY=python3
export PYTHONPATH=src
for t in tests/test_*.py; do echo "--- $t"; "$PY" -W ignore "$t"; done
echo "ALL_TESTS_PASSED"
