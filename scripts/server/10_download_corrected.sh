#!/usr/bin/env bash
# CrossIDS - download the corrected (improved) CIC flow datasets, about 10 GB in total.
# Runs in the background so it survives an SSH disconnect.
#   Start:    bash 10_download_corrected.sh
#   Progress: tail -n 3 /data/crossids/logs/download_corrected.log
set -euo pipefail

BASE="https://intrusion-detection.distrinet-research.be/CNS2022/Datasets"
DEST=/data/crossids/raw/corrected
LOG=/data/crossids/logs/download_corrected.log
SUMS=/data/crossids/logs/checksums.txt
mkdir -p "$DEST"

nohup bash -c "
  set -e
  cd '$DEST'
  for f in CICIDS2017_improved.zip CSECICIDS2018_improved.zip; do
    wget -c --progress=dot:giga '$BASE/'\$f
    sha256sum \$f >> '$SUMS'
  done
  echo ALL_DONE
" > "$LOG" 2>&1 &

echo "Download started in the background (PID $!)."
echo "Check progress with: tail -n 3 $LOG"
