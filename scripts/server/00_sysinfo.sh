#!/usr/bin/env bash
# CrossIDS - step 0: print server specs. Changes nothing on the system.
# Usage: bash 00_sysinfo.sh | tee sysinfo.txt
echo "== OS =="; . /etc/os-release && echo "$PRETTY_NAME"; uname -r
echo "== CPU =="; lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core'
echo "== RAM =="; free -h | sed -n '1,2p'
echo "== Disk =="; df -h --output=source,size,avail,target -x tmpfs -x devtmpfs
echo "== GPU =="; (command -v nvidia-smi >/dev/null && nvidia-smi -L) || echo "no NVIDIA GPU detected"
echo "== Network =="; ip -br addr | grep -v '^lo'
