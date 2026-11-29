#!/usr/bin/env bash
# CrossIDS - step 1: base packages, data directory, Python environment.
# Run on the fresh Ubuntu server as a user with sudo:  bash 01_base.sh
# Suricata, Zeek and Snort 3 are installed by a later script, once the Ubuntu
# version is known (their install method differs between releases).
set -euo pipefail

DATA_DIR=/data/crossids

sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  build-essential git curl wget unzip p7zip-full tmux htop jq \
  python3 python3-venv python3-pip python3-dev \
  tcpdump libpcap-dev

sudo mkdir -p "$DATA_DIR"/{raw,pcap,flows,models,logs}
sudo chown -R "$USER":"$USER" "$DATA_DIR"

python3 -m venv "$HOME/crossids-venv"
"$HOME/crossids-venv/bin/pip" install --upgrade pip
"$HOME/crossids-venv/bin/pip" install \
  numpy pandas pyarrow scikit-learn xgboost lightgbm matplotlib jupyterlab

echo
echo "Done. Data directory: $DATA_DIR"
echo "Activate Python with: source ~/crossids-venv/bin/activate"
