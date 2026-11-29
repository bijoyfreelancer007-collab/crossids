#!/usr/bin/env bash
# CrossIDS - step 2: Suricata from the Ubuntu 26.04 archive + ET Open rules.
# Suricata is used offline only (suricata -r file.pcap), so the live service is disabled.
# Run: bash 02_suricata.sh
set -euo pipefail

sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y suricata
sudo systemctl disable --now suricata 2>/dev/null || true

# Download the default (Emerging Threats Open) ruleset
sudo suricata-update

suricata -V
echo "Rules file:"; ls -lh /var/lib/suricata/rules/suricata.rules
echo "Rule count: $(grep -c '^alert' /var/lib/suricata/rules/suricata.rules)"
