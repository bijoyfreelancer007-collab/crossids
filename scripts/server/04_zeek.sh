#!/usr/bin/env bash
# CrossIDS - step 4 (optional): Zeek from the Zeek project's OBS repository.
# Ubuntu 26.04 itself has no zeek package. This script first checks whether the OBS
# repository has a build for this Ubuntu release, and stops without changing anything
# if it does not.
# Run: bash 04_zeek.sh
set -euo pipefail

. /etc/os-release
REPO="https://download.opensuse.org/repositories/security:/zeek/xUbuntu_${VERSION_ID}"

if ! curl -fsIL "$REPO/Release.key" >/dev/null; then
  echo "No Zeek OBS repository for Ubuntu ${VERSION_ID} at:"
  echo "  $REPO"
  echo "Nothing was changed. Zeek will need Docker or a source build instead."
  exit 1
fi

curl -fsSL "$REPO/Release.key" | gpg --dearmor | sudo tee /usr/share/keyrings/zeek.gpg >/dev/null
echo "deb [signed-by=/usr/share/keyrings/zeek.gpg] $REPO/ /" | sudo tee /etc/apt/sources.list.d/zeek.list
sudo apt-get update
apt-cache policy zeek
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y zeek
/opt/zeek/bin/zeek --version
