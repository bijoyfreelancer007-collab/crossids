#!/usr/bin/env bash
# CrossIDS - step 3: Snort 3 built from source (Ubuntu 26.04 has no Snort 3 package).
# Builds LibDAQ 3 first, then Snort 3, both into /usr/local. Takes roughly 15-40 min.
# Rules are NOT installed here; that is a separate step.
# Run: bash 03_snort3.sh
set -euo pipefail

SRC="$HOME/src"
LOG=/data/crossids/logs/versions.txt

sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  build-essential autoconf automake libtool autoconf-archive pkg-config cmake git \
  flex bison libdumbnet-dev libhwloc-dev libluajit-5.1-dev libssl-dev libpcap-dev \
  libpcre2-dev zlib1g-dev liblzma-dev libunwind-dev

mkdir -p "$SRC"

# --- LibDAQ 3 ---
[ -d "$SRC/libdaq" ] || git clone https://github.com/snort3/libdaq.git "$SRC/libdaq"
cd "$SRC/libdaq"
./bootstrap
./configure --prefix=/usr/local
make -j"$(nproc)"
sudo make install
sudo ldconfig
echo "libdaq commit: $(git rev-parse HEAD)" | tee -a "$LOG"

# --- Snort 3 ---
[ -d "$SRC/snort3" ] || git clone https://github.com/snort3/snort3.git "$SRC/snort3"
cd "$SRC/snort3"
./configure_cmake.sh --prefix=/usr/local
cd build
make -j"$(nproc)"
sudo make install
sudo ldconfig
echo "snort3 commit: $(git -C "$SRC/snort3" rev-parse HEAD)" | tee -a "$LOG"

/usr/local/bin/snort -V
/usr/local/bin/snort -c /usr/local/etc/snort/snort.lua -T | tail -n 3
