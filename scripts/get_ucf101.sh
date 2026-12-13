#!/usr/bin/env bash
# Download UCF101 (about 6.5 GB) and its official splits into data/ucf101.
# Needs wget and unzip. For the .rar it uses `unrar` if installed; otherwise it fetches
# the Ubuntu unrar package and unpacks it into ./tools (no sudo, nothing installed
# system-wide; delete ./tools to remove it).
set -euo pipefail
DATA=${1:-data/ucf101}
REPO=$(cd "$(dirname "$0")/.." && pwd)
TOOLS=$REPO/tools

find_unrar() {
  if command -v unrar >/dev/null; then command -v unrar; return; fi
  if [ -x "$TOOLS/usr/bin/unrar-nonfree" ]; then echo "$TOOLS/usr/bin/unrar-nonfree"; return; fi
  return 1
}

if ! UNRAR=$(find_unrar); then
  echo "unrar not found: fetching the package into $TOOLS (no sudo)"
  mkdir -p "$TOOLS/deb"
  (cd "$TOOLS/deb" && apt download unrar)
  dpkg -x "$TOOLS"/deb/unrar_*.deb "$TOOLS"
  UNRAR=$(find_unrar) || { echo "could not get unrar; install it with: sudo apt install unrar"; exit 1; }
fi
echo "using $UNRAR"

mkdir -p "$DATA"
cd "$DATA"
BASE=https://www.crcv.ucf.edu/data/UCF101
# If the server's certificate is rejected, download these two files in a browser instead.
[ -d UCF-101 ] || wget -c "$BASE/UCF101.rar"
[ -d ucfTrainTestlist ] || wget -c -O splits.zip "$BASE/UCF101TrainTestSplits-RecognitionTask.zip"
[ -d UCF-101 ] || "$UNRAR" x -idq UCF101.rar
[ -d ucfTrainTestlist ] || unzip -q splits.zip
echo "videos: $DATA/UCF-101 ($(find UCF-101 -name '*.avi' | wc -l) files, expected 13320)"
echo "splits: $DATA/ucfTrainTestlist"
