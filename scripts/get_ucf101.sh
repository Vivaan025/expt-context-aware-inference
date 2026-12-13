#!/usr/bin/env bash
# Download UCF101 (about 6.5 GB) and its official splits into data/ucf101.
# Needs wget, unzip and unrar (sudo apt install unrar).
set -euo pipefail
DATA=${1:-data/ucf101}
mkdir -p "$DATA"
cd "$DATA"
BASE=https://www.crcv.ucf.edu/data/UCF101
# If the server's certificate is rejected, download these two files in a browser instead.
[ -f UCF101.rar ] || wget -c "$BASE/UCF101.rar"
[ -f splits.zip ] || wget -c -O splits.zip "$BASE/UCF101TrainTestSplits-RecognitionTask.zip"
[ -d UCF-101 ] || unrar x -idq UCF101.rar
[ -d ucfTrainTestlist ] || unzip -q splits.zip
echo "videos: $DATA/UCF-101   splits: $DATA/ucfTrainTestlist"
