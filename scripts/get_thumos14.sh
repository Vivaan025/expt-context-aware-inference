#!/usr/bin/env bash
# Download the temporally annotated part of the THUMOS14 validation set into data/thumos14:
# the annotation zip, then only the ~200 untrimmed videos it refers to, one file at a time.
# Needs wget and unzip. Nothing is installed. Safe to re-run: finished videos are skipped.
# Source and citation: https://www.crcv.ucf.edu/THUMOS14/download.html
set -euo pipefail
DATA=${1:-data/thumos14}
BASE=https://www.crcv.ucf.edu/THUMOS14/Validation_set
mkdir -p "$DATA/videos"
cd "$DATA"

if [ ! -d ann ]; then
  wget -c -O annotations.zip "$BASE/TH14_Temporal_annotations_validation.zip"
  unzip -q -o annotations.zip -d ann
fi
find ann -name '*_val.txt' -exec cat {} + | awk 'NF>=3 {print $1}' | sort -u > videos.txt
TOTAL=$(wc -l < videos.txt)
echo "$TOTAL annotated videos listed"
[ "$TOTAL" -gt 0 ] || { echo "no annotation files found under $DATA/ann"; exit 1; }

i=0; failed=0
while read -r v; do
  i=$((i + 1))
  [ -s "videos/$v.mp4" ] && continue
  if wget -c -q --tries=20 -O "videos/$v.mp4.part" "$BASE/videos/$v.mp4"; then
    mv "videos/$v.mp4.part" "videos/$v.mp4"
  else
    failed=$((failed + 1))
    echo "failed: $v"
    if [ "$i" -eq 1 ]; then echo "the first download failed; check $BASE/videos/ in a browser"; exit 1; fi
  fi
  [ $((i % 10)) -eq 0 ] && echo "$i / $TOTAL  ($(du -sh videos | cut -f1))"
done < videos.txt
echo "videos: $DATA/videos ($(ls videos/*.mp4 2>/dev/null | wc -l) of $TOTAL, $failed failed, $(du -sh videos | cut -f1))"
echo "annotations: $DATA/ann"
