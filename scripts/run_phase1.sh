#!/usr/bin/env bash
# Phase 1 end to end. Usage:
#   bash scripts/run_phase1.sh toy                 # generated clips, a few minutes
#   bash scripts/run_phase1.sh ucf101 [data_dir]   # after scripts/get_ucf101.sh
#   bash scripts/run_phase1.sh thumos14 [data_dir] # after scripts/get_thumos14.sh (untrimmed)
#   bash scripts/run_phase1.sh toy_untrimmed       # generated long clips with idle gaps
#   MANIFEST=path/to/manifest.csv bash scripts/run_phase1.sh custom
set -euo pipefail
NAME=${1:-toy}
WORKERS=${WORKERS:-$(( $(nproc) > 16 ? 16 : $(nproc) ))}
FPS=${FPS:-8}
EPOCHS=${EPOCHS:-40}
BS=${BS:-256}
MAXFRAMES=${MAXFRAMES:-64}
SEGMENTS=${SEGMENTS:-}
PROFILE=${PROFILE:-1}
OUT=data/$NAME
RES=results/$NAME
mkdir -p "$OUT" "$RES"

case "$NAME" in
  toy)
    python scripts/make_toy_dataset.py --out "$OUT/videos"
    python scripts/make_manifest.py --format folder --root "$OUT/videos" --out "$OUT/manifest.csv"
    MANIFEST=$OUT/manifest.csv; FPS=16; EPOCHS=100; BS=32 ;;
  toy_untrimmed)
    python scripts/make_toy_dataset.py --untrimmed --out "$OUT/videos"
    python scripts/make_manifest.py --format untrimmed --root "$OUT/videos" \
      --segments "$OUT/videos/segments.csv" --test-pct 40 --out "$OUT/manifest.csv"
    MANIFEST=$OUT/manifest.csv; SEGMENTS=$OUT/videos/segments.csv
    FPS=16; EPOCHS=30; MAXFRAMES=0; PROFILE=0 ;;
  thumos14)
    ROOT=${2:-data/thumos14}
    python scripts/make_manifest.py --format thumos14 --root "$ROOT/videos" \
      --labels-dir "$ROOT/ann" --out "$OUT/manifest.csv"
    MANIFEST=$OUT/manifest.csv; SEGMENTS=$OUT/segments.csv
    EPOCHS=15; MAXFRAMES=0; PROFILE=0 ;;
  ucf101)
    ROOT=${2:-data/ucf101}
    python scripts/make_manifest.py --format ucf101 --root "$ROOT/UCF-101" \
      --splits-dir "$ROOT/ucfTrainTestlist" --out "$OUT/manifest.csv"
    MANIFEST=$OUT/manifest.csv ;;
  *)
    : "${MANIFEST:?set MANIFEST=path/to/manifest.csv}" ;;
esac

if [ "$PROFILE" = 1 ]; then
SAMPLE=$(python -c "import pandas as pd,sys; print(pd.read_csv(sys.argv[1]).path[0])" "$MANIFEST")
python scripts/profile_pipeline.py --video "$SAMPLE" --out "$RES/profile.json" | tee "$RES/profile.txt"
python scripts/profile_pipeline.py --resolution 1920x1080 --max-windows 60 --sweep \
  --out "$RES/profile_1080p.json" | tee "$RES/profile_1080p.txt"
python scripts/profile_multistream.py --out "$RES/multistream.json" | tee "$RES/multistream.txt"
fi

for SPLIT in train test; do
  [ -f "$OUT/feats_$SPLIT.pt" ] || python scripts/extract_features.py --manifest "$MANIFEST" \
    --split $SPLIT --out "$OUT/feats_$SPLIT.pt" --fps "$FPS" --workers "$WORKERS" \
    --max-frames "$MAXFRAMES" ${SEGMENTS:+--segments "$SEGMENTS"}
done

python scripts/train_head.py --features "$OUT/feats_train.pt" --val-features "$OUT/feats_test.pt" \
  --out "$OUT/head.pt" --epochs "$EPOCHS" --bs "$BS" | tee "$RES/train_head.txt"
python scripts/oracle_study.py --features "$OUT/feats_test.pt" --head "$OUT/head.pt" \
  --out-dir "$RES/oracle" | tee "$RES/oracle.txt"
echo "done: see $RES/"
