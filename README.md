# Content-aware feature reuse for streaming video inference

Research code for budget-aware, token-level feature reuse across many video streams
on one GPU. This repository currently holds **Phase 1**: the measurements that decide
whether the rest of the project is worth doing.

## What Phase 1 answers

1. **Is the visual encoder the bottleneck?** `scripts/profile_pipeline.py` times
   decode, preprocess, transfer, encode and temporal head for one stream, with and
   without exact sliding-window reuse.
2. **What does reuse buy once streams are batched?** `scripts/profile_multistream.py`
   measures GPU time per tick for 1 to 1024 concurrent streams with no caching, exact
   reuse, and approximate reuse at several skip rates, and estimates how many streams
   one GPU can serve in real time.
3. **How much could approximate reuse save, and at what accuracy cost?**
   `scripts/oracle_study.py` simulates reuse policies on pre-extracted features and
   evaluates a trained temporal head on the result.

**Go / no-go.** Continue to Phase 2 only if, on a real dataset, the encoder dominates
per-window time under exact reuse, and a content-aware policy saves at least about 2x
encoder work within 1 accuracy point, clearly beating the content-blind `uniform`
control. If `uniform` does as well as `pixel` and `feature`, content-awareness adds
nothing at frame level.

## Model

A frozen CLIP ViT-B/16 encodes each frame independently; a small temporal transformer
classifies each window of 8 frames (hop 4). Per-frame independence is what makes a
cached feature exactly reusable across overlapping windows. Clip-level models such as
VideoMAE do not have this property.

## Setup on the GPU server

```bash
git clone <repo-url> && cd context-aware
python -m venv .venv && source .venv/bin/activate
# RTX 5090 needs PyTorch >= 2.7 built against CUDA 12.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
```

## Run

```bash
# 1. Smoke test on generated clips (a few minutes, no downloads except CLIP weights)
bash scripts/run_phase1.sh toy

# 2. UCF101 (about 6.5 GB download; needs unrar)
bash scripts/get_ucf101.sh
bash scripts/run_phase1.sh ucf101

# 3. THUMOS14, untrimmed (downloads only the ~200 annotated validation videos)
bash scripts/get_thumos14.sh
bash scripts/run_phase1.sh thumos14

# 4. Any other dataset: write a manifest CSV with columns path,label,split
MANIFEST=data/my/manifest.csv bash scripts/run_phase1.sh my
```

Results land in `results/<name>/`: `profile.txt` (a dataset clip), `profile_1080p.txt`
(a generated 1080p clip, for an honest decode cost), `multistream.txt`,
`oracle/oracle.csv`, `oracle/summary.json`, `oracle/oracle.png`. Send those back for
the go / no-go call.

`scripts/get_ucf101.sh` uses `unrar` if it is installed. Otherwise it downloads the
Ubuntu `unrar` package and unpacks it into `./tools` without sudo.

`scripts/make_manifest.py` also has an `ssv2` format for Something-Something V2
(download requires registration with Qualcomm). UCF101 is appearance-dominated, so it
will flatter reuse; treat it as a first reading and repeat on Something-Something V2
before trusting the result.

## Untrimmed data

UCF101 clips are trimmed: every frame is action, and almost any frame identifies the
class, so it cannot show whether choosing *which* frames to recompute matters. THUMOS14
videos are minutes long with actions in a minority of the time. For these, each window
is labelled by its newest frame (background or one of 20 actions), the head is scored
by mAP over the action classes, and the oracle reports `recompute_bg` and
`recompute_action`: the share of background and of action frames a policy recomputed.
A content-aware policy earns its keep only if it spends clearly less on background
than on action and matches the uniform control's mAP at a lower total budget.

Only the validation set is used (its videos need no password), split 75/25 by video.
This is not the standard THUMOS14 protocol, so the numbers are not comparable with
published ones; they are for comparing policies with each other.

## Reading the oracle output

| policy | decision rule | role |
|---|---|---|
| `uniform` | recompute every k-th frame | content-blind control |
| `pixel` | reuse while the 56x56 thumbnail differs from the reference by at most delta | practical policy |
| `feature` | reuse while cosine similarity to the reference feature is at least tau | upper bound; it needs the feature it is trying to skip |

`recompute_frac` is relative to exact reuse, where every frame is encoded once.
The "token-level headroom" table estimates what fraction of ViT patches actually
change between frames; it is an upper bound on Phase 2 savings and says nothing yet
about accuracy.

## Layout

```
reuse/      video decoding, frame encoder, ring-buffer cache, temporal head, timing
scripts/    profile_pipeline, profile_multistream, profile_decode, make_manifest,
            extract_features, train_head, oracle_study, get_ucf101, get_thumos14
```

## Notes

- The toy dataset has five classes that differ only in motion direction, so it is a
  worst case for reuse. It checks that the pipeline runs; its numbers are not a result.
- On Windows, use `--workers 0` for `extract_features.py` if worker processes fail.
