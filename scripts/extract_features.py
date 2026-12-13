"""Encode every sampled frame of every video once and save the features.

Output (torch.save dict):
  feats   float16 [N, dim]     per-frame CLIP image embeddings, all videos concatenated
  thumbs  uint8   [N, 56, 56]  grayscale thumbnails (cheap change-detection proxy)
  offsets int64   [V + 1]      video v owns rows offsets[v]:offsets[v+1]
  labels  int64   [V]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import _path  # noqa: F401
from reuse.encoder import FrameEncoder
from reuse.video import load_video


class VideoSet(Dataset):
    def __init__(self, paths, fps, max_frames):
        self.paths, self.fps, self.max_frames = paths, fps, max_frames

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            return load_video(self.paths[i], self.fps, self.max_frames)
        except Exception as e:  # unreadable file: keep the row, with zero frames
            print(f"[warn] {self.paths[i]}: {e}")
            return np.zeros((0, 224, 224, 3), np.uint8), np.zeros((0, 56, 56), np.uint8)


def collate(batch):
    return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", help="only this split (train/test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=8)
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--max-videos", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--videos-per-batch", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256, help="frames per encoder forward")
    ap.add_argument("--model", default="openai/clip-vit-base-patch16")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    df = pd.read_csv(a.manifest)
    classes = sorted(df["label"].astype(str).unique())  # over the whole manifest, so splits agree
    if a.split:
        df = df[df["split"] == a.split]
    if a.max_videos:
        df = df.sample(n=min(a.max_videos, len(df)), random_state=0).sort_index()
    paths = df["path"].tolist()
    cidx = {c: i for i, c in enumerate(classes)}
    labels = torch.tensor([cidx[str(l)] for l in df["label"]])

    enc = FrameEncoder(a.model, a.device, fp16=not a.no_fp16)
    dl = DataLoader(VideoSet(paths, a.fps, a.max_frames), batch_size=a.videos_per_batch,
                    num_workers=a.workers, collate_fn=collate)
    feats, thumbs, lengths = [], [], []
    t0 = time.perf_counter()
    for batch in tqdm(dl, desc="extract"):
        frames = np.concatenate([f for f, _ in batch])
        lengths += [len(f) for f, _ in batch]
        thumbs += [t for _, t in batch]
        for i in range(0, len(frames), a.batch):
            x = torch.from_numpy(frames[i:i + a.batch]).to(a.device, non_blocking=True)
            feats.append(enc(x).half().cpu())
    dt = time.perf_counter() - t0

    feats = torch.cat(feats) if feats else torch.zeros(0, enc.dim, dtype=torch.float16)
    offsets = torch.tensor([0] + list(np.cumsum(lengths)))
    empty = sum(1 for n in lengths if n == 0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"feats": feats, "thumbs": torch.from_numpy(np.concatenate(thumbs)),
                "offsets": offsets, "labels": labels, "paths": paths, "classes": classes,
                "meta": {"fps": a.fps, "max_frames": a.max_frames, "model": a.model}}, a.out)
    print(f"{len(paths)} videos ({empty} unreadable), {len(feats)} frames in {dt:.0f}s "
          f"({len(feats) / max(dt, 1e-9):.0f} frames/s end to end) -> {a.out}")


if __name__ == "__main__":
    main()
