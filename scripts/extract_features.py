"""Encode every sampled frame of every video once and save the features.

Output (torch.save dict):
  feats   float16 [N, dim]     per-frame CLIP image embeddings, all videos concatenated
  thumbs  uint8   [N, 56, 56]  grayscale thumbnails (cheap change-detection proxy)
  times   float32 [N]          seconds from the start of the frame's video
  offsets int64   [V + 1]      video v owns rows offsets[v]:offsets[v+1]
  labels  int64   [V]          video label (trimmed datasets)
  frame_labels int16 [N]       only with --segments: 0 background, 1.. classes, -1 ambiguous

Videos are decoded in chunks, so long untrimmed videos do not have to fit in memory."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from tqdm import tqdm

import _path  # noqa: F401
from reuse.encoder import FrameEncoder
from reuse.video import iter_frames, make_thumb, resize_center_crop


class ChunkStream(IterableDataset):
    """Yields (video index, frames, thumbs, times) chunks, then (video index, None, None, None)."""

    def __init__(self, paths, fps, max_frames, chunk):
        self.paths, self.fps, self.max_frames, self.chunk = paths, fps, max_frames, chunk

    def __iter__(self):
        info = get_worker_info()
        todo = range(len(self.paths)) if info is None else range(info.id, len(self.paths), info.num_workers)
        for v in todo:
            frames, thumbs, times = [], [], []
            try:
                for frame, t in iter_frames(self.paths[v], self.fps, self.max_frames or None, with_time=True):
                    rgb = resize_center_crop(frame)
                    frames.append(rgb)
                    thumbs.append(make_thumb(rgb))
                    times.append(t)
                    if len(frames) == self.chunk:
                        yield v, np.stack(frames), np.stack(thumbs), np.array(times, np.float32)
                        frames, thumbs, times = [], [], []
            except Exception as e:      # unreadable file: keep the video, with the frames read so far
                print(f"[warn] {self.paths[v]}: {e}")
            if frames:
                yield v, np.stack(frames), np.stack(thumbs), np.array(times, np.float32)
            yield v, None, None, None


def identity(x):
    return x


def frame_labels_from_segments(segments_csv, paths, offsets, times):
    seg = pd.read_csv(segments_csv)
    seg["label"] = seg["label"].astype(str)
    classes = ["background"] + sorted(set(seg["label"]) - {"Ambiguous"})
    cidx = {c: i for i, c in enumerate(classes)}
    by_video = {k: g for k, g in seg.groupby(seg["video"].astype(str))}
    out = np.zeros(len(times), np.int16)
    for v, p in enumerate(paths):
        a, b = int(offsets[v]), int(offsets[v + 1])
        g = by_video.get(Path(p).stem)
        if g is None or a == b:
            continue
        t = times[a:b]
        g = g.sort_values("label", key=lambda s: s == "Ambiguous")     # ambiguous spans win
        for start, end, label in zip(g["start"], g["end"], g["label"]):
            out[a:b][(t >= start) & (t <= end)] = -1 if label == "Ambiguous" else cidx[label]
    return torch.from_numpy(out), classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", help="only this split (train/test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--segments", help="CSV video,start,end,label for untrimmed videos (seconds)")
    ap.add_argument("--fps", type=float, default=8)
    ap.add_argument("--max-frames", type=int, default=64, help="per video; 0 = the whole video")
    ap.add_argument("--max-videos", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128, help="frames per decode chunk and encoder forward")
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
    dl = DataLoader(ChunkStream(paths, a.fps, a.max_frames, a.batch), batch_size=None,
                    num_workers=min(a.workers, max(len(paths), 1)), collate_fn=identity)
    parts = [[] for _ in paths]
    t0 = time.perf_counter()
    with tqdm(total=len(paths), desc="extract", unit="video") as bar:
        for v, frames, thumbs, times in dl:
            if frames is None:
                bar.update(1)
                continue
            x = torch.from_numpy(frames).to(a.device, non_blocking=True)
            parts[v].append((enc(x).half().cpu(), thumbs, times))
    dt = time.perf_counter() - t0

    lengths = [sum(len(c[2]) for c in p) for p in parts]
    flat = [c for p in parts for c in p]
    feats = torch.cat([c[0] for c in flat]) if flat else torch.zeros(0, enc.dim, dtype=torch.float16)
    thumbs = np.concatenate([c[1] for c in flat]) if flat else np.zeros((0, 56, 56), np.uint8)
    times = np.concatenate([c[2] for c in flat]) if flat else np.zeros(0, np.float32)
    offsets = torch.tensor([0] + list(np.cumsum(lengths)))
    out = {"feats": feats, "thumbs": torch.from_numpy(thumbs), "times": torch.from_numpy(times),
           "offsets": offsets, "labels": labels, "paths": paths, "classes": classes,
           "meta": {"fps": a.fps, "max_frames": a.max_frames, "model": a.model}}
    note = ""
    if a.segments:
        out["frame_labels"], out["classes"] = frame_labels_from_segments(a.segments, paths, offsets.numpy(), times)
        fl = out["frame_labels"]
        note = (f"; frames: {100 * (fl == 0).float().mean():.0f}% background, "
                f"{100 * (fl > 0).float().mean():.0f}% action, {100 * (fl < 0).float().mean():.0f}% ambiguous")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print(f"{len(paths)} videos ({sum(1 for n in lengths if n == 0)} unreadable), {len(feats)} frames in {dt:.0f}s "
          f"({len(feats) / max(dt, 1e-9):.0f} frames/s end to end){note} -> {a.out}")


if __name__ == "__main__":
    main()
