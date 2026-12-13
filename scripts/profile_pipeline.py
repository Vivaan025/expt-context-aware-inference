"""Where does the time go in streaming inference, and what does exact reuse buy?

Runs one stream through decode -> preprocess -> transfer -> encode -> temporal head with
  none   baseline 1: re-encode all `window` frames for every window
  exact  baseline 2: encode only the `hop` new frames, read the rest from a ring buffer
then sweeps encoder batch size to find raw encoder throughput.

If decode + preprocess dominate the `exact` breakdown, smarter feature reuse cannot
help much on this pipeline and the project needs rethinking."""
import argparse
import json
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

import _path  # noqa: F401
from reuse.cache import RingFeatureCache
from reuse.encoder import FrameEncoder
from reuse.head import TemporalHead
from reuse.timing import StageTimer, sync
from reuse.video import iter_frames, resize_center_crop, write_video


def synthetic_video(path, n=600, w=640, h=480):
    rng = np.random.default_rng(0)
    bg = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    frames = []
    for i in range(n):
        f = bg.copy()
        x = (5 * i) % (w - 80)
        f[200:280, x:x + 80] = (0, 0, 255)
        frames.append(f)
    write_video(path, frames, 30)


def run_stream(mode, video, enc, head, window, hop, target_fps, max_windows, device):
    timer = StageTimer(device)
    raw = deque(maxlen=window)            # preprocessed frames kept on the CPU (mode none)
    cache = RingFeatureCache(window, enc.dim, device)
    frames = iter_frames(video, target_fps)
    n_windows = 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    while n_windows < max_windows:
        need = window if n_windows == 0 else hop
        new = []
        with timer.stage("decode"):
            for _ in range(need):
                f = next(frames, None)
                if f is None:
                    break
                new.append(f)
        if len(new) < need:
            break
        with timer.stage("preprocess"):
            new = [resize_center_crop(f) for f in new]
        raw.extend(new)
        to_encode = list(raw) if mode == "none" else new
        with timer.stage("transfer"):
            x = torch.from_numpy(np.stack(to_encode)).to(device)
        with timer.stage("encode"):
            feats = enc(x)
        with timer.stage("head"):
            if mode == "exact":
                cache.push(feats)
                feats = cache.window()
            with torch.inference_mode():
                head(feats[None])
        n_windows += 1
    sync(device)
    total = time.perf_counter() - t_start
    stages = timer.mean_ms(skip=2)        # drop warm-up windows
    per_window = sum(stages.values())
    return {"mode": mode, "windows": n_windows, "ms_per_window": stages,
            "total_ms_per_window": per_window,
            "stream_fps": 1000.0 * hop / per_window if per_window else 0.0,
            "wall_s": total,
            "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0.0}


def encoder_sweep(enc, device, batches, seconds=2.0):
    out = []
    for bs in batches:
        x = torch.randint(0, 255, (bs, 224, 224, 3), dtype=torch.uint8, device=device)
        try:
            for _ in range(3):
                enc(x)
            sync(device)
            n, t0 = 0, time.perf_counter()
            while time.perf_counter() - t0 < seconds:
                enc(x)
                sync(device)
                n += 1
            dt = time.perf_counter() - t0
            out.append({"batch": bs, "frames_per_s": n * bs / dt, "ms_per_batch": 1000 * dt / n})
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            out.append({"batch": bs, "frames_per_s": None, "ms_per_batch": None})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="video file; omit to use a generated clip")
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--hop", type=int, default=4)
    ap.add_argument("--fps", type=float, help="subsample the source to this rate")
    ap.add_argument("--max-windows", type=int, default=100)
    ap.add_argument("--model", default="openai/clip-vit-base-patch16")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--sweep", type=int, nargs="*", default=[1, 4, 8, 16, 64, 256])
    ap.add_argument("--out", default="results/profile.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    tmp = None
    video = a.video
    if not video:
        tmp = tempfile.TemporaryDirectory()
        video = str(Path(tmp.name) / "synthetic.mp4")
        synthetic_video(video)
        print("no --video given: profiling a generated 640x480 clip (decode cost is not realistic)")

    enc = FrameEncoder(a.model, a.device, fp16=not a.no_fp16)
    head = TemporalHead(enc.dim, 101, a.window).to(a.device).eval()
    run_stream("exact", video, enc, head, a.window, a.hop, a.fps, 5, a.device)   # warm-up

    report = {"device": torch.cuda.get_device_name(0) if a.device == "cuda" else "cpu",
              "torch": torch.__version__, "model": a.model, "fp16": not a.no_fp16,
              "window": a.window, "hop": a.hop, "video": a.video or "synthetic", "streams": []}
    print(f"\n{report['device']}  torch {report['torch']}  window {a.window} hop {a.hop}")
    print(f"{'mode':6s} {'decode':>8s} {'preproc':>8s} {'transfer':>8s} {'encode':>8s} {'head':>8s} "
          f"{'total ms':>9s} {'frames/s':>9s} {'peak MB':>8s}")
    for mode in ("none", "exact"):
        r = run_stream(mode, video, enc, head, a.window, a.hop, a.fps, a.max_windows, a.device)
        report["streams"].append(r)
        s = r["ms_per_window"]
        print(f"{mode:6s} {s['decode']:8.2f} {s['preprocess']:8.2f} {s['transfer']:8.2f} {s['encode']:8.2f} "
              f"{s['head']:8.2f} {r['total_ms_per_window']:9.2f} {r['stream_fps']:9.1f} {r['peak_mem_mb']:8.0f}")
    ex = report["streams"][1]["ms_per_window"]
    share = ex["encode"] / sum(ex.values())
    report["encoder_share_exact"] = share
    print(f"\nencoder share of per-window time under exact reuse: {100 * share:.0f}%")

    if a.sweep:
        report["encoder_sweep"] = encoder_sweep(enc, a.device, a.sweep)
        print("\nencoder throughput (frames already on the GPU):")
        for r in report["encoder_sweep"]:
            if r["frames_per_s"] is None:
                print(f"  batch {r['batch']:4d}  out of memory")
            else:
                print(f"  batch {r['batch']:4d}  {r['frames_per_s']:9.0f} frames/s  {r['ms_per_batch']:7.2f} ms/batch")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(f"\nwrote {a.out}")
    if tmp:
        tmp.cleanup()


if __name__ == "__main__":
    main()
