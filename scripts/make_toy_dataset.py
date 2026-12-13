"""Tiny synthetic dataset for smoke tests.

Every class looks the same in any single frame (a coloured square on a textured
background); only the direction of motion differs. It is therefore a worst case
for feature reuse, and a quick check that the whole pipeline runs."""
import argparse
from pathlib import Path

import cv2
import numpy as np

import _path  # noqa: F401
from reuse.video import write_video

CLASSES = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1), "static": (0, 0)}


def make_clip(rng, direction, n_frames, size, speed):
    bg = rng.integers(90, 160, (size // 8, size // 8, 3), dtype=np.uint8)
    bg = cv2.resize(bg, (size, size), interpolation=cv2.INTER_CUBIC)
    color = tuple(int(c) for c in rng.integers(64, 255, 3))
    side = int(rng.integers(size // 4, size // 3))
    x, y = (float(v) for v in rng.integers(0, size - side, 2))
    frames = []
    for _ in range(n_frames):
        f = bg.copy()
        # wrap around the edges so the object never leaves the frame
        for ox in (0, -size):
            for oy in (0, -size):
                xi, yi = int(x) % size + ox, int(y) % size + oy
                cv2.rectangle(f, (xi, yi), (xi + side, yi + side), color, -1)
        frames.append(f)
        x += direction[0] * speed
        y += direction[1] * speed
    return frames


def make_untrimmed(rng, n_frames, size, fps):
    """One long clip: the object sits still (background) between bursts of motion (actions)."""
    bg = rng.integers(90, 160, (size // 8, size // 8, 3), dtype=np.uint8)
    bg = cv2.resize(bg, (size, size), interpolation=cv2.INTER_CUBIC)
    color = tuple(int(c) for c in rng.integers(64, 255, 3))
    side = int(rng.integers(size // 4, size // 3))
    x, y = (float(v) for v in rng.integers(0, size - side, 2))
    moves = [k for k in CLASSES if k != "static"]
    frames, segments, t, idle = [], [], 0, True
    while t < n_frames:
        length = int(rng.uniform(2.0, 5.0) * fps) if idle else int(rng.uniform(1.5, 3.0) * fps)
        length = min(length, n_frames - t)
        name = "static" if idle else moves[int(rng.integers(len(moves)))]
        speed = float(rng.uniform(4.0, 8.0))
        if not idle:
            segments.append((t / fps, (t + length - 1) / fps, name))
        for _ in range(length):
            f = bg.copy()
            for ox in (0, -size):
                for oy in (0, -size):
                    xi, yi = int(x) % size + ox, int(y) % size + oy
                    cv2.rectangle(f, (xi, yi), (xi + side, yi + side), color, -1)
            frames.append(f)
            x += CLASSES[name][0] * speed
            y += CLASSES[name][1] * speed
        t += length
        idle = not idle
    return frames, segments


def main_untrimmed(a, rng):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(a.videos):
        name = f"long_{i:04d}"
        frames, segments = make_untrimmed(rng, int(a.seconds * a.fps), a.size, a.fps)
        write_video(out / f"{name}.mp4", frames, a.fps)
        rows += [f"{name},{s:.3f},{e:.3f},{label}" for s, e, label in segments]
    (out / "segments.csv").write_text("video,start,end,label\n" + "\n".join(rows) + "\n")
    print(f"wrote {a.videos} untrimmed clips and segments.csv to {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--untrimmed", action="store_true", help="long clips with idle gaps and labelled bursts")
    ap.add_argument("--videos", type=int, default=24, help="untrimmed: number of clips")
    ap.add_argument("--seconds", type=float, default=30, help="untrimmed: clip length")
    ap.add_argument("--out", default="data/toy")
    ap.add_argument("--per-class", type=int, default=80)
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    if a.untrimmed:
        return main_untrimmed(a, rng)
    for name, direction in CLASSES.items():
        d = Path(a.out) / name
        d.mkdir(parents=True, exist_ok=True)
        for i in range(a.per_class):
            speed = float(rng.uniform(4.0, 8.0))
            write_video(d / f"{name}_{i:04d}.mp4", make_clip(rng, direction, a.frames, a.size, speed), a.fps)
    print(f"wrote {a.per_class * len(CLASSES)} clips to {a.out}")


if __name__ == "__main__":
    main()
