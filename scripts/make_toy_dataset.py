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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/toy")
    ap.add_argument("--per-class", type=int, default=80)
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for name, direction in CLASSES.items():
        d = Path(a.out) / name
        d.mkdir(parents=True, exist_ok=True)
        for i in range(a.per_class):
            speed = float(rng.uniform(4.0, 8.0))
            write_video(d / f"{name}_{i:04d}.mp4", make_clip(rng, direction, a.frames, a.size, speed), a.fps)
    print(f"wrote {a.per_class * len(CLASSES)} clips to {a.out}")


if __name__ == "__main__":
    main()
