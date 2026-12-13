"""Can the input pipeline move off the CPU?

Decodes one generated 1080p H.264 clip and produces 224x224 frames on the GPU four ways:

  cpu / cpu        OpenCV decode, OpenCV resize          (what the other scripts do today)
  cpu / gpu        OpenCV decode, resize on the GPU
  torchcodec-cpu   TorchCodec CPU decode, resize on the GPU
  torchcodec-gpu   TorchCodec NVDEC decode, resize on the GPU   (frames never leave the GPU)

It only reads a clip it writes to a temporary directory and writes one JSON file.
The TorchCodec rows are skipped, with the reason printed, if that library fails."""
import argparse
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import _path  # noqa: F401
from reuse.timing import sync
from reuse.video import resize_center_crop


def write_h264(path, n, w, h, fps=30):
    import av
    rng = np.random.default_rng(0)
    bg = rng.integers(0, 255, (h // 16, w // 16, 3), dtype=np.uint8)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC)
    side = h // 5
    with av.open(str(path), "w") as c:
        st = c.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = w, h, "yuv420p"
        for i in range(n):
            f = bg.copy()
            x = (w // 120 * i) % (w - side)
            f[h // 3:h // 3 + side, x:x + side] = (0, 0, 255)
            for p in st.encode(av.VideoFrame.from_ndarray(f, format="bgr24")):
                c.mux(p)
        for p in st.encode():
            c.mux(p)


def gpu_resize(x, size=224):
    """x: uint8 [B,3,H,W] on the GPU -> uint8 [B,size,size,3], short-side resize + center crop."""
    h, w = x.shape[-2:]
    s = size / min(h, w)
    nh, nw = max(size, round(h * s)), max(size, round(w * s))
    y = F.interpolate(x.float(), size=(nh, nw), mode="bilinear", antialias=True, align_corners=False)
    t, l = (nh - size) // 2, (nw - size) // 2
    return y[..., t:t + size, l:l + size].round().clamp(0, 255).byte().permute(0, 2, 3, 1)


def opencv_frames(path, chunk):
    cap = cv2.VideoCapture(str(path))
    buf = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        buf.append(f)
        if len(buf) == chunk:
            yield buf
            buf = []
    if buf:
        yield buf
    cap.release()


def run_opencv(path, chunk, device, resize_on):
    t_dec = t_res = 0.0
    n = 0
    it = opencv_frames(path, chunk)
    while True:
        t0 = time.perf_counter()
        frames = next(it, None)
        t1 = time.perf_counter()
        if frames is None:
            break
        if resize_on == "cpu":
            x = torch.from_numpy(np.stack([resize_center_crop(f) for f in frames])).to(device)
        else:
            x = torch.from_numpy(np.stack(frames)).to(device).permute(0, 3, 1, 2).flip(1)   # BGR -> RGB
            x = gpu_resize(x)
        sync(device)
        t_dec += t1 - t0
        t_res += time.perf_counter() - t1
        n += len(frames)
    return n, t_dec, t_res


def run_torchcodec(path, chunk, device, decode_device):
    from torchcodec.decoders import VideoDecoder
    dec = VideoDecoder(str(path), device=decode_device)
    total = len(dec)
    t_dec = t_res = 0.0
    for i in range(0, total, chunk):
        t0 = time.perf_counter()
        x = dec.get_frames_in_range(i, min(i + chunk, total)).data      # uint8 [B,3,H,W]
        sync(device)
        t1 = time.perf_counter()
        gpu_resize(x.to(device))
        sync(device)
        t_dec += t1 - t0
        t_res += time.perf_counter() - t1
    return total, t_dec, t_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="existing video; omit to generate an H.264 clip")
    ap.add_argument("--resolution", default="1920x1080")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--chunk", type=int, default=4, help="frames handed over at a time (the hop)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results/profile_decode.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    tmp = None
    video = a.video
    if not video:
        tmp = tempfile.TemporaryDirectory()
        video = str(Path(tmp.name) / "clip.mp4")
        w, h = (int(v) for v in a.resolution.lower().split("x"))
        write_h264(video, a.frames, w, h)

    paths = [("cpu / cpu", lambda: run_opencv(video, a.chunk, a.device, "cpu")),
             ("cpu / gpu", lambda: run_opencv(video, a.chunk, a.device, "gpu")),
             ("torchcodec-cpu", lambda: run_torchcodec(video, a.chunk, a.device, "cpu")),
             ("torchcodec-gpu", lambda: run_torchcodec(video, a.chunk, a.device, a.device))]
    print(f"{a.video or 'generated H.264 ' + a.resolution}, {a.chunk} frames at a time, "
          f"{torch.cuda.get_device_name(0) if a.device == 'cuda' else 'cpu'}")
    print(f"{'decode / resize':16s} {'decode ms':>10s} {'resize ms':>10s} {'total ms':>9s} {'frames/s':>9s}   (per frame)")
    rows = []
    for name, fn in paths:
        try:
            fn()                                              # warm-up
            best = min((fn() for _ in range(a.repeats)), key=lambda r: r[1] + r[2])
        except Exception as e:
            print(f"{name:16s} skipped: {type(e).__name__}: {str(e).splitlines()[0][:90]}")
            rows.append({"path": name, "error": f"{type(e).__name__}: {e}"})
            continue
        n, td, tr = best
        rows.append({"path": name, "frames": n, "decode_ms": 1000 * td / n, "resize_ms": 1000 * tr / n,
                     "frames_per_s": n / (td + tr)})
        print(f"{name:16s} {1000 * td / n:10.3f} {1000 * tr / n:10.3f} {1000 * (td + tr) / n:9.3f} {n / (td + tr):9.0f}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"video": a.video or f"generated H.264 {a.resolution}",
                                       "chunk": a.chunk, "rows": rows}, indent=2))
    print(f"\nwrote {a.out}")
    if tmp:
        tmp.cleanup()


if __name__ == "__main__":
    main()
