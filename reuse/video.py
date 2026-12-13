"""Video decoding and CPU-side preprocessing (OpenCV)."""
import cv2
import numpy as np


def resize_center_crop(frame_bgr, size=224):
    """Short-side resize + center crop. Returns RGB uint8 [size, size, 3]."""
    h, w = frame_bgr.shape[:2]
    s = size / min(h, w)
    nh, nw = max(size, round(h * s)), max(size, round(w * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    img = cv2.resize(frame_bgr, (nw, nh), interpolation=interp)
    y, x = (nh - size) // 2, (nw - size) // 2
    return cv2.cvtColor(img[y:y + size, x:x + size], cv2.COLOR_BGR2RGB)


def make_thumb(rgb, size=56):
    """Small grayscale thumbnail, used as a cheap change-detection proxy.

    With a 224px input and 16px patches, a 56px thumbnail gives 4x4 pixels per patch.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def iter_frames(path, target_fps=None, max_frames=None, with_time=False):
    """Yield BGR frames, subsampled to roughly `target_fps` (None keeps every frame).

    With `with_time`, yields (frame, seconds from the start of the video)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    fps_ok = bool(src_fps) and src_fps == src_fps
    if not target_fps or not fps_ok:
        step = 1
    else:
        step = max(1, round(src_fps / target_fps))
    i = n = 0
    try:
        while True:
            if i % step == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                yield (frame, i / src_fps if fps_ok else float(n)) if with_time else frame
                n += 1
                if max_frames and n >= max_frames:
                    break
            elif not cap.grab():
                break
            i += 1
    finally:
        cap.release()


def load_video(path, target_fps=8, max_frames=64, size=224, thumb_size=56):
    """Returns (frames uint8 [T,size,size,3] RGB, thumbs uint8 [T,thumb,thumb])."""
    frames, thumbs = [], []
    for frame in iter_frames(path, target_fps, max_frames):
        rgb = resize_center_crop(frame, size)
        frames.append(rgb)
        thumbs.append(make_thumb(rgb, thumb_size))
    if not frames:
        return (np.zeros((0, size, size, 3), np.uint8),
                np.zeros((0, thumb_size, thumb_size), np.uint8))
    return np.stack(frames), np.stack(thumbs)


def write_video(path, frames_bgr, fps=30):
    h, w = frames_bgr[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise IOError(f"cannot open video writer: {path}")
    for f in frames_bgr:
        vw.write(f)
    vw.release()
