"""Sliding-window indexing over a flat [N, dim] array of per-frame features."""
import numpy as np
import torch


def eval_windows(offsets, window, hop):
    """All windows of `window` frames every `hop` frames, for every video.

    Videos shorter than `window` yield one window padded by repeating the last frame.
    Returns (idx int64 [Nw, window] into the flat feature array, vid int64 [Nw])."""
    idx, vid = [], []
    ar = np.arange(window)
    for v in range(len(offsets) - 1):
        a, b = int(offsets[v]), int(offsets[v + 1])
        n = b - a
        if n == 0:
            continue
        for s in range(0, max(n - window, 0) + 1, hop):
            idx.append(a + np.minimum(s + ar, n - 1))
            vid.append(v)
    return torch.from_numpy(np.stack(idx)), torch.tensor(vid)


def random_windows(offsets, window, generator=None):
    """One random window per non-empty video. Returns (idx [V', window], vid [V'])."""
    offsets = torch.as_tensor(offsets)
    a, n = offsets[:-1], offsets[1:] - offsets[:-1]
    keep = n > 0
    vid = torch.nonzero(keep).squeeze(1)
    a, n = a[keep], n[keep]
    span = (n - window).clamp(min=0) + 1
    start = (torch.rand(len(n), generator=generator) * span).long()
    rel = torch.minimum(start[:, None] + torch.arange(window)[None], (n - 1)[:, None])
    return a[:, None] + rel, vid


def window_targets(d, idx, vid):
    """Label of each window. Trimmed data: the video's label. Untrimmed data: the label of
    the window's newest frame (0 = background, -1 = ambiguous, to be ignored)."""
    if "frame_labels" in d:
        return d["frame_labels"].long()[idx[:, -1].cpu()]
    return d["labels"][vid.cpu()]
