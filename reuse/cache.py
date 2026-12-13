"""Baseline 2: exact sliding-window reuse.

For a single stream with overlapping windows, a fixed ring buffer holding the last
`window` frame features is optimal: a frame that has left the window is never needed
again, so there is no eviction decision to make."""
import torch


class RingFeatureCache:
    def __init__(self, capacity, dim, device):
        self.buf = torch.empty(capacity, dim, device=device)
        self.capacity = capacity
        self.pos = 0      # next write position
        self.count = 0

    def push(self, feats):
        feats = feats[-self.capacity:]
        n = feats.shape[0]
        idx = (self.pos + torch.arange(n, device=self.buf.device)) % self.capacity
        self.buf[idx] = feats
        self.pos = (self.pos + n) % self.capacity
        self.count = min(self.capacity, self.count + n)

    def window(self):
        """Cached features, oldest first. Shape [count, dim]."""
        idx = (self.pos - self.count + torch.arange(self.count, device=self.buf.device)) % self.capacity
        return self.buf[idx]

    def full(self):
        return self.count == self.capacity
