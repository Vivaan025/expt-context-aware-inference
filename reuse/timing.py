"""Wall-clock stage timing that is honest about asynchronous CUDA execution."""
import time
from collections import defaultdict
from contextlib import contextmanager

import torch


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


class StageTimer:
    def __init__(self, device):
        self.device = device
        self.times = defaultdict(list)

    @contextmanager
    def stage(self, name):
        sync(self.device)
        t0 = time.perf_counter()
        yield
        sync(self.device)
        self.times[name].append(time.perf_counter() - t0)

    def mean_ms(self, skip=0):
        """Mean milliseconds per call for each stage, ignoring the first `skip` calls."""
        out = {}
        for k, v in self.times.items():
            v = v[skip:] or v
            out[k] = 1000.0 * sum(v) / len(v)
        return out
