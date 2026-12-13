"""GPU-side cost of serving many streams at once, and what reuse buys when batched.

Each tick, every one of N streams delivers `hop` new frames. All frames that need
encoding are batched across streams, then one window per stream goes through the head.

  none    re-encode every frame of every window                 (N * window frames)
  exact   encode only new frames, the rest come from the cache  (N * hop frames)
  r=0.5   approximate reuse skips half of the new frames        (N * hop * 0.5 frames)

Frames are generated on the GPU, so decode and preprocessing are excluded: this is the
ceiling the GPU allows, not an end-to-end number. The reuse rows say how much wall-clock
time a given skip rate would buy; they say nothing about the accuracy it would cost."""
import argparse
import json
import time
from pathlib import Path

import torch

import _path  # noqa: F401
from reuse.encoder import FrameEncoder
from reuse.head import TemporalHead
from reuse.timing import sync


@torch.inference_mode()
def tick(enc, head, bank, pool, n_encode, hop, max_batch):
    """One step for all streams. bank: [N, window, dim] cached features, oldest first."""
    n, _, dim = bank.shape
    feats = torch.cat([enc(pool[:min(max_batch, n_encode - i)]) for i in range(0, n_encode, max_batch)])
    if n_encode >= n * bank.shape[1]:                 # none: every window rebuilt from scratch
        bank = feats.view(n, -1, dim)
    else:
        new = bank[:, -1:].expand(n, hop, dim).reshape(n * hop, dim).clone()   # default: reuse last
        if n_encode == n * hop:
            new = feats
        else:                                          # scatter the recomputed ones into place
            new[torch.randperm(n * hop, device=bank.device)[:n_encode]] = feats
        bank = torch.cat([bank[:, hop:], new.view(n, hop, dim)], 1)
    for i in range(0, n, 4096):
        head(bank[i:i + 4096])
    return bank


def measure(enc, head, pool, n, n_encode, window, hop, max_batch, device, seconds):
    bank = torch.randn(n, window, enc.dim, device=device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        bank = tick(enc, head, bank, pool, n_encode, hop, max_batch)
    sync(device)
    k, t0 = 0, time.perf_counter()
    while k < 3 or time.perf_counter() - t0 < seconds:
        bank = tick(enc, head, bank, pool, n_encode, hop, max_batch)
        sync(device)
        k += 1
    ms = 1000 * (time.perf_counter() - t0) / k
    mem = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0.0
    return ms, mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, nargs="+", default=[1, 4, 16, 64, 256, 1024])
    ap.add_argument("--reuse", type=float, nargs="*", default=[0.5, 0.25, 0.1],
                    help="fractions of new frames still recomputed under approximate reuse")
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--hop", type=int, default=4)
    ap.add_argument("--fps", type=float, default=30, help="stream frame rate, for the capacity estimate")
    ap.add_argument("--max-batch", type=int, default=64, help="frames per encoder forward")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--model", default="openai/clip-vit-base-patch16")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--out", default="results/multistream.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    enc = FrameEncoder(a.model, a.device, fp16=not a.no_fp16)
    head = TemporalHead(enc.dim, 101, a.window).to(a.device).eval()
    pool = torch.randint(0, 255, (a.max_batch, 224, 224, 3), dtype=torch.uint8, device=a.device)
    modes = [("none", None), ("exact", 1.0)] + [(f"r={r:g}", r) for r in a.reuse]
    budget_ms = 1000 * a.hop / a.fps            # a tick must finish before the next hop arrives

    print(f"{torch.cuda.get_device_name(0) if a.device == 'cuda' else 'cpu'}  window {a.window} hop {a.hop}  "
          f"encoder batch {a.max_batch}  real-time budget {budget_ms:.0f} ms per tick at {a.fps:g} fps")
    print("ms per tick (all streams)")
    print(f"{'streams':>8s} " + " ".join(f"{m:>9s}" for m, _ in modes) + f" {'peak MB':>9s}")
    rows = []
    for n in a.streams:
        row = {"streams": n, "ms": {}, "peak_mem_mb": 0.0}
        for name, r in modes:
            n_enc = n * a.window if r is None else max(1, round(n * a.hop * r))
            try:
                ms, mem = measure(enc, head, pool, n, n_enc, a.window, a.hop, a.max_batch, a.device, a.seconds)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                ms, mem = None, 0.0
            row["ms"][name] = ms
            row["peak_mem_mb"] = max(row["peak_mem_mb"], mem)
        rows.append(row)
        print(f"{n:8d} " + " ".join(f"{'OOM':>9s}" if row['ms'][m] is None else f"{row['ms'][m]:9.2f}"
                                    for m, _ in modes) + f" {row['peak_mem_mb']:9.0f}")

    print(f"\nstreams one GPU can keep up with at {a.fps:g} fps (GPU work only, best case over the sizes tested):")
    capacity = {}
    for name, _ in modes:
        best = max((r["streams"] * budget_ms / r["ms"][name] for r in rows if r["ms"][name]), default=0.0)
        capacity[name] = best
        print(f"  {name:6s} {best:8.0f}")
    ex = capacity.get("exact") or 1.0
    print("speed-up over exact reuse: " + "  ".join(f"{m} {capacity[m] / ex:.2f}x" for m, _ in modes[2:]))

    # What a token-level cache would cost, which is where memory pressure becomes real.
    cfg = enc.model.config
    tokens = (cfg.image_size // cfg.patch_size) ** 2 + 1
    per_layer = a.window * tokens * cfg.hidden_size * 2 / 2**20        # fp16
    print(f"\ncache size per stream: pooled features {a.window * enc.dim * 4 / 2**10:.0f} KB; "
          f"patch tokens {per_layer:.1f} MB per cached layer, "
          f"{per_layer * cfg.num_hidden_layers:.0f} MB for all {cfg.num_hidden_layers} layers (fp16)")
    print(f"  -> 1000 streams caching every layer: {per_layer * cfg.num_hidden_layers * 1000 / 1024:.0f} GB")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"window": a.window, "hop": a.hop, "fps": a.fps, "max_batch": a.max_batch,
                                       "rows": rows, "capacity_streams": capacity}, indent=2))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
