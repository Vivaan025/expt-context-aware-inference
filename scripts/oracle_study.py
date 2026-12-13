"""Phase 1 gate: how much encoder work could reuse save, and what does it cost in accuracy?

Every frame's true feature is already on disk, so a reuse policy can be simulated
exactly: for each frame it either "recomputes" (uses its own feature) or "reuses"
(substitutes the feature of the last recomputed frame). The trained head is then
evaluated on the substituted features.

Policies
  uniform  recompute every k-th frame, blind to content   (the control to beat)
  pixel    reuse while the thumbnail differs from the reference by <= delta  (practical)
  feature  reuse while cosine(feature, reference feature) >= tau   (oracle: it needs the
           very feature it is trying to avoid computing, so it is an upper bound)

`recompute_frac` is relative to exact sliding-window reuse (baseline 2), where each
frame is encoded exactly once. 1.0 means no extra saving.

Untrimmed datasets (features extracted with --segments) are scored by mAP over action
classes, and each row also reports how much of the recompute budget went to background
frames (recompute_bg) versus action frames (recompute_action)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import _path  # noqa: F401
from reuse.head import load_head
from reuse.windows import eval_windows, window_targets
from train_head import evaluate, primary_metric

UNIFORM_K = [2, 3, 4, 6, 8]
PIXEL_DELTA = [0.5, 1, 2, 3, 4, 6, 8, 12, 16]          # mean abs difference, 0-255 scale
FEATURE_TAU = [0.995, 0.99, 0.98, 0.97, 0.95, 0.93, 0.90, 0.85, 0.80]
PATCH_DELTA = [2, 4, 8, 16]


def simulate(n, reuse_ok, max_age):
    """src[t] = index of the frame whose feature frame t ends up using."""
    src = np.zeros(n, dtype=np.int64)
    ref = 0
    for t in range(1, n):
        if (max_age is None or t - ref <= max_age) and reuse_ok(t, ref):
            src[t] = ref
        else:
            ref = t
            src[t] = t
    return src


def build_src(policy, param, feats_n, thumbs, offsets, max_age):
    out = np.arange(int(offsets[-1]), dtype=np.int64)
    for v in range(len(offsets) - 1):
        a, b = int(offsets[v]), int(offsets[v + 1])
        n = b - a
        if n < 2:
            continue
        if policy == "uniform":
            t = np.arange(n)
            src = t - t % param
        elif policy == "feature":
            f = feats_n[a:b]
            src = simulate(n, lambda t, r: f[t] @ f[r] >= param, max_age)
        else:
            th = thumbs[a:b].astype(np.int16)
            src = simulate(n, lambda t, r: np.abs(th[t] - th[r]).mean() <= param, max_age)
        out[a:b] = a + src
    return out


def patch_change_fraction(thumbs, offsets, delta, grid=14, max_videos=500, max_frames=512, seed=0):
    """Fraction of ViT patches whose pixels moved by more than `delta` since that patch
    was last refreshed. This is the headroom for token-level reuse (Phase 2)."""
    vids = np.arange(len(offsets) - 1)
    if len(vids) > max_videos:
        vids = np.random.default_rng(seed).choice(vids, max_videos, replace=False)
    changed = total = 0
    for v in vids:
        a, b = int(offsets[v]), int(offsets[v + 1])
        b = min(b, a + max_frames)
        if b - a < 2:
            continue
        th = thumbs[a:b].astype(np.float32)
        p = th.shape[1] // grid
        ref = th[0].copy()
        for t in range(1, b - a):
            d = np.abs(th[t] - ref).reshape(grid, p, grid, p).mean((1, 3))
            mask = np.repeat(np.repeat(d > delta, p, 0), p, 1)
            ref[mask] = th[t][mask]
            changed += int((d > delta).sum())
            total += grid * grid
    return changed / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="held-out features from extract_features.py")
    ap.add_argument("--head", required=True)
    ap.add_argument("--out-dir", default="results/oracle")
    ap.add_argument("--hop", type=int, default=4)
    ap.add_argument("--max-age", type=int, help="force a recompute after this many reused frames")
    ap.add_argument("--max-drop", type=float, default=1.0, help="tolerated accuracy drop, in points")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device

    d = torch.load(a.features, weights_only=False)
    head, ck = load_head(a.head, dev)
    window = ck["cfg"]["window"]
    feats = d["feats"].float().to(dev)
    untrimmed = "frame_labels" in d
    key = primary_metric(untrimmed)
    offsets = d["offsets"].numpy()
    thumbs = d["thumbs"].numpy()
    feats_n = F.normalize(feats, dim=-1)
    feats_n_np = feats_n.cpu().numpy()
    idx, vid = eval_windows(offsets, window, a.hop)
    ev = dict(target=window_targets(d, idx, vid).to(dev), vid=vid.to(dev),
              video_labels=d["labels"].to(dev), untrimmed=untrimmed)
    idx = idx.to(dev)
    frame_labels = d["frame_labels"].to(dev) if untrimmed else None

    _, clean_logits = evaluate(head, feats, idx, **ev)
    clean_pred = clean_logits.argmax(1)

    runs = [("none", 1)] + [("uniform", k) for k in UNIFORM_K] \
        + [("pixel", x) for x in PIXEL_DELTA] + [("feature", x) for x in FEATURE_TAU]
    rows = []
    for policy, param in runs:
        if policy == "none":
            src = torch.arange(len(feats), device=dev)
        else:
            src = torch.from_numpy(build_src(policy, param, feats_n_np, thumbs, offsets, a.max_age)).to(dev)
        m, logits = evaluate(head, feats[src], idx, **ev)
        fresh = (src == torch.arange(len(src), device=dev)).float()
        row = {"policy": policy, "param": param, "recompute_frac": fresh.mean().item()}
        if untrimmed:       # does the policy spend less on background than on action?
            row["recompute_bg"] = fresh[frame_labels == 0].mean().item()
            row["recompute_action"] = fresh[frame_labels > 0].mean().item()
        row.update(m)
        row["agree_with_clean"] = 100 * (logits.argmax(1) == clean_pred).float().mean().item()
        row["mean_cos_to_true"] = (feats_n * feats_n[src]).sum(-1).mean().item()
        rows.append(row)
        print("  ".join(f"{k}={x:.4g}" if isinstance(x, float) else f"{k}={x}" for k, x in rows[-1].items()))
    df = pd.DataFrame(rows)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "oracle.csv", index=False)

    base = df.loc[df.policy == "none", key].item()
    summary = {"metric": key, "clean": df[df.policy == "none"].iloc[0].drop(["policy", "param"]).to_dict(),
               "window": window, "hop": a.hop, "max_age": a.max_age, "max_drop": a.max_drop,
               "n_videos": len(offsets) - 1, "n_frames": int(offsets[-1]), "best": {}}
    print(f"\nclean {key} {base:.2f}  (chance accuracy {100 / ck['cfg']['n_classes']:.2f})")
    if not untrimmed and base < 2 * 100 / ck["cfg"]["n_classes"]:
        print("WARNING: the head is close to chance on clean features, so the accuracy "
              "comparison below says nothing about reuse. Train a better head first.")
    print(f"cheapest setting per policy within {a.max_drop} points of clean:")
    for policy in ("uniform", "pixel", "feature"):
        ok = df[(df.policy == policy) & (df[key] >= base - a.max_drop)]
        if ok.empty:
            print(f"  {policy:8s} none qualifies")
            summary["best"][policy] = None
            continue
        r = ok.sort_values("recompute_frac").iloc[0]
        summary["best"][policy] = {"param": float(r.param), "recompute_frac": float(r.recompute_frac),
                                   "saving_x": float(1 / r.recompute_frac), key: float(r[key])}
        print(f"  {policy:8s} param={r.param:<6g} recompute {100 * r.recompute_frac:5.1f}% "
              f"-> {1 / r.recompute_frac:4.2f}x fewer encoder calls, {key} {r[key]:.2f}")

    print("\ntoken-level headroom (fraction of patches that changed since last refreshed):")
    summary["patch_change_frac"] = {}
    for delta in PATCH_DELTA:
        f = patch_change_fraction(thumbs, offsets, delta)
        summary["patch_change_frac"][str(delta)] = f
        print(f"  delta={delta:<3d} {100 * f:5.1f}% of patches recomputed -> {1 / max(f, 1e-9):.2f}x upper bound")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for policy, style in (("uniform", "s--"), ("pixel", "o-"), ("feature", "^-")):
        s = df[df.policy == policy].sort_values("recompute_frac")
        ax.plot(100 * s.recompute_frac, s[key], style, label=policy)
    ax.axhline(base, color="gray", lw=1, ls=":", label="no reuse")
    ax.set_xlabel("frames recomputed (%)")
    ax.set_ylabel(f"{key} (%)")
    ax.set_title(f"{key} vs encoder work under frame-level reuse")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "oracle.png", dpi=150)
    print(f"\nwrote {out / 'oracle.csv'}, {out / 'summary.json'}, {out / 'oracle.png'}")


if __name__ == "__main__":
    main()
