"""Train the temporal head on clean (never reused) pre-extracted features."""
import argparse

import torch
import torch.nn.functional as F

import _path  # noqa: F401
from reuse.head import TemporalHead, save_head
from reuse.windows import eval_windows, random_windows, window_targets


def mean_ap(scores, target):
    """Mean average precision over the action classes (class 0, background, is excluded)."""
    aps = []
    for c in range(1, scores.shape[1]):
        pos = target == c
        if not pos.any():
            continue
        hits = pos[scores[:, c].argsort(descending=True)].float()
        prec = hits.cumsum(0) / torch.arange(1, len(hits) + 1, device=hits.device)
        aps.append(((prec * hits).sum() / hits.sum()).item())
    return sum(aps) / max(len(aps), 1)


@torch.inference_mode()
def evaluate(head, feats, idx, target, vid=None, video_labels=None, untrimmed=False, bs=4096):
    """Returns (metrics in percent, logits). Windows with target -1 are ignored.

    Trimmed data: window_acc and video_acc (mean logits per video).
    Untrimmed data: window_acc, action_acc (non-background windows) and mAP over action classes."""
    logits = torch.cat([head(feats[idx[i:i + bs]]) for i in range(0, len(idx), bs)])
    keep = target >= 0
    pred = logits.argmax(1)
    m = {"window_acc": 100 * (pred[keep] == target[keep]).float().mean().item()}
    if untrimmed:
        act = target > 0
        m["action_acc"] = 100 * (pred[act] == target[act]).float().mean().item()
        m["mAP"] = 100 * mean_ap(logits[keep].float().softmax(1), target[keep])
    elif vid is not None:
        agg = torch.zeros(len(video_labels), logits.shape[1], device=logits.device).index_add_(0, vid, logits)
        seen = torch.zeros(len(video_labels), dtype=torch.bool, device=logits.device)
        seen[vid] = True
        m["video_acc"] = 100 * (agg.argmax(1) == video_labels)[seen].float().mean().item()
    return m, logits


def primary_metric(untrimmed):
    return "mAP" if untrimmed else "window_acc"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--val-features")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--hop", type=int, default=4)
    ap.add_argument("--pool", choices=["transformer", "mean"], default="transformer")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = a.device

    d = torch.load(a.features, weights_only=False)
    untrimmed = "frame_labels" in d
    feats = d["feats"].float().to(dev)
    head = TemporalHead(feats.shape[1], len(d["classes"]), a.window, pool=a.pool).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    val = None
    if a.val_features:
        v = torch.load(a.val_features, weights_only=False)
        vi, vv = eval_windows(v["offsets"], a.window, a.hop)
        val = dict(feats=v["feats"].float().to(dev), idx=vi.to(dev), target=window_targets(v, vi, vv).to(dev),
                   vid=vv.to(dev), video_labels=v["labels"].to(dev), untrimmed=untrimmed)

    if untrimmed:      # every window of every video, each epoch (dense labels, few long videos)
        all_idx, all_vid = eval_windows(d["offsets"], a.window, max(1, a.hop // 2))
        all_tgt = window_targets(d, all_idx, all_vid)
        all_idx, all_tgt = all_idx[all_tgt >= 0], all_tgt[all_tgt >= 0]
        print(f"{len(all_idx)} training windows, {100 * (all_tgt == 0).float().mean():.0f}% background")

    g = torch.Generator().manual_seed(a.seed)
    for ep in range(a.epochs):
        head.train()
        if untrimmed:
            idx, tgt = all_idx, all_tgt
        else:
            idx, vid = random_windows(d["offsets"], a.window, g)
            tgt = window_targets(d, idx, vid)
        perm = torch.randperm(len(idx), generator=g)
        idx, tgt = idx[perm].to(dev), tgt[perm].to(dev)
        tot = 0.0
        for i in range(0, len(idx), a.bs):
            loss = F.cross_entropy(head(feats[idx[i:i + a.bs]]), tgt[i:i + a.bs], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx[i:i + a.bs])
        sched.step()
        msg = f"epoch {ep + 1:3d}  loss {tot / len(idx):.4f}"
        if val is not None and ((ep + 1) % 5 == 0 or ep + 1 == a.epochs):
            head.eval()
            m, _ = evaluate(head, **val)
            msg += "  val " + "  ".join(f"{k} {x:.2f}" for k, x in m.items())
        print(msg)

    save_head(head.eval(), a.out, classes=d["classes"], hop=a.hop, meta=d["meta"])
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
