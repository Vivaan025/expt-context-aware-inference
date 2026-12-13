"""Train the temporal head on clean (never reused) pre-extracted features."""
import argparse

import torch
import torch.nn.functional as F

import _path  # noqa: F401
from reuse.head import TemporalHead, save_head
from reuse.windows import eval_windows, random_windows


@torch.inference_mode()
def evaluate(head, feats, idx, vid, labels, bs=4096):
    """Returns (window accuracy, video accuracy from mean logits, logits)."""
    logits = torch.cat([head(feats[idx[i:i + bs]]) for i in range(0, len(idx), bs)])
    win_acc = (logits.argmax(1) == labels[vid]).float().mean().item()
    agg = torch.zeros(len(labels), logits.shape[1], device=logits.device).index_add_(0, vid, logits)
    seen = torch.zeros(len(labels), dtype=torch.bool, device=logits.device)
    seen[vid] = True
    vid_acc = (agg.argmax(1) == labels)[seen].float().mean().item()
    return win_acc, vid_acc, logits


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
    feats, labels = d["feats"].float().to(dev), d["labels"].to(dev)
    head = TemporalHead(feats.shape[1], len(d["classes"]), a.window, pool=a.pool).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    val = None
    if a.val_features:
        v = torch.load(a.val_features, weights_only=False)
        vi, vv = eval_windows(v["offsets"], a.window, a.hop)
        val = (v["feats"].float().to(dev), vi.to(dev), vv.to(dev), v["labels"].to(dev))

    g = torch.Generator().manual_seed(a.seed)
    for ep in range(a.epochs):
        head.train()
        idx, vid = random_windows(d["offsets"], a.window, g)
        perm = torch.randperm(len(idx), generator=g)
        idx, vid = idx[perm].to(dev), vid[perm].to(dev)
        tot = 0.0
        for i in range(0, len(idx), a.bs):
            loss = F.cross_entropy(head(feats[idx[i:i + a.bs]]), labels[vid[i:i + a.bs]],
                                   label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx[i:i + a.bs])
        sched.step()
        msg = f"epoch {ep + 1:3d}  loss {tot / len(idx):.4f}"
        if val is not None and ((ep + 1) % 5 == 0 or ep + 1 == a.epochs):
            head.eval()
            w, vacc, _ = evaluate(head, *val)
            msg += f"  val window acc {100 * w:.2f}  video acc {100 * vacc:.2f}"
        print(msg)

    save_head(head.eval(), a.out, classes=d["classes"], hop=a.hop, meta=d["meta"])
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
