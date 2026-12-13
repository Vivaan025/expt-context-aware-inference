"""Small temporal model over per-frame features."""
import torch
import torch.nn.functional as F
from torch import nn


class TemporalHead(nn.Module):
    def __init__(self, dim, n_classes, window=8, width=256, depth=2, heads=4,
                 pool="transformer", dropout=0.1):
        super().__init__()
        self.cfg = dict(dim=dim, n_classes=n_classes, window=window, width=width,
                        depth=depth, heads=heads, pool=pool, dropout=dropout)
        self.pool = pool
        self.proj = nn.Linear(dim, width)
        if pool == "transformer":
            self.pos = nn.Parameter(torch.zeros(1, window, width))
            nn.init.trunc_normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout,
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        elif pool != "mean":
            raise ValueError(pool)
        self.norm = nn.LayerNorm(width)
        self.fc = nn.Linear(width, n_classes)

    def forward(self, x):
        """x: [B, T, dim] frame features in temporal order."""
        x = self.proj(F.normalize(x, dim=-1))
        if self.pool == "transformer":
            x = self.enc(x + self.pos[:, :x.shape[1]])
        return self.fc(self.norm(x.mean(1)))


def save_head(head, path, **extra):
    torch.save({"cfg": head.cfg, "state": head.state_dict(), **extra}, path)


def load_head(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    head = TemporalHead(**ck["cfg"]).to(device)
    head.load_state_dict(ck["state"])
    return head.eval(), ck
