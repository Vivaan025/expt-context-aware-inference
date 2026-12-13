"""Per-frame visual encoder. Each frame is encoded independently of the others,
which is what makes cached per-frame features exactly reusable across windows."""
import torch
from torch import nn

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class FrameEncoder(nn.Module):
    def __init__(self, name="openai/clip-vit-base-patch16", device="cuda", fp16=True):
        super().__init__()
        from transformers import CLIPVisionModelWithProjection
        self.model = CLIPVisionModelWithProjection.from_pretrained(name).to(device).eval()
        self.device = torch.device(device)
        self.fp16 = fp16 and self.device.type == "cuda"
        self.dim = self.model.config.projection_dim
        self.register_buffer("mean", torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1))

    @torch.inference_mode()
    def forward(self, frames_u8):
        """frames_u8: uint8 [B,H,W,3] RGB already on the device. Returns float32 [B,dim]."""
        x = frames_u8.permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - self.mean) / self.std
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
            out = self.model(pixel_values=x).image_embeds
        return out.float()
