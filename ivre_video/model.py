"""From-scratch conditional 3-D U-Net: no pretrained model or network calls."""
from __future__ import annotations

import math
import torch
from torch import nn

from .contracts import ModelConfig, palette_features, tokenize


def batch_conditions(prompts, brands, cfg, device):
    return (
        torch.tensor([tokenize(p, cfg.max_prompt_bytes) for p in prompts], device=device, dtype=torch.long),
        torch.tensor([tokenize(b["style"], cfg.max_style_bytes) for b in brands], device=device, dtype=torch.long),
        torch.tensor([palette_features(b["palette"]) for b in brands], device=device, dtype=torch.float32),
    )


class Conditioning(nn.Module):
    """Byte tokens with positions/type embeddings, separate palette token and learned null."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.context_dim
        self.embedding = nn.Embedding(259, d, padding_idx=0)
        self.prompt_pos = nn.Parameter(torch.randn(cfg.max_prompt_bytes + 2, d) * 0.02)
        self.style_pos = nn.Parameter(torch.randn(cfg.max_style_bytes + 2, d) * 0.02)
        self.kind = nn.Parameter(torch.randn(3, d) * 0.02)
        self.palette = nn.Sequential(nn.Linear(20, d), nn.SiLU(), nn.Linear(d, d))
        self.null = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.norm = nn.LayerNorm(d)

    def forward(self, prompt, style, palette, drop=None):
        p = self.embedding(prompt) + self.prompt_pos + self.kind[0]
        s = self.embedding(style) + self.style_pos + self.kind[1]
        c = self.palette(palette)[:, None, :] + self.kind[2]
        tokens = torch.cat((p, s, c), dim=1)
        padding = torch.cat((prompt == 0, style == 0,
                             torch.zeros((prompt.shape[0], 1), dtype=torch.bool, device=prompt.device)), dim=1)
        # True=unconditional. Keep one unmasked token to prevent all-masked attention NaNs.
        if drop is not None:
            nulls = self.null.expand_as(tokens)
            tokens = torch.where(drop[:, None, None], nulls, tokens)
            null_mask = torch.ones_like(padding)
            null_mask[:, 0] = False
            padding = torch.where(drop[:, None], null_mask, padding)
        return self.norm(tokens), padding


def sinusoidal(t, dim):
    freq = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device, dtype=torch.float32)
                     / max(1, dim // 2 - 1))
    angles = t.float()[:, None] * freq[None]
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


class Residual3D(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim):
        super().__init__()
        self.conv1 = nn.Sequential(nn.GroupNorm(8, in_ch), nn.SiLU(),
                                   nn.Conv3d(in_ch, out_ch, 3, padding=1))
        self.modulate = nn.Linear(t_dim, 2 * out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Sequential(nn.SiLU(), nn.Conv3d(out_ch, out_ch, 3, padding=1))
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv3d(in_ch, out_ch, 1)

    def forward(self, x, time):
        h = self.conv1(x)
        scale, shift = self.modulate(time)[:, :, None, None, None].chunk(2, 1)
        h = self.norm2(h) * (1 + scale) + shift
        return self.skip(x) + self.conv2(h)


class CrossAttention3D(nn.Module):
    """Every downsampled space-time location attends to text and brand tokens."""
    def __init__(self, channels, cfg):
        super().__init__()
        d = cfg.context_dim
        self.norm = nn.LayerNorm(channels)
        self.query = nn.Linear(channels, d)
        self.attn = nn.MultiheadAttention(d, cfg.attention_heads, batch_first=True)
        self.proj = nn.Linear(d, channels)

    def forward(self, x, tokens, padding):
        b, c, t, h, w = x.shape
        q = x.flatten(2).transpose(1, 2)
        result, _ = self.attn(self.query(self.norm(q)), tokens, tokens,
                              key_padding_mask=padding, need_weights=False)
        return x + self.proj(result).transpose(1, 2).reshape(b, c, t, h, w)


class VideoUNet(nn.Module):
    """Predict diffusion noise for B x 3 x T x H x W (joint, not framewise)."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg.base_channels
        td = c * 4
        self.condition = Conditioning(cfg)
        self.time = nn.Sequential(nn.Linear(c, td), nn.SiLU(), nn.Linear(td, td))
        self.in_conv = nn.Conv3d(3, c, 3, padding=1)
        self.enc1 = Residual3D(c, c, td)
        self.down1 = nn.Conv3d(c, 2*c, (3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1))
        self.enc2 = Residual3D(2*c, 2*c, td)
        self.down2 = nn.Conv3d(2*c, 4*c, (3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1))
        self.mid1 = Residual3D(4*c, 4*c, td)
        self.attention = CrossAttention3D(4*c, cfg)
        self.mid2 = Residual3D(4*c, 4*c, td)
        self.up2 = nn.ConvTranspose3d(4*c, 2*c, (1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1))
        self.dec2 = Residual3D(4*c, 2*c, td)
        self.up1 = nn.ConvTranspose3d(2*c, c, (1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1))
        self.dec1 = Residual3D(2*c, c, td)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv3d(c, 3, 3, padding=1))

    def forward(self, video, timestep, prompt, style, palette, drop=None):
        expected = (3, self.cfg.frames, self.cfg.height, self.cfg.width)
        if video.ndim != 5 or tuple(video.shape[1:]) != expected:
            raise ValueError(f"video shape must be B x {expected}")
        time = self.time(sinusoidal(timestep, self.cfg.base_channels))
        tokens, padding = self.condition(prompt, style, palette, drop)
        a = self.enc1(self.in_conv(video), time)
        b = self.enc2(self.down1(a), time)
        h = self.mid1(self.down2(b), time)
        h = self.mid2(self.attention(h, tokens, padding), time)
        h = self.dec2(torch.cat((self.up2(h), b), dim=1), time)
        h = self.dec1(torch.cat((self.up1(h), a), dim=1), time)
        return self.out(h)
