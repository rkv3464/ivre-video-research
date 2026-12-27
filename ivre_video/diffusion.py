"""Cosine forward diffusion, epsilon loss, deterministic DDIM sampling with CFG."""
from __future__ import annotations

import math
import torch
from torch import nn


class Diffusion(nn.Module):
    def __init__(self, steps: int):
        super().__init__()
        self.steps = steps
        t = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
        a = torch.cos((t + 0.008) / 1.008 * math.pi / 2).square()
        a = a / a[0]
        betas = (1 - a[1:] / a[:-1]).clamp(1e-5, 0.999)
        self.register_buffer("alpha_bar", torch.cumprod(1 - betas, dim=0).float())

    def q_sample(self, clean, t, noise):
        alpha = self.alpha_bar[t].view(-1, 1, 1, 1, 1)
        return alpha.sqrt() * clean + (1 - alpha).sqrt() * noise

    def loss(self, model, clean, conditions, *, generator=None, condition_dropout=0.0):
        b = clean.shape[0]
        t = torch.randint(self.steps, (b,), device=clean.device, generator=generator)
        noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
        drop = torch.rand((b,), device=clean.device, generator=generator) < condition_dropout
        pred = model(self.q_sample(clean, t, noise), t, *conditions, drop=drop)
        return (noise - pred).square().mean()

    @torch.no_grad()
    def sample(self, model, conditions, shape, *, steps, guidance, generator):
        if not 2 <= steps <= self.steps:
            raise ValueError("invalid sampler step count")
        device = self.alpha_bar.device
        x = torch.randn(shape, device=device, generator=generator)
        # Integer rounded, strictly descending for steps <= diffusion steps.
        schedule = torch.linspace(self.steps - 1, 0, steps).round().long().tolist()
        null = torch.ones((shape[0],), device=device, dtype=torch.bool)
        cond = torch.zeros_like(null)
        for i, current in enumerate(schedule):
            t = torch.full((shape[0],), current, device=device, dtype=torch.long)
            conditional = model(x, t, *conditions, drop=cond)
            if guidance == 1.0:
                eps = conditional
            else:
                unconditional = model(x, t, *conditions, drop=null)
                eps = unconditional + guidance * (conditional - unconditional)
            a = self.alpha_bar[current]
            x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
            if i == len(schedule) - 1:
                x = x0
            else:
                # Recompute epsilon after clipping to maintain the DDIM identity.
                eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
                previous = self.alpha_bar[schedule[i+1]]
                x = previous.sqrt() * x0 + (1 - previous).sqrt() * eps
        return x
