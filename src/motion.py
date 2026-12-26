"""Keeps what moves in the latents, as DISReg in MotionJEPA (arXiv 2609.23881). SIGReg over
the whole batch lets the static scenery in, and without this it would crowd out the rest."""

import torch
import torch.nn as nn

from loss import SIGReg, masked_mean
from model import embed, make_projector, make_vit


class MotionLoss(nn.Module):
    """A small encoder sees the difference of two frames, and its latent has to be predicted
    from the latents of both. Only used in training."""

    def __init__(self, n_layers=4, n_patches=256, dim=192, hidden_dim=512):
        super().__init__()
        self.n_patches = n_patches
        self.encoder = make_vit(n_layers, sincos=True)
        self.projector = make_projector()
        self.predictor = nn.Sequential(
            nn.Linear(2 * dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, obs, embd, mask):
        # obs: (B, T + 1, 3, H, W) in [0, 1], embd: (B, T + 1, D), mask: (B, T + 1)
        diff = obs[:, 1:] - obs[:, :-1]
        with torch.autocast(obs.device.type, torch.bfloat16):
            target = embed(self.encoder, self.projector, diff, self.n_patches)
        target, mask = target.float(), mask[:, 1:]
        pred = self.predictor(torch.cat([embd[:, :-1], embd[:, 1:]], dim=-1))
        error = masked_mean((pred - target).square().mean(dim=-1), mask)
        return error, SIGReg(target.flatten(0, 1), mask.flatten())
