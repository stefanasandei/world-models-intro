import math

import torch
from torch.optim.lr_scheduler import LambdaLR


def masked_mean(x, mask):
    # x, mask: the same shape, a mask can also hold weights
    return (x * mask).sum() / mask.sum().clamp(min=1)


def SIGReg(proj, mask, knots=17, num_proj=1024):
    # proj: (..., B, D) latent embeddings, mask: (..., B)
    t = torch.linspace(0, 3, knots, device=proj.device)
    dt = 3 / (knots - 1)
    weights = torch.full((knots,), 2 * dt, device=proj.device)
    weights[[0, -1]] = dt
    window = torch.exp(-t.square() / 2.0)
    weights = weights * window

    directions = torch.randn(proj.size(-1), num_proj, device=proj.device)
    directions = directions / directions.norm(dim=0)

    x_t = (proj @ directions).unsqueeze(-1) * t
    n = mask.sum(-1, keepdim=True)
    mean = lambda x: (x * (mask / n)[..., None, None]).sum(-3)
    err = (mean(x_t.cos()) - window).square() + mean(x_t.sin()).square()
    statistic = (err @ weights) * n
    return statistic.mean()


def cosine(optimizer, steps, warmup=0):
    """Cosine decay to 0, after a linear warmup."""
    return LambdaLR(
        optimizer,
        lambda i: (
            min(1, (i + 1) / (warmup + 1)) * (1 + math.cos(math.pi * i / steps)) / 2
        ),
    )
