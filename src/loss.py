import torch


def SIGReg(proj, knots=17, num_proj=1024):
    # proj: (..., B, D) latent embeddings
    t = torch.linspace(0, 3, knots, device=proj.device)
    dt = 3 / (knots - 1)
    weights = torch.full((knots,), 2 * dt, device=proj.device)
    weights[[0, -1]] = dt
    window = torch.exp(-t.square() / 2.0)
    weights = weights * window

    directions = torch.randn(proj.size(-1), num_proj, device=proj.device)
    directions = directions / directions.norm(dim=0)

    x_t = (proj @ directions).unsqueeze(-1) * t
    err = (x_t.cos().mean(-3) - window).square() + x_t.sin().mean(-3).square()
    statistic = (err @ weights) * proj.size(-2)
    return statistic.mean()
