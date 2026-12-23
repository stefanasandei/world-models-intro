import torch

from data import decompress, to_obs

# a cost maps rolled out latents (N, T, D) to one cost per candidate (N,)


@torch.no_grad()
def encode_episodes(model, episodes, chunk=256):
    """Latents (T + 1, D) of every episode's frames."""
    device = next(model.parameters()).device
    return [
        torch.cat(
            [
                model.encode(to_obs(x.to(device)))
                for x in torch.from_numpy(decompress(e["frames"])).split(chunk)
            ]
        )
        for e in episodes
    ]


def whitening(latents, eps=1e-6):
    """Matrix (D, D) that gives latents (N, D) the same variance in every direction.

    SIGReg should, but a few directions keep most of the variance and would decide
    the distance to the goal alone."""
    cov = torch.cov(latents.double().T)
    cov += eps * torch.eye(len(cov), dtype=cov.dtype, device=cov.device)
    return torch.linalg.inv(torch.linalg.cholesky(cov)).T.float()


def goal_distance(goal, whiten):
    """Squared distance to a goal latent (1, D) at the end of the rollout, whitened."""
    return lambda latents: ((latents[:, -1] - goal) @ whiten).square().sum(dim=-1)
