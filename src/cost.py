import numpy as np
import torch
from tqdm import tqdm

from data import decompress, to_obs

# a cost maps (history (1, H, D), rolled out latents (N, T, D), actions (N, T, chunk * A))
# to one cost per candidate (N,)


@torch.no_grad()
def encode_episodes(model, episodes, batch_size=8):
    """Latents (T + 1, D) of every episode's frames."""
    device = next(model.parameters()).device
    latents = []
    for i in tqdm(range(0, len(episodes), batch_size), "encoding"):
        frames = [decompress(e["frames"]) for e in episodes[i : i + batch_size]]
        x = torch.from_numpy(np.concatenate(frames)).to(device)
        z = model.encode(to_obs(x))
        latents += z.split([len(x) for x in frames])
    return latents


def whitening(latents, eps=1e-6):
    """Matrix (D, D) that gives latents (N, D) the same variance in every direction.

    SIGReg should, but a few directions keep most of the variance and would decide
    the distance to the goal alone."""
    cov = torch.cov(latents.double().T)
    cov += eps * torch.eye(len(cov), dtype=cov.dtype, device=cov.device)
    return torch.linalg.inv(torch.linalg.cholesky(cov)).T.float()


def goal_distance(goal, whiten):
    """Squared distance to a goal latent (1, D) at the end of the rollout, whitened."""
    return lambda history, latents, actions: (
        ((latents[:, -1] - goal) @ whiten).square().sum(dim=-1)
    )
