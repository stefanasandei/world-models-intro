from itertools import pairwise

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.linear_model import LinearRegression

from data import to_obs

# a cost maps rolled out latents (N, T, D) to one cost per candidate (N,)


@torch.no_grad()
def encode_episodes(model, episodes, chunk=256):
    """Latents (T + 1, D) of every episode's frames."""
    device = next(model.parameters()).device
    return [
        torch.cat(
            [model.encode(x.to(device)) for x in to_obs(e["frames"]).split(chunk)]
        )
        for e in episodes
    ]


def goal_distance(goal):
    """Squared latent distance to a goal latent (1, D), summed along the rollout."""
    return lambda latents: (latents - goal).square().mean(dim=-1).sum(dim=-1)


def position_probe(latents, episodes):
    """Sanity check only, since it reads the true states: a linear probe
    latent -> position, the cost rewards being far to the right."""
    X = torch.cat([z[1:] for z in latents])  # frames[t + 1] <-> states[t]
    y = np.concatenate([e["states"][:, 0] for e in episodes])
    probe = LinearRegression().fit(X.cpu().numpy(), y)

    w = torch.tensor(probe.coef_, dtype=X.dtype, device=X.device)
    return lambda latents: -(latents @ w).mean(dim=-1)


class GraphDistance:
    """Steps to the goal along the data manifold, instead of straight through
    latent space (see "Latent World Models Should Plan with Distances Along the
    Latent Manifold").

    Nodes are (latent, latent change) of consecutive frames, so they carry
    velocity. A node moves only by recorded transitions: its own and those of
    its `k` nearest neighbours, costing 1 step plus the neighbour's distance
    (in units of an average step), so no edge is cheaper than real dynamics.
    Dijkstra from the goal nodes gives every node its distance to the goal, a
    rollout costs the mean distance of its nearest nodes.
    """

    def __init__(self, latents, is_goal, k=5, chunk=1024):
        # latents: list of (T + 1, D), is_goal: list of bool (T,) for pair t -> t + 1
        self.nodes = torch.cat([self.pairs(z) for z in latents])
        offsets = np.cumsum([0] + [len(z) - 1 for z in latents])
        n = len(self.nodes)

        # recorded transitions: pair t -> pair t + 1 within an episode
        src = np.concatenate([np.arange(a, b - 1) for a, b in pairwise(offsets)])
        succ = np.full(n, -1)
        succ[src] = src + 1
        step = (self.nodes[succ[src]] - self.nodes[src]).norm(dim=-1).median()

        # borrow the transitions of the k nearest neighbours (the first is itself)
        knn_dist, knn = map(
            torch.cat,
            zip(
                *[
                    torch.cdist(x, self.nodes).topk(k + 1, largest=False)
                    for x in self.nodes.split(chunk)
                ]
            ),
        )
        i = np.repeat(np.arange(n), k + 1)
        j = succ[knn.cpu().numpy().ravel()]
        w = 1 + (knn_dist / step).cpu().numpy().ravel()
        i, j, w = i[j >= 0], j[j >= 0], w[j >= 0]  # last frames have no successor

        # csr_matrix sums duplicate edges, keep the shortest one instead
        order = np.argsort(w)
        _, first = np.unique((i * n + j)[order], return_index=True)
        keep = order[first]
        graph = csr_matrix((w[keep], (i[keep], j[keep])), shape=(n, n))

        # distance to the goal = distance from the goal on the reversed graph
        goals = np.flatnonzero(np.concatenate(is_goal))
        dist = dijkstra(graph.T, indices=goals, min_only=True)
        dist[np.isinf(dist)] = 2 * dist[np.isfinite(dist)].max()  # unreachable
        self.dist = torch.tensor(dist, dtype=self.nodes.dtype, device=self.nodes.device)

    @staticmethod
    def pairs(z):
        return torch.cat([z[..., :-1, :], z[..., 1:, :] - z[..., :-1, :]], dim=-1)

    def __call__(self, latents):
        pairs = self.pairs(latents)
        nearest = torch.cdist(pairs.flatten(0, 1), self.nodes).argmin(dim=-1)
        return self.dist[nearest].view(pairs.shape[:2]).mean(dim=-1)
