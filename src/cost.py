import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from data import to_obs

# a cost maps rolled out latents (N, T, D) to one cost per candidate (N,)


@torch.no_grad()
def encode_episodes(model, episodes, chunk=256):
    """Latents (T + 1, D) of every episode's frames."""
    device = next(model.parameters()).device
    return [
        torch.cat(
            [
                model.encode(to_obs(x.to(device)))
                for x in torch.from_numpy(e["frames"]).split(chunk)
            ]
        )
        for e in episodes
    ]


def knn(x, y, k, chunk=1024):
    """Distances and indices (len(x), k) of the k nearest rows of y for each row of x."""
    parts = [torch.cdist(c, y).topk(k, largest=False) for c in x.split(chunk)]
    return [torch.cat(t) for t in zip(*parts)]


def goal_distance(goal):
    """Squared latent distance to a goal latent (1, D), summed along the rollout."""
    return lambda latents: (latents - goal).square().mean(dim=-1).sum(dim=-1)


class GraphDistance:
    """Steps to the goal along recorded transitions, instead of straight through
    latent space.

    Nodes are (latent, latent change) of consecutive frames, so they carry
    velocity. A node moves only by recorded transitions: its own and those of
    its `k` nearest neighbours, for 1 step plus the neighbour's distance (in
    average steps), so no edge is cheaper than real dynamics. The `k` nodes
    whose frame is closest to the goal latent (1, D) lead to the goal. A rollout
    costs the mean goal distance of its nearest nodes.
    """

    def __init__(self, latents, goal, k=5):
        # latents: list of (T + 1, D) per episode
        self.nodes = torch.cat([self.pairs(z) for z in latents])
        n = len(self.nodes)
        flat = lambda t: t.cpu().numpy().ravel()

        # recorded transitions: node t -> t + 1, except at the end of an episode
        succ = np.arange(1, n + 1)
        succ[np.cumsum([len(z) - 1 for z in latents]) - 1] = -1
        src = np.flatnonzero(succ >= 0)
        step = (self.nodes[succ[src]] - self.nodes[src]).norm(dim=-1).median()

        # edges to the neighbours' successors (the first neighbour is the node
        # itself) and from the goal's nearest frames to a virtual goal node n
        dist, idx = knn(self.nodes, self.nodes, k + 1)
        goal_dist, goal_idx = knn(goal, self.nodes[:, : goal.size(-1)], k)
        i = np.concatenate([np.repeat(np.arange(n), k + 1), flat(goal_idx)])
        j = np.concatenate([succ[flat(idx)], np.full(k, n)])
        w = np.concatenate([1 + flat(dist / step), flat(goal_dist / step)])
        w, edge = np.maximum(w, 1e-6), j >= 0  # csr_matrix drops zero weights
        graph = csr_matrix((w[edge], (i[edge], j[edge])), shape=(n + 1, n + 1))

        # distance to the goal = distance from the goal on the reversed graph
        dist = dijkstra(graph.T, indices=n)[:n]
        dist[np.isinf(dist)] = 2 * dist[np.isfinite(dist)].max()  # unreachable
        self.dist = torch.tensor(dist, dtype=self.nodes.dtype, device=self.nodes.device)

    @staticmethod
    def pairs(z):
        return torch.cat([z[..., :-1, :], z[..., 1:, :] - z[..., :-1, :]], dim=-1)

    def __call__(self, latents):
        pairs = self.pairs(latents)
        _, nearest = knn(pairs.flatten(0, 1), self.nodes, 1)
        return self.dist[nearest].view(pairs.shape[:2]).mean(dim=-1)
