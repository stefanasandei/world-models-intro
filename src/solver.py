import torch
import torch.nn.functional as F


class CEMSolver:
    """Cross-entropy method planner in the world model's latent space.

    Each iteration samples `pop_size` action sequences, rolls them out with the
    predictor and refits the search distribution to the `n_elites` with the
    lowest `cost_fn`. With `discrete=True` it searches over one-hot actions.
    """

    def __init__(
        self,
        model,
        horizon=10,
        pop_size=64,
        n_elites=8,
        n_iters=5,
        min_std=0.05,
        discrete=False,
    ):
        self.model = model.eval()  # batch norm in the projectors needs eval mode
        self.action_dim = model.action_encoder.patch_embed.in_channels
        # the loss never trains the last position's prediction, so plan from one less
        self.history_size = model.predictor.pos_embedding.size(1) - 1
        self.horizon = horizon
        self.pop_size = pop_size
        self.n_elites = n_elites
        self.n_iters = n_iters
        self.min_std = min_std
        self.discrete = discrete

    def rollout(self, z, past_actions, actions):
        # z: (1, H, D), past_actions: (1, H - 1, A), actions: (N, T, A) -> (N, T, D)
        z = z.expand(actions.size(0), -1, -1)
        past = past_actions.expand(actions.size(0), -1, -1)

        latents = []
        for t in range(actions.size(1)):
            act = torch.cat([past, actions[:, t : t + 1]], dim=1)
            z = torch.cat([z[:, 1:], self.model.predict(z, act)[:, -1:]], dim=1)
            past = act[:, 1:]
            latents.append(z[:, -1])
        return torch.stack(latents, dim=1)

    def sample(self, mean, std):
        if self.discrete:
            idx = torch.multinomial(mean, self.pop_size, replacement=True).T
            return F.one_hot(idx, self.action_dim).float()
        return mean + std * torch.randn(self.pop_size, *mean.shape, device=mean.device)

    @torch.no_grad()
    def plan(self, z, past_actions, cost_fn):
        # z: (1, H, D), past_actions: (1, H - 1, A) -> (horizon, A)
        # cost_fn: rolled out latents (N, horizon, D) -> costs (N,)
        shape = (self.horizon, self.action_dim)
        mean = torch.full(shape, 1 / self.action_dim if self.discrete else 0.0)
        mean, std = mean.to(z.device), torch.ones(shape, device=z.device)

        for _ in range(self.n_iters):
            actions = self.sample(mean, std)
            costs = cost_fn(self.rollout(z, past_actions, actions))
            elites = actions[costs.topk(self.n_elites, largest=False).indices]
            mean, std = elites.mean(dim=0), elites.std(dim=0).clamp(min=self.min_std)
            if self.discrete:  # keep some uniform mass so the search can't collapse
                mean = (1 - self.min_std) * mean + self.min_std / self.action_dim

        if self.discrete:
            return F.one_hot(mean.argmax(dim=-1), self.action_dim).float()
        return mean


if __name__ == "__main__":
    from cost import goal_distance
    from model import LeWorldModel

    model = LeWorldModel(action_dim=3, history_size=3)

    z = model.eval().encode(torch.randn(1, 2, 3, 224, 224))  # 2 history frames
    goal = model.encode(torch.randn(1, 1, 3, 224, 224))[:, 0]
    past = torch.zeros(1, 1, 3)

    for discrete in (False, True):
        solver = CEMSolver(model, horizon=5, pop_size=32, n_elites=4, discrete=discrete)
        print(solver.plan(z, past, goal_distance(goal)).shape)  # (horizon, action_dim)
