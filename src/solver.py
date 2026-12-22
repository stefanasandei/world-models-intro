import torch
import torch.nn.functional as F


class CEMSolver:
    """Cross-entropy method over discrete action sequences in latent space.

    Each iteration samples `pop_size` one-hot sequences from per-step action
    probabilities, rolls them out with the predictor and refits the
    probabilities to the `n_elites` with the lowest cost.
    """

    def __init__(self, model, horizon=20, pop_size=32, n_elites=4, n_iters=4, eps=0.05):
        self.model = model.eval()  # batch norm in the projectors needs eval mode
        self.action_dim = model.action_encoder.patch_embed.in_channels
        # the loss never trains the last position's prediction, so plan from one less
        self.history_size = model.predictor.pos_embedding.size(1) - 1
        self.horizon = horizon
        self.pop_size = pop_size
        self.n_elites = n_elites
        self.n_iters = n_iters
        self.eps = eps

    def rollout(self, z, past_actions, actions):
        # z: (1, H, D), past_actions: (1, H - 1, A), actions: (N, T, A) -> (N, T, D)
        z = z.expand(actions.size(0), -1, -1)
        past = past_actions.expand(actions.size(0), -1, -1)

        latents = []
        for action in actions.unbind(dim=1):
            act = torch.cat([past, action[:, None]], dim=1)
            z = torch.cat([z[:, 1:], self.model.predict(z, act)[:, -1:]], dim=1)
            past = act[:, 1:]
            latents.append(z[:, -1])
        return torch.stack(latents, dim=1)

    @torch.no_grad()
    def plan(self, z, past_actions, cost_fn):
        # z: (1, H, D), past_actions: (1, H - 1, A) -> (horizon, A)
        # cost_fn: rolled out latents (N, horizon, D) -> costs (N,)
        probs = torch.full((self.horizon, self.action_dim), 1 / self.action_dim)
        probs = probs.to(z.device)

        for _ in range(self.n_iters):
            idx = torch.multinomial(probs, self.pop_size, replacement=True).T
            actions = F.one_hot(idx, self.action_dim).float()
            costs = cost_fn(self.rollout(z, past_actions, actions))
            elites = actions[costs.topk(self.n_elites, largest=False).indices]
            # keep some uniform mass so the search can't collapse
            probs = (1 - self.eps) * elites.mean(dim=0) + self.eps / self.action_dim

        return F.one_hot(probs.argmax(dim=-1), self.action_dim).float()


if __name__ == "__main__":
    from cost import goal_distance
    from model import LeWorldModel

    model = LeWorldModel(action_dim=3, history_size=3)
    solver = CEMSolver(model, horizon=5)

    z = model.encode(torch.randn(1, 2, 3, 224, 224))  # 2 history frames
    goal = model.encode(torch.randn(1, 1, 3, 224, 224))[:, 0]
    print(solver.plan(z, torch.zeros(1, 1, 3), goal_distance(goal)).shape)  # (5, 3)
