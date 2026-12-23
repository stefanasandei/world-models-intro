from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from data import resize, to_obs


class CEMSolver:
    """Cross-entropy method over discrete action sequences in latent space.

    A plan is `horizon` actions, each held for a whole chunk. Each iteration samples
    `pop_size` one-hot sequences from per-step action probabilities, rolls them
    out with the predictor and refits the probabilities to the `n_elites` with the
    lowest cost. The search starts from the previous plan, mixed with `restart`
    uniform mass.
    """

    def __init__(
        self,
        model,
        horizon=9,
        pop_size=128,
        n_elites=16,
        n_iters=3,
        eps=0.05,
        restart=0.7,
    ):
        self.model = model.eval()  # batch norm in the projectors needs eval mode
        self.action_dim = model.action_dim
        self.history_size = model.predictor.pos_embedding.size(1)
        self.chunk = model.chunk
        self.horizon = horizon
        self.pop_size = pop_size
        self.n_elites = n_elites
        self.n_iters = n_iters
        self.eps = eps
        self.restart = restart

    @torch.no_grad()
    def plan(self, z, past_actions, cost_fn, prev=None):
        # z: (1, H, D), past_actions: (1, H - 1, chunk * A)
        # -> action probs (horizon, A)
        # prev: the probs returned for the previous step
        # cost_fn: rolled out latents (N, horizon, D) -> costs (N,)
        probs = torch.full((self.horizon, self.action_dim), 1 / self.action_dim)
        probs = probs.to(z.device)
        if prev is not None:
            probs = (1 - self.restart) * prev + self.restart * probs

        for _ in range(self.n_iters):
            idx = torch.multinomial(probs, self.pop_size, replacement=True).T
            actions = F.one_hot(idx, self.action_dim).float()
            chunks = actions.repeat(1, 1, self.chunk)
            costs = cost_fn(self.model.rollout(z, past_actions, chunks))
            elites = actions[costs.topk(self.n_elites, largest=False).indices]
            # keep some uniform mass so the search can't collapse
            probs = (1 - self.eps) * elites.mean(dim=0) + self.eps / self.action_dim

        return probs


def play_episode(env, solver, cost_fn):
    """Replan and act every step, yields (frame, solved) after each one."""
    device = next(solver.model.parameters()).device
    one_hot = torch.eye(solver.action_dim, device=device)
    # the model sees every `chunk`-th frame, keep all those since its oldest one
    n = (solver.history_size - 1) * solver.chunk

    env.reset()
    frames = deque([resize(env.render())] * (n + 1), maxlen=n + 1)
    actions = deque([one_hot[env.noop]] * n, maxlen=n)

    probs, episode_return, episode_over = None, 0.0, False
    while not episode_over:
        obs = to_obs(np.stack(frames)[:: solver.chunk]).to(device)
        z = solver.model.encode(obs.unsqueeze(0))
        past = torch.stack(list(actions)).view(1, solver.history_size - 1, -1)
        probs = solver.plan(z, past, cost_fn, probs)
        action = int(probs[0].argmax())

        _, reward, terminated, truncated, _ = env.step(action)
        episode_return += reward
        frame = env.render()
        frames.append(resize(frame))
        actions.append(one_hot[action])
        episode_over = terminated or truncated
        yield frame, env.solved(terminated, episode_return)


if __name__ == "__main__":
    from cost import goal_distance
    from model import LeWorldModel

    model = LeWorldModel(action_dim=3, history_size=3)
    solver = CEMSolver(model, horizon=5)

    z = model.encode(torch.randn(1, 3, 3, 224, 224))  # 3 history frames
    goal = model.encode(torch.randn(1, 1, 3, 224, 224))[:, 0]
    print(
        solver.plan(z, torch.zeros(1, 2, 3), goal_distance(goal, model.whiten)).shape
    )  # (5, 3)
