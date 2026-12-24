from collections import deque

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

    With `n_keep`, the best plans are scored again in the next iteration and step, like
    in iCEM, next to the most likely plan and each action held for the whole horizon.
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
        n_keep=0,
        blend=0,
    ):
        self.model = model.eval()  # batch norm in the projectors needs eval mode
        self.action_dim = model.action_dim
        self.history_size = model.history_size
        self.chunk = model.chunk
        self.horizon = horizon
        self.pop_size = pop_size
        self.n_elites = n_elites
        self.n_iters = n_iters
        self.eps = eps
        self.restart = restart
        self.n_keep = n_keep
        self.blend = blend  # see play_episode

    @torch.no_grad()
    def plan(self, z, past_actions, cost_fn, prev=None):
        # z: (1, H, D), past_actions: (1, H - 1, chunk * A)
        # -> action probs (horizon, A) and the elites (n_elites, horizon)
        # prev: what it returned for the previous step
        # cost_fn: see cost.py
        probs = torch.full((self.horizon, self.action_dim), 1 / self.action_dim)
        probs = probs.to(z.device)
        held = torch.arange(self.action_dim, device=z.device)
        held = held[:, None].expand(-1, self.horizon)
        elites = held[:0]
        if prev is not None:
            probs = (1 - self.restart) * prev[0] + self.restart * probs
            elites = prev[1]

        for _ in range(self.n_iters):
            idx = torch.multinomial(probs, self.pop_size, replacement=True).T
            if self.n_keep:
                kept = [probs.argmax(dim=1)[None], held, elites[: self.n_keep]]
                idx = torch.cat([*kept, idx])[: self.pop_size]
            actions = F.one_hot(idx, self.action_dim).float()
            chunks = actions.repeat(1, 1, self.chunk)
            costs = cost_fn(z, self.model.rollout(z, past_actions, chunks), chunks)
            best = costs.topk(self.n_elites, largest=False).indices
            elites = idx[best]
            # keep some uniform mass so the search can't collapse
            probs = (1 - self.eps) * actions[best].mean(dim=0)
            probs = probs + self.eps / self.action_dim

        return probs, elites


def play_episode(env, solver, cost_fn, seed=None):
    """Replan and act every step, yields (frame, return so far, solved) after each one.

    With `solver.blend`, each new latent is mixed with the prediction of it from the past
    ones, which smooths what a single frame gets wrong."""
    model, chunk = solver.model, solver.chunk
    device = next(model.parameters()).device
    one_hot = torch.eye(solver.action_dim, device=device)
    n = solver.history_size * chunk  # one chunk more than the history, to predict from

    def encode(frame):
        return model.encode(to_obs(resize(frame)).to(device)[None])

    env.reset(seed=seed)
    latents = deque([encode(env.render())] * (n + 1), maxlen=n + 1)
    actions = deque([one_hot[env.noop]] * n, maxlen=n)

    plan, episode_return, episode_over, step = None, 0.0, False, 0
    while not episode_over:
        # the model sees every `chunk`-th frame
        z = torch.stack(list(latents)[::chunk], dim=1)
        past = torch.stack(list(actions)).view(1, solver.history_size, -1)
        if solver.blend and step >= n:
            pred = model.rollout(z[:, :-1], past[:, :-1], past[:, -1:])[:, 0]
            latents[-1] = (1 - solver.blend) * latents[-1] + solver.blend * pred
            z[:, -1] = latents[-1]
        plan = solver.plan(z[:, 1:], past[:, 1:], cost_fn, plan)
        action = int(plan[0][0].argmax())

        _, reward, terminated, truncated, _ = env.step(action)
        episode_return += reward
        frame = env.render()
        latents.append(encode(frame))
        actions.append(one_hot[action])
        episode_over = terminated or truncated
        step += 1
        yield frame, episode_return, env.solved(terminated, episode_return)


if __name__ == "__main__":
    from cost import goal_distance
    from model import LeWorldModel

    model = LeWorldModel(action_dim=3, history_size=3)
    solver = CEMSolver(model, horizon=5)

    z = model.encode(torch.randn(1, 3, 3, 224, 224))  # 3 history frames
    goal = model.encode(torch.randn(1, 1, 3, 224, 224))[:, 0]
    probs, elites = solver.plan(
        z, torch.zeros(1, 2, 3), goal_distance(goal, model.whiten)
    )
    print(probs.shape, elites.shape)  # (5, 3), (16, 5)
