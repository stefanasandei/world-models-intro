"""The task, kept apart from the world model: a small head on its frozen latents that
predicts the reward and the end of the episode."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from data import take_windows
from loss import cosine, masked_mean


class RewardHead(nn.Module):
    """Reward of a chunk of actions if the episode goes on, if it ends in it, and whether
    it ends, from the last `history_size` latents up to the one the chunk leads to (one
    latent doesn't show velocity)."""

    def __init__(self, action_dim, chunk=1, history_size=3, dim=192, hidden_dim=1024):
        super().__init__()
        self.history_size = history_size
        self.net = nn.Sequential(
            nn.Linear(history_size * dim + chunk * action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.register_buffer("scale", torch.ones(()))  # of the rewards

    def forward(self, history, latents, actions):
        # history: (1 or N, H, D), latents: (N, T, D), actions: (N, T, chunk * A)
        # -> rewards if it goes on and if it ends, in units of `scale`, and logits of the
        # end, all (N, T)
        z = torch.cat([history.expand(len(latents), -1, -1), latents], dim=1)
        z = (z - self.mean) / self.std
        z = z.unfold(1, self.history_size, 1)[:, 1:].transpose(2, 3).flatten(2)
        return self.net(torch.cat([z, actions], dim=-1)).unbind(dim=-1)


def negative_return(head):
    """Cost: minus the predicted return, rewards after the predicted end don't count."""

    def cost_fn(history, latents, actions):
        reward, end_reward, end = head(history, latents, actions)
        p_end = end.sigmoid()
        alive = (1 - p_end).cumprod(dim=1)
        alive = torch.cat([torch.ones_like(alive[:, :1]), alive[:, :-1]], dim=1)
        return -(alive * ((1 - p_end) * reward + p_end * end_reward)).sum(dim=1)

    return cost_fn


def load_reward_head(path, model, device):
    head = RewardHead(model.action_dim, model.chunk, model.history_size).to(device)
    head.load_state_dict(torch.load(path, map_location=device))
    return head.eval()


def train_reward_head(model, latents, actions, lengths, rewards, ended, cfg):
    """Trains a head on the frozen `model`, from padded episodes (N, T, ...) of `lengths`
    actions, and on its rollouts too, as those are what planning sees."""
    model.eval()
    chunk, horizon, k = model.chunk, cfg.horizon, model.history_size - 1
    device = latents.device

    # 1. every window with a chunk to predict, nothing counts once the episode is over
    rewards, ended = [F.pad(x, (0, horizon * chunk)) for x in (rewards, ended)]
    over = ended.cumsum(dim=1) - ended.long() > 0
    first = torch.arange(actions.size(1), device=device)  # action of the prediction
    valid = (first + chunk <= lengths[:, None]) & ~over[:, : len(first)]
    i, t = valid[:, k * chunk :].nonzero(as_tuple=True)

    steps = t[:, None] + torch.arange(horizon * chunk, device=device) + k * chunk
    rew = rewards[i[:, None], steps].unflatten(1, (horizon, chunk)).sum(dim=-1)
    end = ended[i[:, None], steps].unflatten(1, (horizon, chunk)).any(dim=-1)
    ok = steps[:, chunk - 1 :: chunk] < lengths[i, None]
    ok &= ~over[i[:, None], steps[:, ::chunk]]

    def windows(b):
        z, a, _ = take_windows(
            latents, actions, lengths, i[b], t[b], k + horizon, chunk
        )
        return z[:, : k + 1], z[:, k + 1 :], a[:, :k], a[:, k:]

    rollouts = []  # computed once, as the model is frozen
    with torch.no_grad():
        for b in tqdm(torch.arange(len(i), device=device).split(8192), "rollouts"):
            history, _, past, a = windows(b)
            rollouts.append(model.rollout(history, past, a).half())
    rollouts = torch.cat(rollouts)

    # episodes of a layout are consecutive, so the last ones are held out layouts
    is_train = i < int(0.95 * len(latents))
    train, held_out = [x.nonzero()[:, 0] for x in (is_train, ~is_train)]

    # 2. no numbers of the env: rewards in units of their std, and rare end rewards weigh
    # more, or every end would look like the most common one
    first_rew, first_end = rew[train, 0], end[train, 0]
    spread = lambda x: x.std() if x.std() > 1e-3 else 1.0  # all rewards may be equal
    scale = spread(first_rew[~first_end])
    ends = first_rew[first_end]
    end_std = spread(ends)
    bins = lambda x: ((x - ends.mean()) / end_std).round().long().clamp(-20, 20) + 20
    counts = torch.bincount(bins(ends), minlength=41).clamp(min=1)
    weights = (counts.sum() / counts).sqrt()

    head = RewardHead(model.action_dim, chunk, k + 1).to(device)
    z = latents[torch.arange(latents.size(1), device=device) <= lengths[:, None]]
    head.mean.copy_(z.mean(dim=0))
    head.std.copy_(z.std(dim=0))
    head.scale.fill_(scale)

    # 3. training
    optimizer = AdamW(head.parameters(), lr=cfg.lr)
    scheduler = cosine(optimizer, cfg.steps, warmup=200)
    for _ in (bar := tqdm(range(cfg.steps), "reward head")):
        b = train[torch.randint(len(train), (cfg.batch_size,), device=device)]
        history, future, _, a = windows(b)
        ends_here, alive = ok[b] & end[b], ok[b] & ~end[b]
        loss = 0.0
        for z in (future, rollouts[b].float()):
            reward, end_reward, logit = head(history, z, a)
            err = (reward - rew[b] / scale) * alive
            end_err = (end_reward * scale - rew[b]) / end_std
            end_loss = F.binary_cross_entropy_with_logits(
                logit, end[b].float(), reduction="none"
            )
            loss += (
                10 * masked_mean(err.square(), alive)
                + 0.5 * masked_mean(err.cumsum(dim=1).square(), alive)
                + 0.1 * masked_mean(end_err.square(), ends_here * weights[bins(rew[b])])
                + masked_mean(end_loss, ok[b])
            )
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        bar.set_postfix(loss=f"{loss.item():.3f}")

    # 4. the return on held out layouts (the head never saw them, the world model did)
    head.eval()
    b = held_out[(ok & ~end)[held_out].all(dim=1)][:20_000]
    history, future, _, a = windows(b)
    y = rew[b].sum(dim=1)
    for name, z in (("real latents", future), ("rollouts", rollouts[b].float())):
        with torch.no_grad():
            pred = head(history, z, a)[0].sum(dim=1) * scale
        r2 = 1 - (pred - y).square().mean() / y.var()
        print(f"reward head, return R^2 from {name}: {r2:.3f}")
    return head
