"""How much of the simulator state the latents hold, on layouts the model never saw. Only to
measure: nothing here reaches the training."""

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

from data import decompress, make_dataset, to_obs
from loss import cosine


class Probes:
    def __init__(self, env, episodes, cfg, n_fit=3000, n_test=20_000, per_episode=3):
        n_actions = cfg.data.n_chunks * cfg.chunk
        test = make_dataset(env, n_test, n_actions, cfg.data.tail, cfg.seed + 1)
        fit = episodes[:: max(1, len(episodes) // n_fit)]
        self.span = (cfg.model.history_size - 1) * cfg.chunk
        self.sets = [
            self.windows(env, x, cfg.chunk, per_episode) for x in (fit, test["episodes"])
        ]

    def windows(self, env, episodes, chunk, per_episode):
        """The frames the predictor would see, and what is true at the last of them."""
        rng, frames, targets = np.random.default_rng(0), [], []
        for episode in episodes:
            n = len(episode["actions"])
            if n < self.span:
                continue
            t = rng.integers(self.span, n + 1, size=per_episode)
            steps = t[:, None] + np.arange(-self.span, 1, chunk)
            frames.append((episode["frames"], steps))  # unpacked they take several GB
            targets.append(env.probe_targets(episode["layout"], episode["states"][t - 1]))
        self.names = list(targets[0])
        y = [np.stack([x[k] for k in self.names], axis=1) for x in targets]
        return frames, torch.tensor(np.concatenate(y), dtype=torch.float32)

    def __call__(self, model, steps=1200):
        """R^2 of a small MLP per target. `model` has to be in eval mode."""
        device = next(model.parameters()).device
        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()  # training goes on
        torch.manual_seed(0)

        data = []
        for frames, y in self.sets:
            z = []
            for i in range(0, len(frames), 64):
                x = np.concatenate([decompress(f)[t] for f, t in frames[i : i + 64]])
                with torch.no_grad():
                    x = to_obs(torch.from_numpy(x).to(device))
                    z.append(model.encode(x).float().flatten(1))
            data.append((torch.cat(z), y.to(device)))
        (x, y), (x_test, y_test) = data
        x_mean, x_std, y_mean, y_std = x.mean(0), x.std(0) + 1e-6, y.mean(0), y.std(0)
        x, x_test = (x - x_mean) / x_std, (x_test - x_mean) / x_std
        y = (y - y_mean) / (y_std + 1e-6)

        probe = nn.Sequential(
            nn.Linear(x.size(1), 512),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(512, y.size(1)),
        ).to(device)
        optimizer = AdamW(probe.parameters(), lr=1e-3, weight_decay=0.1)
        scheduler = cosine(optimizer, steps)
        with torch.enable_grad():
            for _ in range(steps):
                i = torch.randint(len(x), (1024,), device=device)
                loss = (probe(x[i]) - y[i]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

        with torch.no_grad():
            pred = probe.eval()(x_test) * (y_std + 1e-6) + y_mean
        r2 = 1 - (pred - y_test).square().sum(0) / (
            y_test - y_test.mean(0)
        ).square().sum(0)
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
        r2 = dict(zip(self.names, r2.tolist()))
        # e.g. terrain/0, terrain/1, ... are one thing
        groups = {}
        for name, value in r2.items():
            groups.setdefault(name.split("/")[0], []).append(value)
        return {name: float(np.mean(v)) for name, v in groups.items()}
