import multiprocessing as mp
import pickle
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import torch
from compression import zstd
from PIL import Image
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

IMAGE_SIZE = 224


def resize(frame, image_size=IMAGE_SIZE):
    frame = Image.fromarray(frame).resize((image_size, image_size))
    return np.array(frame, dtype=np.uint8)


def to_obs(frames):
    # uint8 (..., H, W, 3) -> float32 (..., 3, H, W) in [0, 1]
    return torch.as_tensor(frames).movedim(-1, -3).float() / 255.0


def held_actions(rng, n_actions, size, max_hold=10):
    """Random actions, each held for a random number of steps."""
    actions = rng.integers(n_actions, size=size)
    return actions.repeat(rng.integers(1, max_hold + 1, size=size))[:size]


def record_episode(env, layout, rng, n_actions, tail=None):
    """Random actions from a random state. Goes on after a success or a failure (for
    `tail` actions), so the recording doesn't tell which states are which."""
    env.reset(seed=layout)
    env.random_state(rng)
    actions = held_actions(rng, env.action_space.n, n_actions)

    frames, states = [resize(env.render())], []
    rewards = np.zeros(len(actions), dtype=np.float32)
    ended = np.zeros(len(actions), dtype=bool)
    for t, action in enumerate(actions):
        for _ in range(env.repeat):
            observation, reward, terminated, *_ = env.unwrapped.step(int(action))
            if not ended.any():  # the first end counts, there are no rewards after it
                rewards[t] += reward
                ended[t] = terminated
        frames.append(resize(env.render()))
        states.append(observation)
        if tail is not None and ended.any() and t - ended.argmax() >= tail:
            break
    n = len(states)

    # actions[t] leads frames[t] -> frames[t + 1], states[t] is frames[t + 1]
    return {
        "layout": layout,
        "frames": compress(np.stack(frames)),  # (T + 1, H, W, 3) uint8
        "actions": np.eye(env.action_space.n, dtype=np.float32)[actions[:n]],  # (T, A)
        "states": np.stack(states),  # (T, state_dim), only for the probes in eval.py
        "rewards": rewards[:n],  # (T,), only for the reward head
        "ended": ended[:n],  # (T,), only for the reward head
    }


def record_layout(make_env, layout, n_actions, tail, n_starts=8):
    """Episodes in the same scenery (e.g. terrain), which `layout` seeds."""
    # its own stream: gymnasium seeds the terrain with `layout` too, and the starts would
    # follow the terrain
    env, rng = make_env(), np.random.default_rng([layout, 1])
    return [record_episode(env, layout, rng, n_actions, tail) for _ in range(n_starts)]


def make_dataset(env, n_samples, n_actions, tail=None, seed=None):
    make_env = partial(type(env), env.repeat)
    record = partial(record_layout, make_env, n_actions=n_actions, tail=tail)
    layouts = np.random.default_rng(seed)
    episodes = []

    pool = mp.get_context("fork").Pool()
    with tqdm(total=n_samples, desc=env.id, unit="frame") as bar:
        while bar.n < n_samples:
            for group in pool.imap(record, layouts.integers(2**31, size=48).tolist()):
                episodes += group
                bar.update(sum(len(e["actions"]) for e in group))
    pool.close()  # `with` would terminate it, but pygame ignores SIGTERM
    pool.join()

    return {"env_id": env.id, "action_dim": env.action_space.n, "episodes": episodes}


def compress(frames):
    # whole episodes: consecutive frames are nearly identical
    return {"shape": frames.shape, "zstd": zstd.compress(frames.tobytes())}


def decompress(frames):
    # bytearray, as torch wants writable memory
    data = bytearray(zstd.decompress(frames["zstd"]))
    return np.frombuffer(data, dtype=np.uint8).reshape(frames["shape"])


def cache_dataset(dataset, path, rewards_path):
    # in their own file, so the world model can't use them
    rewards = {
        k: np.concatenate([e.pop(k) for e in dataset["episodes"]])
        for k in ("rewards", "ended")
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(dataset, f)
    np.savez(rewards_path, **rewards)
    return path


def load_dataset(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def count_windows(n_actions, size, chunk, min_size=7):
    """How many windows of `size` chunks an episode has. Long ones may go past its end, as
    short episodes would be left out, but keep `min_size` chunks if there are as many."""
    return max(1, n_actions - min(size, min_size) * chunk + 1)


class GymnasiumDataset(Dataset):
    """Sliding windows of `size` chunks of actions and the `size + 1` frames around them,
    so every chunk has a next frame to predict.

    Returns dicts of:
        obs:     uint8 (size + 1, image_size, image_size, 3), see `to_obs`
        actions: float32 (size, chunk * action_dim)
        mask:    bool (size + 1), False for frames past the end of the episode
    """

    def __init__(self, source, size=3, chunk=1):
        dataset = load_dataset(source) if isinstance(source, (str, Path)) else source

        self.episodes = dataset["episodes"]
        self.action_dim = dataset["action_dim"]
        self.size = size
        self.chunk = chunk

        self.index = [
            (epi_idx, start)
            for epi_idx, episode in enumerate(self.episodes)
            for start in range(count_windows(len(episode["actions"]), size, chunk))
        ]

        # frames stay compressed in memory, except for the last few episodes used
        self.frames = lru_cache(maxsize=8)(
            lambda epi_idx: decompress(self.episodes[epi_idx]["frames"])
        )

    def __getitem__(self, idx):
        epi_idx, start = self.index[idx]
        actions = self.episodes[epi_idx]["actions"]
        n = len(actions)

        # the last frame and action are repeated past the end
        t = start + np.arange(self.size + 1) * self.chunk
        steps = start + np.arange(self.size * self.chunk)
        return {
            "obs": torch.from_numpy(self.frames(epi_idx)[t.clip(max=n)]),
            "actions": torch.from_numpy(actions[steps.clip(max=n - 1)]).view(
                self.size, -1
            ),
            "mask": torch.from_numpy(t <= n),
        }

    def __len__(self):
        return len(self.index)


def take_windows(latents, actions, lengths, i, t, size, chunk):
    """Windows like above, from padded episodes (N, T, ...) of `lengths` actions, starting
    at actions `t` of episodes `i`."""
    frames = t[:, None] + torch.arange(size + 1, device=t.device) * chunk
    steps = t[:, None] + torch.arange(size * chunk, device=t.device)
    i = i[:, None]
    z = latents[i, frames.clamp(max=latents.size(1) - 1)]
    a = actions[i, steps.clamp(max=actions.size(1) - 1)].unflatten(1, (size, chunk))
    return z, a.flatten(2), frames <= lengths[i]


class LayoutBatchSampler(Sampler):
    """Batches of `n_layouts` consecutive groups, each with windows of one layout."""

    def __init__(self, dataset, batch_size, n_layouts):
        self.n_layouts = n_layouts
        self.n_windows = batch_size // n_layouts
        layouts = [dataset.episodes[epi_idx]["layout"] for epi_idx, _ in dataset.index]
        _, counts = torch.tensor(layouts).unique_consecutive(return_counts=True)
        self.layouts = torch.arange(len(dataset)).split(counts.tolist())

    def __iter__(self):
        groups = [
            group
            for windows in self.layouts
            for group in windows[torch.randperm(len(windows))].split(self.n_windows)
            if len(group) == self.n_windows
        ]
        order = torch.randperm(len(groups))[: len(self) * self.n_layouts]
        for batch in order.view(-1, self.n_layouts):
            yield torch.cat([groups[i] for i in batch]).tolist()

    def __len__(self):
        n_groups = sum(len(windows) // self.n_windows for windows in self.layouts)
        return n_groups // self.n_layouts
