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


def record_episode(env, layout, rng, n_chunks=15):
    """Random actions from a random state. Goes on after a success or a failure, so the
    recording doesn't tell which states are which."""
    env.reset(seed=layout)
    env.random_state(rng)
    actions = held_actions(rng, env.action_space.n, n_chunks * env.chunk)

    frames, states = [resize(env.render())], []
    for action in actions:
        for _ in range(env.repeat):
            observation, *_ = env.unwrapped.step(int(action))
        frames.append(resize(env.render()))
        states.append(observation)

    # actions[t] leads frames[t] -> frames[t + 1], states[t] is frames[t + 1]
    return {
        "layout": layout,
        "frames": compress(np.stack(frames)),  # (T + 1, H, W, 3) uint8
        "actions": np.eye(env.action_space.n, dtype=np.float32)[actions],  # (T, A)
        "states": np.stack(states),  # (T, state_dim), only for the probes in eval.py
    }


def record_layout(env_class, layout, n_starts=8):
    """Episodes in the same scenery (e.g. terrain), which `layout` seeds."""
    env, rng = env_class(), np.random.default_rng(layout)
    return [record_episode(env, layout, rng) for _ in range(n_starts)]


def make_dataset(env, n_samples, seed=None):
    record = partial(record_layout, type(env))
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


def cache_dataset(dataset, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(dataset, f)
    return path


def load_dataset(path):
    with open(path, "rb") as f:
        return pickle.load(f)


class GymnasiumDataset(Dataset):
    """Sliding windows of `history_size` chunks of actions and the `history_size + 1`
    frames around them, so every chunk has a next frame to predict.

    Returns dicts of:
        obs:     uint8 (history_size + 1, image_size, image_size, 3), see `to_obs`
        actions: float32 (history_size, chunk * action_dim)
    """

    def __init__(self, source, history_size=3, chunk=1):
        dataset = load_dataset(source) if isinstance(source, (str, Path)) else source

        self.episodes = dataset["episodes"]
        self.action_dim = dataset["action_dim"]
        self.history_size = history_size
        self.chunk = chunk

        self.index = [
            (epi_idx, start)
            for epi_idx, episode in enumerate(self.episodes)
            for start in range(len(episode["actions"]) - history_size * chunk + 1)
        ]

        # frames stay compressed in memory, except for the last few episodes used
        self.frames = lru_cache(maxsize=8)(
            lambda epi_idx: decompress(self.episodes[epi_idx]["frames"])
        )

    def __getitem__(self, idx):
        epi_idx, start = self.index[idx]
        end = start + self.history_size * self.chunk

        actions = torch.from_numpy(self.episodes[epi_idx]["actions"][start:end])

        return {
            "obs": torch.from_numpy(self.frames(epi_idx)[start : end + 1 : self.chunk]),
            "actions": actions.view(self.history_size, -1),
        }

    def __len__(self):
        return len(self.index)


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
