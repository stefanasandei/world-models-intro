import pickle
from pathlib import Path

import numpy as np
import torch
from compression import zstd
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

IMAGE_SIZE = 224


def resize(frame, image_size=IMAGE_SIZE):
    frame = Image.fromarray(frame).resize((image_size, image_size))
    return np.array(frame, dtype=np.uint8)


def to_obs(frames):
    # uint8 (..., H, W, 3) -> float32 (..., 3, H, W) in [0, 1]
    return torch.as_tensor(frames).movedim(-1, -3).float() / 255.0


def make_dataset(env, n_samples, seed=None):
    env.reset(seed=seed)
    env.action_space.seed(seed)
    action_dim = env.action_space.n
    one_hot = np.eye(action_dim, dtype=np.float32)

    episodes = []
    n_frames = 0

    with tqdm(total=n_samples, desc=env.id, unit="frame") as bar:
        while n_frames < n_samples:
            observation, _ = env.reset()
            frames = [resize(env.render())]
            actions, rewards, states = [], [], []

            episode_over = False
            while not episode_over:
                action = env.policy(observation)
                observation, reward, terminated, truncated, _ = env.step(action)

                frames.append(resize(env.render()))
                actions.append(one_hot[action])
                rewards.append(float(reward))
                states.append(observation)

                episode_over = terminated or truncated
                bar.update(1)

            n_frames += len(actions)
            # actions[t] leads frames[t] -> frames[t + 1], states[t] is frames[t + 1]
            episodes.append(
                {
                    "frames": np.stack(frames),  # (T + 1, H, W, 3) uint8
                    "actions": np.stack(actions),  # (T, action_dim)
                    "rewards": np.array(rewards, dtype=np.float32),  # (T,)
                    "states": np.stack(states),  # (T, state_dim)
                }
            )

    return {"env_id": env.id, "action_dim": action_dim, "episodes": episodes}


def compress(frames):
    # whole episodes: consecutive frames are nearly identical
    return {"shape": frames.shape, "zstd": zstd.compress(frames.tobytes())}


def decompress(frames):
    # bytearray, as torch wants writable memory
    data = bytearray(zstd.decompress(frames["zstd"]))
    return np.frombuffer(data, dtype=np.uint8).reshape(frames["shape"])


def cache_dataset(dataset, path):
    episodes = [{**e, "frames": compress(e["frames"])} for e in dataset["episodes"]]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({**dataset, "episodes": episodes}, f)
    return path


def load_dataset(path):
    with open(path, "rb") as f:
        dataset = pickle.load(f)
    for episode in dataset["episodes"]:
        episode["frames"] = decompress(episode["frames"])
    return dataset


class GymnasiumDataset(Dataset):
    """Sliding windows of `history_size` actions and the `history_size + 1` frames
    around them, so every action has a next frame to predict.

    Returns dicts of:
        obs:     uint8 (history_size + 1, image_size, image_size, 3), see `to_obs`
        actions: float32 (history_size, action_dim)
        rewards: float32 (history_size,)
    """

    def __init__(self, source, history_size=3):
        dataset = load_dataset(source) if isinstance(source, (str, Path)) else source

        self.episodes = dataset["episodes"]
        self.action_dim = dataset["action_dim"]
        self.history_size = history_size

        self.index = [
            (epi_idx, start)
            for epi_idx, episode in enumerate(self.episodes)
            for start in range(len(episode["actions"]) - history_size + 1)
        ]

    def __getitem__(self, idx):
        epi_idx, start = self.index[idx]
        episode = self.episodes[epi_idx]
        end = start + self.history_size

        actions = torch.from_numpy(episode["actions"][start:end])
        rewards = torch.from_numpy(episode["rewards"][start:end])

        return {
            "obs": torch.from_numpy(episode["frames"][start : end + 1]),
            "actions": actions,
            "rewards": rewards,
        }

    def __len__(self):
        return len(self.index)
