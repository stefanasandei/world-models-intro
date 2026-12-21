import pickle
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

IMAGE_SIZE = 224


def make_dataset(env_id, n_samples, image_size=IMAGE_SIZE):
    env = gym.make(env_id, render_mode="rgb_array")
    action_dim = env.action_space.n
    one_hot = np.eye(action_dim, dtype=np.float32)

    episodes = []
    n_frames = 0

    def _render(env, image_size=IMAGE_SIZE):
        frame = Image.fromarray(env.render())
        return np.array(frame.resize((image_size, image_size)), dtype=np.uint8)

    with tqdm(total=n_samples, desc=env_id, unit="frame") as bar:
        while n_frames < n_samples:
            env.reset()
            frames = [_render(env, image_size)]
            actions, rewards, states = [], [], []

            episode_over = False
            while not episode_over:
                action = env.action_space.sample()
                observation, reward, terminated, truncated, _ = env.step(action)

                frames.append(_render(env, image_size))
                actions.append(one_hot[action])
                rewards.append(float(reward))
                states.append(observation)

                episode_over = terminated or truncated
                bar.update(1)

            n_frames += len(actions)
            episodes.append(
                {
                    "frames": np.stack(frames),  # (T + 1, H, W, 3) uint8
                    "actions": np.stack(
                        actions
                    ),  # (T, action_dim), frames[t] -> frames[t+1]
                    "rewards": np.array(rewards, dtype=np.float32),  # (T,)
                    "states": np.stack(states),  # (T, state_dim)
                }
            )

    env.close()
    return {"env_id": env_id, "action_dim": action_dim, "episodes": episodes}


def cache_dataset(dataset, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(dataset, f)
    return path


def load_dataset(path):
    with open(path, "rb") as f:
        return pickle.load(f)


class GymnasiumDataset(Dataset):
    """Sliding windows of `history_size` frames for LeWorldModel training.

    Returns dicts of:
        obs:     float32 (history_size, 3, image_size, image_size) in [0, 1]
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

        obs = torch.from_numpy(episode["frames"][start:end])
        actions = torch.from_numpy(episode["actions"][start:end])
        rewards = torch.from_numpy(episode["rewards"][start:end])

        return {
            "obs": obs.permute(0, 3, 1, 2).float() / 255.0,
            "actions": actions,
            "rewards": rewards,
        }

    def __len__(self):
        return len(self.index)


if __name__ == "__main__":
    path = Path(__file__).resolve().parent.parent / "cache" / "mountaincar-v0.pkl"
    if not path.exists():
        cache_dataset(make_dataset("MountainCar-v0", 10_000), path)

    ds = GymnasiumDataset(path, history_size=3)
    print(len(ds), ds[0]["obs"].shape, ds[0]["actions"].shape)
