"""Env specific settings, one module per env: action repeat, how to collect
data (make_dataset kwargs) and the goal frame."""

import gymnasium as gym

from ..data import make_dataset
from ..wrappers import ActionRepeat
from . import mountaincar

ENVS = {
    "MountainCar-v0": mountaincar.CONFIG,
}


def make_env(env_id):
    repeat = ENVS.get(env_id, {}).get("repeat", 1)
    env = gym.make(env_id, render_mode="rgb_array")
    return ActionRepeat(env, repeat) if repeat > 1 else env


def collect(env_id, n_samples, **kwargs):
    """make_dataset with the env's wrappers and collection settings."""
    env = make_env(env_id)
    kwargs = {**ENVS.get(env_id, {}).get("collect", {}), **kwargs}
    dataset = make_dataset(env, n_samples, **kwargs)
    env.close()
    return dataset
