"""Env specific settings: wrappers and how to collect data in each env."""

import gymnasium as gym
import numpy as np

from .data import make_dataset
from .wrappers import ActionRepeat


def random_state(env, observation):
    """Start anywhere in the observation space, for classic control envs whose
    state is their observation."""
    state = env.observation_space.sample().astype(np.float64)
    env.unwrapped.state = state
    return state


def pump(eps):
    """MountainCar: push along the velocity to swing up the hill, with a random
    action `eps` of the time."""

    def policy(env, observation):
        if env.unwrapped.np_random.random() < eps:
            return env.action_space.sample()
        return 2 if observation[1] >= 0 else 0

    return policy


ENVS = {
    "MountainCar-v0": {"repeat": 4, "collect": {"policy": pump(eps=0.5)}},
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
