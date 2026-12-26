import gymnasium as gym
import numpy as np
from sklearn.metrics import r2_score


def fit_probe(probe, X, y, split):
    probe.fit(np.concatenate(X[:split]), np.concatenate(y[:split]))
    pred = probe.predict(np.concatenate(X[split:]))
    return probe, r2_score(np.concatenate(y[split:]), pred)


class BaseEnv(gym.Wrapper):
    id: str
    noop = 0

    def __init__(self, repeat=1):
        super().__init__(gym.make(self.id, render_mode="rgb_array"))
        # env steps per action: more motion and shorter horizons to plan over
        self.repeat = repeat

    def step(self, action):
        total = 0.0
        for _ in range(self.repeat):
            observation, reward, terminated, truncated, info = self.env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        return observation, total, terminated, truncated, info

    def random_state(self, rng):
        """Moves the env to a uniformly random state, to start a recording from."""
        raise NotImplementedError

    def goal(self):
        """Frame of the goal state."""
        raise NotImplementedError

    def solved(self, terminated, episode_return):
        return terminated

    def probe_targets(self, layout, states):
        """What the probes read from the latents, for `states` (N, S) in one layout: arrays
        (N,) by name. Names like "terrain/3" are averaged."""
        return {str(i): states[:, i] for i in range(states.shape[1])}

    def metrics(self, latents, states, split, rollouts, rollout_states):
        """Extra rows for the eval table, probes train on the first `split` episodes."""
        return {}
