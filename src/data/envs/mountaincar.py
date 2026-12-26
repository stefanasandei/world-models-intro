import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

from .base import BaseEnv, fit_probe


class MountainCar(BaseEnv):
    id = "MountainCar-v0"
    noop = 1

    def random_state(self, rng):
        space = self.unwrapped.observation_space
        self.unwrapped.state = rng.uniform(space.low, space.high)

    def goal(self):
        self.reset()
        # the car parked on the flag
        self.unwrapped.state = np.array([self.unwrapped.goal_position, 0.0])
        return self.render()

    def probe_targets(self, layout, states):
        return {"x": states[:, 0], "vx": states[:, 1]}

    def metrics(self, latents, states, split, rollouts, rollout_states):
        # position is linear in the latent. Velocity needs the latent change too, as a
        # single frame doesn't show it, and k-NN, as the direction of that change
        # depends on the position
        Z = [z[1:] for z in latents]
        pairs = [np.hstack([z[1:], np.diff(z, axis=0)]) for z in latents]
        pos, vel = [[y[:, i] for y in states] for i in range(2)]

        probe, pos_r2 = fit_probe(LinearRegression(), Z, pos, split)
        _, vel_r2 = fit_probe(KNeighborsRegressor(), pairs, vel, split)

        pred = probe.predict(rollouts.reshape(-1, rollouts.shape[-1]))
        pos_errors = np.abs(pred.reshape(rollouts.shape[:2]) - rollout_states[..., 0])
        return {
            "position probe R^2": pos_r2,
            "velocity probe R^2": vel_r2,
            "rollout position error": pos_errors.mean(axis=0),
        }
