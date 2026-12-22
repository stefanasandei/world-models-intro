import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor

from .base import BaseEnv


def fit_probe(probe, X, y, split):
    probe.fit(np.concatenate(X[:split]), np.concatenate(y[:split]))
    pred = probe.predict(np.concatenate(X[split:]))
    return probe, r2_score(np.concatenate(y[split:]), pred)


class MountainCar(BaseEnv):
    id = "MountainCar-v0"
    repeat = 4
    noop = 1

    def policy(self, observation):
        # push along the velocity to swing up the hill, half of the time
        if self.unwrapped.np_random.random() < 0.5:
            return self.action_space.sample()
        return 2 if observation[1] >= 0 else 0

    def goal(self):
        self.reset()
        # the car parked on the flag
        self.unwrapped.state = np.array([self.unwrapped.goal_position, 0.0])
        return self.render()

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
