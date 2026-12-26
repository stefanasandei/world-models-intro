import numpy as np
from gymnasium.envs.box2d.lunar_lander import (
    SCALE,
    VIEWPORT_H,
    VIEWPORT_W,
)
from sklearn.linear_model import LinearRegression

from .base import BaseEnv, fit_probe


class LunarLander(BaseEnv):
    id = "LunarLander-v3"

    def random_state(self, rng):
        env = self.unwrapped
        width, height = VIEWPORT_W / SCALE, VIEWPORT_H / SCALE
        x = rng.uniform(0.05, 0.95) * width
        terrain = np.array([env.sky_polys[0][0], *(poly[1] for poly in env.sky_polys)])
        ground = np.interp([x - 1, x, x + 1], *terrain.T).max()  # below the lander
        y = rng.uniform(ground + 0.6, height)  # from standing on its legs
        self.place(
            position=(x, y),
            angle=rng.uniform(-0.8, 0.8),
            velocity=rng.uniform(-6, 6, size=2),
            spin=rng.uniform(-2, 2),
        )

    def place(self, position, angle=0.0, velocity=(0, 0), spin=0.0):
        """Moves the lander and its legs as one rigid body."""
        lander, legs = self.unwrapped.lander, self.unwrapped.legs
        offsets = [
            (lander.GetLocalPoint(b.position), b.angle - lander.angle) for b in legs
        ]
        velocity = tuple(map(float, velocity))

        lander.transform = (tuple(map(float, position)), float(angle))
        for leg, (offset, tilt) in zip(legs, offsets):
            leg.transform = (lander.GetWorldPoint(offset), float(angle + tilt))
        for body in (lander, *legs):
            body.linearVelocity, body.angularVelocity = velocity, float(spin)
            body.awake = True

    def goal(self):
        self.reset()
        env = self.unwrapped
        # put onto the middle of the pad, until it's at rest
        self.place(position=(VIEWPORT_W / SCALE / 2, env.helipad_y + 0.5))
        while env.lander.awake:
            env.step(self.noop)
        env._clean_particles(True)
        return self.render()

    def solved(self, terminated, episode_return):
        return terminated and episode_return >= 200  # crashing terminates too

    def probe_targets(self, layout, states):
        self.reset(seed=int(layout))
        env = self.unwrapped
        width, height = VIEWPORT_W / SCALE / 2, VIEWPORT_H / SCALE / 2  # state units
        xs, ys = np.array([env.sky_polys[0][0], *(p[1] for p in env.sky_polys)]).T
        terrain = (ys - env.helipad_y) / height
        x, y, vx, vy, angle, spin = states[:, :6].T
        ground = np.interp((x + 1) * width, xs, terrain)
        outside = [i for i in range(len(xs)) if abs(i - len(xs) // 2) > 1]
        return {
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy,
            "angle": np.sin(angle),
            "spin": spin,
            "ground below": ground,
            "height above ground": y - ground,
            # the pad always looks the same
            **{f"terrain/{i}": np.full(len(x), terrain[i]) for i in outside},
        }

    def metrics(self, latents, states, split, rollouts, rollout_states):
        Z = [z[1:] for z in latents]
        pairs = [np.hstack([z[1:], np.diff(z, axis=0)]) for z in latents]
        # x, y, vx, vy, angle, angular velocity, leg contacts
        pos, vel = [[y[:, i] for y in states] for i in ([0, 1], [2, 3])]
        # the lander can spin past a full turn, which looks the same
        angle = [np.stack([np.sin(y[:, 4]), np.cos(y[:, 4])], axis=1) for y in states]

        probe, pos_r2 = fit_probe(LinearRegression(), Z, pos, split)
        _, vel_r2 = fit_probe(LinearRegression(), pairs, vel, split)
        _, angle_r2 = fit_probe(LinearRegression(), Z, angle, split)

        pred = probe.predict(rollouts.reshape(-1, rollouts.shape[-1]))
        pos_errors = pred.reshape(*rollouts.shape[:2], 2) - rollout_states[..., :2]
        return {
            "position probe R^2": pos_r2,
            "velocity probe R^2": vel_r2,
            "angle probe R^2 (sin, cos)": angle_r2,
            "rollout position error": np.linalg.norm(pos_errors, axis=-1).mean(axis=0),
        }
