"""Play the LeWM benchmark environments by hand.

python3 ./scripts/play-envs.py tworoom   # WASD
python3 ./scripts/play-envs.py pusht     # WASD
python3 ./scripts/play-envs.py reacher   # A/D shoulder, W/S elbow
python3 ./scripts/play-envs.py cube      # WASD move, Q/E up/down, Space grip
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("MUJOCO_GL", "egl")  # must be set before mujoco is imported

import gymnasium as gym
import numpy as np
import stable_worldmodel  # noqa: F401  (registers the swm/* envs)
from gymnasium.utils.play import play

a = lambda *v: np.array(v, dtype=np.float32)

MOVE = {"w": a(0, -1), "s": a(0, 1), "a": a(-1, 0), "d": a(1, 0)}

# name: (env id, make kwargs, key -> action, no-op action)
GAMES = {
    "tworoom": ("swm/TwoRoom-v1", {}, MOVE, a(0, 0)),
    "pusht": ("swm/PushT-v1", {}, {k: 0.3 * v for k, v in MOVE.items()}, a(0, 0)),
    "reacher": (
        "swm/ReacherDMControl-v0",
        {},
        {"a": a(-1, 0), "d": a(1, 0), "w": a(0, 1), "s": a(0, -1)},
        a(0, 0),
    ),
    # action = [dx, dy, dz, yaw, gripper]
    "cube": (
        "swm/OGBCube-v0",
        {"env_type": "single"},
        {
            "w": a(1, 0, 0, 0, -1),
            "s": a(-1, 0, 0, 0, -1),
            "a": a(0, 1, 0, 0, -1),
            "d": a(0, -1, 0, 0, -1),
            "q": a(0, 0, 1, 0, -1),
            "e": a(0, 0, -1, 0, -1),
            " ": a(0, 0, 0, 0, 1),
        },
        a(0, 0, 0, 0, -1),
    ),
}


class OwnThread(gym.Wrapper):
    """Run the env on its own thread, so MuJoCo's OpenGL context
    doesn't fight pygame's on the main thread (black frames)."""

    def __init__(self, make):
        self.pool = ThreadPoolExecutor(1)
        super().__init__(self.run(make))

    def run(self, fn, *args, **kwargs):
        return self.pool.submit(fn, *args, **kwargs).result()

    def reset(self, **kwargs):
        return self.run(self.env.reset, **kwargs)

    def step(self, action):
        return self.run(self.env.step, action)

    def render(self):
        return self.run(self.env.render)

    def close(self):
        return self.run(self.env.close)


def make(env_id, kwargs):
    env = gym.make(env_id, disable_env_checker=True, **kwargs)
    env.unwrapped.render_mode = "rgb_array"  # play() shows env.render() frames
    return env


env_id, kwargs, keys, noop = GAMES[sys.argv[1] if len(sys.argv) > 1 else "tworoom"]
env = OwnThread(lambda: make(env_id, kwargs))
play(env, keys_to_action=keys, noop=noop, fps=10, zoom=3)
env.close()
