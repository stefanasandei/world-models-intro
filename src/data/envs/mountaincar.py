import numpy as np


def random_state(env, observation):
    # Start anywhere in the observation space instead of the valley.
    state = env.observation_space.sample().astype(np.float64)
    env.unwrapped.state = state
    return state


def pump(eps):
    """Push along the velocity to swing up the hill, with a random action `eps`
    of the time."""

    def policy(env, observation):
        if env.unwrapped.np_random.random() < eps:
            return env.action_space.sample()
        return 2 if observation[1] >= 0 else 0

    return policy


def goal(env):
    env.reset()
    # The car parked on the flag.
    env.unwrapped.state = np.array([env.unwrapped.goal_position, 0.0])
    return env.render()


CONFIG = {
    "repeat": 4,
    "noop": 1,
    "collect": {"policy": pump(eps=0.5)},
    "goal": goal,
}
