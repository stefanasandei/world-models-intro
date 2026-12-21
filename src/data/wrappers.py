import gymnasium as gym


class ActionRepeat(gym.Wrapper):
    """Repeat every action `n` times and sum the rewards: more motion per step
    and shorter horizons to plan over."""

    def __init__(self, env, n):
        super().__init__(env)
        self.n = n

    def step(self, action):
        total = 0.0
        for _ in range(self.n):
            observation, reward, terminated, truncated, info = self.env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        return observation, total, terminated, truncated, info
