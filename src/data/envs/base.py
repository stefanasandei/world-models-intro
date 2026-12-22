import gymnasium as gym


class BaseEnv(gym.Wrapper):
    id: str
    repeat = 1  # env steps per action: more motion and shorter horizons to plan over
    noop = 0

    def __init__(self):
        super().__init__(gym.make(self.id, render_mode="rgb_array"))

    def step(self, action):
        total = 0.0
        for _ in range(self.repeat):
            observation, reward, terminated, truncated, info = self.env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        return observation, total, terminated, truncated, info

    def policy(self, observation):
        """Collects the dataset."""
        return self.action_space.sample()

    def goal(self):
        """Frame of the goal state."""
        raise NotImplementedError

    def solved(self, terminated, episode_return):
        return terminated

    def metrics(self, latents, states, split, rollouts, rollout_states):
        """Extra rows for the eval table, probes train on the first `split` episodes."""
        return {}
