"""Plan through the world model with CEM.

python3 ./src/play.py graph   # steps to the goal along the data (default)
python3 ./src/play.py probe   # x position from a linear probe (sanity check)
python3 ./src/play.py goal    # latent distance to the goal frame
"""

import sys
from collections import deque

import numpy as np
import pygame
import torch

from cost import GraphDistance, encode_episodes, goal_distance, position_probe
from data import load_dataset, make_env, resize, to_obs
from model import LeWorldModel
from solver import CEMSolver

# 0. setup
device = "cuda" if torch.cuda.is_available() else "cpu"
seed = 67
torch.random.manual_seed(seed)
torch.set_grad_enabled(False)

env = make_env("MountainCar-v0")
action_dim = env.action_space.n

# 1. model
model = LeWorldModel(action_dim=action_dim, history_size=3).to(device)
model.load_state_dict(torch.load("./cache/lewm-mountaincar.pt", map_location=device))
model.predict = torch.compile(model.predict, mode="reduce-overhead")  # cuda graphs

solver = CEMSolver(model, horizon=20, pop_size=32, n_elites=4, n_iters=4, discrete=True)
history_size = solver.history_size


def encode(frames):
    return model.encode(to_obs(np.stack(frames)).unsqueeze(0).to(device))


# 2. cost; goal = the car parked on the flag
env.reset(seed=seed)
goal_position = env.unwrapped.goal_position
env.unwrapped.state = np.array([goal_position, 0.0])
goal_frame = env.render()
goal = encode([resize(goal_frame)])[:, 0]

episodes = load_dataset("./cache/mountaincar-v0.pkl")["episodes"]
latents = encode_episodes(model, episodes)

COSTS = {
    "goal": lambda: goal_distance(goal),
    "probe": lambda: position_probe(latents, episodes),
    "graph": lambda: GraphDistance(
        latents, [e["states"][:, 0] >= goal_position for e in episodes]
    ),
}
cost_fn = COSTS[sys.argv[1] if len(sys.argv) > 1 else "graph"]()

# 3. play
pygame.init()
height, width = goal_frame.shape[:2]
screen = pygame.display.set_mode((2 * width, height))  # current | goal
pygame.display.set_caption("CEM planner - MountainCar-v0")
clock = pygame.time.Clock()


def draw(frame):
    for i, f in enumerate((frame, goal_frame)):
        screen.blit(pygame.surfarray.make_surface(f.swapaxes(0, 1)), (i * width, 0))
    pygame.display.flip()


running = True
while running:
    env.reset()
    frames = deque([resize(env.render())] * history_size, maxlen=history_size)
    noop = torch.zeros(action_dim, device=device)
    actions = deque([noop] * (history_size - 1), maxlen=history_size - 1)

    episode_over = False
    while running and not episode_over:
        running = not any(e.type == pygame.QUIT for e in pygame.event.get())

        past = torch.stack(list(actions)).unsqueeze(0)
        action = solver.plan(encode(frames), past, cost_fn)[0]

        _, _, terminated, truncated, _ = env.step(int(action.argmax()))
        frame = env.render()
        frames.append(resize(frame))
        actions.append(action)
        episode_over = terminated or truncated

        draw(frame)
        clock.tick(30)

    print(f"episode over: reached goal={terminated}")

env.close()
pygame.quit()
