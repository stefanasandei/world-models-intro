"""Plan through the world model with CEM, towards the goal frame."""

import pygame
import torch

from cost import goal_distance
from data import CHECKPOINT_PATH, Env, resize, to_obs
from model import LeWorldModel
from solver import CEMSolver, play_episode

# 0. setup
device = "cuda" if torch.cuda.is_available() else "cpu"
seed = 67
torch.random.manual_seed(seed)
torch.set_grad_enabled(False)

env = Env()
action_dim = env.action_space.n

# 1. model
model = LeWorldModel(action_dim=action_dim, chunk=env.chunk).to(device)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
model.predict = torch.compile(model.predict, mode="reduce-overhead")  # cuda graphs

solver = CEMSolver(model)

# 2. cost
env.reset(seed=seed)
goal_frame = env.goal()
goal = model.encode(to_obs(resize(goal_frame)).unsqueeze(0).to(device))
cost_fn = goal_distance(goal, model.whiten)

# 3. play
pygame.init()
height, width = goal_frame.shape[:2]
screen = pygame.display.set_mode((2 * width, height))  # current | goal
pygame.display.set_caption(f"CEM planner - {env.id}")
clock = pygame.time.Clock()


def draw(frame):
    for i, f in enumerate((frame, goal_frame)):
        screen.blit(pygame.surfarray.make_surface(f.swapaxes(0, 1)), (i * width, 0))
    pygame.display.flip()


running = True
while running:
    solved = False
    for frame, solved in play_episode(env, solver, cost_fn):
        draw(frame)
        clock.tick(30)
        running = not any(e.type == pygame.QUIT for e in pygame.event.get())
        if not running:
            break

    print(f"episode over: reached goal={solved}")

env.close()
pygame.quit()
