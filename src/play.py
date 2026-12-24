"""Plan through the world model with CEM, with the reward head or towards the goal frame."""

import hydra
import numpy as np
import pygame
import torch
from PIL import Image, ImageDraw, ImageFont

from cost import goal_distance
from data import ENVS, resize, to_obs
from model import LeWorldModel
from reward import load_reward_head, negative_return
from solver import CEMSolver, play_episode


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg):
    # 0. setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.random.manual_seed(cfg.seed)
    torch.set_grad_enabled(False)

    env = ENVS[cfg.name](cfg.repeat)

    # 1. model
    model = LeWorldModel(env.action_space.n, cfg.chunk, **cfg.model).to(device)
    model.load_state_dict(torch.load(cfg.paths.checkpoint, map_location=device))
    model.predict = torch.compile(model.predict, mode="reduce-overhead")  # cuda graphs

    solver = CEMSolver(model, **cfg.solver)

    # 2. cost
    if cfg.reward_head:
        cost_fn = negative_return(
            load_reward_head(cfg.paths.reward_head, model, device)
        )
    else:
        env.reset(seed=cfg.seed)
        goal = model.encode(to_obs(resize(env.goal())).unsqueeze(0).to(device))
        cost_fn = goal_distance(goal, model.whiten)

    # 3. play
    pygame.init()
    env.reset()
    height, width = env.render().shape[:2]
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption(f"CEM planner - {env.id}")
    font = ImageFont.load_default(18)  # pygame.font fails on python 3.14
    clock = pygame.time.Clock()

    def draw(frame, text):
        image = Image.fromarray(frame)
        ImageDraw.Draw(image).text(
            (10, 8), text, "white", font, stroke_width=2, stroke_fill="black"
        )
        frame = np.asarray(image).swapaxes(0, 1)
        screen.blit(pygame.surfarray.make_surface(frame), (0, 0))
        pygame.display.flip()

    running, n = True, 0
    while running:
        n += 1
        for frame, episode_return, solved in play_episode(env, solver, cost_fn):
            text = f"episode {n}   return {episode_return:.0f}"
            draw(frame, text)
            clock.tick(30)
            running = not any(e.type == pygame.QUIT for e in pygame.event.get())
            if not running:
                break
        else:  # the episode is over
            print(f"episode over: reached goal={solved}")
            draw(frame, f"{text}   {'success' if solved else 'failed'}")
            pygame.time.wait(1500)

    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
