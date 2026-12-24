import hydra
import numpy as np
import torch

from cost import encode_episodes, goal_distance
from data import ENVS, make_dataset, resize, to_obs
from model import LeWorldModel
from reward import load_reward_head, negative_return
from solver import CEMSolver, play_episode


def fmt(value):
    if isinstance(value, np.ndarray):  # one value per rollout step
        return " / ".join(f"{value[k - 1]:.3f}" for k in (1, 2, 5, 10))
    return value if isinstance(value, str) else f"{value:.3f}"


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg):
    # 0. setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.random.manual_seed(cfg.seed)
    torch.set_grad_enabled(False)

    # 1. data: fresh random episodes the model never trained on
    env = ENVS[cfg.name](cfg.repeat)
    n_actions = cfg.data.n_chunks * cfg.chunk
    dataset = make_dataset(env, 4000, n_actions, cfg.data.tail, cfg.seed)
    episodes = dataset["episodes"]
    split = int(0.7 * len(episodes))

    model = LeWorldModel(dataset["action_dim"], cfg.chunk, **cfg.model).to(device)
    model.load_state_dict(torch.load(cfg.paths.checkpoint, map_location=device))
    model.predict = torch.compile(model.predict, mode="reduce-overhead")  # cuda graphs

    solver = CEMSolver(model, **cfg.solver)
    history_size = solver.history_size

    latents = encode_episodes(model, episodes)  # (T + 1, D) per episode

    # 2. open loop rollouts: predict `horizon` latents from recorded actions
    horizon, stride = 10, 5
    size = history_size - 1 + horizon  # chunks per window
    rollouts, targets, last, states = [], [], [], []

    for z, episode in zip(latents[split:], episodes[split:]):
        actions = torch.from_numpy(episode["actions"]).to(device)

        for t in range(0, len(z) - size * cfg.chunk, stride):
            # the first H frames with H - 1 chunks of actions as history,
            # the other chunks lead to the other frames
            end = t + size * cfg.chunk
            window = z[t : end + 1 : cfg.chunk]
            chunks = actions[t:end].view(1, size, -1)
            rollout = model.rollout(
                window[:history_size].unsqueeze(0),
                chunks[:, : history_size - 1],
                chunks[:, history_size - 1 :],
            )
            rollouts.append(rollout[0])
            targets.append(window[history_size:])
            last.append(window[history_size - 1 : history_size])
            states.append(
                episode["states"][t - 1 + cfg.chunk : end : cfg.chunk][-horizon:]
            )

    rollouts, targets, last = [torch.stack(x) for x in (rollouts, targets, last)]
    z_var = torch.cat(latents).var(dim=0).sum()

    def rollout_error(pred):
        # per step, normalized by the latent variance
        return ((pred - targets).square().sum(-1) / z_var).mean(0).cpu().numpy()

    # 3. planning: how often it solves the env, with the reward head or the goal image
    n_episodes = 50
    if cfg.reward_head:
        cost_fn = negative_return(
            load_reward_head(cfg.paths.reward_head, model, device)
        )
    else:
        env.reset(seed=cfg.seed)
        goal = model.encode(to_obs(resize(env.goal())).unsqueeze(0).to(device))
        cost_fn = goal_distance(goal, model.whiten)

    steps = []  # of the solved episodes
    for i in range(n_episodes):
        episode = play_episode(env, solver, cost_fn, seed=cfg.seed + i)
        *_, (step, (*_, solved)) = enumerate(episode, 1)
        if solved:
            steps.append(step)
    env.close()

    # 4. metrics, as the markdown table of the readme
    metrics = {
        "planning success": f"{len(steps)}/{n_episodes}",
        "mean steps of the solved episodes": np.mean(steps) if steps else "-",
        "rollout error": rollout_error(rollouts),
        "rollout error, copying the last frame": rollout_error(last),
        **env.metrics(
            [z.cpu().numpy() for z in latents],
            [e["states"] for e in episodes],
            split,
            rollouts.cpu().numpy(),
            np.stack(states),
        ),
    }

    print(f"\n| {env.id} | |\n|---|---|")
    for name, value in metrics.items():
        print(f"| {name} | {fmt(value)} |")


if __name__ == "__main__":
    main()
