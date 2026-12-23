import numpy as np
import torch

from cost import encode_episodes, goal_distance
from data import CHECKPOINT_PATH, Env, make_dataset, resize, to_obs
from model import LeWorldModel
from solver import CEMSolver, play_episode

# 0. setup
device = "cuda" if torch.cuda.is_available() else "cpu"
seed = 67
torch.random.manual_seed(seed)
torch.set_grad_enabled(False)

# 1. data: fresh random episodes the model never trained on
env = Env()
dataset = make_dataset(env, 4000, seed=seed)
episodes = dataset["episodes"]
split = int(0.7 * len(episodes))

model = LeWorldModel(action_dim=dataset["action_dim"], chunk=env.chunk).to(device)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
model.predict = torch.compile(model.predict, mode="reduce-overhead")  # cuda graphs

solver = CEMSolver(model)
history_size = solver.history_size

latents = encode_episodes(model, episodes)  # (T + 1, D) per episode

# 2. open loop rollouts: predict `horizon` latents from recorded actions
horizon, stride = 10, 5
size = history_size - 1 + horizon  # chunks per window
rollouts, targets, last, states = [], [], [], []

for z, episode in zip(latents[split:], episodes[split:]):
    actions = torch.from_numpy(episode["actions"]).to(device)

    for t in range(0, len(z) - size * env.chunk, stride):
        # the first H frames with H - 1 chunks of actions as history,
        # the other chunks lead to the other frames
        end = t + size * env.chunk
        window = z[t : end + 1 : env.chunk]
        chunks = actions[t:end].view(1, size, -1)
        rollout = model.rollout(
            window[:history_size].unsqueeze(0),
            chunks[:, : history_size - 1],
            chunks[:, history_size - 1 :],
        )
        rollouts.append(rollout[0])
        targets.append(window[history_size:])
        last.append(window[history_size - 1 : history_size])
        states.append(episode["states"][t - 1 + env.chunk : end : env.chunk][-horizon:])

rollouts, targets, last = [torch.stack(x) for x in (rollouts, targets, last)]
z_var = torch.cat(latents).var(dim=0).sum()


def rollout_error(pred):
    # per step, normalized by the latent variance
    return ((pred - targets).square().sum(-1) / z_var).mean(0).cpu().numpy()


# 3. planning: how often the planner reaches the goal from random starts
n_episodes = 50
env.reset(seed=seed)
goal_frame = resize(env.goal())
goal = model.encode(to_obs(goal_frame).unsqueeze(0).to(device))
cost_fn = goal_distance(goal, model.whiten)

steps = []  # to the goal, for the solved episodes
for _ in range(n_episodes):
    *_, (step, (_, solved)) = enumerate(play_episode(env, solver, cost_fn), 1)
    if solved:
        steps.append(step)
env.close()

# 4. metrics, as the markdown table of the readme
metrics = {
    "planning success": f"{len(steps)}/{n_episodes}",
    "mean steps to the goal": np.mean(steps) if steps else "-",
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


def fmt(value):
    if isinstance(value, np.ndarray):  # one value per rollout step
        return " / ".join(f"{value[k - 1]:.3f}" for k in (1, 2, 5, 10))
    return value if isinstance(value, str) else f"{value:.3f}"


print(f"\n| {env.id} | |\n|---|---|")
for name, value in metrics.items():
    print(f"| {name} | {fmt(value)} |")
