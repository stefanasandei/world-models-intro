import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor

from cost import GraphDistance, encode_episodes
from data import ENVS, collect, load_dataset, make_env, resize, to_obs
from model import LeWorldModel
from solver import CEMSolver, play_episode

# 0. setup
device = "cuda" if torch.cuda.is_available() else "cpu"
seed = 67
torch.random.manual_seed(seed)
torch.set_grad_enabled(False)

# 1. data: fresh random episodes the model never trained on
env_id = "MountainCar-v0"
dataset = collect(env_id, 4000, seed=seed)
episodes = dataset["episodes"]
split = int(0.7 * len(episodes))

model = LeWorldModel(action_dim=dataset["action_dim"], history_size=3).to(device)
model.load_state_dict(torch.load("./cache/lewm-mountaincar.pt", map_location=device))
model.predict = torch.compile(model.predict, mode="reduce-overhead")  # cuda graphs

solver = CEMSolver(model)
history_size = solver.history_size

latents = encode_episodes(model, episodes)  # (T + 1, D) per episode

# 2. probes of states[t] = (position, velocity) at frames[t + 1]: position is linear in
# the latent. Velocity needs the latent change too, as a single frame doesn't show it,
# and k-NN, as the direction of that change depends on the position
Z = [z[1:].cpu().numpy() for z in latents]
dZ = [z.diff(dim=0).cpu().numpy() for z in latents]
Y = [e["states"] for e in episodes]


def fit_probe(probe, X, y):
    """Fit a probe on the first `split` episodes, returns it and its R^2 on the rest."""
    probe.fit(np.concatenate(X[:split]), np.concatenate(y[:split]))
    pred = probe.predict(np.concatenate(X[split:]))
    return probe, r2_score(np.concatenate(y[split:]), pred)


pos_probe, pos_r2 = fit_probe(LinearRegression(), Z, [y[:, 0] for y in Y])
pairs = [np.hstack(x) for x in zip(Z, dZ)]
_, vel_r2 = fit_probe(KNeighborsRegressor(), pairs, [y[:, 1] for y in Y])
print(f"probe R^2: position={pos_r2:.3f} velocity={vel_r2:.3f}")

# 3. open loop rollouts: predict `horizon` latents from recorded actions
horizon, stride = 20, 5
z_var = torch.cat(latents).var(dim=0).sum()
errors, copy_errors, pos_errors = [], [], []

for z, episode in zip(latents[split:], episodes[split:]):
    actions = torch.from_numpy(episode["actions"]).to(device)
    states = episode["states"]

    for t in range(0, len(z) - history_size - horizon + 1, stride):
        # frames[t : t + H] with actions[t : t + H - 1] as history,
        # actions[t + H - 1 :] lead to frames[t + H :]
        end = t + history_size
        rollout = solver.rollout(
            z[t:end].unsqueeze(0),
            actions[t : end - 1].unsqueeze(0),
            actions[end - 1 : end - 1 + horizon].unsqueeze(0),
        )[0]
        target = z[end : end + horizon]

        errors.append((rollout - target).square().sum(-1) / z_var)
        copy_errors.append((z[end - 1] - target).square().sum(-1) / z_var)
        pos = pos_probe.predict(rollout.cpu().numpy())
        pos_errors.append(np.abs(pos - states[end - 1 : end - 1 + horizon, 0]))

errors = torch.stack(errors).mean(0).cpu()
copy_errors = torch.stack(copy_errors).mean(0).cpu()
pos_errors = np.stack(pos_errors).mean(0)
pos_range = np.ptp(np.concatenate(Y)[:, 0])

print(f"\nrollout error over {len(pos_errors)} steps (normalized by latent variance)")
print(f"{'step':>4} {'model':>8} {'copy last':>10} {'|pos err|':>10}")
for k in [0, 1, 2, 4, 9, 14, 19]:
    print(
        f"{k + 1:>4} {errors[k]:>8.3f} {copy_errors[k]:>10.3f} {pos_errors[k]:>10.4f}"
    )
print(f"position range in data: {pos_range:.3f}")

# 4. planning: how often the planner reaches the goal from random starts
n_episodes = 50
env = make_env(env_id)
env.reset(seed=seed)
goal_frame = resize(ENVS[env_id]["goal"](env))
goal = model.encode(to_obs(goal_frame).unsqueeze(0).to(device))

recorded = load_dataset("./cache/mountaincar-v0.pkl")["episodes"]
cost_fn = GraphDistance(encode_episodes(model, recorded), goal)

solved = 0
for _ in range(n_episodes):
    *_, (_, reached) = play_episode(env, solver, cost_fn)
    solved += reached
env.close()

print(f"\nplanning success: {solved}/{n_episodes}")
