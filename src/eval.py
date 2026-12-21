import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader

from cost import encode_episodes
from data import GymnasiumDataset, collect
from model import LeWorldModel
from solver import CEMSolver

# 0. setup
device = "cuda" if torch.cuda.is_available() else "cpu"
seed = 67
torch.random.manual_seed(seed)
torch.set_grad_enabled(False)

# 1. data: fresh random episodes the model never trained on
dataset = collect("MountainCar-v0", 4000, seed=seed)
episodes = dataset["episodes"]
split = int(0.7 * len(episodes))

model = LeWorldModel(action_dim=dataset["action_dim"], history_size=3).to(device)
model.load_state_dict(torch.load("./cache/lewm-mountaincar.pt", map_location=device))
train = GymnasiumDataset({**dataset, "episodes": episodes[:split]})
model.recalibrate(DataLoader(train, batch_size=64, shuffle=True))

solver = CEMSolver(model)
history_size = solver.history_size

latents = encode_episodes(model, episodes)  # (T + 1, D) per episode

# 2. linear probe: latent of frames[t + 1] -> states[t] = (position, velocity)
X = [z[1:].cpu().numpy() for z in latents]
Y = [e["states"] for e in episodes]

probe = LinearRegression().fit(np.concatenate(X[:split]), np.concatenate(Y[:split]))
pred = probe.predict(np.concatenate(X[split:]))
r2 = r2_score(np.concatenate(Y[split:]), pred, multioutput="raw_values")
print(f"probe R^2: position={r2[0]:.3f} velocity={r2[1]:.3f}")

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
        pos = probe.predict(rollout.cpu().numpy())[:, 0]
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
