import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb
from cost import encode_episodes, whitening
from data import (
    CHECKPOINT_PATH,
    DATASET_PATH,
    Env,
    GymnasiumDataset,
    LayoutBatchSampler,
    to_obs,
)
from model import LeWorldModel

# 0. setup
batch_size = 128
n_layouts = 4  # per batch
device = "cuda" if torch.cuda.is_available() else "cpu"
seed = 67
torch.random.manual_seed(seed)

run = wandb.init(project="leworldmodel")

# 1. data
dataset = GymnasiumDataset(DATASET_PATH, chunk=Env.chunk)
loader = DataLoader(
    dataset,
    batch_sampler=LayoutBatchSampler(dataset, batch_size, n_layouts),
    num_workers=8,
    persistent_workers=True,
    multiprocessing_context="fork",  # shares the dataset instead of copying it
    pin_memory=device == "cuda",
)

batch = next(iter(loader))
print("First dataset batch:")
print({k: batch[k].shape for k in batch})

# 2. model
model = LeWorldModel(action_dim=dataset.action_dim, chunk=Env.chunk).to(device)
# model.load_state_dict(torch.load(CHECKPOINT_PATH))
model.encoder.compile()
model.predictor.compile()

# 3. training
epochs = 3
lr = 2e-4
lambd = 0.02

optimizer = AdamW(model.parameters(), lr=lr)
scheduler = CosineAnnealingLR(optimizer, T_max=epochs * len(loader))

model.train()
print(f"Training for {epochs} epochs")
for epoch in range(epochs):
    avg_loss = 0.0

    for batch in tqdm(loader):
        batch = {k: batch[k].to(device, non_blocking=True) for k in batch}
        obs = to_obs(batch["obs"])

        loss, pred_loss, reg_loss, inverse_loss = model.loss(
            obs, batch["actions"], lambd, n_layouts
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        avg_loss += loss.item()
        run.log(
            {
                "loss": loss.item(),
                "pred_loss": pred_loss.item(),
                "reg_loss": reg_loss.item(),
                "inverse_loss": inverse_loss.item(),
                "ratio": lambd * reg_loss.item() / pred_loss.item(),
                "lr": scheduler.get_last_lr()[0],
            }
        )

    avg_loss = avg_loss / len(loader)
    print(f"epoch {epoch}: avg_loss={avg_loss:.2f}")

print("Training done!")

# eval mode batch norm stats must match the batch stats seen during training
model.recalibrate(loader)

# 4. rollout training: planning feeds predictions back in, which the loss above never
# does. Only for the predictor, on frozen latents, so they can't collapse
steps, batch_size = 5_000, 256
history_size, horizon = dataset.history_size, 5
size = history_size - 1 + horizon  # chunks per window

latents = torch.stack(encode_episodes(model, dataset.episodes))
actions = torch.stack([torch.from_numpy(e["actions"]) for e in dataset.episodes])
actions = actions.to(device)
frame_offsets = torch.arange(size + 1, device=device) * Env.chunk
action_offsets = torch.arange(size * Env.chunk, device=device)

model.encoder.requires_grad_(False)
model.projector.requires_grad_(False)
optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
scheduler = CosineAnnealingLR(optimizer, T_max=steps)

for _ in tqdm(range(steps)):
    i = torch.randint(len(latents), (batch_size, 1), device=device)
    t = torch.randint(actions.size(1) - len(action_offsets) + 1, i.shape, device=device)
    z = latents[i, t + frame_offsets]
    a = actions[i, t + action_offsets].view(batch_size, size, -1)

    pred = model.rollout(
        z[:, :history_size], a[:, : history_size - 1], a[:, history_size - 1 :]
    )
    loss = F.mse_loss(pred, z[:, history_size:])

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    run.log({"rollout_loss": loss.item()})

model.whiten.copy_(whitening(latents.flatten(0, 1)))
torch.save(model.state_dict(), CHECKPOINT_PATH)
