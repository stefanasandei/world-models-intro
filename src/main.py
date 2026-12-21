import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb
from data import GymnasiumDataset
from model import LeWorldModel

# 0. setup
device = "cuda" if torch.cuda.is_available() else "cpu"
seed = 67
torch.random.manual_seed(seed)

run = wandb.init(project="leworldmodel")

# 1. data
dataset = GymnasiumDataset("./cache/mountaincar-v0.pkl")
loader = DataLoader(dataset, batch_size=32, shuffle=True)

batch = next(iter(loader))
print("First dataset batch:")
print({k: batch[k].shape for k in batch})

# 2. model
model = LeWorldModel(action_dim=dataset.action_dim, history_size=3).to(device)
print("Model output shape:")
print(model(batch["obs"].to(device), batch["actions"].to(device)).shape)

# 3. training
epochs = 2
lr = 1e-3

optimizer = AdamW(model.parameters(), lr=lr)

model.train()
for epoch in range(epochs):
    avg_loss = 0.0

    for batch in tqdm(loader):
        batch = {k: batch[k].to(device) for k in batch}

        loss = model.loss(batch["obs"], batch["actions"])
        run.log({"loss": loss.item()})

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        avg_loss += loss.item()

    avg_loss = avg_loss / len(loader)
    print(f"epoch {epoch}: avg_loss={avg_loss:.2f}")

print("Training done!")
torch.save(model.state_dict(), "./cache/lewm-mountaincar.pt")
