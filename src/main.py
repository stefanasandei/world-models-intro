import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb
from data import GymnasiumDataset
from loss import SIGReg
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
# model.load_state_dict(torch.load("./cache/lewm-mountaincar.pt"))
print("Model output shape:")
print(model(batch["obs"].to(device), batch["actions"].to(device)).shape)

# 3. training
epochs = 10
lr = 2e-4
lambd = 0.1

optimizer = AdamW(model.parameters(), lr=lr)
scheduler = CosineAnnealingLR(optimizer, T_max=epochs * len(loader))

model.train()
print(f"Training for {epochs} epochs")
for epoch in range(epochs):
    avg_loss = 0.0

    for batch in tqdm(loader):
        batch = {k: batch[k].to(device) for k in batch}

        embd = model.encode(batch["obs"])
        embd_next = model.predict(embd, batch["actions"])

        pred_loss = F.mse_loss(embd[:, 1:], embd_next[:, :-1])
        reg_loss = torch.mean(SIGReg(embd.transpose(0, 1)))
        loss = pred_loss + lambd * reg_loss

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
                "ratio": lambd * reg_loss.item() / pred_loss.item(),
                "lr": scheduler.get_last_lr()[0],
            }
        )

    avg_loss = avg_loss / len(loader)
    print(f"epoch {epoch}: avg_loss={avg_loss:.2f}")

print("Training done!")

# eval mode batch norm stats must match the batch stats seen during training
model.recalibrate(DataLoader(dataset, batch_size=32, shuffle=True))
torch.save(model.state_dict(), "./cache/lewm-mountaincar.pt")
