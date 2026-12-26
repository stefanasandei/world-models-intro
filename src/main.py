from itertools import islice
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.nn.utils import clip_grad_norm_
from torch.nn.utils.rnn import pad_sequence
from torch.optim import AdamW, Muon
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb
from cost import encode_episodes, whitening
from data import (
    ENVS,
    GymnasiumDataset,
    LayoutBatchSampler,
    count_windows,
    take_windows,
    to_obs,
)
from loss import cosine
from model import LeWorldModel
from motion import MotionLoss
from probes import Probes
from reward import train_reward_head


def make_optimizers(model, lr, muon_lr=None):
    """AdamW, and Muon for the weights inside the transformers if it has a lr."""
    if muon_lr is None:
        return [AdamW(model.parameters(), lr=lr)]

    is_muon = lambda name, p: (
        p.ndim == 2 and ("layers" in name or "blocks" in name) and "adaLN" not in name
    )
    params = list(model.named_parameters())
    return [
        AdamW([p for name, p in params if not is_muon(name, p)], lr=lr),
        Muon(
            [p for name, p in params if is_muon(name, p)], lr=muon_lr, weight_decay=0.01
        ),
    ]


def measure(model, probes, batches, run, step):
    """Probe R^2 on unseen layouts. The mean leaves out what the others already tell."""
    model.recalibrate(batches)
    r2 = probes(model)
    model.train()
    main = [v for k, v in r2.items() if k not in ("ground below", "height above ground")]
    r2["mean"] = float(np.mean(np.clip(main, 0, None)))
    run.log({f"probes/{k}": v for k, v in r2.items()})
    print(f"step {step}: " + "  ".join(f"{k} {v:.2f}" for k, v in r2.items()), flush=True)


def train(model, loader, cfg, run, motion=None, probes=None, checkpoint=None):
    model.encoder.encoder.layers.compile()
    model.predictor.compile()
    modules, weighted = model, None
    if motion:
        motion.encoder.encoder.layers.compile()
        modules = nn.ModuleList([model, motion])

        def weighted(*args):
            error, reg = motion(*args)
            return {
                "motion": cfg.motion.weight * error,
                "motion_reg": cfg.motion.lambd * reg,
            }

    optimizers = make_optimizers(modules, cfg.lr, cfg.muon_lr)
    steps = cfg.epochs * len(loader)
    schedulers = [cosine(x, steps, cfg.warmup) for x in optimizers]
    device = next(model.parameters()).device
    every = max(1, len(loader) // cfg.probes_per_epoch)

    # kept, as another pass over the loader would restart its workers mid-epoch
    batches = list(islice(loader, 10)) if probes else None

    step = 0
    modules.train()
    print(f"Training for {cfg.epochs} epochs")
    for epoch in range(cfg.epochs):
        avg_loss = 0.0

        for batch in tqdm(loader):
            batch = {k: batch[k].to(device, non_blocking=True) for k in batch}
            loss, parts = model.loss(
                to_obs(batch["obs"]),
                batch["actions"],
                batch["mask"],
                cfg.lambd,
                cfg.n_layouts,
                cfg.pool_steps,
                cfg.horizon,
                cfg.scene_dims,
                cfg.scene_lambd,
                weighted,
            )

            modules.zero_grad()
            loss.backward()
            clip_grad_norm_(modules.parameters(), cfg.grad_clip)
            for x in (*optimizers, *schedulers):
                x.step()

            avg_loss += loss.item()
            run.log(
                {
                    "loss": loss.item(),
                    **{f"{k}_loss": v.item() for k, v in parts.items()},
                    "ratio": cfg.lambd * parts["reg"].item() / parts["pred"].item(),
                    "lr": schedulers[0].get_last_lr()[0],
                }
            )

            step += 1
            last = step == steps
            if probes and (last or (step % every == 0 and steps - step >= every // 2)):
                measure(model, probes, batches, run, step)

        if checkpoint:  # the run can be stopped, or continue from the best epoch
            torch.save(model.state_dict(), f"{checkpoint}.epoch{epoch}")
        avg_loss = avg_loss / len(loader)
        print(f"epoch {epoch}: avg_loss={avg_loss:.2f}")

    # eval mode batch norm stats must match the batch stats seen during training
    model.recalibrate(loader)


def train_rollouts(model, latents, actions, lengths, cfg, train_cfg, run):
    """Planning feeds predictions back in, on longer horizons than the loss above. Only
    for the predictor, on frozen latents, so they can't collapse."""
    size = model.history_size - 1 + cfg.horizon  # chunks per window
    starts = [count_windows(n, size, model.chunk) for n in lengths.tolist()]
    starts = torch.tensor(starts, device=lengths.device)

    model.encoder.requires_grad_(False)
    model.projector.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=cfg.lr)
    scheduler = cosine(optimizer, cfg.steps, train_cfg.warmup)

    for _ in tqdm(range(cfg.steps)):
        i = torch.randint(len(latents), (cfg.batch_size,), device=latents.device)
        t = (torch.rand(len(i), device=i.device) * starts[i]).long()
        z, a, mask = take_windows(latents, actions, lengths, i, t, size, model.chunk)
        loss = model.rollout_loss(z, a, mask, cfg.horizon)

        optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(params, train_cfg.grad_clip)
        optimizer.step()
        scheduler.step()
        run.log({"rollout_loss": loss.item()})


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg):
    # 0. setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.random.manual_seed(cfg.seed)
    paths = cfg.paths
    run = wandb.init(
        project="leworldmodel", config=OmegaConf.to_container(cfg, resolve=True)
    )

    # 1. data
    dataset = GymnasiumDataset(paths.dataset, cfg.train.size, cfg.chunk)
    loader = DataLoader(
        dataset,
        batch_sampler=LayoutBatchSampler(
            dataset, cfg.train.batch_size, cfg.train.n_layouts
        ),
        num_workers=cfg.train.num_workers,
        persistent_workers=True,
        multiprocessing_context="fork",  # shares the dataset instead of copying it
        pin_memory=device == "cuda",
    )

    # 2. world model: pixels and actions only
    model = LeWorldModel(dataset.action_dim, cfg.chunk, **cfg.model).to(device)
    motion = None
    if cfg.train.motion:
        motion = MotionLoss(cfg.train.motion.n_layers, cfg.model.n_patches).to(device)
    Path(paths.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    env = ENVS[cfg.name](cfg.repeat)
    probes = Probes(env, dataset.episodes, cfg)
    train(model, loader, cfg.train, run, motion, probes, paths.checkpoint)
    del motion

    latents = encode_episodes(model, dataset.episodes)
    all_latents = torch.cat(latents)
    latents = pad_sequence(latents, batch_first=True)
    actions = [torch.from_numpy(e["actions"]) for e in dataset.episodes]
    lengths = torch.tensor([len(a) for a in actions], device=device)
    actions = pad_sequence(actions, batch_first=True).to(device)

    train_rollouts(model, latents, actions, lengths, cfg.rollout, cfg.train, run)
    model.whiten.copy_(whitening(all_latents))
    del all_latents
    Path(paths.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), paths.checkpoint)

    # 3. reward head: the only part that sees rewards, on the frozen world model
    if cfg.reward_head:
        labels = np.load(paths.rewards)
        rewards, ended = [
            pad_sequence(
                torch.from_numpy(labels[k]).split(lengths.tolist()), batch_first=True
            ).to(device)
            for k in ("rewards", "ended")
        ]
        head = train_reward_head(
            model, latents, actions, lengths, rewards, ended, cfg.reward_head
        )
        torch.save(head.state_dict(), paths.reward_head)


if __name__ == "__main__":
    main()
