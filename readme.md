# Intro to World Models 

Work in progress.

## How to run

The settings are [hydra](https://hydra.cc) configs: shared ones in `configs/config.yaml`, and what differs per env in `configs/env/`. Add `env=lunarlander` to any command below, the default is `mountaincar`. Any setting can be changed the same way, e.g. `train.lr=1e-4`.

1. Generate the dataset

```
python3 -m src.data # will cache a dataset to ./cache/datasets (needs python 3.14+)
```

2. Train the world model, and a reward head on its frozen latents if the config has one (LunarLander does)

```
python3 ./src/main.py
```

3. Evaluate it, or watch it play

```
python3 ./src/eval.py
python3 ./src/play.py
```

To add an environment: subclass `BaseEnv` like `src/data/envs/mountaincar.py` does, add it to `ENVS` in `src/data/envs/__init__.py` and give it a config in `configs/env/`.

## Results

Each env has one trained model, evaluated on 50 episodes it never saw.

| | MountainCar-v0 | LunarLander-v3 |
|---|---|---|
| solved | **50/50** | **24/50** |
| planning towards | the goal image | predicted rewards |
| mean steps of the solved episodes | 34.7 (max 50) | 118.5 (max 250) |
| position probe R^2 | 0.995 | 0.959 (x), 0.972 (y) |
| velocity probe R^2 | 0.582 | 0.693 (x), 0.842 (y) |
| angle probe R^2 (sin) | - | 0.920 |
| angular velocity probe R^2 | - | 0.468 |
| rollout error, 1 / 2 / 5 predictions | 0.022 / 0.048 / 0.107 | 0.004 / 0.006 / 0.011 |

A step is one planned action, held for 4 env steps. Rollout error is normalized by the latent variance. A prediction covers 5 actions for MountainCar and 2 for LunarLander, and the probes differ a little between the envs, so compare within a column.

### Training

The world model trains on pixels and random actions from random states. It sees no rewards, success labels or simulator state, and no episodes are picked by outcome. Main differences from LeWM:
- an inverse dynamics loss, and SIGReg per layout (e.g. terrain) with a weight of 0.02
- the predictor is also trained on its own rollouts
- MountainCar: the goal distance is whitened, as a few latent directions hold most of the variance and the plain distance fails

LunarLander also uses:
- position embeddings that start as 2D sin-cos, pixels in [-1, 1] and the Muon optimizer. Together they made the horizontal position visible in the latents
- only the 52 patches with the most variance, for speed. This suits plain backgrounds
- a reward head on the frozen latents, the only part that sees rewards. Rare end rewards weigh more in its loss, by 1 / sqrt(frequency). Otherwise it learns that every end is a crash: without this it landed 0/24, with it 8/24 (an earlier version of the weighting)
- CEM that keeps its best plans between iterations and steps, as in iCEM, and blends each new latent with the model's own prediction of it

## Papers

*A brief selection of papers references in this project.*

Baselines:
- DINO WM: https://www.alphaxiv.org/abs/2411.04983
- PLDM: https://www.alphaxiv.org/abs/2502.14819v4

Fundamental:
- LeJEPA: https://www.alphaxiv.org/abs/2511.08544
- LeWorldModel: https://www.alphaxiv.org/abs/2603.19312
- When Does LeJEPA Learn a World Model: https://www.alphaxiv.org/abs/2605.26379
- Latent World Models Should Plan with Distances Along the Latent Manifold: https://www.alphaxiv.org/abs/2610.25013
- Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models: https://alphaxiv.org/abs/2610.07540

Improvements:
- Fast LeWorldModel: https://www.alphaxiv.org/abs/2606.26217
- HIJP: https://www.alphaxiv.org/abs/2610.23615

Future directions:
- EgoExoWM: https://www.alphaxiv.org/abs/2612.13857
- When Does LeJEPA Learn a World Model: https://www.alphaxiv.org/abs/2605.26379
- Subspace-Decomposed JEPAs: https://www.alphaxiv.org/abs/2605.31111
