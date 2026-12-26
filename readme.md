# Intro to World Models 

World models learn the dynamic of the environment. The core idea is to learn to predict the next frame embeddings, given last few frames and an action. This way they learn how an action will affect the agent in the environment. After the world model is trained, we use a planner, like CEM, with a goal to solve the episodes.

The scope of this repo is to reimplement papers in this field, adapt them to classic envs from gym and explore how and why they work. Latest papers test their methods on few environments where the goal state image has enough data to solve, while Box2D gym envs are harder.

[![The planner landing LunarLander: the plans it imagines, and the real flight](assets/lunarlander-planner.gif)](assets/lunarlander-planner.mp4)

R2 probes are a straight forward way to measure if the model learned important properties of the agent (x, y position, velocity, etc.), they are reported for each method. One takeaway so far is that a model can ace these probes, on validation data, while still struggling to solve. Hence planning is a core issue I am still exploring how to properly implement for each env.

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

Evaluated on 50 episodes the models never saw. A step is one planned action, held for 4 env steps. Rollout error is normalized by the latent variance.

### MountainCar-v0

| | LeWM |
|---|---|
| solved | **50/50** |
| planning towards | the goal image |
| mean steps of the solved episodes | 34.7 (max 50) |
| position probe R^2 | 0.995 |
| velocity probe R^2 | 0.582 |
| rollout error, 1 / 2 / 5 predictions | 0.022 / 0.048 / 0.107 |

A prediction covers 5 actions.

### LunarLander-v3

Both models fly the same 50 episodes and plan towards predicted rewards.

| | LeWM | MotionJEPA |
|---|---|---|
| solved | 24/50 | **30/50** |
| mean steps of the solved episodes (max 250) | 118.5 | 118.3 |
| position probe R^2, x / y | 0.898 / 0.888 | **0.949 / 0.952** |
| velocity probe R^2, x / y | 0.722 / 0.712 | **0.834 / 0.807** |
| angle probe R^2 (sin) | 0.811 | **0.883** |
| angular velocity probe R^2 | 0.365 | **0.432** |
| terrain height probe R^2, outside the pad | -0.033 | **0.612** |
| rollout error, 1 / 2 / 5 predictions | **0.006 / 0.009 / 0.030** | 0.010 / 0.015 / 0.041 |

A prediction covers 2 actions. The probes are the ones of `src/probes.py`, on new terrains.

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

### MotionJEPA for LunarLander

SIGReg per terrain pushes the latents of every terrain to the same distribution, so the first LunarLander model can't tell what the ground looks like outside the pad. The second one adds ideas from MotionJEPA to keep both the terrain and the lander in the latents:
- 128 of the 192 latent dimensions keep SIGReg per terrain, for what moves. The other 64 get it over the whole batch (weight 0.1, 16 terrains per batch), so they can hold what stays the same in an episode
- a motion loss: a small encoder sees only the difference between two frames, and its latent has to be predicted from the latents of both. It has its own SIGReg and is only used in training

`configs/env/lunarlander.yaml` now trains this model. To evaluate it, or watch it with `play.py` and the same settings:

```
python3 ./src/eval.py env=lunarlander paths.checkpoint=cache/checkpoints/lunarlander-split.pt paths.reward_head=cache/checkpoints/lunarlander-split-reward.pt
```

## Papers

*A brief selection of papers referenced in this project, while I'm still exploring and improving the project.*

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
- MotionJEPA: https://www.alphaxiv.org/abs/2609.23881

Future directions:
- EgoExoWM: https://www.alphaxiv.org/abs/2612.13857
- Subspace-Decomposed JEPAs: https://www.alphaxiv.org/abs/2605.31111

## License

Copyright © 2026 Asandei Stefan-Alexandru. Released under the [MIT License](LICENSE).
