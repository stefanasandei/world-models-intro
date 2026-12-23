# Intro to World Models 

Work in progress.

## How to run

To switch environments: subclass `BaseEnv` like `src/data/envs/mountaincar.py` does, and set `Env` in `src/data/envs/__init__.py`.

1. generate the dataset (mountain car by default)

```
python3 -m src.data # will cache a dataset to ./cache (needs python 3.14+)
```

2. Train your world model

```
python3 ./src/main.py
```

3. Evaluate it, prints the table below

```
python3 ./src/eval.py
```

## Results

| MountainCar-v0 | |
|---|---|
| planning success | 50/50 |
| mean steps to the goal | 34.680 |
| rollout error | 0.022 / 0.048 / 0.107 / 0.243 |
| rollout error, copying the last frame | 0.441 / 0.812 / 0.851 / 1.243 |
| position probe R^2 | 0.995 |
| velocity probe R^2 | 0.582 |
| rollout position error | 0.052 / 0.062 / 0.082 / 0.119 |

One trained model, 50/50 on a second evaluation seed too. Rollout metrics are after 1 / 2 / 5 / 10 predictions of 5 actions each. Rollout error is normalized by the latent variance, position error is in env units (the track is 1.8 long). An episode is at most 50 steps.

`LunarLander` is implemented, but it's not solved yet.

Training uses pixels and random actions from random states, no rewards, success labels or simulator state. Main differences from LeWM:
- an inverse dynamics loss, and SIGReg per layout (e.g. terrain) with a weight of 0.02
- the predictor is also trained on its own rollouts, planning fails without it
- the goal distance is whitened: a few latent directions hold most of the variance, and the plain distance fails (still exploring this aspect)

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
