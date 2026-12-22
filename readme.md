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
| planning success | 44/50 |
| mean steps to the goal | 40.705 |
| rollout error | 0.007 / 0.042 / 0.122 / 0.486 |
| rollout error, copying the last frame | 0.363 / 1.446 / 1.768 / 1.799 |
| position probe R^2 | 0.999 |
| velocity probe R^2 | 0.981 |
| rollout position error | 0.023 / 0.029 / 0.048 / 0.117 |

Rollout metrics are after 1 / 5 / 10 / 20 predicted steps. Rollout error is normalized by the latent variance, position error is in env units (the track is 1.8 long). An episode is at most 50 steps.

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

Improvements:
- Fast LeWorldModel: https://www.alphaxiv.org/abs/2606.26217
- HIJP: https://www.alphaxiv.org/abs/2610.23615

Future directions:
- EgoExoWM: https://www.alphaxiv.org/abs/2612.13857
- When Does LeJEPA Learn a World Model: https://www.alphaxiv.org/abs/2605.26379
- Subspace-Decomposed JEPAs: https://www.alphaxiv.org/abs/2605.31111
