# Intro to World Models 

Work in progress.

## How to run

1. generate the dataset (mountain car env by default)

```
python3 ./src/data.py # will cache a pkl dataset to ./cache
```

2. Train your world model

```
python3 ./src/main.py
```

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
- Fast LeWorldModel: https://www.alphaxiv.org/abs/2603.19312
- HIJP: https://www.alphaxiv.org/abs/2610.23615

Future directions:
- EgoExoWM: https://www.alphaxiv.org/abs/2612.13857
- When Does LeJEPA Learn a World Model: https://www.alphaxiv.org/abs/2605.26379
- Subspace-Decomposed JEPAs: https://www.alphaxiv.org/abs/2605.31111
