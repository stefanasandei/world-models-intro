from . import DATASET_PATH, Env, GymnasiumDataset, cache_dataset, make_dataset

seed = 0  # not the seed of eval.py, which needs unseen episodes
if not DATASET_PATH.exists():
    cache_dataset(make_dataset(Env(), 10_000, seed=seed), DATASET_PATH)

ds = GymnasiumDataset(DATASET_PATH, history_size=3)
print(len(ds), ds[0]["obs"].shape, ds[0]["actions"].shape)
