from . import DATASET_PATH, Env, GymnasiumDataset, cache_dataset, make_dataset

seed = 0  # not the seed of eval.py, which needs unseen episodes
if not DATASET_PATH.exists():
    env = Env()
    cache_dataset(make_dataset(env, env.n_samples, seed=seed), DATASET_PATH)

ds = GymnasiumDataset(DATASET_PATH, chunk=Env.chunk)
print(len(ds), ds[0]["obs"].shape, ds[0]["actions"].shape)
