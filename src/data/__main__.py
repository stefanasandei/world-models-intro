from pathlib import Path

from . import GymnasiumDataset, cache_dataset, collect

env_id = "MountainCar-v0"
path = Path(__file__).resolve().parents[2] / "cache" / "mountaincar-v0.pkl"
if not path.exists():
    cache_dataset(collect(env_id, 10_000), path)

ds = GymnasiumDataset(path, history_size=3)
print(len(ds), ds[0]["obs"].shape, ds[0]["actions"].shape)
