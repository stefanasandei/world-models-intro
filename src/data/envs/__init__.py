from pathlib import Path

from .mountaincar import MountainCar

Env = MountainCar  # the env every script uses

_name = Env.id.split("-")[0].lower()
_cache = Path(__file__).resolve().parents[3] / "cache"
DATASET_PATH = _cache / f"{_name}.pkl.zst"
CHECKPOINT_PATH = _cache / f"lewm-{_name}.pt"
