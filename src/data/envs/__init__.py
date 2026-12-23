from pathlib import Path

from .lunarlander import LunarLander
from .mountaincar import MountainCar

__all__ = ["LunarLander", "MountainCar"]

Env = MountainCar  # the env every script uses

_name = Env.id.split("-")[0].lower()
_cache = Path(__file__).resolve().parents[3] / "cache"
DATASET_PATH = _cache / f"{_name}-random.pkl.zst"
CHECKPOINT_PATH = _cache / f"lewm-{_name}-random.pt"
