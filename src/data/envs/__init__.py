from .lunarlander import LunarLander
from .mountaincar import MountainCar

__all__ = ["ENVS", "LunarLander", "MountainCar"]

ENVS = {"lunarlander": LunarLander, "mountaincar": MountainCar}  # name in the config
