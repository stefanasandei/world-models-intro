from pathlib import Path

import hydra

from . import ENVS, GymnasiumDataset, cache_dataset, make_dataset

CONFIGS = str(Path(__file__).resolve().parents[2] / "configs")


@hydra.main(config_path=CONFIGS, config_name="config", version_base=None)
def main(cfg):
    if not Path(cfg.paths.dataset).exists():
        env = ENVS[cfg.name](cfg.repeat)
        dataset = make_dataset(
            env,
            cfg.data.n_samples,
            cfg.data.n_chunks * cfg.chunk,
            cfg.data.tail,
            cfg.data.seed,
        )
        cache_dataset(dataset, cfg.paths.dataset, cfg.paths.rewards)

    ds = GymnasiumDataset(cfg.paths.dataset, cfg.train.size, cfg.chunk)
    print(len(ds), ds[0]["obs"].shape, ds[0]["actions"].shape)


if __name__ == "__main__":
    main()
