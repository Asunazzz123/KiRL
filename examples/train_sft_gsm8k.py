"""Hydra entry point: SFT phase on GSM8K with Qwen3.5-4B."""
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
from omegaconf import DictConfig

from kirl.config import register_configs, resolve_train_config
from kirl.pipeline.train_sft import run_sft

register_configs()


@hydra.main(
    version_base="1.3",
    config_path=str(Path(__file__).resolve().parents[1] / "configs"),
    config_name="train_sft",
)
def main(cfg: DictConfig) -> None:
    config = resolve_train_config(
        cfg,
        base_dir=get_original_cwd(),
        output_dir=HydraConfig.get().runtime.output_dir,
    )
    checkpoint = run_sft(config)
    print(f"SFT done. Checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
