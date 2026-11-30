"""Hydra entry point for the GSM8K GRPO recipe."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
from omegaconf import DictConfig

from kirl.config import register_configs, resolve_train_config
from examples.gsm8k_grpo import run_gsm8k

register_configs()


@hydra.main(
    version_base="1.3", config_path=str(Path(__file__).resolve().parents[1] / "configs"), config_name="train"
)
def main(cfg: DictConfig) -> None:
    config = resolve_train_config(
        cfg, base_dir=get_original_cwd(), output_dir=HydraConfig.get().runtime.output_dir
    )
    # Stage 5: keep Hydra parsing thin and reuse the common GRPO execution path.
    result = run_gsm8k(config)
    print(f"GRPO finished at step {result.global_step}. Final model: {result.export_dir}")


if __name__ == "__main__":
    main()
