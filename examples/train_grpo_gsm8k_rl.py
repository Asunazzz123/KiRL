"""Hydra entry point: GRPO phase on GSM8K, optionally from a SFT checkpoint.

Usage:
    # From hub model (no prior SFT checkpoint):
    python examples/train_grpo_gsm8k_rl.py

    # From a SFT checkpoint:
    python examples/train_grpo_gsm8k_rl.py sft_checkpoint=/path/to/sft/checkpoints/best
"""
from pathlib import Path
import sys

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
from omegaconf import DictConfig

from kirl.config import register_configs, resolve_train_config
from kirl.pipeline.train_grpo import run_grpo

register_configs()


@hydra.main(
    version_base="1.3",
    config_path=str(Path(__file__).resolve().parents[1] / "configs"),
    config_name="train_grpo",
)
def main(cfg: DictConfig) -> None:
    # Allow passing sft_checkpoint=<path> as a bare CLI override without
    # polluting the Hydra schema (it is not part of TrainSchema).
    sft_checkpoint: str | None = None
    for arg in sys.argv[1:]:
        if arg.startswith("sft_checkpoint="):
            sft_checkpoint = arg.split("=", 1)[1]

    config = resolve_train_config(
        cfg,
        base_dir=get_original_cwd(),
        output_dir=HydraConfig.get().runtime.output_dir,
    )
    checkpoint = run_grpo(config, sft_checkpoint=sft_checkpoint)
    print(f"GRPO done. Checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
