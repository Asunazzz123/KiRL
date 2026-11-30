"""Hydra entry point: GRPO phase on GSM8K, optionally from a SFT checkpoint.

Usage:
    # From hub model (no prior SFT checkpoint):
    python examples/train_grpo_gsm8k_rl.py

    # From a SFT checkpoint:
    python examples/train_grpo_gsm8k_rl.py sft_checkpoint=/path/to/sft/checkpoints/best
"""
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
_SFT_CHECKPOINT = None


@hydra.main(
    version_base="1.3",
    config_path=str(Path(__file__).resolve().parents[1] / "configs"),
    config_name="train_grpo",
)
def main(cfg: DictConfig) -> None:
    config = resolve_train_config(
        cfg,
        base_dir=get_original_cwd(),
        output_dir=HydraConfig.get().runtime.output_dir,
    )
    # Stage 5: SFT-to-RL initialization is an example concern.
    result = run_gsm8k(config, sft_checkpoint=_SFT_CHECKPOINT)
    print(f"GRPO finished at step {result.global_step}. Final model: {result.export_dir}")


if __name__ == "__main__":
    # Remove this recipe argument before Hydra validates its structured schema.
    recipe_args = [arg for arg in sys.argv[1:] if arg.startswith("sft_checkpoint=")]
    if len(recipe_args) > 1:
        raise ValueError("Pass sft_checkpoint only once")
    if recipe_args:
        _SFT_CHECKPOINT = recipe_args[0].split("=", 1)[1]
        if not _SFT_CHECKPOINT:
            raise ValueError("sft_checkpoint must not be empty")
        sys.argv.remove(recipe_args[0])
    main()
