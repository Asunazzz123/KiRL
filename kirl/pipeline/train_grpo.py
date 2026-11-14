"""GRPO training pipeline: load model (optionally from SFT checkpoint) → rollout → RL update."""
from __future__ import annotations

from pathlib import Path
from transformers import TrainingArguments

from ..algorithms.grpo import GRPOTrainer
from ..algorithms.gsm8k_reward import gsm8k_reward
from ..config.adapters import TrainConfig
from ..datasets.base import RLDataCollator
from ..datasets.factory import build_dataset
from ..engine.inference.vllm_engine import vLLMEngine
from ..utils.determinism import set_deterministic_training
from ..utils.logging import Log

logger = Log.get_logger(__name__, role="pipeline", phase="grpo")


def run_grpo(config: TrainConfig, sft_checkpoint: str | None = None) -> str:
    """Run the GRPO phase and return the best checkpoint directory path.

    Args:
        config: Fully-resolved ``TrainConfig`` from ``resolve_train_config``.
        sft_checkpoint: Optional path to a SFT checkpoint directory to use as
            the starting model instead of ``engine.model_id``.  If ``None``,
            training starts from the hub model defined in the config.

    Returns:
        Absolute path string to the saved best checkpoint directory.
    """
    resolved = config.resolved
    if resolved.get("deterministic"):
        set_deterministic_training(resolved["seed"])

    train_dataset = build_dataset(resolved["dataset"], split="train")
    eval_dataset = build_dataset(resolved["dataset"], split="eval")

    if train_dataset is None:
        raise ValueError("GRPO requires dataset.train_path to be configured")

    model_id = sft_checkpoint if sft_checkpoint else resolved["engine"]["model_id"]

    logger.info(
        "Building vLLM rollout engine: model=%s tp=%d",
        model_id,
        config.rollout.tensor_parallel_size,
        extra={"event": "grpo.vllm.init", "phase": "init"},
    )
    # VLLMBackendConfig is frozen; rebuild with the SFT checkpoint as model.
    from dataclasses import replace as dc_replace
    rollout_cfg = dc_replace(config.rollout, model=model_id) if sft_checkpoint else config.rollout
    rollout_engine = vLLMEngine.from_config(rollout_cfg)

    args = TrainingArguments(**config.training_args)

    trainer = GRPOTrainer(
        model=model_id,
        reward_fn=gsm8k_reward,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=args,
        generation_backend=rollout_engine,
        algo_config=config.algo_config,
        generation_config=config.generation_config,
        data_collator=RLDataCollator(),
    )

    logger.info(
        "Starting GRPO training: model=%s steps=%d batch=%d group_size=%d",
        model_id,
        resolved["num_steps"],
        resolved["batch_size"],
        config.algo_config["group_size"],
        extra={"event": "grpo.start", "phase": "grpo"},
    )

    trainer.train(
        resume_from_checkpoint=resolved.get("resume_from_checkpoint"),
    )

    best_dir = str(Path(resolved["best_checkpoint_dir"]).resolve())
    trainer.save_model(best_dir)

    logger.info(
        "GRPO done. Checkpoint saved to %s",
        best_dir,
        extra={"event": "grpo.done", "phase": "grpo"},
    )
    return best_dir
