"""SFT training pipeline: config → dataset → trainer → checkpoint."""
from __future__ import annotations

from pathlib import Path
from transformers import TrainingArguments

from ..algorithms.sft import SFTTrainer
from ..config.adapters import TrainConfig
from ..datasets.factory import build_dataset
from ..datasets.sft_collator import SFTCollator
from ..utils.determinism import set_deterministic_training
from ..utils.logging import Log

logger = Log.get_logger(__name__, role="pipeline", phase="sft")


def run_sft(config: TrainConfig) -> str:
    """Run the SFT phase and return the best checkpoint directory path.

    Args:
        config: Fully-resolved ``TrainConfig`` from ``resolve_train_config``.

    Returns:
        Absolute path string to the saved best checkpoint directory.
    """
    resolved = config.resolved
    if resolved.get("deterministic"):
        set_deterministic_training(resolved["seed"])

    train_dataset = build_dataset(resolved["dataset"], split="train")
    eval_dataset = build_dataset(resolved["dataset"], split="eval")

    if train_dataset is None:
        raise ValueError("SFT requires dataset.train_path to be configured")

    args = TrainingArguments(**config.training_args)

    # Build trainer; tokenizer is resolved inside SFTTrainer.__init__
    trainer = SFTTrainer(
        model=resolved["engine"]["model_id"],
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=args,
        algo_config=config.algo_config,
    )

    # Replace the default DataCollatorForSeq2Seq with our SFTCollator now that
    # the tokenizer is available via trainer.processing_class.
    trainer.data_collator = SFTCollator(
        tokenizer=trainer.processing_class,
        max_length=config.algo_config.get("max_seq_length", 1024),
    )

    logger.info(
        "Starting SFT training: model=%s steps=%d batch=%d",
        resolved["engine"]["model_id"],
        resolved["num_steps"],
        resolved["batch_size"],
        extra={"event": "sft.start", "phase": "sft"},
    )

    trainer.train(
        resume_from_checkpoint=resolved.get("resume_from_checkpoint"),
    )

    best_dir = str(Path(resolved["best_checkpoint_dir"]).resolve())
    trainer.save_model(best_dir)

    logger.info(
        "SFT done. Checkpoint saved to %s",
        best_dir,
        extra={"event": "sft.done", "phase": "sft"},
    )
    return best_dir
