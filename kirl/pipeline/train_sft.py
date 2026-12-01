"""SFT training pipeline: config → dataset → trainer → checkpoint."""
from __future__ import annotations

from functools import partial
from pathlib import Path

from transformers import TrainingArguments

from ..algorithms.sft import SFTTrainer
from ..config.adapters import TrainConfig
from ..datasets.factory import build_dataset
from ..datasets.sft_collator import SFTCollator
from ..distributed.training_backend import training_backend
from ..engine.checkpoint import export_hf_model
from ..utils.determinism import set_deterministic_training
from ..utils.logging import Log
from .models import load_tokenizer
from .profiling import StepProfile

logger = Log.get_logger(__name__, role="pipeline", phase="sft")


def run_sft(config: TrainConfig, *, probe=None, callbacks=(), model=None, tokenizer=None,
            trainer_factory=SFTTrainer, export_dir=None, full_answer=False) -> str:
    """Run the SFT phase and return the model export directory path.

    Args:
        config: Fully-resolved ``TrainConfig`` from ``resolve_train_config``.

    Returns:
        Absolute path string to the saved model export directory.
    """
    resolved = config.resolved
    if resolved.get("deterministic"):
        set_deterministic_training(resolved["seed"])

    train_dataset = build_dataset({**resolved["dataset"], "full_answer": full_answer}, split="train")
    eval_dataset = build_dataset({**resolved["dataset"], "full_answer": full_answer}, split="eval")

    if train_dataset is None:
        raise ValueError("SFT requires dataset.train_path to be configured")

    args = TrainingArguments(**config.training_args)

    # Build trainer; tokenizer is resolved inside SFTTrainer.__init__
    trainer = trainer_factory(
        model=resolved["engine"]["model_id"] if model is None else model,
        processing_class=tokenizer, probe=probe,
        training_backend=training_backend(resolved["engine"]),
        optimizer_cls_and_kwargs=config.optimizer_cls_and_kwargs,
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

    profile = StepProfile(trainer)
    trainer.add_callback(profile)
    for callback in callbacks:
        trainer.add_callback(callback)
    try:
        trainer.train(resume_from_checkpoint=resolved.get("resume_from_checkpoint"))
    finally:
        profile.close()

    best_dir = str(Path(resolved["best_checkpoint_dir"]).resolve())
    if export_dir is not None:
        return str(export_hf_model(trainer, export_dir))
    trainer.save_model(best_dir)

    logger.info(
        "SFT done. Checkpoint saved to %s",
        best_dir,
        extra={"event": "sft.done", "phase": "sft"},
    )
    return best_dir

def run_sft_stage(config, model, paths, history, probe):
    tokenizer = load_tokenizer(config.resolved["engine"]["model_id"], "right")
    return run_sft(config, model=model, tokenizer=tokenizer, full_answer=True,
                   export_dir=paths.models / "final", probe=probe, callbacks=[history],
                   trainer_factory=partial(history.trainer_factory, SFTTrainer))
