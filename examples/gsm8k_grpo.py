"""GSM8K recipe used by both Hydra CLIs; training lives in kirl.pipeline.train."""
import os
from dataclasses import replace
from pathlib import Path

import torch
from omegaconf import OmegaConf
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from kirl.datasets.factory import build_dataset
from kirl.pipeline.train import train_grpo, train_ppo
from kirl.utils.determinism import set_deterministic_training


def run_gsm8k(config, *, sft_checkpoint=None):
    # Stage 5: model/data/reward selection belongs to this recipe, not the pipeline.
    if config.resolved.get("deterministic"):
        set_deterministic_training(config.resolved["seed"])
    source = sft_checkpoint or config.resolved["engine"]["model_id"]
    if sft_checkpoint:
        source = str(Path(sft_checkpoint).expanduser().resolve())
    rollout = replace(config.rollout, model=source)
    config = replace(config, rollout=rollout, resolved={**config.resolved,
                     "engine": {**config.resolved["engine"], "model_id": source}})
    train_dataset = build_dataset(config.resolved["dataset"], split="train")
    eval_dataset = build_dataset(config.resolved["dataset"], split="eval")
    if train_dataset is None:
        raise ValueError("The GSM8K recipe requires dataset.train_path")
    tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_config = AutoConfig.from_pretrained(source)
    if model_config.model_type in ("qwen3_5", "qwen3_5_moe"):
        from examples.qwen35_rl.training import load_model
        model = load_model(source)
        config = replace(config, ipc_options={**config.ipc_options,
                         "language_model_only": True, "allowed_missing_prefixes": ("model.visual.",)})
    else:
        model = AutoModelForCausalLM.from_pretrained(
            source, dtype=getattr(torch, config.resolved["engine"]["compute_dtype"]))
        model.config.use_cache = False
    output = Path(config.resolved["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get("RANK", "0")) == 0:
        snapshot = dict(config.resolved)
        snapshot["engine"] = {**snapshot["engine"], "model_id": source}
        snapshot["ipc"] = config.ipc_options
        OmegaConf.save(OmegaConf.create(snapshot), output / "resolved_config.yaml", resolve=True)
    # A final export is not called "best": best selection remains experiment policy.
    train = {"grpo": train_grpo, "ppo": train_ppo}[config.algo_config["name"]]
    return train(config, model=model, tokenizer=tokenizer,
                      train_dataset=train_dataset, eval_dataset=eval_dataset,
                      export_dir=output / "final-model")
