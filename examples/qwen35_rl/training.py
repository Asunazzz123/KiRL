"""Qwen model recipe and experiment configuration shared by SFT, GRPO and PPO."""
import json
from pathlib import Path

import torch
from transformers import TrainingArguments

from kirl.config import resolve_train_config
from kirl.engine.checkpoint import export_hf_model, run_on_main


def load_model(source):
    from kirl.pipeline.models import load_model as load_policy
    return load_policy(source, torch.bfloat16)


def experiment_config(source, output, steps, lr, mode, *, stage="grpo",
                      group_size=4, completion_tokens=256, worker_python=None,
                      slots_per_worker=None, gradient_accumulation_steps=1, enforce_eager=False,
                      gpu_memory_utilization=0.25, beta=0.01, recompute_old_log_probs=False,
                      controller_mode="local", critic_backbone=None):
    # Stage 5: translate experiment labels to the shared Stage 2 configuration.
    if mode not in ("fullgpu", "cpu-offload"):
        raise ValueError(f"Unknown optimizer mode {mode}")
    values = {
        "controller_mode": controller_mode,
        "output_dir": str(output), "num_steps": steps, "batch_size": 1,
        "gradient_accumulation_steps": gradient_accumulation_steps, "seed": 42, "deterministic": False,
        "log_interval": 1,
        "algo": {"name": stage, "group_size": group_size, "beta": beta,
                 "recompute_old_log_probs": recompute_old_log_probs},
        "engine": {
            "name": "fsdp", "model_id": str(source), "compute_dtype": "bfloat16", "param_dtype": "bfloat16",
            "learning_rate": lr, "weight_decay": 0.0, "lr_scheduler": "constant",
            "warmup_steps": 0, "max_grad_norm": 1.0, "optimizer": "adamw",
            "sharding_strategy": "FULL_SHARD", "cpu_offload": False,
            "fsdp_version": 2, "transformer_layer_cls_to_wrap": ["Qwen3_5DecoderLayer"],
            "activation_checkpointing": True, "cpu_ram_efficient_loading": False,
        },
        "optimizer": {"mode": "native" if mode == "fullgpu" else "hybrid",
                      "cpu_ratio": 1.0, "sub_group_size": 16_000_000},
        "rollout": {
            "backend": "vllm_ipc", "gpu_memory_utilization": gpu_memory_utilization,
            "tensor_parallel_size": 1, "max_model_len": max(1024, 512 + completion_tokens),
            "max_num_seqs": max(group_size, slots_per_worker or 0), "max_num_batched_tokens": max(1024, 512 + completion_tokens),
            "enforce_eager": enforce_eager,
        },
        "generation": {"max_new_tokens": completion_tokens, "temperature": 1.0, "top_p": 1.0},
        "ipc": {"language_model_only": True, "allowed_missing_prefixes": ["model.visual."]},
        "training_args": {
            "num_train_epochs": 1, "report_to": "none", "save_strategy": "no",
            "ddp_timeout": 1800, "dataloader_num_workers": 0, "dataloader_pin_memory": False,
        },
    }
    if critic_backbone is not None:
        values["algo"]["critic_backbone"] = critic_backbone
    if slots_per_worker is not None:
        values["ipc"]["slots_per_worker"] = slots_per_worker
    if worker_python is not None:
        values["ipc"]["worker_python"] = str(worker_python)
    return resolve_train_config(values, external_inputs=True)


def training_args(config):
    """Construct arguments only after the recipe has selected its device."""
    return TrainingArguments(**config.training_args)


def optimizer_kwargs(config):
    return ({"optimizer_cls_and_kwargs": config.optimizer_cls_and_kwargs}
            if config.optimizer_cls_and_kwargs is not None else {})


def export_model(trainer, destination, run_id, mode, stage):
    # Stage 5: reuse Stage 3 collectives; keep the SFT-to-RL manifest in the recipe.
    destination = export_hf_model(trainer, destination)
    manifest = {"run_id": run_id, "optimizer": mode, "stage": stage,
                "steps": trainer.state.global_step}
    run_on_main(trainer, lambda: (destination / "kirl-stage.json").write_text(
        json.dumps(manifest), encoding="utf-8"))
    return destination


def require_sft_export(source, run_id, mode):
    manifest = json.loads((Path(source) / "kirl-stage.json").read_text(encoding="utf-8"))
    if (manifest["run_id"], manifest["optimizer"], manifest["stage"]) != (run_id, mode, "sft"):
        raise ValueError(f"SFT checkpoint does not belong to {run_id}/{mode}: {source}")
