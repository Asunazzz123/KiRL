"""Shared model, optimizer and checkpoint conventions for the two experiments."""
import json

import torch
from transformers import AutoModelForImageTextToText, TrainingArguments

from kirl.engine.optim import CPUOffloadAdamW


def load_model(source):
    model = AutoModelForImageTextToText.from_pretrained(
        source, dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
    )
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    for name, parameter in model.named_parameters():
        if name.startswith("model.visual."):
            parameter.requires_grad_(False)
    return model


def training_args(output, steps, lr):
    return TrainingArguments(
        output_dir=str(output), max_steps=steps, num_train_epochs=1,
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
        learning_rate=lr, lr_scheduler_type="constant", weight_decay=0.0,
        optim="adamw_torch", max_grad_norm=1.0, bf16=True, report_to="none",
        logging_steps=1, save_strategy="no", remove_unused_columns=False,
        seed=42, ddp_timeout=1800, dataloader_num_workers=0, dataloader_pin_memory=False,
        fsdp="full_shard auto_wrap",
        fsdp_config={"version": 2, "cpu_offload": False,
                     "transformer_layer_cls_to_wrap": ["Qwen3_5DecoderLayer"],
                     "activation_checkpointing": True, "cpu_ram_efficient_loading": False},
    )


def optimizer_kwargs(mode, lr):
    if mode == "fullgpu":
        return {}
    if mode != "cpu-offload":
        raise ValueError(f"Unknown optimizer mode {mode}")
    return {"optimizer_cls_and_kwargs": (
        CPUOffloadAdamW, {"lr": lr, "weight_decay": 0.0,
                         "cpu_ratio": 1.0, "sub_group_size": 16_000_000}
    )}


def export_model(trainer, destination, run_id, mode, stage):
    # Every rank participates in gathering; only rank zero writes the export.
    trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    trainer.save_model(str(destination))
    if trainer.is_world_process_zero():
        if not (destination / "config.json").is_file() or not list(destination.glob("model*.safetensors")):
            raise RuntimeError(f"Incomplete model export: {destination}")
        (destination / "kirl-stage.json").write_text(json.dumps({
            "run_id": run_id, "optimizer": mode, "stage": stage,
            "steps": trainer.state.global_step,
        }))
    trainer.accelerator.wait_for_everyone()


def require_sft_export(source, run_id, mode):
    manifest = json.loads((source / "kirl-stage.json").read_text())
    if (manifest["run_id"], manifest["optimizer"], manifest["stage"]) != (run_id, mode, "sft"):
        raise ValueError(f"SFT checkpoint does not belong to {run_id}/{mode}: {source}")
