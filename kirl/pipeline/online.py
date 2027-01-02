"""Shared online training assembly. Model and task recipes belong to callers."""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedModel, TrainingArguments

from ..algorithms.base import _BaseTrainer
from ..config import TrainConfig
from ..datasets import BaseDataset
from ..datasets.factory import build_dataset
from ..distributed.training_backend import training_backend
from ..engine.checkpoint import export_hf_model, run_on_main
from ..reward import RewardController
from ..runtime import RLState
from .models import load_tokenizer
from .profiling import pipeline_adapters

_RESUME_MANIFEST = "kirl_resume.json"


@dataclass(frozen=True)
class OnlineTrainResult:
    """Detached outcome; no live worker or Trainer ownership escapes the call."""

    metrics: dict[str, Any]
    global_step: int
    export_dir: Path | None
    policy_version: int | None
    rl_state: RLState


def _reference_digest(model: PreTrainedModel) -> str:
    # Stage 4: verify the original KL reference on resume, with bounded CPU copies.
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if tensor.is_meta or hasattr(tensor, "to_local"):
            raise ValueError("Pass a fully loaded, unwrapped initial model")
        digest.update(repr((name, tuple(tensor.shape), str(tensor.dtype))).encode())
        flat = tensor.detach().reshape(-1)
        for offset in range(0, flat.numel(), 1024 * 1024):
            chunk = flat[offset : offset + 1024 * 1024].contiguous().cpu().view(torch.uint8)
            digest.update(memoryview(chunk.numpy()))
    return digest.hexdigest()


def _resume_contract(config, model):
    return {
        "kind": "kirl_accelerate_checkpoint",
        "schema_version": 2,
        "reference_sha256": _reference_digest(model) if config.algo_config.get("beta", 0.1) > 0 else None,
        "algo_config": config.algo_config,
        "generation_config": config.generation_config,
        "optimizer": config.resolved.get("optimizer", {"mode": "native"}),
        "optimization": {
            key: config.resolved["engine"][key]
            for key in ("optimizer", "learning_rate", "weight_decay", "lr_scheduler", "warmup_steps", "max_grad_norm")
        },
        "sampling": {key: config.resolved[key] for key in ("batch_size", "gradient_accumulation_steps", "seed")},
        "data_seed": config.resolved["dataset"]["seed"],
    }


def _validate_resume(path, contract):
    if path is None:
        return
    checkpoint = Path(path)
    if (checkpoint / "scheduler.pt").exists() and not (checkpoint / "scheduler.bin").exists():
        raise ValueError(
            "Legacy HF Trainer checkpoints require the previous training path. "
            "Native GRPO resumes KiRL Accelerate checkpoints (schema 2)."
        )
    required = [
        checkpoint / name
        for name in ("trainer_state.json", "scheduler.bin", "rl_state.json", "cursor.json", _RESUME_MANIFEST)
    ]
    if any(not item.is_file() for item in required) or not list(checkpoint.glob("*optim*")):
        raise ValueError("resume_from_checkpoint requires a full KiRL Accelerate checkpoint, not an HF export")
    if not list(checkpoint.glob("random_states_*.pkl")):
        raise ValueError("KiRL checkpoint has no RNG state")
    actual = json.loads((checkpoint / _RESUME_MANIFEST).read_text(encoding="utf-8"))
    # Earlier schema-2 runs always sourced old log probabilities from rollout.
    if isinstance(actual.get("algo_config"), dict) and "recompute_old_log_probs" in contract["algo_config"]:
        actual["algo_config"].setdefault("recompute_old_log_probs", False)
    if contract["algo_config"].get("name") == "ppo" and isinstance(actual.get("algo_config"), dict):
        # Schema-2 PPO checkpoints predating this setting always reused the actor.
        saved = actual["algo_config"].setdefault("critic_backbone", "shared")
        if saved != contract["algo_config"]["critic_backbone"]:
            raise ValueError(f"PPO checkpoint requires algo.critic_backbone={saved} to resume")
    if "reward" not in actual:
        warnings.warn("Legacy checkpoint lacks a reward configuration. Verify the original scorers before resuming.")
        contract = {key: value for key, value in contract.items() if key != "reward"}
    if actual != json.loads(json.dumps(contract)):
        raise ValueError(
            "Resume requires the original reference model and unchanged algorithm/sampling/optimizer/reward config"
        )


def _runtime_versions():
    result = {"python": sys.version, "cuda": torch.version.cuda}
    for package in ("torch", "transformers", "accelerate", "kirl"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "source checkout"
    return result


def _make_backend(config, args, probe, log_dir=None):
    # Stage 1/4: importing this entry never imports vLLM into the Trainer interpreter.
    from ..engine.inference.vllm_ipc import VLLMIPCBackend

    if args.device.type != "cuda":
        raise ValueError("Default CUDA IPC backend needs Linux/CUDA; pass a backend for CPU training")
    return VLLMIPCBackend(
        config.rollout,
        device=args.device,
        probe=probe,
        log_path=Path(log_dir or args.output_dir) / f"vllm-rank{args.process_index}.log",
        **config.ipc_options,
    )


def _train_online(
    config: TrainConfig,
    trainer_cls: type[_BaseTrainer],
    *,
    backend_factory,
    probe_factory,
    model: PreTrainedModel,
    tokenizer,
    train_dataset: BaseDataset,
    reward_fn=None,
    eval_dataset: BaseDataset | None = None,
    generation_backend=None,
    probe=None,
    trainer_factory: Callable[..., _BaseTrainer] | None = None,
    callbacks=(),
    log_dir: str | Path | None = None,
    export_dir: str | Path | None = None,
    export_metadata: dict | None = None,
) -> OnlineTrainResult:
    """Train supplied objects with a default rank-local CUDA IPC rollout worker.

    Every training rank must call this function. The caller owns supplied backend,
    probe, model and the launcher/Accelerate process group. Created backends/probes
    are closed on success and failure. ``model`` is the initial, unwrapped policy;
    on resume supply the same original weights so the frozen reference is rebuilt.
    Only full checkpoints created by this entry are accepted for resume.
    """
    if not isinstance(config, TrainConfig):
        raise TypeError("config must be a resolved TrainConfig")
    if not isinstance(model, PreTrainedModel):
        raise TypeError("Load the HF model in the caller and pass a PreTrainedModel")
    name = trainer_cls._name.lower()
    if config.algo_config.get("name", "grpo") != name:
        raise ValueError(f"train_{name} only accepts the {name} algorithm")
    trainer_factory = trainer_factory or trainer_cls
    trainer_cls._validate_config(None, config.algo_config, config.generation_config)
    trainer_cls._validate_dataset(train_dataset)
    trainer_cls._validate_dataset(eval_dataset)
    controller = RewardController.from_config(config.resolved["reward"], reward_fn=reward_fn)
    if train_dataset is None or len(train_dataset) == 0 or tokenizer is None:
        raise ValueError("Provide a tokenizer and a nonempty training dataset")
    if generation_backend is not None and any(
        not callable(getattr(generation_backend, name, None)) for name in ("generate", "update_weight")
    ):
        raise TypeError("A training backend must implement generate and synchronous update_weight")
    if generation_backend is None and config.rollout.tensor_parallel_size != 1:
        raise ValueError("The default rank-local IPC backend requires tensor_parallel_size=1")
    if config.training_args.get("deepspeed"):
        raise NotImplementedError("This entry supports single-device, DDP and FSDP training")
    # Stage 4: scoring/best selection belongs to the recipe; HF's default eval
    # loop cannot feed prompt/solution strings to a causal language model.
    options = config.training_args
    if (
        options.get("eval_strategy", "no") != "no"
        or options.get("evaluation_strategy", "no") != "no"
        or options.get("eval_on_start")
        or options.get("load_best_model_at_end")
        or options.get("save_strategy") == "best"
    ):
        raise NotImplementedError(
            "Online Trainer evaluation and best-model selection must be implemented in the experiment"
        )
    if options.get("save_only_model"):
        raise ValueError("Use export_dir for model-only artifacts; Trainer checkpoints must include resume state")
    if generation_backend is None and config.resolved["engine"]["cpu_offload"]:
        raise NotImplementedError(
            "Default CUDA IPC does not support FSDP parameter CPU offload; optimizer CPU placement is supported"
        )

    # Stage 4: reject incompatible resume inputs before launching workers.
    contract = _resume_contract(config, model)
    contract["reward"] = controller.checkpoint_contract()
    resume = config.resolved.get("resume_from_checkpoint")
    _validate_resume(resume, contract)
    args = TrainingArguments(**config.training_args)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    owned = []
    try:
        if probe is None:
            probe = probe_factory(
                config.profiler,
                run_id=output.name,
                rank=args.process_index,
                algorithm=name,
                adapters=pipeline_adapters(config.profiler),
            )
            owned.append(probe)
        if generation_backend is None:
            generation_backend = backend_factory(config, args, probe, log_dir)
            owned.append(generation_backend)
        trainer = trainer_factory(
            model=model,
            args=args,
            processing_class=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            reward_fn=controller,
            generation_backend=generation_backend,
            algo_config=dict(config.algo_config),
            generation_config=dict(config.generation_config),
            probe=probe,
            optimizer_cls_and_kwargs=config.optimizer_cls_and_kwargs,
            training_backend=training_backend(config.resolved["engine"]),
            **({"controller_mode": "managed"} if config.resolved.get("controller_mode") == "managed" else {}),
        )
        trainer.publish_initial = True
        trainer.resume_contract = contract
        for callback in callbacks:
            trainer.add_callback(callback)
        run_on_main(
            trainer,
            lambda: (output / "runtime_versions.json").write_text(
                json.dumps(_runtime_versions(), indent=2), encoding="utf-8"
            ),
        )
        result = trainer.train(resume_from_checkpoint=resume)
        exported = export_hf_model(trainer, export_dir, metadata=export_metadata) if export_dir is not None else None
        return OnlineTrainResult(
            dict(result.metrics),
            trainer.state.global_step,
            exported,
            getattr(generation_backend, "version", None),
            trainer.controller.checkpoint(),
        )
    finally:
        # Stage 4: attempt every owned cleanup; preserve the original training exception.
        active_error = sys.exc_info()[1]
        cleanup_errors = []
        for resource in reversed(owned):
            try:
                resource.close()
            except BaseException as exc:  # noqa: BLE001 - close every owned resource, then propagate the original error
                cleanup_errors.append(exc)
        if cleanup_errors:
            if active_error is None:
                raise cleanup_errors[0]
            for error in cleanup_errors:
                warnings.warn(
                    f"{name.upper()} cleanup failed while handling {type(active_error).__name__}: {error}",
                    RuntimeWarning,
                )


def _run_online_stage(config, model, paths, history, probe, trainer_cls, train):
    tokenizer = load_tokenizer(config.resolved["engine"]["model_id"], "left")
    return train(
        config,
        model=model,
        tokenizer=tokenizer,
        train_dataset=build_dataset(config.resolved["dataset"]),
        export_dir=paths.models / "final",
        log_dir=paths.logs,
        probe=probe,
        callbacks=[history],
        trainer_factory=partial(history.trainer_factory, trainer_cls),
    )
