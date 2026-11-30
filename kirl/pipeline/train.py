"""Stage 4: callable GRPO assembly; model and task recipes belong to callers."""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable

import torch
from transformers import PreTrainedModel, TrainerCallback, TrainingArguments

from ..algorithms.base import ReferencePolicyCallback, RolloutWeightSyncCallback
from ..algorithms.grpo import GRPOTrainer
from ..config import TrainConfig
from ..datasets import BaseDataset
from ..distributed.fsdp_config import FSDPConfig
from ..engine.checkpoint import export_hf_model, run_on_main
from ..profiler import TorchProfilerAdapter, create_probe

_RESUME_MANIFEST = "kirl_resume.json"


@dataclass(frozen=True)
class GRPOTrainResult:
    """Detached outcome; no live worker or Trainer ownership escapes the call."""
    metrics: dict[str, Any]
    global_step: int
    export_dir: Path | None
    policy_version: int | None


def _reference_digest(model: PreTrainedModel) -> str:
    # Stage 4: verify the original KL reference on resume, with bounded CPU copies.
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if tensor.is_meta or hasattr(tensor, "to_local"):
            raise ValueError("Pass a fully loaded, unwrapped initial model")
        digest.update(repr((name, tuple(tensor.shape), str(tensor.dtype))).encode())
        flat = tensor.detach().reshape(-1)
        for offset in range(0, flat.numel(), 1024 * 1024):
            chunk = flat[offset:offset + 1024 * 1024].contiguous().cpu().view(torch.uint8)
            digest.update(memoryview(chunk.numpy()))
    return digest.hexdigest()


def _resume_contract(config, model):
    return {
        "kind": "trainer_checkpoint", "schema_version": 1,
        "reference_sha256": _reference_digest(model) if config.algo_config.get("beta", 0.1) > 0 else None,
        "algo_config": config.algo_config,
        "generation_config": config.generation_config,
        "optimizer": config.resolved.get("optimizer", {"mode": "native"}),
        "optimization": {key: config.resolved["engine"][key] for key in
                         ("optimizer", "learning_rate", "weight_decay", "lr_scheduler", "warmup_steps", "max_grad_norm")},
        "sampling": {key: config.resolved[key] for key in
                     ("batch_size", "gradient_accumulation_steps", "seed")},
        "data_seed": config.resolved["dataset"]["seed"],
    }


def _validate_resume(path, contract):
    if path is None:
        return
    checkpoint = Path(path)
    required = [checkpoint / "trainer_state.json", checkpoint / "scheduler.pt", checkpoint / _RESUME_MANIFEST]
    if any(not item.is_file() for item in required) or not list(checkpoint.glob("optimizer*")):
        raise ValueError("resume_from_checkpoint requires a full KiRL Trainer checkpoint, not an HF export")
    if not list(checkpoint.glob("rng_state*.pth")):
        raise ValueError("Trainer checkpoint has no RNG state")
    actual = json.loads((checkpoint / _RESUME_MANIFEST).read_text(encoding="utf-8"))
    if actual != json.loads(json.dumps(contract)):
        raise ValueError("Resume requires the original reference model and unchanged algorithm/sampling/optimizer config")


def _runtime_versions():
    result = {"python": sys.version, "cuda": torch.version.cuda}
    for package in ("torch", "transformers", "accelerate", "kirl"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "source checkout"
    return result


class _RuntimeCallback(TrainerCallback):
    def __init__(self, trainer, contract):
        self.trainer, self.contract = trainer, contract
        self.window = None

    def on_train_begin(self, args, state, control, **kwargs):
        # Stage 4: Trainer has restored/wrapped the policy before this event.
        with self.trainer._probe.stage("weight_sync.initial"):
            with self.trainer._policy_params_for_rollout() as params:
                self.trainer._generation_backend.update_weight(params)
        return control

    def on_step_begin(self, args, state, control, **kwargs):
        probe = self.trainer._probe
        probe.step(state.global_step)
        self.window = probe.iteration(state.global_step,
                                      policy_version=getattr(self.trainer._generation_backend, "version", None))
        self.window.__enter__()
        return control

    def on_step_end(self, args, state, control, **kwargs):
        self.close()
        return control

    def on_save(self, args, state, control, **kwargs):
        # Stage 4: metadata accompanies Trainer's optimizer/scheduler/RNG checkpoint.
        path = Path(args.output_dir) / f"checkpoint-{state.global_step}" / _RESUME_MANIFEST
        run_on_main(self.trainer, lambda: path.write_text(json.dumps(self.contract, indent=2), encoding="utf-8"))
        return control

    def close(self):
        if self.window is not None:
            window, self.window = self.window, None
            window.__exit__(*sys.exc_info())


def _make_backend(config, args, probe):
    # Stage 1/4: importing this entry never imports vLLM into the Trainer interpreter.
    from ..engine.inference.vllm_ipc import VLLMIPCBackend
    if args.device.type != "cuda":
        raise ValueError("Default CUDA IPC backend needs Linux/CUDA; pass a backend for CPU training")
    return VLLMIPCBackend(config.rollout, device=args.device, probe=probe,
                          log_path=Path(args.output_dir) / f"vllm-rank{args.process_index}.log",
                          **config.ipc_options)


def train_grpo(
    config: TrainConfig, *, model: PreTrainedModel, tokenizer,
    train_dataset: BaseDataset, reward_fn, eval_dataset: BaseDataset | None = None,
    generation_backend=None, probe=None,
    trainer_factory: Callable[..., GRPOTrainer] = GRPOTrainer, callbacks=(),
    export_dir: str | Path | None = None, export_metadata: dict | None = None,
) -> GRPOTrainResult:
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
    if config.algo_config.get("name", "grpo") != "grpo":
        raise ValueError("train_grpo only accepts the grpo algorithm")
    GRPOTrainer._validate_config(None, config.algo_config, config.generation_config)
    GRPOTrainer._validate_dataset(train_dataset)
    GRPOTrainer._validate_dataset(eval_dataset)
    GRPOTrainer._normalize_rewards(reward_fn)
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
    if (options.get("eval_strategy", "no") != "no"
            or options.get("evaluation_strategy", "no") != "no"
            or options.get("eval_on_start") or options.get("load_best_model_at_end")
            or options.get("save_strategy") == "best"):
        raise NotImplementedError("Online Trainer evaluation and best-model selection must be implemented in the experiment")
    if options.get("save_only_model"):
        raise ValueError("Use export_dir for model-only artifacts; Trainer checkpoints must include resume state")
    if generation_backend is None and config.resolved["engine"]["cpu_offload"]:
        raise NotImplementedError("Default CUDA IPC does not support FSDP parameter CPU offload; optimizer CPU placement is supported")

    # Stage 4: reject incompatible resume inputs before launching workers.
    contract = _resume_contract(config, model)
    resume = config.resolved.get("resume_from_checkpoint")
    _validate_resume(resume, contract)
    args = TrainingArguments(**config.training_args)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    owned = []
    runtime = None
    try:
        if probe is None:
            probe = create_probe(config.profiler.global_config, run_id=output.name,
                                 rank=args.process_index, algorithm="grpo",
                                 adapters=(TorchProfilerAdapter(config.profiler.torch),))
            owned.append(probe)
        if generation_backend is None:
            generation_backend = _make_backend(config, args, probe)
            owned.append(generation_backend)
        engine = config.resolved["engine"]
        fsdp_config = None
        if args.fsdp:
            # Stage 1/4: share develop's explicit preparation before optimizer creation.
            is_v2 = engine.get("fsdp_version", 2) == 2
            fsdp_config = FSDPConfig(
                mode="FSDP2" if is_v2 else "FSDP",
                compute_dtype=getattr(torch, engine["compute_dtype"]),
                param_dtype=getattr(torch, engine["param_dtype"]),
                cpu_offload=engine["cpu_offload"],
                sharding_strategy=None if is_v2 else engine["sharding_strategy"],
                reshard_after_forward=(engine["sharding_strategy"] == "FULL_SHARD") if is_v2 else None,
            )
        trainer = trainer_factory(
            model=model, args=args, processing_class=tokenizer, train_dataset=train_dataset,
            eval_dataset=eval_dataset, reward_fn=reward_fn, generation_backend=generation_backend,
            algo_config=dict(config.algo_config), generation_config=dict(config.generation_config),
            probe=probe, optimizer_cls_and_kwargs=config.optimizer_cls_and_kwargs,
            fsdp_backend_config=fsdp_config,
        )
        runtime = _RuntimeCallback(trainer, contract)
        # Keep reference preparation and update publication before experiment callbacks.
        registered = trainer.callback_handler.callbacks
        boundary = max((i for i, callback in enumerate(registered)
                        if isinstance(callback, (ReferencePolicyCallback, RolloutWeightSyncCallback))), default=-1) + 1
        registered.insert(boundary, runtime)
        for callback in callbacks:
            trainer.add_callback(callback)
        run_on_main(trainer, lambda: (output / "runtime_versions.json").write_text(
            json.dumps(_runtime_versions(), indent=2), encoding="utf-8"))
        result = trainer.train(resume_from_checkpoint=resume)
        exported = export_hf_model(trainer, export_dir, metadata=export_metadata) if export_dir is not None else None
        return GRPOTrainResult(dict(result.metrics), trainer.state.global_step, exported,
                               getattr(generation_backend, "version", None))
    finally:
        # Stage 4: attempt every owned cleanup; preserve the original training exception.
        active_error = sys.exc_info()[1]
        cleanup_errors = []
        for resource in ([runtime] if runtime is not None else []) + list(reversed(owned)):
            try:
                resource.close()
            except BaseException as exc:
                cleanup_errors.append(exc)
        if cleanup_errors:
            if active_error is None:
                raise cleanup_errors[0]
            for error in cleanup_errors:
                warnings.warn(f"GRPO cleanup failed while handling {type(active_error).__name__}: {error}", RuntimeWarning)
