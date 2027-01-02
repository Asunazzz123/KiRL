"""Validate an experiment and adapt it without loading models or initializing devices."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig, OmegaConf

from kirl.engine.inference.base import GenerationConfig
from kirl.engine.inference.vllm_config import VLLMBackendConfig
from kirl.profiler.settings import ProfilerSettings
from kirl.reward import RewardController

from .schema import TrainSchema

# ---------------------------------------------------------------------------
# Module registry — single source of truth for supported pluggable names.
# To extend the system, add a name to config/registry.yaml and write the
# corresponding implementation; nothing in this file needs to change.
# ---------------------------------------------------------------------------
_REGISTRY_PATH = Path(__file__).parent / "registry.yaml"
_REG: dict[str, list[str]] = yaml.safe_load(_REGISTRY_PATH.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class TrainConfig:
    """Resolved experiment plus parameters for the future training pipeline.

    training_args are constructor kwargs, not a TrainingArguments instance:
    constructing that instance belongs to the runtime/device initialization phase.
    """

    resolved: dict[str, Any]
    training_args: dict[str, Any]
    algo_config: dict[str, Any]
    generation_config: dict[str, Any]
    generation: GenerationConfig
    rollout: VLLMBackendConfig | None
    profiler: ProfilerSettings
    optimizer_cls_and_kwargs: tuple | None = None
    ipc_options: dict[str, Any] = field(default_factory=dict)


def _number(name: str, value: Any, *, minimum: float = 0, inclusive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < minimum or (not inclusive and value == minimum):
        operator = ">=" if inclusive else ">"
        raise ValueError(f"{name} must be {operator} {minimum}")


def _choice(name: str, value: Any, choices: tuple) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")


def _integer(name: str, value: Any, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _path(value: str, base_dir: Path) -> str:
    if not value.strip():
        raise ValueError("Configured paths must not be empty")
    path = Path(value).expanduser()
    return str((base_dir / path if not path.is_absolute() else path).resolve())


def resolve_train_config(
    cfg: DictConfig | Mapping[str, Any],
    *,
    base_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    external_inputs: bool = False,
) -> TrainConfig:
    """
    Resolve CLI/YAML values; input paths are relative to base_dir (default cwd).

    Stage 2: ``external_inputs=True`` leaves recipe-specific dataset/reward
    validation to the caller, which supplies these objects to ``train_grpo``.
    ``engine.model_id`` still identifies the model loaded by the rollout worker.
    """
    source = cfg if isinstance(cfg, DictConfig) else OmegaConf.create(dict(cfg))
    schema = OmegaConf.structured(TrainSchema)
    if OmegaConf.select(source, "algo.name") == "ppo":
        schema.algo.group_size = 1
        schema.algo.beta = 0.0
        schema.algo.advantage_normalization = "global"
        schema.algo.critic_backbone = "independent"
    validated = OmegaConf.merge(schema, source)
    values = OmegaConf.to_container(validated, resolve=True, throw_on_missing=True)
    algo, engine = values["algo"], values["engine"]
    generation, rollout = values["generation"], values["rollout"]
    dataset = values["dataset"]

    # 新增算法组件时，在这里设置
    _choice("algo.name", algo["name"], tuple(_REG["algo"]))
    _choice("engine.name", engine["name"], tuple(_REG["engine"]))
    _choice("controller_mode", values["controller_mode"], ("local", "managed"))
    if values["controller_mode"] == "managed" and algo["name"] not in ("grpo", "ppo"):
        raise ValueError("controller_mode=managed is only supported for GRPO and PPO")
    if not external_inputs:
        _choice("dataset.name", dataset["name"], tuple(_REG["dataset"]))
        if dataset["train_path"] is None:
            raise ValueError("dataset.train_path is required unless external_inputs=True")
    _choice("rollout.backend", rollout["backend"], tuple(_REG["rollout"]))

    
    # Stage 2: -1 preserves existing one-epoch SFT/RL recipes.
    if values["num_steps"] != -1:
        _integer("num_steps", values["num_steps"])
    for name in ("batch_size", "gradient_accumulation_steps", "prompts_per_batch",
                 "log_interval", "eval_interval", "eval_examples", "save_interval"):
        _integer(name, values[name])
    _integer("seed", values["seed"], 0)
    _integer("dataset.seed", dataset["seed"], 0)
    is_ppo = algo["name"] == "ppo"
    recompute = algo["recompute_old_log_probs"]
    if type(recompute) is not bool:
        raise ValueError("algo.recompute_old_log_probs must be a boolean")
    if algo["name"] not in ("grpo", "ppo"):
        if recompute:
            raise ValueError("algo.recompute_old_log_probs is only supported for GRPO and PPO")
        algo.pop("recompute_old_log_probs")
    _integer("algo.group_size", algo["group_size"], 1 if is_ppo else 2)
    _number("algo.beta", algo["beta"], inclusive=True)
    _number("algo.cliprange", algo["cliprange"], inclusive=True)
    if algo["cliprange"] >= 1:
        raise ValueError("algo.cliprange must be < 1")
    _choice("algo.loss_normalization", algo["loss_normalization"], ("token", "sequence"))
    if is_ppo:
        _choice("algo.critic_backbone", algo["critic_backbone"], tuple(_REG["critic_backbone"]))
        _choice("algo.advantage_normalization", algo["advantage_normalization"], ("global", "batch", "none"))
        for key in ("gamma", "gae_lambda", "clip_ratio", "value_clip_ratio", "value_loss_coef", "entropy_coef"):
            _number(f"algo.{key}", algo[key], inclusive=True)
        if algo["gamma"] > 1 or algo["gae_lambda"] > 1 or algo["clip_ratio"] >= 1:
            raise ValueError("PPO requires gamma and gae_lambda <= 1 and clip_ratio < 1")
    else:
        if algo.pop("critic_backbone") is not None:
            raise ValueError("algo.critic_backbone is only supported for PPO")
        _choice("algo.advantage_normalization", algo["advantage_normalization"], ("group",))
        # Preserve existing GRPO resume contracts.
        for key in ("gamma", "gae_lambda", "clip_ratio", "value_clip_ratio", "value_loss_coef", "entropy_coef"):
            algo.pop(key)
    _integer("generation.max_new_tokens", generation["max_new_tokens"])
    _number("generation.temperature", generation["temperature"])
    _number("generation.top_p", generation["top_p"])
    if generation["top_p"] > 1:
        raise ValueError("generation.top_p must be <= 1")
    if generation["top_k"] != -1:
        _integer("generation.top_k", generation["top_k"])
    for token_id in generation["stop_token_ids"]:
        _integer("generation.stop_token_ids", token_id, 0)
    for name in ("learning_rate", "max_grad_norm"):
        _number(f"engine.{name}", engine[name])
    for name in ("weight_decay", "warmup_steps"):
        _number(f"engine.{name}", engine[name], inclusive=True)
    for name in ("compute_dtype", "param_dtype"):
        _choice(f"engine.{name}", engine[name], ("float16", "bfloat16", "float32"))
    if not engine["model_id"].strip():
        raise ValueError("engine.model_id must not be empty")
    # Stage 2: Reuse develop's placement adapter, independent of FSDP offload.
    placement = values["optimizer"]
    _choice("optimizer.mode", placement["mode"], ("native", "hybrid"))
    optimizer_spec = None
    if placement["mode"] == "hybrid":
        import torch

        from kirl.engine.optim import HybridDeviceOptimizer

        classes = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD", "muon": "Muon"}
        _choice("engine.optimizer", engine["optimizer"], tuple(classes))
        _number("optimizer.cpu_ratio", placement["cpu_ratio"], inclusive=True)
        if placement["cpu_ratio"] > 1:
            raise ValueError("optimizer.cpu_ratio must be <= 1")
        _integer("optimizer.sub_group_size", placement["sub_group_size"])
        options = dict(placement["kwargs"])
        reserved = {"params", "optimizer_cls", "cpu_ratio", "sub_group_size", "lr", "weight_decay"}
        if reserved.intersection(options):
            raise ValueError("Use dedicated configuration fields for placement, lr and weight decay")
        optimizer_cls = getattr(torch.optim, classes[engine["optimizer"]], None)
        if optimizer_cls is None:
            raise ValueError(f"Installed torch does not provide optimizer {engine['optimizer']!r}")
        optimizer_spec = (HybridDeviceOptimizer, dict(
            optimizer_cls=optimizer_cls, cpu_ratio=placement["cpu_ratio"],
            sub_group_size=placement["sub_group_size"], lr=engine["learning_rate"],
            weight_decay=engine["weight_decay"], **options,
        ))
    else:
        _choice("engine.optimizer", engine["optimizer"], ("adamw", "sgd"))
    _choice("engine.lr_scheduler", engine["lr_scheduler"], ("cosine", "linear", "constant"))
    if engine["name"] == "fsdp":
        _choice("engine.sharding_strategy", engine["sharding_strategy"],
                ("FULL_SHARD", "SHARD_GRAD_OP", "NO_SHARD"))
        _choice("engine.fsdp_version", engine["fsdp_version"], (1, 2))
        if engine["fsdp_version"] == 2 and engine["sharding_strategy"] == "NO_SHARD":
            raise ValueError("FSDP2 does not support NO_SHARD; use DDP or FSDP1")
        if engine["activation_checkpointing"] and engine["gradient_checkpointing"]:
            raise ValueError("Use FSDP activation_checkpointing or gradient_checkpointing, not both")
    elif engine["cpu_offload"] or engine["sharding_strategy"] is not None:
        raise ValueError("DDP cannot use FSDP sharding_strategy or cpu_offload")
    if algo["name"] != "sft":
        _number("rollout.gpu_memory_utilization", rollout["gpu_memory_utilization"])
        if rollout["gpu_memory_utilization"] > 1:
            raise ValueError("rollout.gpu_memory_utilization must be <= 1")
        _integer("rollout.tensor_parallel_size", rollout["tensor_parallel_size"])
        if rollout["tensor_parallel_size"] != 1:
            raise ValueError("The rank-local CUDA IPC training backend requires tensor_parallel_size=1")
        for name in ("max_model_len", "max_num_seqs", "max_num_batched_tokens"):
            if rollout[name] is not None:
                _integer(f"rollout.{name}", rollout[name])
        if rollout["max_model_len"] is not None and generation["max_new_tokens"] >= rollout["max_model_len"]:
            raise ValueError("rollout.max_model_len must leave room for prompt tokens")
    if dataset["max_samples"] is not None:
        _number("dataset.max_samples", dataset["max_samples"])
    if dataset["difficulty_filter"] is not None:
        _choice("dataset.difficulty_filter", dataset["difficulty_filter"], (1, 2, 3, 4, 5))
    reward = values["reward"]
    _number("reward.format_weight", reward["format_weight"], inclusive=True)
    _choice("reward.aggregation", reward["aggregation"], ("mean", "weighted_sum"))
    if reward["workers"] < 0:
        raise ValueError("reward.workers must be nonnegative")
    if reward["model"] is not None or reward["type"] == "model" or reward["functions"] or not external_inputs:
        RewardController.from_config(reward)
    ipc_options = dict(values["ipc"])
    slots = ipc_options.pop("slots_per_worker")
    if slots is not None:
        _integer("ipc.slots_per_worker", slots)
        if rollout["max_num_seqs"] is not None and slots > rollout["max_num_seqs"]:
            raise ValueError("ipc.slots_per_worker exceeds rollout.max_num_seqs")
        ipc_options["slots_per_worker"] = slots
    _integer("ipc.chunk_bytes", ipc_options["chunk_bytes"], 8)
    for name in ("startup_timeout", "rpc_timeout"):
        _number(f"ipc.{name}", ipc_options[name])
    prefixes = ipc_options["allowed_missing_prefixes"]
    if any(not isinstance(prefix, str) or not prefix for prefix in prefixes):
        raise ValueError("ipc.allowed_missing_prefixes must contain nonempty strings")
    ipc_options["allowed_missing_prefixes"] = tuple(prefixes)
    if ipc_options["worker_python"] is None:
        ipc_options.pop("worker_python")

    root = Path(base_dir or Path.cwd()).expanduser().resolve()
    if "worker_python" in ipc_options:
        # Resolving a venv's python symlink would bypass its site-packages.
        worker_python = ipc_options["worker_python"]
        if not worker_python.strip():
            raise ValueError("ipc.worker_python must not be empty")
        ipc_options["worker_python"] = str(root / Path(worker_python).expanduser())
    for name in ("train_path", "eval_path", "prompt_template_path"):
        if dataset[name] is not None:
            dataset[name] = _path(dataset[name], root)
    if values["resume_from_checkpoint"] is not None:
        values["resume_from_checkpoint"] = _path(values["resume_from_checkpoint"], root)
    values["output_dir"] = _path(str(output_dir) if output_dir is not None else values["output_dir"], root)
    run_dir = Path(values["output_dir"])
    # Relative output children use the run directory; explicit absolute paths survive.
    values["best_checkpoint_dir"] = _path(values["best_checkpoint_dir"], run_dir)
    profiler_mapping = values["profiler"]
    global_profiler = profiler_mapping.setdefault("global", {})
    global_profiler["output_dir"] = _path(global_profiler.get("output_dir", "profile"), run_dir)
    nsight = profiler_mapping.get("nsight", {})
    if nsight.get("report_dir"):
        nsight["report_dir"] = _path(nsight["report_dir"], root)
    vllm_profiler = profiler_mapping.get("vllm", {})
    if vllm_profiler.get("torch_profiler_dir"):
        vllm_profiler["torch_profiler_dir"] = _path(vllm_profiler["torch_profiler_dir"], root)
    profiler = ProfilerSettings.from_mapping(profiler_mapping)

    # Leave TrainingArguments construction to the pipeline, including device setup.
    training_args = {
        "output_dir": values["output_dir"], "max_steps": values["num_steps"],
        "per_device_train_batch_size": values["batch_size"],
        "gradient_accumulation_steps": values["gradient_accumulation_steps"],
        "learning_rate": engine["learning_rate"], "weight_decay": engine["weight_decay"],
        "max_grad_norm": engine["max_grad_norm"], "warmup_steps": engine["warmup_steps"],
        "lr_scheduler_type": engine["lr_scheduler"],
        "gradient_checkpointing": engine["gradient_checkpointing"],
        "bf16": engine["compute_dtype"] == "bfloat16", "fp16": engine["compute_dtype"] == "float16",
        "logging_steps": values["log_interval"], "eval_steps": values["eval_interval"],
        "save_steps": values["save_interval"], "seed": values["seed"],
        "data_seed": dataset["seed"], "full_determinism": values["deterministic"],
        # Keep custom string columns (prompt, solution) — Trainer would otherwise
        # strip fields not in the model's forward() signature before collation.
        "remove_unused_columns": False,
    }
    if optimizer_spec is None:
        training_args["optim"] = {"adamw": "adamw_torch", "sgd": "sgd"}[engine["optimizer"]]
    if engine["name"] == "fsdp":
        strategy = {"FULL_SHARD": "full_shard", "SHARD_GRAD_OP": "shard_grad_op", "NO_SHARD": "no_shard"}
        training_args["fsdp"] = strategy[engine["sharding_strategy"]] + " auto_wrap" + (" offload" if engine["cpu_offload"] else "")
        training_args["fsdp_config"] = {
            "version": engine["fsdp_version"],
            "cpu_offload": engine["cpu_offload"],
            "activation_checkpointing": engine["activation_checkpointing"],
            "cpu_ram_efficient_loading": engine["cpu_ram_efficient_loading"],
        }
        if engine["transformer_layer_cls_to_wrap"]:
            training_args["fsdp_config"]["transformer_layer_cls_to_wrap"] = list(engine["transformer_layer_cls_to_wrap"])
    else:
        training_args["ddp_find_unused_parameters"] = engine["find_unused_parameters"]
    # Stage 2: Validate extras without constructing TrainingArguments/devices.
    overrides = values["training_args"]
    canonical = set(training_args) | {"fsdp", "fsdp_config", "optim", "ddp_find_unused_parameters", "fp16", "bf16"}
    conflicts = [key for key in overrides if key in canonical and overrides[key] != training_args.get(key)]
    if conflicts:
        raise ValueError(f"Set derived TrainingArguments through dedicated config fields: {sorted(conflicts)}")
    training_args.update(overrides)
    generation_config = dict(generation)
    generation_config["stop"] = tuple(generation_config["stop"])
    generation_config["stop_token_ids"] = tuple(generation_config["stop_token_ids"])
    generation_config["seed"] = values["seed"]
    generation_output = GenerationConfig(
        **generation_config, num_return_sequences=algo["group_size"], return_logprobs=not recompute
    )
    rollout_config = None if algo["name"] == "sft" else VLLMBackendConfig(
        **{key: value for key, value in rollout.items() if key != "backend"},
        model=engine["model_id"], dtype=engine["compute_dtype"], seed=values["seed"],
    )
    return TrainConfig(values, training_args, dict(algo), generation_config, generation_output,
                       rollout_config, profiler, optimizer_spec, ipc_options)
