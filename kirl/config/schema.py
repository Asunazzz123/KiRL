"""Serializable experiment schema. No model or distributed runtime is created here."""

from dataclasses import dataclass, field
from typing import Any

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING


@dataclass
class AlgoSchema:
    name: str = "grpo"
    group_size: int = 4
    beta: float = 0.1
    # Preserve the input type until validation. OmegaConf would coerce "false" and 1 to bool.
    recompute_old_log_probs: Any = False
    cliprange: float = 0.2
    loss_normalization: str = "token"
    advantage_normalization: str = "group"
    critic_backbone: str | None = None  # PPO only. Set the default when selecting the algorithm.
    clip_ratio: float = 0.2
    value_clip_ratio: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    # SFT-specific; unused by GRPO/PPO/DPO
    max_seq_length: int = 2048


@dataclass
class DatasetSchema:
    name: str = "gsm8k"
    train_path: str | None = None
    eval_path: str | None = None
    prompt_template_path: str | None = None
    max_samples: int | None = None
    shuffle: bool = True
    seed: int = 42
    difficulty_filter: int | None = None
    subject_filter: str | None = None


@dataclass
class EngineSchema:
    name: str = "fsdp"
    model_id: str = MISSING
    compute_dtype: str = "bfloat16"
    param_dtype: str = "float32"
    sharding_strategy: str | None = None
    cpu_offload: bool = False
    gradient_checkpointing: bool = False
    # Stage 2: Express FSDP preparation separately from optimizer placement.
    fsdp_version: int = 2
    transformer_layer_cls_to_wrap: list[str] = field(default_factory=list)
    activation_checkpointing: bool = False
    cpu_ram_efficient_loading: bool = False
    find_unused_parameters: bool = False
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    optimizer: str = "adamw"
    lr_scheduler: str = "cosine"
    warmup_steps: int = 100


@dataclass
class GenerationSchema:
    max_new_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 0.9
    top_k: int = -1
    do_sample: bool = True
    stop: list[str] = field(default_factory=list)
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False


@dataclass
class RolloutSchema:
    backend: str = "vllm_ipc"
    gpu_memory_utilization: float | None = None
    tensor_parallel_size: int = 1
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    enable_sleep_mode: bool = False
    enforce_eager: bool = False
    trust_remote_code: bool = False


@dataclass
class RewardFunctionSchema:
    name: str = ""
    weight: float = 1.0
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class RewardSchema:
    type: str = "gsm8k_reward"
    model: dict[str, Any] | None = None  # Reserved for managed reward models.
    format_weight: float = 0.1  # Legacy interpolation value. No implicit shaping.
    aggregation: str = "mean"
    functions: list[RewardFunctionSchema] = field(default_factory=list)
    workers: int = 0


@dataclass
class OptimizerPlacementSchema:
    # Stage 2: Preserve develop's independent optimizer placement contract.
    mode: str = "native"
    cpu_ratio: float = 1.0
    sub_group_size: int = 10**9
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class IPCSchema:
    slots_per_worker: int | None = None
    worker_python: str | None = None
    chunk_bytes: int = 256 * 1024**2
    startup_timeout: float = 900.0
    rpc_timeout: float = 300.0
    language_model_only: bool = False
    allowed_missing_prefixes: list[str] = field(default_factory=list)


@dataclass
class TrainSchema:
    optimizer: OptimizerPlacementSchema = field(default_factory=OptimizerPlacementSchema)
    ipc: IPCSchema = field(default_factory=IPCSchema)
    # Stage 2: Recipe-specific Trainer options; derived runtime fields stay canonical.
    training_args: dict[str, Any] = field(default_factory=dict)
    algo: AlgoSchema = field(default_factory=AlgoSchema)
    dataset: DatasetSchema = field(default_factory=DatasetSchema)
    engine: EngineSchema = field(default_factory=EngineSchema)
    generation: GenerationSchema = field(default_factory=GenerationSchema)
    rollout: RolloutSchema = field(default_factory=RolloutSchema)
    reward: RewardSchema = field(default_factory=RewardSchema)
    # Validated against the existing profiler dataclasses by the adapter.
    profiler: dict[str, Any] = field(default_factory=dict)
    num_steps: int = 1000
    batch_size: int = 8  # Training sequences per device, per microbatch.
    gradient_accumulation_steps: int = 4
    prompts_per_batch: int = 32  # Global prompt count per rollout.
    log_interval: int = 10
    eval_interval: int = 100
    eval_examples: int = 500
    output_dir: str = "./outputs"
    save_interval: int = 500
    best_checkpoint_dir: str = "checkpoints/best"  # Relative to this run's output directory.
    resume_from_checkpoint: str | None = None
    seed: int = 42
    deterministic: bool = True
    controller_mode: str = "local"


def register_configs() -> None:
    """Register before Hydra composes the defaults list."""
    ConfigStore.instance().store(name="train_schema", node=TrainSchema)
