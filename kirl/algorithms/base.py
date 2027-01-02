"""Shared Trainer infrastructure for supervised and post-training algorithms."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, dataclass
from numbers import Real
from typing import Any, ClassVar, Literal

import torch
from accelerate.utils import gather_object
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from ..datasets import BaseDataset
from ..distributed.fsdp_config import FSDPConfig
from ..distributed.training_backend import FSDPTrainingBackend, TrainingBackend
from ..profiler import NullProbe, Probe
from ..reward import RewardFunc as RewardFunc
from ..reward import RewardOutput
from ..runtime.training import TrainingRuntime
from ..utils.logging import Log

_DISTRIBUTED_PLATFORM = {
    "FSDP"
}

_BASIC_TRAINER = {
    "GRPOTrainer",
    "PPOTrainer",
    "DPOTrainer"
}



@dataclass
class RolloutData:
    """
    Rollout 产物对象
    """
    rewards: torch.Tensor
    log_probs: torch.Tensor
    response_mask: torch.Tensor
    old_log_probs: torch.Tensor
    values: torch.Tensor = None
    reward_output: RewardOutput | None = None

    def to(self,device):
        return RolloutData(
            rewards=self.rewards.to(device),
            log_probs=self.log_probs.to(device),
            response_mask=self.response_mask.to(device),
            old_log_probs=self.old_log_probs.to(device),
            values = self.values.to(device) if self.values is not None else None,
            reward_output=self.reward_output,
        )


class RolloutWeightSyncCallback(TrainerCallback):
    """
    Legacy adapter for external Trainer users. Native GRPO uses PolicyPublisher.

    Runs at Trainer's step-end boundary, after gradient accumulation and the
    optimizer step. Skips synchronization when the accelerator reports that
    the optimizer update was skipped, and records the transfer under the
    ``weight_sync`` profiling stage.

    All participating ranks must enter this callback when policy parameter
    gathering requires distributed collectives, such as FSDP all-gather.

    Args:
        trainer: Trainer providing the accelerator, profiling probe, rollout
            backend, and policy parameter iterator. Register an instance with
            ``trainer.add_callback(RolloutWeightSyncCallback(trainer))``.
    """
    def __init__(self,trainer:_BaseTrainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        self.trainer._bind_rollout_policy()
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if not self.trainer.accelerator.optimizer_step_was_skipped:
            with self.trainer._probe.stage("weight_sync"), self.trainer._policy_params_for_rollout() as params:
                self.trainer._generation_backend.update_weight(params)
        return control


class ReferencePolicyCallback(TrainerCallback):
    """Prepare the frozen reference after Trainer prepares the policy."""
    def __init__(self,trainer:_BaseTrainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        self.trainer._prepare_reference_policy()
        return control


class _ProfilerCallback(TrainerCallback):
    """Span one zero-based Trainer update, including all microsteps and publication."""

    def __init__(self, trainer):
        self.trainer = trainer
        self.probe = trainer._probe
        self.window = ExitStack()
        self.optimizer_stage = ExitStack()

    def on_step_begin(self, args, state, control, **kwargs):
        self.probe.step(state.global_step)
        backend = getattr(self.trainer, "_generation_backend", None)
        self.window.enter_context(self.probe.iteration(
            state.global_step, policy_version=getattr(backend, "version", None)
        ))

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.window.enter_context(self.optimizer_stage)
        self.optimizer_stage.enter_context(self.probe.stage("train.optimizer"))

    def on_optimizer_step(self, args, state, control, **kwargs):
        self.optimizer_stage.close()

    def on_step_end(self, args, state, control, **kwargs):
        self.window.close()


class _TrainingSupport:
    """
    Shared validation, metric aggregation, reference ownership and parameter export.
    """

    _name: ClassVar[str] = "Base"
    _tag_names: ClassVar[tuple[str, ...]] = ("kirl",)
    _paper: ClassVar[dict[str, str]] = {}
    _cls_logger: ClassVar[Any] = None

    @classmethod
    def _get_cls_logger(cls):
        """Lazy per-class logger for classmethods (e.g. ``_validate_config``).

        Picks up ``cls._name`` dynamically so each subclass gets its own
        algorithm tag without hardcoding. Cached on the subclass after first
        call; instance logger (``self.logger``) supersedes this once ``__init__``
        runs because it carries ``run_id`` and ``rank`` too.
        """
        if cls._cls_logger is None:
            cls._cls_logger = Log.get_logger(
                __name__, algorithm=cls._name.lower(), role="trainer"
            )
        return cls._cls_logger

    def __init__(
            self,
            *args: Any,
            run_id: str | None = None,
            probe: Probe | NullProbe | None = None,
            fsdp_backend_config: FSDPConfig | None = None,
            training_backend: TrainingBackend | None = None,
            **kwargs: Any
        ) -> None:
        # Allocate before Trainer initialization so subclass hooks can use it.
        self._metrics: dict[str, dict[str, tuple[float, float]]] = {
            "train": {},
            "eval": {},
        }
        # Probe Hook
        self._probe: Probe | NullProbe = (
            probe if probe is not None else NullProbe()
        )
        self._evaluating = False
        if fsdp_backend_config is not None:
            if training_backend is not None:
                raise ValueError("Pass only one of training_backend and fsdp_backend_config")
            training_backend = FSDPTrainingBackend(fsdp_backend_config)
        self.training_backend = training_backend if training_backend is not None else TrainingBackend()
        self._rollout_policy = None
        super().__init__(*args, **kwargs)
        self.training_backend.validate(self)
        # A supplied Probe remains owned/closed by the caller. Reuse its run ID
        # without installing another handler or generating another experiment ID.
        probe_context = getattr(probe, "logging_context", {})
        self._logging_context = {
            "run_id": run_id if run_id is not None else probe_context.get("run_id", Log.get_context()["run_id"]),
            "role": "trainer",
            "algorithm": self._name.lower(),
            "rank": self.accelerator.process_index,
        }
        self.logger = Log.get_logger(__name__, **self._logging_context)
        if hasattr(self.model, "add_model_tags"):
            self.model.add_model_tags(list(self._tag_names))
        self._telemetry()
        # Reference Model
        self.reference_model: torch.nn.Module | None = None
        self._reference_prepared = False

    def _telemetry(self) -> dict[str, Any]:
        """Return runtime metadata and log it locally on the main process."""
        backend = "none"
        if self.is_deepspeed_enabled:
            backend = "deepspeed"
        elif self.is_fsdp_enabled:
            backend = "fsdp"
        elif self.accelerator.num_processes > 1:
            backend = "ddp"
        metadata = {
            "trainer": type(self).__name__,
            "algorithm": self._name,
            "distributed": backend,
            "world_size": self.accelerator.num_processes,
            "device": self.accelerator.device.type,
        }
        if self.is_world_process_zero():
            self.logger.info(
                "Trainer runtime: %s", metadata,
                extra={"event": "trainer.initialized", "phase": "init", "step": self.state.global_step},
            )
        return metadata

    def _create_reference_policy(self) -> None:
        """Create the frozen reference before policy wrapping."""
        if self.reference_model is not None:
            raise RuntimeError("Reference policy has already been created.")
        self.reference_model = self.training_backend.create_reference(self)
        self._reference_prepared = False

    def _prepare_reference_policy(self) -> None:
        """Prepare the reference after the training policy is prepared."""
        if self.reference_model is None or self._reference_prepared:
            return

        self.reference_model = self.training_backend.prepare_reference(self, self.reference_model)
        self._reference_prepared = True

    @contextmanager
    def _policy_params_for_rollout(self):
        """Keep gathered parameters alive until synchronous backend loading ends.

        All ranks must consume the iterator in the same order. Closing it on
        failure also exits any FSDP1 full-parameter context held by the iterator.
        The backend must finish consuming/copying tensors before returning.
        """
        with closing(self._iter_policy_params()) as params:
            yield params

    def _bind_rollout_policy(self):
        self._rollout_policy = (self.model_wrapped, self.training_backend.rollout_model(self))

    def _iter_policy_params(self, *, submodule=None):
        if self._rollout_policy is None or self._rollout_policy[0] is not self.model_wrapped:
            self._bind_rollout_policy()
        model = self._rollout_policy[1]
        if submodule is not None:
            model = model.get_submodule(submodule)
        yield from self.training_backend.parameters(self, model)

    def store_metrics(
        self,
        metrics: Mapping[str, float | torch.Tensor],
        *,
        mode: Literal["train", "eval"] | None = None,
        weight: float = 1.0,
    ) -> None:
        """
        Buffer local scalar means until the next Trainer logging event.
        """
        mode = mode if mode is not None else ("train" if self.model.training else "eval")
        if mode not in self._metrics:
            raise ValueError("mode must be 'train' or 'eval'")
        if not isinstance(weight, Real) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("weight must be a finite positive number")

        # Validate the whole update before mutating the accumulation window.
        scalars = {}
        for name, value in metrics.items():
            if not isinstance(name, str) or not name:
                raise ValueError("metric names must be non-empty strings")
            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    raise ValueError(f"Metric {name!r} must be scalar")
                value = value.detach().item()
            if not isinstance(value, Real):
                raise TypeError(f"Metric {name!r} must be a real number")
            scalars[name] = float(value)

        for name, value in scalars.items():
            total, count = self._metrics[mode].get(name, (0.0, 0.0))
            self._metrics[mode][name] = (total + value * weight, count + weight)

    def log(self, logs: dict[str, float], *args: Any, **kwargs: Any) -> None:
        """
        Merge weighted algorithm metrics into Trainer's logging pipeline.
        """
        mode = "eval" if self._evaluating or any(name.startswith("eval_") for name in logs) else "train"
        totals: dict[str, tuple[float, float]] = {}
        for rank_metrics in gather_object([self._metrics[mode]]):
            for name, (value, weight) in rank_metrics.items():
                total, count = totals.get(name, (0.0, 0.0))
                totals[name] = (total + value, count + weight)

        merged = {}
        for name, (total, count) in totals.items():
            key = f"eval_{name}" if mode == "eval" and not name.startswith("eval_") else name
            merged[key] = total / count
        controller = getattr(self, "controller", None)
        if controller is not None and mode == "train":
            merged.update({f"rl/{key}": value for key, value in asdict(controller.state).items()})
        # Preserve Trainer's loss, timing and other standard metrics on collision.
        merged.update(logs)
        with Log.bind(**self._logging_context, phase="eval" if mode == "eval" else "update",
                      step=self.state.global_step, event=f"{mode}.metrics"):
            super().log(merged, *args, **kwargs)
            for name, value in merged.items():
                if type(value) in (int, float):
                    self._probe.metric(name, value, labels={"mode": mode})
        self._metrics[mode].clear()

    def model_card(
        self,
        model_name: str | None = None,
        dataset_name: str | None = None,
        tags: str | Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Return model-card metadata without writing files or publishing it."""
        extra_tags = [tags] if isinstance(tags, str) else list(tags or ())
        config = getattr(self.model, "config", None)
        return {
            "model_name": model_name or getattr(self, "hub_model_id", None),
            "base_model": getattr(config, "_name_or_path", None),
            "dataset_name": dataset_name,
            "trainer_name": self._name,
            "tags": sorted(set(self._tag_names).union(extra_tags)),
            "paper": dict(self._paper),
        }

    @staticmethod
    def _resolve_model(
            model: str | PreTrainedModel,
            *,
            model_init_kwargs: dict | None = None
        ) -> PreTrainedModel:
            """
            Resolve
            """
            if isinstance(model,str):
                assert model.strip(), "model 字段不能为空字符串!"
                model = AutoModelForCausalLM.from_pretrained(
                    model,
                    **(model_init_kwargs or {})
                )
            elif isinstance(model,PreTrainedModel):
                if model_init_kwargs is not None:
                    raise ValueError("传入模型不能再设置model_init_kwargs")
            else:
                raise ValueError("model 必须是字符串或者PreTrainedModel实例")
            return model

    @classmethod
    def _validate_config(
        cls, args: TrainingArguments | None = None,
    ) -> TrainingArguments | None:
        """Validate common Trainer arguments without initializing runtime state."""
        if args is not None and not isinstance(args, TrainingArguments):
            raise TypeError("args must be TrainingArguments or None")
        return args

    @staticmethod
    def _require_mapping(name: str, value: Any) -> None:
        if value is not None and not isinstance(value, Mapping):
            raise TypeError(f"{name} must be a mapping or None")

    @staticmethod
    def _require_int(name: str, value: Any, minimum: int) -> int:
        if type(value) is not int:
            raise TypeError(f"{name} must be an integer")
        if value < minimum:
            raise ValueError(f"{name} must be >= {minimum}")
        return value

    @staticmethod
    def _require_number(name: str, value: Any) -> Real:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value

    @classmethod
    def _validate_generation_config(cls, config: Mapping[str, Any]) -> None:
        """
        Validate common text generation fields, when explicitly requested.
        """
        if not isinstance(config, Mapping):
            raise TypeError("generation_config must be a non-None mapping with resolved defaults")
        cls._require_int("max_new_tokens", config["max_new_tokens"], 1)
        if cls._require_number("temperature", config["temperature"]) <= 0:
            raise ValueError("temperature must be > 0")
        if not 0 < cls._require_number("top_p", config["top_p"]) <= 1:
            raise ValueError("top_p must satisfy 0 < top_p <= 1")
        if type(config["do_sample"]) is not bool:
            raise TypeError("do_sample must be a boolean")


    @classmethod
    def _resolve_tokenizer(
        cls,
        model: str | PreTrainedModel,
        processing_class: PreTrainedTokenizerBase | None = None,
        *,
        tokenizer_init_kwargs: Mapping[str, Any] | None = None,
        padding_side: str | None = None,
        require_padding: bool = False,
    ) -> PreTrainedTokenizerBase:
        """Resolve a text tokenizer; explicit padding settings mutate it in place.

        Loading options are independent of model loading options. A requested
        padding side takes precedence over tokenizer_init_kwargs. Reusing EOS
        for padding requires callers to preserve the tokenizer's attention mask.
        """
        cls._require_mapping("tokenizer_init_kwargs", tokenizer_init_kwargs)
        if padding_side not in (None, "left", "right"):
            raise ValueError("padding_side must be 'left', 'right' or None")
        if type(require_padding) is not bool:
            raise TypeError("require_padding must be a boolean")

        if processing_class is not None:
            if not isinstance(processing_class, PreTrainedTokenizerBase):
                raise TypeError("processing_class must be a text PreTrainedTokenizerBase")
            if tokenizer_init_kwargs is not None:
                raise ValueError("An instantiated tokenizer cannot use tokenizer_init_kwargs")
            tokenizer = processing_class
        else:
            if isinstance(model, str):
                source = model
            elif isinstance(model, PreTrainedModel):
                source = getattr(model.config, "_name_or_path", None)
            else:
                raise TypeError("model must be a string or PreTrainedModel")
            if not isinstance(source, str) or not source.strip():
                raise ValueError("Cannot infer tokenizer source; pass processing_class explicitly")
            tokenizer = AutoTokenizer.from_pretrained(
                source,
                **dict(tokenizer_init_kwargs if tokenizer_init_kwargs is not None else {}),
            )

        if padding_side is not None:
            tokenizer.padding_side = padding_side
        if require_padding and tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("Tokenizer requires a pad token or an EOS token to reuse")
            tokenizer.pad_token = tokenizer.eos_token
            if tokenizer.pad_token_id is None:
                raise ValueError("Tokenizer could not resolve pad_token_id from EOS")
        return tokenizer

    @staticmethod
    def _validate_dataset(dataset: Any) -> None:
        """Raise TypeError if dataset is neither a BaseDataset nor None."""
        if dataset is not None and not isinstance(dataset, BaseDataset):
            raise TypeError(
                f"train_dataset must be a BaseDataset instance or None, "
                f"got {type(dataset).__name__!r}"
            )


class _BaseTrainer(_TrainingSupport, TrainingRuntime):
    """Shared native runtime only. Each RL trainer owns its algorithm and experience lifecycle."""

    @staticmethod
    def _validate_recompute(algo):
        if type(algo["recompute_old_log_probs"]) is not bool:
            raise TypeError("recompute_old_log_probs must be a boolean")

    def _policy_inputs(self, prompts, ids, response_mask):
        """Construct identical causal contexts for pre-update and differentiable scoring."""
        device = self.accelerator.device
        enc = self.processing_class(prompts, return_tensors="pt", padding=True, truncation=False)
        count = self.algo_config["group_size"]
        prompt = enc["input_ids"].to(device).repeat_interleave(count, dim=0)
        prompt_mask = enc["attention_mask"].to(device).repeat_interleave(count, dim=0)
        actions = ids.to(device)
        tokens = torch.cat([prompt, actions], dim=1)
        mask = torch.cat([prompt_mask, response_mask.to(device).long()], dim=1)
        return actions, tokens, mask, prompt.shape[1]

    @contextmanager
    def _old_policy(self):
        """Use eval mode for policy scoring. Leave the legacy value-only forward unchanged."""
        model = self.model_wrapped
        switch_mode = self.algo_config["recompute_old_log_probs"] and model.training
        try:
            if switch_mode:
                model.eval()
            with torch.no_grad(), self.accelerator.autocast():
                yield model
        finally:
            if switch_mode:
                model.train()

    @staticmethod
    def _action_log_probs(logits, actions):
        # Both policy losses use the unfiltered model distribution, not a top-p/top-k distribution.
        return logits.float().log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)

    def _old_action_log_probs(self, logits, actions, response_mask):
        selected = self._action_log_probs(logits, actions)
        return selected.float().cpu().masked_fill(~response_mask.bool(), 0.0)


class _SupervisedTrainer(_TrainingSupport, Trainer):
    """Supervised training retains the Transformers loop."""

    def _prepare_for_training(self, max_steps, train_dataloader, resume_from_checkpoint):
        prepare = super()._prepare_for_training
        return self.training_backend.prepare_training(
            self, lambda: prepare(max_steps, train_dataloader, resume_from_checkpoint)
        )

    def train(self, *args: Any, **kwargs: Any):
        """Register last so step-end weight sync runs inside the caller's probe."""
        if not self._probe.enabled or self._probe.iteration_id is not None:
            return super().train(*args, **kwargs)
        callback = _ProfilerCallback(self)
        self.add_callback(callback)
        try:
            with callback.window:
                return super().train(*args, **kwargs)
        finally:
            self.remove_callback(callback)

    def training_step(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Attach update context without changing Trainer's loss/backward logic."""
        with Log.bind(**self._logging_context, phase="update", step=self.state.global_step):
            with self._probe.stage("train.microstep"):
                return super().training_step(*args, **kwargs)

    def evaluate(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        """Keep evaluation metrics separate, including custom metric prefixes."""
        previous = self._evaluating
        self._evaluating = True
        self._metrics["eval"].clear()
        try:
            with Log.bind(**self._logging_context, phase="eval", step=self.state.global_step):
                return super().evaluate(*args, **kwargs)
        finally:
            self._evaluating = previous
            self._metrics["eval"].clear()
