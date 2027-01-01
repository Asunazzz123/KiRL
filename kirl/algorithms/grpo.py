"""GRPO algorithm implementation."""
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase, TrainingArguments

from ..datasets import BaseDataset, RLDataCollator
from ..distributed.fsdp_config import FSDPConfig
from ..distributed.training_backend import TrainingBackend
from ..engine.inference.base import GenerationBackend, GenerationConfig
from ..profiler.probe import NullProbe, Probe
from ..reward import RewardController, RewardFunc, RewardInput, RewardManager, RewardModelManager
from ..rollout.runtime import RolloutRuntime, RolloutWindow
from ..runtime import RLController
from ..runtime.training import TrainingRuntime
from .base import ReferencePolicyCallback, RolloutData, _TrainingSupport
from .core_algo import compute_grpo_policy_loss


@dataclass(frozen=True)
class _GeneratedBatch:
    completion_ids: torch.Tensor
    response_mask: torch.Tensor
    old_log_probs: torch.Tensor


@dataclass(frozen=True)
class GRPOExperience:
    prompts: list[str]
    rollout: RolloutData
    advantages: torch.Tensor
    completion_ids: torch.Tensor
    round_id: int | None
    policy_version: int


class GRPOAlgorithm:
    """Group-relative normalization and clipped policy objective."""

    def __init__(self, config):
        self.config = config

    def advantages(self, rewards):
        groups = rewards.view(-1, self.config["group_size"])
        centered = groups - groups.mean(dim=1, keepdim=True)
        return (centered / (groups.std(dim=1, unbiased=False, keepdim=True) + 1e-8)).flatten()

    def compute_loss(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        response_mask: torch.Tensor,
        ref_log_probs: torch.Tensor | None = None,
        *,
        clip_range: float,
        beta: float,
        loss_normalize: str,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute GRPO clipped surrogate loss with optional KL penalty.

        Delegates the clipped surrogate to ``compute_grpo_policy_loss`` and
        adds the reference-policy KL estimator exp(delta) - delta - 1 when
        ``beta > 0``, where delta = log(pi_ref) - log(pi). Both terms use
        the requested token or sequence reduction over valid response tokens.

        Args:
            log_probs: Current policy log-probs, shape ``[B, T]``.
            old_log_probs: Rollout log-probs (detached), shape ``[B, T]``.
            advantages: Group-normalised advantages, shape ``[B]``.
            response_mask: Boolean mask over response tokens, shape ``[B, T]``.
            ref_log_probs: Reference policy log-probs, shape ``[B, T]``.
                Required when ``beta > 0``, ignored otherwise.
            clip_range: PPO clip epsilon.
            beta: KL penalty coefficient. Pass ``0`` to skip KL entirely.
            loss_normalize: ``"token"`` or ``"sequence"`` reduction mode.

        Returns:
            A ``(loss, metadata)`` pair. ``metadata`` contains per-token
            diagnostic scalars suitable for ``store_metrics``.
        """
        reduction = "token_mean" if loss_normalize == "token" else "sequence_mean"
        loss, metadata = compute_grpo_policy_loss(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            response_mask=response_mask,
            clip_eps=clip_range,
            reduction=reduction,
        )
        if beta > 0:
            if ref_log_probs is None:
                raise ValueError("ref_log_probs is required when beta > 0")
            mask = response_mask.bool()
            # Mask before exponentiation so padding cannot overflow the estimator.
            delta = torch.where(
                mask, ref_log_probs.detach().float() - log_probs.float(), 0.0
            )
            kl = torch.expm1(delta) - delta
            token_counts = mask.sum(dim=-1)
            if reduction == "sequence_mean":
                kl_per_seq = kl.sum(dim=-1) / token_counts.clamp_min(1)
                mean_kl = kl_per_seq.sum() / (token_counts > 0).sum().clamp_min(1)
            else:
                mean_kl = kl.sum() / mask.sum().clamp_min(1)
            kl_loss = beta * mean_kl
            loss = loss + kl_loss
            metadata["policy/kl"] = kl_loss.detach()
        return loss, metadata


class GRPOTrainer(_TrainingSupport, TrainingRuntime):
    """Compatibility entry point for the native KiRL synchronous runtime."""

    _name = "GRPO"

    _ALGO_DEFAULTS: ClassVar[dict] = {
        "group_size": 4,
        "beta": 0.1,
        "cliprange": 0.2,
        "loss_normalization": "token",
        "advantage_normalization": "group",
    }
    _GENERATION_DEFAULTS: ClassVar[dict] = {
        "temperature": 1.0,
        "top_p": 0.9,
        "max_new_tokens": 256,
        "do_sample": True,
    }

    def __init__(
        self,
        model: str | PreTrainedModel,
        reward_fn: RewardController | RewardManager | RewardModelManager | RewardFunc | list[RewardFunc] | None = None,
        train_dataset: BaseDataset | None = None,
        eval_dataset: BaseDataset | None = None,
        *,
        probe: Probe | NullProbe | None = None,
        args: TrainingArguments | None = None,
        generation_backend: GenerationBackend | None = None,
        algo_config: Mapping[str, Any] | None = None,
        generation_config: Mapping[str, Any] | None = None,
        model_init_kwargs: dict[str,Any] | None = None,
        tokenizer_init_kwargs: Mapping[str, Any] | None = None,
        processing_class: PreTrainedTokenizerBase | None = None,
        optimizer_cls_and_kwargs=None,
        data_collator=None,
        fsdp_backend_config: FSDPConfig | None = None,
        training_backend: TrainingBackend | None = None,
    ):
        args = self._validate_config(args, algo_config, generation_config)
        self.algo_config = {**self._ALGO_DEFAULTS, **(algo_config if algo_config is not None else {})}
        self.generation_config = {
            **self._GENERATION_DEFAULTS,
            **(generation_config if generation_config is not None else {}),
        }
        model_source = model
        model = self._resolve_model(
            model,
            model_init_kwargs=model_init_kwargs
        )
        tokenizer = self._resolve_tokenizer(
            model_source,
            processing_class=processing_class,
            tokenizer_init_kwargs=tokenizer_init_kwargs,
            padding_side="left",
            require_padding=True,
        )
        self.reward_controller = RewardController.wrap(reward_fn)
        self._validate_dataset(train_dataset)
        if data_collator is None:
            data_collator = RLDataCollator()
        super().__init__(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            data_collator=data_collator,
            **({"optimizer_cls_and_kwargs": optimizer_cls_and_kwargs} if optimizer_cls_and_kwargs else {}),
            probe=probe,
            fsdp_backend_config=fsdp_backend_config,
            training_backend=training_backend,
        )
        if self.algo_config["beta"] > 0:
            self._create_reference_policy()
            self.add_callback(ReferencePolicyCallback(self))
        self._setup_generation(backend=generation_backend)
        self._initialize_rollout_state()
        self.rollout = RolloutRuntime(self._generation_backend, self._generation_config, tokenizer)
        self.algorithm = GRPOAlgorithm(self.algo_config)
        self.controller = RLController[GRPOExperience]()

    def _setup_generation(
        self,
        backend: GenerationBackend | None = None
    ) -> None :
        gc = self.generation_config
        # Stage 2: keep every declared sampling option on the path to the backend.
        self._generation_config = GenerationConfig(
            num_return_sequences=self.algo_config["group_size"],
            max_new_tokens=gc["max_new_tokens"],
            do_sample=gc["do_sample"],
            temperature=gc["temperature"],
            top_p=gc["top_p"],
            top_k=gc.get("top_k", -1),
            stop=tuple(gc.get("stop", ())),
            stop_token_ids=tuple(gc.get("stop_token_ids", ())),
            ignore_eos=gc.get("ignore_eos", False),
            seed=gc.get("seed"),
            return_logprobs=True,
        )
        self._generation_backend: GenerationBackend | None = backend

    @classmethod
    def _validate_config(
        cls,
        args: TrainingArguments | None = None,
        algo_config: Mapping[str, Any] | None = None,
        generation_config: Mapping[str, Any] | None = None,
    ) -> TrainingArguments | None:
        """
        Validate configuration before loading weights, preserve Trainer args.
        """
        args = super()._validate_config(args)
        cls._require_mapping("algo_config", algo_config)
        cls._require_mapping("generation_config", generation_config)

        algo = {**cls._ALGO_DEFAULTS, **(algo_config if algo_config is not None else {})}
        generation = {
            **cls._GENERATION_DEFAULTS,
            **(generation_config if generation_config is not None else {}),
        }
        if "temperature" in algo:
            raise ValueError("Set temperature only in generation_config, not algo_config")
        if "name" in algo and algo["name"] != "grpo":
            raise ValueError("algo_config.name must be 'grpo'")

        cls._validate_generation_config(generation)

        # A single response cannot provide a useful within-group baseline.
        cls._require_int("group_size", algo["group_size"], 2)
        if cls._require_number("beta", algo["beta"]) < 0:
            raise ValueError("beta must be >= 0")
        # Match compute_grpo_policy_loss's current clip_eps contract.
        if not 0 <= cls._require_number("cliprange", algo["cliprange"]) < 1:
            raise ValueError("cliprange must satisfy 0 <= cliprange < 1")
        if not generation["do_sample"]:
            warnings.warn(
                "do_sample=False can produce identical responses within a GRPO group, "
                "leaving no reward differences to learn from. Sampling parameters "
                "temperature and top_p may be ignored by the generation backend.",
                UserWarning,
                stacklevel=2,
            )
        if algo["loss_normalization"] not in ("token", "sequence"):
            raise ValueError("loss_normalization must be 'token' or 'sequence'")
        if algo["advantage_normalization"] != "group":
            raise NotImplementedError(
                f"advantage_normalization={algo['advantage_normalization']!r} is not yet supported"
            )
        return args

    def _initialize_rollout_state(self) -> None:
        """Validate online sampling before starting a round."""
        if self._generation_backend is None:
            raise RuntimeError(
                "GRPOTrainer requires a generation_backend for online rollout. "
                "Pass one via the generation_backend constructor argument."
            )
        self.logger.info(
            "Rollout state initialized (group_size=%d, beta=%.4f)",
            self.algo_config["group_size"], self.algo_config["beta"],
            extra={"event": "grpo.rollout_state.init", "phase": "init", "step": 0},
        )

    @torch.no_grad()
    def _collect_experience(self, batches, state, *, evaluation=False):
        window = self.rollout.window(batches)
        offset = 0
        pending = []
        with self.reward_controller.session() as submit:
            for prompts, solutions in batches:
                with self._probe.stage("grpo.rollout"):
                    generated, samples = self._run_rollout(prompts, solutions, window=window, offset=offset)
                    with self._probe.stage("grpo.reward_submit" if self.reward_controller.asynchronous else "grpo.reward"):
                        scores = submit(samples)
                pending.append((prompts, generated, scores))
                offset += len(prompts)

        # Join in submission order, even if later microbatches completed first.
        for prompts, generated, scores in pending:
            result = scores.result()
            for name, value, count in result.metrics():
                self.store_metrics({name: value}, weight=count)
            rewards = torch.tensor(result.scores, dtype=torch.float32)
            rollout = RolloutData(
                rewards=rewards,
                log_probs=torch.zeros_like(generated.old_log_probs),
                response_mask=generated.response_mask,
                old_log_probs=generated.old_log_probs,
                reward_output=result,
            )
            yield GRPOExperience(prompts, rollout, self.algorithm.advantages(rewards), generated.completion_ids,
                                 None if evaluation else state.round_id, state.policy_version)

    @torch.no_grad()
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        batches = [(inputs["prompt"], inputs["solution"])]
        experience = next(self._collect_experience(batches, self.controller.state, evaluation=True))
        loss = self.compute_loss(model, {"experience": experience})
        return loss.detach(), None, None

    def _run_rollout(
        self,
        prompts: list[str],
        solutions: list[str],
        *,
        window: RolloutWindow | None = None,
        offset: int = 0,
    ) -> tuple[_GeneratedBatch, list[RewardInput]]:
        """Return aligned training tensors and unpadded scoring inputs."""
        G = self.algo_config["group_size"]
        tokenizer = self.processing_class

        outputs = self.rollout.generate(prompts, window, offset)

        # Regroup: (B, G) of completion token ids and rollout log-probs.
        B = len(prompts)
        completions_by_prompt: list[list[list[int]]] = [[] for _ in range(B)]
        logprobs_by_prompt: list[list[tuple[float, ...]]] = [[] for _ in range(B)]
        if len(solutions) != B:
            raise ValueError("Each prompt requires a solution")
        for out in outputs:
            if not 0 <= out.prompt_index < B or not out.completion_token_ids or (
                out.log_probs is None or len(out.log_probs) != len(out.completion_token_ids)
            ):
                raise ValueError("Invalid generation index or misaligned completion log probabilities")
            completions_by_prompt[out.prompt_index].append(list(out.completion_token_ids))
            logprobs_by_prompt[out.prompt_index].append(out.log_probs or ())

        if any(len(group) != G for group in completions_by_prompt):
            raise ValueError("Each prompt requires a complete reward group")

        # Pad completions to uniform length T across the whole batch.
        pad_id = tokenizer.pad_token_id
        T = max(
            len(ids)
            for group in completions_by_prompt
            for ids in group
        )
        padded_ids: list[list[int]] = []
        response_masks: list[list[int]] = []
        old_lp_rows: list[list[float]] = []
        for group_ids, group_lps in zip(completions_by_prompt, logprobs_by_prompt):
            for ids, lps in zip(group_ids, group_lps):
                pad_len = T - len(ids)
                padded_ids.append(ids + [pad_id] * pad_len)
                response_masks.append([1] * len(ids) + [0] * pad_len)
                old_lp_rows.append(list(lps) + [0.0] * pad_len)

        samples = [
            RewardInput(prompt=prompts[i], completion=tokenizer.decode(ids, skip_special_tokens=True),
                        solution=solutions[i], group_id=offset+i, sample_id=j, token_ids=tuple(ids))
            for i, group in enumerate(completions_by_prompt)
            for j, ids in enumerate(group)
        ]
        return _GeneratedBatch(
            torch.tensor(padded_ids, dtype=torch.long),
            torch.tensor(response_masks, dtype=torch.float32),
            torch.tensor(old_lp_rows, dtype=torch.float32),
        ), samples

    def compute_loss(
        self,
        model,
        inputs: dict,
        return_outputs: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """Score a fixed microbatch without generating or advancing the round."""
        if self.algo_config["beta"] > 0 and (
            self.reference_model is None or not self._reference_prepared
        ):
            raise RuntimeError(
                "Reference policy must be created and prepared before compute_loss; "
                "train() prepares it in on_train_begin. Standalone evaluation "
                "requires explicit preparation after policy setup."
            )

        experience: GRPOExperience = inputs["experience"]
        prompts = experience.prompts
        rollout = experience.rollout
        completion_ids = experience.completion_ids
        advantages = experience.advantages

        device = self.accelerator.device
        completion_ids = completion_ids.to(device)
        response_mask = rollout.response_mask.to(device)
        old_log_probs = rollout.old_log_probs.to(device)
        advantages = advantages.to(device)

        # Encode prompts again to build full input_ids for the policy forward.
        tokenizer = self.processing_class
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
        prompt_ids = enc["input_ids"].to(device)       # [B, P]
        prompt_mask = enc["attention_mask"].to(device)  # [B, P]
        G = self.algo_config["group_size"]

        # Repeat each prompt G times to align with completions.
        prompt_ids = prompt_ids.repeat_interleave(G, dim=0)    # [B*G, P]
        prompt_mask = prompt_mask.repeat_interleave(G, dim=0)  # [B*G, P]

        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)      # [B*G, P+T]
        attn_mask = torch.cat([prompt_mask, response_mask.long()], dim=1)
        P = prompt_ids.shape[1]

        # --- policy forward ---
        with self._probe.stage("grpo.policy_forward"):
            logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
        # Shift: predict token t from context up to t-1; slice response tokens only.
        shift_logits = logits[:, P - 1:-1, :]          # [B*G, T, V]
        log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
        log_probs = log_probs.gather(
            2, completion_ids.unsqueeze(-1)
        ).squeeze(-1)                                   # [B*G, T]

        # --- reference forward (KL penalty) ---
        ref_log_probs: torch.Tensor | None = None
        beta = self.algo_config["beta"]
        if beta > 0:
            with self._probe.stage("grpo.reference_forward"), torch.no_grad():
                ref_logits = self.reference_model(
                    input_ids=input_ids, attention_mask=attn_mask
                ).logits
                shift_ref = ref_logits[:, P - 1:-1, :]
                ref_lp = torch.nn.functional.log_softmax(shift_ref, dim=-1)
                ref_log_probs = ref_lp.gather(
                    2, completion_ids.unsqueeze(-1)
                ).squeeze(-1)

        # --- loss ---
        loss, metadata = self.algorithm.compute_loss(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            response_mask=response_mask,
            ref_log_probs=ref_log_probs,
            clip_range=self.algo_config["cliprange"],
            beta=beta,
            loss_normalize=self.algo_config["loss_normalization"],
        )

        # Reward mean/std diagnostics.
        with torch.no_grad():
            metadata["reward/mean"] = rollout.rewards.mean()
            metadata["reward/std"] = rollout.rewards.std(unbiased=False)

        self.store_metrics(metadata)
        return loss
