"""Synchronous PPO with independent or shared actor and critic backbones."""

from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
from typing import ClassVar

import torch
from torch import nn

from ..datasets import RLDataCollator
from ..engine.inference.base import GenerationConfig
from ..reward import RewardController
from ..rollout.runtime import RolloutRuntime
from ..runtime import RLController
from .base import ReferencePolicyCallback, RolloutData, _BaseTrainer
from .core_algo import _reduce_ppo_tokens, compute_ppo_policy_loss, compute_ppo_value_loss


@dataclass(frozen=True)
class PPOExperience:
    prompts: list[str]
    rollout: RolloutData
    completion_ids: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    round_id: int | None
    policy_version: int


class PPOAlgorithm:
    """All sequence boundaries, including length caps, are terminal in this runtime."""

    defaults: ClassVar[dict] = {
        "group_size": 1,
        "critic_backbone": "independent",
        "beta": 0.0,
        "recompute_old_log_probs": False,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_ratio": 0.2,
        "value_clip_ratio": 0.2,
        "value_loss_coef": 0.5,
        "entropy_coef": 0.01,
        "loss_normalization": "token",
        "advantage_normalization": "global",
    }

    @classmethod
    def resolve_config(cls, config):
        algo = {**cls.defaults, **(config or {})}
        if algo["critic_backbone"] not in ("independent", "shared"):
            raise ValueError("algo.critic_backbone must be independent or shared")
        return algo

    def __init__(self, config=None):
        self.config = self.resolve_config(config)
        self.reduction = self.config["loss_normalization"] + "_mean"

    @torch.no_grad()
    def compute_gae(self, token_rewards, values, response_mask):
        """V[t] predicts return before action t. Padding resets both recurrences."""
        if token_rewards.ndim != 2 or token_rewards.shape != values.shape or values.shape != response_mask.shape:
            raise ValueError("Token rewards, values and mask must share shape [B, T]")
        gamma = self.config["gamma"]
        decay = gamma * self.config["gae_lambda"]
        mask = response_mask.bool()
        values = values.float().masked_fill(~mask, 0)
        advantages = torch.zeros_like(values)
        next_value = carry = values.new_zeros(values.shape[0])
        for t in reversed(range(values.shape[1])):
            delta = token_rewards[:, t].float() + gamma * next_value - values[:, t]
            carry = torch.where(mask[:, t], delta + decay * carry, 0.0)
            advantages[:, t] = carry
            next_value = values[:, t]
        return advantages, advantages + values

    @torch.no_grad()
    def targets(self, rollout, ref_log_probs=None):
        mask = rollout.response_mask.bool()
        # The generation adapter supplies nonempty right-padded completions.
        rewards = torch.zeros_like(rollout.old_log_probs, dtype=torch.float32)
        rewards.scatter_(1, mask.sum(1, keepdim=True) - 1, rollout.rewards.float()[:, None])
        if self.config["beta"]:
            if ref_log_probs is None:
                raise ValueError("Reference log probabilities required for KL shaping")
            rewards -= self.config["beta"] * (rollout.old_log_probs - ref_log_probs)
        return self.compute_gae(rewards, rollout.values, mask)

    def compute_loss(self, log_probs, values, experience, entropy=None):
        cfg = self.config
        rollout = experience.rollout
        device = log_probs.device
        mask = rollout.response_mask.to(device)
        policy, metrics = compute_ppo_policy_loss(
            log_probs,
            rollout.old_log_probs.to(device),
            experience.advantages.to(device),
            mask,
            clip_eps=cfg["clip_ratio"],
            reduction=self.reduction,
        )
        value, value_metrics = compute_ppo_value_loss(
            values,
            rollout.values.to(device),
            experience.returns.to(device),
            mask,
            clip_eps=cfg["value_clip_ratio"],
            reduction=self.reduction,
        )
        metrics.update(value_metrics)
        loss = policy + cfg["value_loss_coef"] * value
        if cfg["entropy_coef"]:
            if entropy is None or entropy.shape != mask.shape:
                raise ValueError("Expected entropy per response token")
            bonus = _reduce_ppo_tokens(entropy, mask.bool(), self.reduction)
            loss = loss - cfg["entropy_coef"] * bonus
            metrics["policy/entropy"] = bonus.detach()
        metrics["ppo/loss"] = loss.detach()
        return loss, metrics


class _ActorCritic(nn.Module):
    """Wrap both heads before distributed preparation and optimizer creation."""

    def __init__(self, actor, critic_backbone="independent"):
        super().__init__()
        self.actor = actor
        self.config = actor.config
        self._no_split_modules = getattr(actor, "_no_split_modules", None)
        # Copy the loaded HF backbone before sharding. Tied token embeddings
        # stay tied within the actor and never alias the critic's embeddings.
        self.critic = None
        if critic_backbone == "independent":
            if actor.base_model is actor:
                raise ValueError("Independent PPO needs a separate HF base_model. Use algo.critic_backbone=shared.")
            self.critic = deepcopy(actor.base_model)
        elif critic_backbone != "shared":
            raise ValueError(f"Unknown PPO critic_backbone: {critic_backbone!r}")
        hidden = self.config.get_text_config().hidden_size
        self.value_head = nn.Linear(hidden, 1, device=actor.device, dtype=actor.dtype)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    def gradient_checkpointing_enable(self, **kwargs):
        self.actor.gradient_checkpointing_enable(**kwargs)
        if self.critic is not None:
            self.critic.gradient_checkpointing_enable(**kwargs)

    def forward(self, input_ids, attention_mask, prompt_width, *, values_only=False):
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False, "return_dict": True}
        # The last prompt position predicts both the first action and its baseline.
        positions = slice(prompt_width - 1, -1)
        if self.critic is None:
            output = self.actor(**inputs, output_hidden_states=True)
            hidden = output.hidden_states[-1]
            logits = output.logits[:, positions]
        else:
            logits = None if values_only else self.actor(**inputs).logits[:, positions]
            hidden = self.critic(**inputs).last_hidden_state
        return logits, self.value_head(hidden[:, positions]).squeeze(-1).float()


class PPOTrainer(_BaseTrainer):
    """Collect once, freeze GAE targets, then perform one joint optimizer update."""

    _name = "PPO"
    _ALGO_DEFAULTS = PPOAlgorithm.defaults
    _GENERATION_DEFAULTS: ClassVar[dict] = {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 256, "do_sample": True}

    def __init__(
        self,
        model,
        reward_fn=None,
        train_dataset=None,
        eval_dataset=None,
        *,
        args=None,
        generation_backend=None,
        algo_config=None,
        generation_config=None,
        processing_class=None,
        model_init_kwargs=None,
        tokenizer_init_kwargs=None,
        data_collator=None,
        **kwargs,
    ):
        self._validate_config(args, algo_config, generation_config)
        if generation_backend is None:
            raise ValueError("PPOTrainer requires a generation_backend")
        self._validate_dataset(train_dataset)
        self._validate_dataset(eval_dataset)
        self.algorithm = PPOAlgorithm(algo_config)
        self.algo_config = self.algorithm.config
        self.reward_controller = RewardController.wrap(reward_fn)
        self.generation_config = {**self._GENERATION_DEFAULTS, **(generation_config or {})}
        self._generation_config = GenerationConfig(
            **self.generation_config,
            num_return_sequences=self.algo_config["group_size"],
            return_logprobs=not self.algo_config["recompute_old_log_probs"],
        )
        self._generation_backend = generation_backend
        tokenizer = self._resolve_tokenizer(
            model,
            processing_class=processing_class,
            tokenizer_init_kwargs=tokenizer_init_kwargs,
            padding_side="left",
            require_padding=True,
        )
        actor = self._resolve_model(model, model_init_kwargs=model_init_kwargs)
        super().__init__(
            model=actor,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            data_collator=data_collator or RLDataCollator(),
            **kwargs,
        )
        if self.algo_config["beta"] > 0:
            self._create_reference_policy()
            self.add_callback(ReferencePolicyCallback(self))
        self.model = self.model_wrapped = _ActorCritic(actor, self.algo_config["critic_backbone"])
        self.rollout = RolloutRuntime(generation_backend, self._generation_config, tokenizer)
        self.controller = RLController[PPOExperience]()
        self.publish_initial = True

    @classmethod
    def _validate_config(cls, args=None, algo_config=None, generation_config=None):
        super()._validate_config(args)
        cls._require_mapping("algo_config", algo_config)
        cls._require_mapping("generation_config", generation_config)
        algo = PPOAlgorithm.resolve_config(algo_config)
        if algo.get("name", "ppo") != "ppo":
            raise ValueError("algo_config.name must be 'ppo'")
        cls._validate_generation_config({**cls._GENERATION_DEFAULTS, **(generation_config or {})})
        cls._validate_recompute(algo)
        cls._require_int("group_size", algo["group_size"], 1)
        if cls._require_number("beta", algo["beta"]) < 0:
            raise ValueError("beta must be non-negative")
        if algo["loss_normalization"] not in ("token", "sequence"):
            raise ValueError("loss_normalization must be token or sequence")
        for key in ("gamma", "gae_lambda"):
            if not 0 <= cls._require_number(key, algo[key]) <= 1:
                raise ValueError(f"{key} must be in [0, 1]")
        if not 0 <= cls._require_number("clip_ratio", algo["clip_ratio"]) < 1:
            raise ValueError("clip_ratio must be in [0, 1)")
        for key in ("value_clip_ratio", "value_loss_coef", "entropy_coef"):
            if cls._require_number(key, algo[key]) < 0:
                raise ValueError(f"{key} must be non-negative")
        if algo["advantage_normalization"] not in ("none", "batch", "global"):
            raise ValueError("PPO advantage_normalization must be none, batch or global")

    def _iter_policy_params(self):
        # Filter before gathering DTensors. FSDP1 needs its root full-parameter context.
        if not self.is_fsdp_enabled or self.accelerator.state.fsdp_plugin.fsdp_version == 2:
            yield from super()._iter_policy_params(submodule="actor")
            return
        with closing(super()._iter_policy_params()) as params:
            for name, param in params:
                if name.startswith("actor."):
                    yield name.removeprefix("actor."), param

    def _optimization_roles(self):
        if self.algo_config["critic_backbone"] == "shared":
            return super()._optimization_roles()
        model = self.model
        return model.actor.parameters(), chain(model.critic.parameters(), model.value_head.parameters())

    def _clip_grad_norm(self, max_norm):
        if self.algo_config["critic_backbone"] == "shared":
            return super()._clip_grad_norm(max_norm)
        # Unscale once per optimizer, then clip each role independently. FSDP2
        # DTensors account for their shards, unlike FSDP1's local flat views.
        self.accelerator.unscale_gradients(self.optimizer)
        fsdp1 = self.is_fsdp_enabled and self.accelerator.state.fsdp_plugin.fsdp_version == 1
        for role in self._optimization_roles():
            if fsdp1 and self.model_wrapped.sharding_strategy.name != "NO_SHARD":
                grads = [p.grad.detach() for p in role if p.grad is not None]
                squared = torch.zeros((), device=self.accelerator.device)
                for grad in grads:
                    squared.add_(grad.norm(dtype=torch.float32).square().to(squared.device))
                torch.distributed.all_reduce(squared, group=self.model_wrapped.process_group)
                factor = (max_norm / (squared.sqrt() + 1e-6)).clamp(max=1.0)
                for grad in grads:
                    grad.mul_(factor.to(grad.device))
            else:
                torch.nn.utils.clip_grad_norm_(role, max_norm)

    def _save(self, output_dir, *, state_dict):
        actor = self.accelerator.unwrap_model(self.model_wrapped).actor
        weights = {k.removeprefix("actor."): v for k, v in state_dict.items() if k.startswith("actor.")}
        actor.save_pretrained(output_dir, state_dict=weights)
        self.processing_class.save_pretrained(output_dir)

    def _collect_rollouts(self, batches):
        window = self.rollout.window(batches)
        pending = []
        offset = 0
        with self.reward_controller.session() as submit:
            for prompts, solutions in batches:
                with self._probe.stage("ppo.rollout"):
                    generated, samples = self.rollout.generate_batch(prompts, solutions, window=window, offset=offset)
                with self._probe.stage("ppo.reward_submit" if self.reward_controller.asynchronous else "ppo.reward"):
                    pending.append((prompts, generated, submit(samples)))
                offset += len(prompts)
        for prompts, generated, future in pending:
            result = future.result()
            for name, value, count in result.metrics():
                self.store_metrics({name: value}, weight=count)
            yield prompts, generated, result

    @torch.no_grad()
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        batches = [(inputs["prompt"], inputs["solution"])]
        batch = next(self._collect_experience(batches, self.controller.state, evaluation=True))
        return self.compute_loss(model, {"experience": batch}).detach(), None, None

    @torch.no_grad()
    def _collect_experience(self, batches, state, *, evaluation=False):
        experiences = []
        recompute = self.algo_config["recompute_old_log_probs"]
        for prompts, generated, result in self._collect_rollouts(batches):
            ids = generated.completion_ids
            actions, tokens, mask, width = self._policy_inputs(prompts, ids, generated.response_mask)
            # With a private critic, rollout-supplied scores need no actor forward.
            with self._old_policy() as model:
                with self._probe.stage("ppo.old_values"):
                    if not recompute and self.algo_config["critic_backbone"] == "independent":
                        logits, values = model(tokens, mask, width, values_only=True)
                    else:
                        logits, values = model(tokens, mask, width)
                    values = values.cpu()
                old = generated.old_log_probs
                if recompute:
                    with self._probe.stage("ppo.old_log_prob"):
                        old = self._old_action_log_probs(logits, actions, generated.response_mask)
                del logits
            if old is None:
                raise ValueError("Missing PPO old log probabilities")
            rollout = RolloutData(
                rewards=torch.tensor(result.scores, dtype=torch.float32),
                log_probs=old,
                old_log_probs=old,
                values=values,
                response_mask=generated.response_mask,
                reward_output=result,
            )
            ref = None
            if self.algo_config["beta"]:
                with self._probe.stage("ppo.reference_forward"), self.accelerator.autocast():
                    logits = self.reference_model(input_ids=tokens, attention_mask=mask, use_cache=False).logits
                    ref = self._action_log_probs(logits[:, width - 1 : -1], actions).cpu()
                    del logits
            advantages, returns = self.algorithm.targets(rollout, ref)
            experiences.append(
                PPOExperience(
                    prompts,
                    rollout,
                    ids,
                    advantages,
                    returns,
                    None if evaluation else state.round_id,
                    state.policy_version,
                )
            )
        mode = self.algo_config["advantage_normalization"]
        if mode == "global":
            self._normalize(experiences, distributed=True)
        elif mode == "batch":
            for batch in experiences:
                self._normalize([batch], distributed=False)
        yield from experiences

    def _normalize(self, batches, *, distributed):
        valid = torch.cat([b.advantages[b.rollout.response_mask.bool()] for b in batches]).double()
        stats = torch.stack([valid.new_tensor(valid.numel()), valid.sum(), valid.square().sum()])
        if distributed and self.accelerator.num_processes > 1:
            stats = self.accelerator.reduce(stats.to(self.accelerator.device), reduction="sum").cpu()
        count, total, squares = stats
        if count <= 1:
            return
        mean = total / count
        std = (squares / count - mean.square()).clamp_min(0).sqrt()
        for batch in batches:
            batch.advantages.sub_(mean).div_(std + 1e-8).masked_fill_(~batch.rollout.response_mask.bool(), 0)

    def compute_loss(self, model, inputs, **kwargs):
        batch = inputs["experience"]
        actions, tokens, mask, width = self._policy_inputs(
            batch.prompts, batch.completion_ids, batch.rollout.response_mask
        )
        with self._probe.stage("ppo.policy_forward"):
            logits, values = model(tokens, mask, width)
            log_dist = logits.float().log_softmax(-1)
            log_probs = log_dist.gather(-1, actions[..., None]).squeeze(-1)
            entropy = -(log_dist.exp() * log_dist).sum(-1) if self.algo_config["entropy_coef"] else None
        loss, metrics = self.algorithm.compute_loss(log_probs, values, batch, entropy)
        metrics["reward/mean"] = batch.rollout.rewards.mean()
        metrics["reward/std"] = batch.rollout.rewards.std(unbiased=False)
        self.store_metrics(metrics)
        return loss
