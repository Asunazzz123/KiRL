"""Experiment-only PPO variants. The production algorithm and optimizer are unchanged."""

from copy import deepcopy
from math import sqrt

import torch
import torch.distributed as dist
from torch import nn

from examples.train_ppo_qwen35_4b import local
from kirl.algorithms.core_algo import compute_ppo_value_loss
from kirl.algorithms.ppo import PPOAlgorithm


def _chunks(a, v):
    # Bound workspace even for Qwen's tied input embedding / output projection.
    yield from zip(a.flatten().split(8 << 20), v.flatten().split(8 << 20), strict=True)


@torch.no_grad()
def project(pairs, weight, *, reverse=False):
    """Remove the component of gV along gA, or of gA along gV when reverse=True.

    pairs contains disjoint, already reduce-scattered local parameter shards.
    Each (saved_actor, critic) pair is overwritten on the Critic side with the joint gradient.
    """
    stats = torch.zeros(3, device=pairs[0][0].device, dtype=torch.float64)
    for a, v in pairs:
        for x, y in _chunks(a, v):
            ax, vy = x.float(), y.float()
            stats += torch.stack([ax.dot(ax), vy.dot(vy), ax.dot(vy)])
    if dist.is_initialized():
        dist.all_reduce(stats)
    aa, vv, av = stats.tolist()
    if not torch.isfinite(stats).all():
        raise FloatingPointError("Non-finite global gradient statistics")
    base_sq = vv if reverse else aa
    coefficient = av / base_sq if base_sq else 0.0
    after = torch.zeros_like(stats)
    for a, v in pairs:
        for x, y in _chunks(a, v):
            base, source = (y, x) if reverse else (x, y)
            base = base.float()
            orth = source.float().add(base, alpha=-coefficient)
            after[0] += orth.dot(orth)
            after[1] += base.dot(orth)
            # k always multiplies the Critic, including its unprojected reverse component.
            combined = orth.add_(base, alpha=weight) if reverse else orth.mul_(weight).add_(base)
            rounded = combined.to(y.dtype)
            retained = base * weight if reverse else base
            after[2] += base.dot(rounded.float() - retained)
            y.copy_(rounded)
    if dist.is_initialized():
        dist.all_reduce(after)
    pp, ap, applied_dot = after.tolist()
    if not torch.isfinite(after).all():
        raise FloatingPointError("Non-finite projected gradient statistics")
    return {
        "norm_a": sqrt(aa),
        "norm_v": sqrt(vv),
        "dot": av,
        "coefficient": coefficient,
        "grad_cos": av / sqrt(aa * vv) if aa * vv else None,
        "projected_cos": ap / sqrt(base_sq * pp) if base_sq * pp else None,
        "removed_frac": av * av / (aa * vv) if aa * vv else None,
        "rounded_relative_dot": applied_dot / base_sq if base_sq else None,
    }


class ActorOnlyBackward(PPOAlgorithm):
    def compute_loss(self, log_probs, values, experience, entropy=None):
        # Identical joint loss for logging. Only L_A contributes to this backward pass.
        total, metrics = super().compute_loss(log_probs, values.detach(), experience, entropy)
        return total + 0.0 * values.sum(), metrics


class Orthogonal:
    reverse = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.algorithm = ActorOnlyBackward(self.algo_config)
        model = self.model.actor
        assert model.lm_head.weight is model.model.language_model.embed_tokens.weight

    def backward(self, batch, count, last):
        if count != 1 or not last:
            raise ValueError("Projection requires one full accumulation window per backward in this benchmark")
        loss = super().backward(batch, count, last)
        # In Qwen3.5-4B the LM head is tied to the input embedding. Include it exactly once.
        model = self.model_wrapped
        actor = {n: local(p.grad).detach().clone() for n, p in model.actor.named_parameters() if p.requires_grad}
        self.optimizer.zero_grad(set_to_none=True)
        actions, tokens, attention, width = self._policy_inputs(
            batch.prompts, batch.completion_ids, batch.rollout.response_mask
        )
        del actions
        with self.accelerator.autocast():
            logits, values = model(tokens, attention, width)
            del logits
            value, _ = compute_ppo_value_loss(
                values,
                batch.rollout.values.to(values.device),
                batch.returns.to(values.device),
                batch.rollout.response_mask.to(values.device),
                clip_eps=self.algo_config["value_clip_ratio"],
                reduction=self.algorithm.reduction,
            )
        self.accelerator.backward(value)
        pairs = []
        for name, p in model.actor.named_parameters():
            if p.requires_grad:
                assert name.startswith("model.language_model."), name
                assert p.grad is not None, name
                pairs.append((actor[name], local(p.grad)))
        k = self.algo_config["value_loss_coef"]
        self.tracker.grad = project(pairs, k, reverse=self.reverse)
        for p in model.value_head.parameters():
            local(p.grad).mul_(k)
        return loss


class ReverseOrthogonal(Orthogonal):
    reverse = True


class IndependentModel(nn.Module):
    """Two untied transformers. The critic has a value head and no vocabulary projection."""

    def __init__(self, shared):
        super().__init__()
        self.actor = shared.actor
        self.config = shared.config
        self._no_split_modules = shared._no_split_modules
        self.value_head = shared.value_head
        self.critic = deepcopy(self.actor.model)
        assert not set(self.actor.parameters()).intersection(self.critic.parameters())

    def forward(self, input_ids, attention_mask, prompt_width):
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False, "return_dict": True}
        positions = slice(prompt_width - 1, -1)
        logits = self.actor(**inputs).logits[:, positions]
        hidden = self.critic(**inputs).last_hidden_state[:, positions]
        return logits, self.value_head(hidden).squeeze(-1).float()


class Independent:
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = self.model_wrapped = IndependentModel(self.model)

    def _iter_policy_params(self):
        # Do not gather the independent critic during weight sync.
        yield from self.training_backend.parameters(self, self._rollout_policy[1].actor)

    def _optimizer(self):
        opt = super()._optimizer()
        names = {id(p): name for name, p in self.model.named_parameters()}
        self._group_names = [[names[id(p)] for p in group["params"]] for group in opt.param_groups]
        return opt

    def _prepare(self):
        super()._prepare()
        # Split after Accelerate has remapped the FSDP parameters, before either optimizer has state.
        if self.args.lr_scheduler_type != "constant" or self.args.warmup_steps or self.args.fp16:
            raise ValueError("This comparison uses BF16 with constant LR and no warmup")
        opt = self.optimizer.optimizer
        assert isinstance(opt, torch.optim.AdamW) and not opt.state
        # Both empty value-head shards have data_ptr() == 0 on rank 1. Use
        # stable FQNs to distinguish them after Accelerate's pointer remap.
        named = dict(self.model_wrapped.named_parameters())
        mismatches = []
        for group, names in zip(opt.param_groups, self._group_names, strict=True):
            for p, name in zip(group["params"], names, strict=True):
                if p is not named[name]:
                    mismatches.append((name, local(p).numel(), local(named[name]).numel()))
            group["params"] = [named[name] for name in names]
        print("Optimizer FQN repair", dist.get_rank() if dist.is_initialized() else 0, mismatches, flush=True)
        if any(old or new for _, old, new in mismatches):
            raise RuntimeError("Unexpected nonempty FSDP shard remapping")
        self.actor_params = [p for p in self.model_wrapped.actor.parameters() if p.requires_grad]
        actor_ids = {id(p) for p in self.actor_params}
        self.critic_params = [p for p in self.model_wrapped.parameters() if p.requires_grad and id(p) not in actor_ids]
        groups = []
        for group in opt.param_groups:
            groups.append({**group, "params": [p for p in group["params"] if id(p) not in actor_ids]})
            group["params"] = [p for p in group["params"] if id(p) in actor_ids]
        assert {id(p) for g in groups for p in g["params"]} == {id(p) for p in self.critic_params}
        assert {id(p) for g in opt.param_groups for p in g["params"]} == actor_ids
        self.critic_optimizer = torch.optim.AdamW(groups)

    def optimizer_step(self):
        # Same scalar L_A + k L_V. With disjoint parameters its partial derivatives are independent.
        for name, params in (("a", self.actor_params), ("v_weighted", self.critic_params)):
            norm = torch.nn.utils.clip_grad_norm_(params, self.args.max_grad_norm, error_if_nonfinite=False)
            norm = norm.full_tensor() if hasattr(norm, "full_tensor") else norm
            if not torch.isfinite(norm):
                raise FloatingPointError("Non-finite gradient norm")
            self.tracker.grad[f"norm_{name}"] = norm.item()
        self.event("on_pre_optimizer_step")
        self.optimizer.step()
        self.critic_optimizer.step()
        self.event("on_optimizer_step")
        if self.accelerator.optimizer_step_was_skipped:
            raise RuntimeError("Unexpected skip during paired AdamW steps")
        self.lr_scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        return False


def experiment_trainer(base, mode, kwargs):
    mixin = {"independent": Independent, "orthogonal": Orthogonal, "reverse": ReverseOrthogonal}[mode]

    class Trainer(mixin, base):
        pass

    return Trainer(**kwargs)
