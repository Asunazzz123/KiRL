"""CPU checks of the old-policy source across the public GRPO and PPO training paths."""

import json
from dataclasses import replace

import pytest
import torch
from transformers import TrainingArguments

from kirl.algorithms import GRPOTrainer, PPOTrainer
from kirl.config import resolve_train_config
from kirl.datasets import BaseDataset
from kirl.pipeline.train import train_grpo, train_ppo
from tests.test_fsdp_reference import RecordingBackend, _model
from tests.test_grpo_pipeline import Backend, _config, _inputs


class SampleBackend(Backend):
    """Supply deliberately wrong probabilities first, then omit unrequested scores."""

    def generate(self, prompt_token_ids, config):
        outputs = super().generate(prompt_token_ids, config)
        if self.version == 2 and not config.return_logprobs:
            return [replace(item, log_probs=None) for item in outputs]
        return outputs  # RecordingBackend returns zero for each token's log probability.


@torch.no_grad()
def _prefix_scores(model, tokenizer, batch):
    """Independently score the unpadded prefix before each sampled token."""
    scores = torch.zeros_like(batch.rollout.response_mask)
    for row, tokens in enumerate(batch.completion_ids):
        prefix = tokenizer.encode(batch.prompts[row // 2])
        for i in range(int(batch.rollout.response_mask[row].sum())):
            token = int(tokens[i])
            scores[row, i] = model(torch.tensor([prefix])).logits[0, -1].log_softmax(-1)[token]
            prefix.append(token)
    return scores


def _settings(tmp_path, algo, recompute):
    raw = _config(tmp_path, steps=2).resolved
    raw["batch_size"] = 2
    raw["algo"] = {"name": algo, "group_size": 2, "beta": 0.1}
    if recompute:
        raw["algo"]["recompute_old_log_probs"] = True
    if algo == "ppo":
        raw["algo"].update(gamma=1.0, gae_lambda=1.0, advantage_normalization="none")
    return resolve_train_config(raw, external_inputs=True)


@pytest.mark.parametrize(
    "algo,trainer_type,train,backbone",
    [
        ("grpo", GRPOTrainer, train_grpo, None),
        ("ppo", PPOTrainer, train_ppo, "independent"),
        ("ppo", PPOTrainer, train_ppo, "shared"),
    ],
)
@pytest.mark.parametrize("recompute", [False, True], ids=["default-rollout", "actor"])
def test_old_log_probs_used_by_policy_and_targets(tmp_path, algo, trainer_type, train, backbone, recompute):
    inputs = _inputs()
    inputs["train_dataset"] = BaseDataset([{"prompt": p, "solution": "w3"} for p in ("w1", "w4 w5 w6")])
    backend = SampleBackend()
    calls, critic_calls, batches, trainers = [], [], [], []

    class Capture(trainer_type):
        def compute_loss(self, model, inputs, **kwargs):
            batches.append(inputs["experience"])
            return super().compute_loss(model, inputs, **kwargs)

    def factory(**kwargs):
        trainer = Capture(**kwargs)
        trainers.append(trainer)
        # Install after the frozen reference has been cloned to count only Actor forwards.
        inputs["model"].register_forward_pre_hook(
            lambda actor, args: calls.append((torch.is_grad_enabled(), actor.training))
        )
        if backbone == "independent":
            trainer.model.critic.register_forward_pre_hook(lambda *_: critic_calls.append(torch.is_grad_enabled()))
        return trainer

    config = _settings(tmp_path, algo, recompute)
    if backbone == "shared":
        raw = config.resolved
        raw["algo"]["critic_backbone"] = backbone
        config = resolve_train_config(raw, external_inputs=True)
    train(config, **inputs, trainer_factory=factory, generation_backend=backend)
    assert len(batches) == len(backend.generations) == 2
    assert all(cfg.return_logprobs is not recompute for _, cfg in backend.generations)
    # Only a shared backbone requires the actor for the default old-value pass.
    assert [grad for grad, _ in calls] == ([False, True] if recompute or backbone == "shared" else [True]) * 2
    if backbone == "independent":
        assert critic_calls == [False, True] * 2
    if recompute:
        assert calls == [(False, False), (True, True)] * 2
    assert any(not torch.equal(w, backend.weights[1][k]) for k, w in backend.weights[0].items())

    scorer = _model().eval()
    ratios = []
    for step, batch in enumerate(batches):
        mask = batch.rollout.response_mask.bool()
        assert mask.sum(1).tolist() == [2, 3, 2, 3]
        assert set(batch.prompts) == {"w1", "w4 w5 w6"}
        scorer.load_state_dict(backend.weights[step])
        current = _prefix_scores(scorer, inputs["tokenizer"], batch)
        expected = current if recompute else torch.zeros_like(current)
        assert not batch.rollout.old_log_probs.requires_grad
        torch.testing.assert_close(batch.rollout.old_log_probs, expected)
        ratios.append((current - expected)[mask].exp().mean())
        if algo == "ppo":
            ref = _prefix_scores(trainers[0].reference_model, inputs["tokenizer"], batch)
            # With gamma = lambda = 1, the return is terminal reward minus remaining sampled KL.
            remaining_kl = (expected - ref).flip(1).cumsum(1).flip(1)
            returns = batch.rollout.rewards[:, None] - 0.1 * remaining_kl
            torch.testing.assert_close(batch.returns, returns.masked_fill(~mask, 0))

    metrics = trainers[0].state.log_history[-1]
    assert metrics["policy/ratio_mean"] == pytest.approx(torch.stack(ratios).mean().item(), abs=1e-6)


@pytest.mark.parametrize("trainer_type", [GRPOTrainer, PPOTrainer])
def test_policy_ratio_keeps_the_pre_update_denominator(tmp_path, trainer_type):
    """An unchanged policy's ratio of 1 would also pass if the loss detached its numerator."""
    inputs = _inputs()
    actor, tokenizer = inputs["model"], inputs["tokenizer"]
    trainer = trainer_type(
        model=actor,
        processing_class=tokenizer,
        reward_fn=inputs["reward_fn"],
        train_dataset=inputs["train_dataset"],
        args=TrainingArguments(**_config(tmp_path).training_args),
        generation_backend=RecordingBackend(),
        algo_config={"group_size": 2, "recompute_old_log_probs": True, "beta": 0.0},
    )
    trainer.model_wrapped.eval()
    batch = next(trainer._collect_experience([(["w1 w2"], ["w3"])], trainer.controller.state))
    assert not trainer.model_wrapped.training
    old = _prefix_scores(actor, tokenizer, batch)
    # Simulate movement after collection while keeping the sampled tokens and old policy fixed.
    with torch.no_grad():
        actor.lm_head.weight[2, 0].add_(0.5)
    current = _prefix_scores(actor, tokenizer, batch)
    expected = (current - old).exp()[batch.rollout.response_mask.bool()].mean().item()
    assert abs(expected - 1) > 1e-4
    trainer.model_wrapped.train()
    trainer.compute_loss(trainer.model_wrapped, {"experience": batch})
    trainer.log({})
    torch.testing.assert_close(batch.rollout.old_log_probs, old)
    assert trainer.state.log_history[-1]["policy/ratio_mean"] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("algo,train", [("grpo", train_grpo), ("ppo", train_ppo)])
@pytest.mark.parametrize("invalid", [None, (0.0,)])
def test_default_rejects_missing_or_misaligned_scores(tmp_path, algo, train, invalid):
    class InvalidBackend(Backend):
        def generate(self, prompt_token_ids, config):
            outputs = super().generate(prompt_token_ids, config)
            return [replace(item, log_probs=invalid) for item in outputs]

    with pytest.raises(ValueError, match="log probabilities"):
        train(_settings(tmp_path, algo, False), **_inputs(), generation_backend=InvalidBackend())


@pytest.mark.parametrize("trainer_type", [GRPOTrainer, PPOTrainer])
@pytest.mark.parametrize("invalid", ["false", 1, None])
def test_direct_trainer_rejects_non_boolean_flag(trainer_type, invalid):
    with pytest.raises(TypeError, match="recompute_old_log_probs"):
        trainer_type(_model(), generation_backend=Backend(), algo_config={"recompute_old_log_probs": invalid})


@pytest.mark.parametrize("algo,train", [("grpo", train_grpo), ("ppo", train_ppo)])
def test_recompute_restores_training_mode_on_forward_error(tmp_path, algo, train):
    inputs = _inputs()

    def fail(actor, args):
        assert not torch.is_grad_enabled() and not actor.training
        raise RuntimeError("old policy forward failed")

    inputs["model"].register_forward_pre_hook(fail)
    with pytest.raises(RuntimeError, match="old policy forward failed"):
        train(_settings(tmp_path, algo, True), **inputs, generation_backend=Backend())
    assert inputs["model"].training


@pytest.mark.parametrize("algo,train", [("grpo", train_grpo), ("ppo", train_ppo)])
@pytest.mark.parametrize("source", [False, True], ids=["legacy-rollout", "actor"])
def test_resume_preserves_probability_source(tmp_path, algo, train, source):
    def cfg(name, enabled, resume=None):
        raw = _config(tmp_path / name, steps=2, accumulation=2, save=resume is None, resume=resume).resolved
        raw["algo"] = {"name": algo, "group_size": 2, "beta": 0.1, "recompute_old_log_probs": enabled}
        return resolve_train_config(raw, external_inputs=True)

    first = Backend()
    train(cfg("run", source), **_inputs(), generation_backend=first)
    checkpoint = tmp_path / "run" / "checkpoint-1"
    manifest = checkpoint / "kirl_resume.json"
    saved = json.loads(manifest.read_text())
    assert saved["algo_config"]["recompute_old_log_probs"] is source
    if not source:
        # Schema 2 before this option was introduced.
        del saved["algo_config"]["recompute_old_log_probs"]
        manifest.write_text(json.dumps(saved))

    resumed = Backend()
    train(cfg("resume", source, checkpoint), **_inputs(), generation_backend=resumed)
    for name, value in first.weights[-1].items():
        torch.testing.assert_close(resumed.weights[-1][name], value, rtol=0, atol=0)
    rejected = Backend()
    with pytest.raises(ValueError, match="unchanged algorithm"):
        train(cfg("changed", not source, checkpoint), **_inputs(), generation_backend=rejected)
    assert not rejected.weights
