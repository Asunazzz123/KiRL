"""Synthetic PPO math and CPU runtime tests using a deterministic generation backend."""

import json

import pytest
import torch
from transformers import LlamaForCausalLM

from kirl.algorithms import GRPOTrainer, PPOAlgorithm, PPOExperience, PPOTrainer, _BaseTrainer
from kirl.algorithms.base import RolloutData
from kirl.algorithms.ppo import _ActorCritic
from kirl.config import resolve_train_config
from kirl.pipeline.train_ppo import train_ppo
from kirl.runtime import RLState
from tests.test_grpo_pipeline import Backend, _config, _inputs


def config(path, *, steps=2, resume=None, save=False, **overrides):
    raw = _config(path, accumulation=2, steps=steps, resume=resume, save=save).resolved
    return resolve_train_config({**raw, "algo": {"name": "ppo", **overrides}}, external_inputs=True)


@pytest.mark.parametrize("backbone", ["independent", "shared"])
def test_ppo_backbone_initialization_and_gradient_routes(backbone):
    actor = _inputs()["model"]
    model = _ActorCritic(actor, backbone)
    assert not model.value_head.weight.count_nonzero()
    assert not model.value_head.bias.count_nonzero()
    if backbone == "independent":
        assert actor.base_model is not model.critic
        torch.testing.assert_close(actor.base_model.state_dict(), model.critic.state_dict(), rtol=0, atol=0)
        actor_storage = {p.data_ptr() for p in actor.parameters()}
        assert not actor_storage.intersection(p.data_ptr() for p in model.critic.parameters())
    else:
        assert model.critic is None
        assert not any(k.startswith("critic.") for k in model.state_dict())

    # A zero head blocks the first backbone gradient even for a nonzero loss.
    with torch.no_grad():
        model.value_head.weight[0, 0] = 1
    tokens = torch.tensor([[2, 4, 8, 3]])
    logits, values = model(tokens, torch.ones_like(tokens), 2)
    assert values.shape == logits.shape[:2] == (1, 2)
    logits.sum().backward(retain_graph=True)
    assert all(p.grad is None for p in model.value_head.parameters())
    if model.critic is not None:
        assert all(p.grad is None for p in model.critic.parameters())
    model.zero_grad(set_to_none=True)
    values.sum().backward()
    assert model.value_head.weight.grad.count_nonzero()
    if model.critic is not None:
        assert all(p.grad is None for p in actor.parameters())
        assert any(p.grad is not None and p.grad.count_nonzero() for p in model.critic.parameters())
    else:
        assert any(p.grad is not None and p.grad.count_nonzero() for p in actor.base_model.parameters())


def test_ppo_default_separates_clip_norms_and_optimizer_state(tmp_path):
    trainers = []

    def build(**kw):
        trainers.append(PPOTrainer(**kw))
        return trainers[0]

    train_ppo(config(tmp_path), **_inputs(), generation_backend=Backend(), trainer_factory=build)
    trainer = trainers[0]
    model = trainer.model
    assert trainer.algo_config["critic_backbone"] == "independent"
    actor = set(model.actor.parameters())
    critic = set(model.critic.parameters()) | set(model.value_head.parameters())
    assert set(trainer.optimizer.state) == actor | critic
    assert all(set(g["params"]) <= actor or set(g["params"]) <= critic for g in trainer.optimizer.param_groups)
    assert any(
        not torch.equal(a, c)
        for a, c in zip(model.actor.base_model.parameters(), model.critic.parameters(), strict=True)
    )
    trainer.optimizer.zero_grad(set_to_none=True)
    a = next(model.actor.parameters())
    a.grad = torch.ones_like(a)
    model.value_head.bias.grad = torch.full_like(model.value_head.bias, 0.25)
    trainer._clip_grad_norm(1.0)
    assert a.grad.norm().item() == pytest.approx(1, abs=1e-5)
    assert model.value_head.bias.grad.item() == 0.25


def test_gae_terminal_rewards_and_padding():
    algo = PPOAlgorithm({"gamma": 0.5, "gae_lambda": 0.5})
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]])
    values = torch.tensor([[1.0, 2.0, 3.0], [4.0, 55.0, 66.0]], requires_grad=True)
    rewards = torch.tensor([[0.0, 0.0, 7.0], [9.0, 12.0, 88.0]])
    adv, returns = algo.compute_gae(rewards, values, mask)
    # Deltas are [0, -0.5, 4], discounted by gamma * lambda = 0.25.
    torch.testing.assert_close(adv, torch.tensor([[0.125, 0.5, 4.0], [5.0, 0.0, 0.0]]))
    torch.testing.assert_close(returns, torch.tensor([[1.125, 2.5, 7.0], [9.0, 0.0, 0.0]]))
    assert not adv.requires_grad and not returns.requires_grad


def test_terminal_placement_and_reference_penalty():
    algo = PPOAlgorithm({"gamma": 1.0, "gae_lambda": 1.0, "beta": 0.5})
    z = torch.zeros(2, 3)
    rollout = RolloutData(torch.tensor([2.0, 3.0]), z, torch.tensor([[1, 1, 0], [1, 0, 0]]), z, z)
    adv, _ = algo.targets(rollout, ref_log_probs=z - 1)
    torch.testing.assert_close(adv, torch.tensor([[1.0, 1.5, 0.0], [2.5, 0.0, 0.0]]))


def test_combined_loss_clips_both_heads_and_masks_entropy():
    algo = PPOAlgorithm({"entropy_coef": 0.1, "value_loss_coef": 0.5})
    mask = torch.tensor([[1, 0]])
    z = torch.zeros_like(mask, dtype=torch.float32)
    rollout = RolloutData(torch.tensor([1.0]), z, mask, z, z)
    batch = PPOExperience(["p"], rollout, mask, z + 1, z + 1, 0, 0)
    log_probs = torch.tensor([[2.0, 1.0]]).log().requires_grad_()
    values = torch.tensor([[1.0, 2.0]], requires_grad=True)
    entropy = torch.tensor([[0.5, 1.0]], requires_grad=True)
    loss, stats = algo.compute_loss(log_probs, values, batch, entropy)
    assert loss.item() == pytest.approx(-1.2 + 0.5 * 0.5 * 0.8**2 - 0.05)
    assert stats["policy/clip_fraction"] == stats["value/clip_fraction"] == 1
    loss.backward()
    assert not values.grad.any() and not log_probs.grad.any()
    torch.testing.assert_close(entropy.grad, torch.tensor([[-0.1, 0.0]]))


@pytest.mark.parametrize("mode", ["batch", "none", "global"])
def test_ppo_runtime(tmp_path, mode):
    assert PPOTrainer.__bases__ == GRPOTrainer.__bases__ == (_BaseTrainer,)
    trainers = []

    def build(**kw):
        trainers.append(PPOTrainer(**kw))
        return trainers[0]

    backend = Backend()
    backend.slots_per_worker = 2
    inputs = _inputs()
    cfg = config(tmp_path, beta=0.05, advantage_normalization=mode)
    assert cfg.generation.num_return_sequences == 1
    result = train_ppo(
        cfg, **inputs, generation_backend=backend, trainer_factory=build, eval_dataset=inputs["train_dataset"]
    )
    trainer = trainers[0]
    assert result.rl_state == RLState(2, 2, 2, 4)
    assert len(backend.generations) == 2
    assert len(backend.weights) == 3
    assert trainer.model.value_head.weight.count_nonzero()
    assert any(not torch.equal(p, backend.weights[-1][n]) for n, p in backend.weights[0].items())
    assert set(backend.weights[-1]) == set(dict(inputs["model"].named_parameters()))
    assert all(torch.equal(p, backend.weights[0][n]) for n, p in trainer.reference_model.named_parameters())
    assert all(key in trainer.state.log_history[-1] for key in ("policy/entropy", "value/loss", "ppo/loss"))
    assert "eval_loss" in trainer.evaluate()
    assert trainer.controller.state == result.rl_state


@pytest.mark.parametrize("backbone", ["independent", "shared"])
def test_ppo_resume_and_actor_export(tmp_path, backbone):
    trainers = []

    def build(**kw):
        trainers.append(PPOTrainer(**kw))
        return trainers[-1]

    full = train_ppo(
        config(tmp_path / "full", save=True, group_size=2, critic_backbone=backbone),
        **_inputs(),
        trainer_factory=build,
        generation_backend=Backend(),
        export_dir=tmp_path / "actor",
    )
    checkpoint = tmp_path / "full/checkpoint-1"
    manifest = checkpoint / "kirl_resume.json"
    saved = json.loads(manifest.read_text())
    assert saved["algo_config"]["critic_backbone"] == backbone
    if backbone == "shared":
        # The previous schema-2 layout had no explicit mode and always shared.
        del saved["algo_config"]["critic_backbone"]
        manifest.write_text(json.dumps(saved))
    wrong = "independent" if backbone == "shared" else "shared"
    with pytest.raises(ValueError, match=f"critic_backbone={backbone}"):
        train_ppo(
            config(tmp_path / "wrong", resume=checkpoint, group_size=2, critic_backbone=wrong),
            **_inputs(),
            generation_backend=Backend(),
        )
    resumed = train_ppo(
        config(tmp_path / "resume", resume=checkpoint, group_size=2, critic_backbone=backbone),
        **_inputs(),
        trainer_factory=build,
        generation_backend=Backend(),
    )
    assert resumed.rl_state == full.rl_state == RLState(2, 2, 2, 8)
    torch.testing.assert_close(trainers[0].model.state_dict(), trainers[1].model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(trainers[0].optimizer.state_dict(), trainers[1].optimizer.state_dict(), rtol=0, atol=0)
    actor = LlamaForCausalLM.from_pretrained(full.export_dir)
    torch.testing.assert_close(actor.state_dict(), trainers[0].model.actor.state_dict(), rtol=0, atol=0)


def test_ppo_task_stage(tmp_path, monkeypatch):
    from kirl.pipeline import train_ppo as entry
    from kirl.pipeline.train import run_task
    from tests.test_fsdp_reference import _model, _tokenizer

    backend = Backend()
    monkeypatch.setattr(entry, "_make_backend", lambda *args: backend)
    _model().save_pretrained(tmp_path / "initial")
    _tokenizer().save_pretrained(tmp_path / "initial")
    (tmp_path / "samples.jsonl").write_text('{"question":"w1","answer":"w2 #### 3"}\n' * 4)
    task = {
        "task": "tiny",
        "stages": {
            "ppo": {
                "config": {
                    "dataset": {"train_path": "samples.jsonl"},
                    "engine": {"name": "ddp", "model_id": "./initial", "compute_dtype": "float32"},
                    "training_args": {"use_cpu": True, "report_to": "none", "dataloader_pin_memory": False},
                    "num_steps": 1,
                    "batch_size": 1,
                    "gradient_accumulation_steps": 2,
                    "generation": {"max_new_tokens": 4},
                    "rollout": {"gpu_memory_utilization": 0.25},
                }
            }
        },
    }
    run = run_task(task, base_dir=tmp_path)
    stage = json.loads((run / "manifest.json").read_text())["stages"]["ppo"]
    assert stage["status"] == "completed" and stage["global_step"] == 1
    assert backend.closed == 1 and len(backend.weights) == 2


def test_ppo_same_policy_action_alignment(tmp_path):
    """Compare training positions to independent autoregressive prefix forwards."""
    from dataclasses import replace

    inputs = _inputs()
    actor = inputs["model"]
    trainers = []

    def build(**kwargs):
        trainer = PPOTrainer(**kwargs)
        trainers.append(trainer)
        with torch.no_grad():
            trainer.model.value_head.weight[0, 0] = 1
        return trainer

    class OnPolicy(Backend):
        @torch.no_grad()
        def generate(self, prompt_token_ids, config):
            completions = super().generate(prompt_token_ids, config)
            self.expected_values = []
            outputs = []
            for item in completions:
                prefix = list(prompt_token_ids[item.prompt_index])
                log_probs = []
                for token in item.completion_token_ids:
                    out = actor(torch.tensor([prefix]), output_hidden_states=True)
                    self.expected_values.append(out.hidden_states[-1][0, -1, 0])
                    log_probs.append(out.logits[0, -1].log_softmax(-1)[token].item())
                    prefix.append(token)
                outputs.append(replace(item, log_probs=tuple(log_probs)))
            return outputs

    backend = OnPolicy()
    recorded = []

    def capture(**kwargs):
        trainer = build(**kwargs)
        original = trainer.compute_loss

        def check(model, inputs, **options):
            rollout = inputs["experience"].rollout
            recorded.append(rollout.values[rollout.response_mask.bool()])
            return original(model, inputs, **options)

        trainer.compute_loss = check
        return trainer

    train_ppo(config(tmp_path, steps=1, group_size=2), **inputs, trainer_factory=capture, generation_backend=backend)
    assert trainers[0].state.log_history[-1]["policy/ratio_mean"] == pytest.approx(1, abs=1e-6)
    for values in recorded:
        torch.testing.assert_close(values, torch.stack(backend.expected_values), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "invalid",
    [
        {"gamma": 1.1},
        {"gae_lambda": -1},
        {"value_clip_ratio": -0.1},
        {"clip_ratio": 1},
        {"advantage_normalization": "group"},
        {"group_size": 0},
        {"critic_backbone": "unknown"},
    ],
)
def test_invalid_ppo_config(tmp_path, invalid):
    with pytest.raises(ValueError):
        config(tmp_path, **invalid)
    with pytest.raises(ValueError):
        PPOTrainer._validate_config(algo_config=invalid)
