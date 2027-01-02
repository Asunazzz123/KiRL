"""CPU checks for the experimental gradient rules, independent from the GPU report."""

from types import SimpleNamespace

import pytest
import torch

from benchmark.ppo_critic.run import ReplayPrefix, training_ids
from benchmark.ppo_critic.variants import experiment_trainer, project
from kirl.algorithms import PPOTrainer
from kirl.engine.inference.base import GenerationConfig
from kirl.pipeline.train import train_ppo
from kirl.rollout.runtime import RolloutRuntime
from tests.test_fsdp_reference import _tokenizer
from tests.test_grpo_pipeline import Backend, _inputs
from tests.test_ppo import config


@pytest.mark.parametrize("sign", [1, -1, 0])
def test_one_projection_across_shards_of_both_signs(sign):
    # Per-tensor projection would zero out every coordinate in this example.
    a = torch.tensor([1.0, 2.0, 3.0]) * sign
    v = torch.tensor([2.0, 1.0, 3.0])
    saved = v.clone()
    result = project(list(zip(a.split(1), v.split(1), strict=True)), 0.5)
    expected = saved - (a.dot(saved) / a.dot(a)) * a if sign else saved
    torch.testing.assert_close(v, a + 0.5 * expected)
    torch.testing.assert_close((v - a).dot(a), torch.zeros(()))
    if sign:
        assert result["grad_cos"] * sign > 0
        assert abs(result["projected_cos"]) < 1e-5
    else:
        assert result["projected_cos"] is None


@pytest.mark.parametrize("sign", [1, -1, 0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reverse_projects_actor_against_global_unweighted_critic(sign, dtype):
    a = torch.tensor([3.0, 1.0, 4.0], dtype=dtype)
    v = torch.tensor([1.0, 2.0, -1.0], dtype=dtype) * sign
    before = a.float().clone()
    base = v.float().clone()
    result = project(list(zip(a.split(1), v.split(1), strict=True)), 0.5, reverse=True)
    c = before.dot(base) / base.dot(base) if sign else 0.0
    expected = before - c * base + 0.5 * base
    torch.testing.assert_close(v, expected.to(dtype))
    torch.testing.assert_close(a.float(), before)
    if sign:
        assert result["grad_cos"] * sign > 0
        assert result["coefficient"] == pytest.approx(c.item())
        assert abs(result["projected_cos"]) < 1e-5
        residual = (v.float() - 0.5 * base).dot(base) / base.dot(base)
        assert result["rounded_relative_dot"] == pytest.approx(residual.item(), abs=1e-7)
    else:
        assert result["projected_cos"] is None
        assert result["coefficient"] == 0.0


def test_independent_critic_has_private_parameters_and_optimizer(tmp_path):
    trainers = []
    backend = Backend()

    def build(**kwargs):
        trainer = experiment_trainer(PPOTrainer, "independent", kwargs)
        trainer.tracker = SimpleNamespace(grad={})
        trainers.append(trainer)
        return trainer

    result = train_ppo(
        config(tmp_path, critic_backbone="shared"), **_inputs(), generation_backend=backend, trainer_factory=build
    )
    t = trainers[0]
    actor = set(t.model.actor.parameters())
    critic = set(t.model.critic.parameters()) | set(t.model.value_head.parameters())
    assert not actor.intersection(critic)
    assert set(t.optimizer.state) == actor
    assert set(t.critic_optimizer.state) == critic
    assert set(backend.weights[-1]) == set(dict(t.model.actor.named_parameters()))
    assert result.global_step == 2


def test_continuation_never_trains_on_the_frozen_panel():
    assert training_ids(10) == list(range(40))
    assert training_ids(30) == list(range(40)) + list(range(56, 136))


def test_replay_restores_per_prompt_token_order_then_calls_backend():
    prompts = ["w1", "w2"]
    cfg = GenerationConfig(num_return_sequences=2, max_new_tokens=4)
    backend = Backend()
    backend.update_weight([])
    state = SimpleNamespace(round_id=0)
    tracker = SimpleNamespace(
        trainer=SimpleNamespace(controller=SimpleNamespace(state=state)),
        ids={"w1": 0, "w2": 1},
        replay=[{}, {"train": {"ids": [0, 1], "lengths": [2, 1, 1, 3], "actions": [2, 3, 4, 5, 6, 7, 8]}}],
    )
    runtime = ReplayPrefix(RolloutRuntime(backend, cfg, _tokenizer()), tracker)
    out = runtime.generate(prompts, None, 0)
    assert [(r.prompt_index, r.completion_token_ids) for r in out] == [
        (0, (2, 3)),
        (0, (4,)),
        (1, (5,)),
        (1, (6, 7, 8)),
    ]
    assert not backend.generations
    with pytest.raises(AssertionError):
        runtime.generate(prompts[::-1], None, 0)
    state.round_id = 1
    assert len(runtime.generate(prompts, None, 0)) == 4
    assert len(backend.generations) == 1
