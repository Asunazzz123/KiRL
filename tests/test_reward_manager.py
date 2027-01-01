"""Scoring contracts and native GRPO integration."""

import json
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Event, Thread

import pytest

from kirl.config import resolve_train_config
from kirl.reward import RewardInput, RewardManager, RewardTerm, register_reward, resolve_reward
from tests.test_grpo_pipeline import Backend, _capture_trainers, _config, _inputs, pipeline
from tests.test_train_config import _config as config_dict


def samples():
    return [
        RewardInput("Q", "#### 1", "1", 0, 0, (1, 2)),
        RewardInput("Q", "#### 2", "3", 1, 0, (1, 2, 3)),
        RewardInput("Q", "wrong", "1", 0, 1, (1, 2, 3, 4)),
        RewardInput("Q", "#### 3", "3", 1, 1, (1,)),
    ]


def test_default_mean_missing_scores_and_metrics():
    manager = RewardManager.from_functions([lambda c, s: [1, 0, None, None], lambda c, s: [0, None, 1, None]])
    output = manager.score(samples())
    assert output.scores == [0.5, 0.0, 1.0, 0.0]
    assert len(output.components) == 2
    assert ("reward/<lambda>/coverage", 0.5, 4) in list(output.metrics())
    assert ("reward/<lambda>/mean", 0.5, 2) in list(output.metrics())


def test_config_aggregation_and_token_lengths():
    reward = {
        "aggregation": "weighted_sum",
        "format_weight": 0.25,
        "functions": [
            {"name": "gsm8k_reward"},
            {"name": "format_reward", "weight": "${reward.format_weight}"},
            {"name": "length_reward", "weight": 0.5, "kwargs": {"budget": 2, "decay": 2}},
        ],
    }
    config = resolve_train_config(config_dict(reward=reward), external_inputs=True)
    scores = RewardManager.from_config(config.resolved["reward"]).score(samples())
    assert scores.components["length_reward"] == [0, -0.5, -1, 0]
    assert scores.components["gsm8k_reward"] == [1, 0, 0, 1]
    assert scores.scores == [1.25, 0.0, -0.5, 1.25]


def test_group_dispatch_preserves_order_and_separates_identical_prompts():
    def scorer(group):
        assert [s.sample_id for s in group] == [0, 1]
        return [int(s.solution) + s.sample_id for s in group]

    register_reward("test_group", scorer, mode="group")
    manager = RewardManager([resolve_reward("test_group")])
    assert manager.score(samples()).scores == [1, 3, 2, 4]
    with pytest.raises(ValueError, match="duplicate"):
        register_reward("test_group", scorer)


@pytest.mark.parametrize("scores", [[1], [1, 2, 3, 4, 5], [None, 0, float("nan"), 0], [1, 0, "1", 0]])
def test_reject_bad_scores(scores):
    with pytest.raises(ValueError, match="bad"):
        RewardManager([RewardTerm("bad", lambda c, s: scores)]).score(samples())


@pytest.mark.parametrize(
    "reward",
    [
        {"functions": [{"name": "missing_reward"}]},
        {"functions": [{"name": "gsm8k_reward", "weight": 0.2}]},
        {"functions": [{"name": "gsm8k_reward"}] * 2},
        {"functions": [{"name": "math_reward"}], "workers": 1},
        {"functions": [{"name": "length_reward"}]},
        {"workers": -1},
        {"aggregation": "unknown"},
    ],
)
def test_invalid_config_before_training(reward):
    with pytest.raises((ValueError, TypeError)):
        resolve_train_config(config_dict(reward=reward), external_inputs=True)


def test_http_batch():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"scores":[0.25,0.5,null,1]}')

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/score"
        manager = RewardManager([resolve_reward("external_model", kwargs={"url": url, "timeout": 3})])
        assert manager.score(samples()).scores == [0.25, 0.5, 0.0, 1.0]
        thread.join(timeout=3)
    assert received == [{"completions": [s.completion for s in samples()], "solutions": ["1", "3", "1", "3"]}]


def test_overlapping_reward_and_rollout_preserve_order(tmp_path):
    started, release = Event(), Event()
    results = []

    class OverlapBackend(Backend):
        def generate(self, *args, **kwargs):
            if self.generations:
                assert started.wait(5)
            return super().generate(*args, **kwargs)

    def score_group(group):
        if group[0].group_id == 0:
            started.set()
            assert release.wait(5)
            return [1, 0]
        release.set()
        return [0, 1]

    class Trainer(pipeline.GRPOTrainer):
        def compute_loss(self, model, inputs, **kwargs):
            experience = inputs["experience"]
            results.append((experience.rollout.reward_output.components["judge"], experience.advantages.tolist()))
            return super().compute_loss(model, inputs, **kwargs)

    inputs = _inputs()
    inputs["reward_fn"] = RewardManager([RewardTerm("judge", score_group, mode="group")], workers=2)
    pipeline.train_grpo(
        _config(tmp_path, steps=1, accumulation=2),
        **inputs,
        generation_backend=OverlapBackend(),
        trainer_factory=Trainer,
    )
    assert results == [([1, 0], [1, -1]), ([0, 1], [-1, 1])]


def test_pipeline_config_scoring_metrics_and_resume_guard(tmp_path):
    cfg = _config(tmp_path, steps=1, accumulation=2, save=True)
    reward = {
        "aggregation": "weighted_sum",
        "functions": [
            {"name": "length_reward", "weight": 0.5, "kwargs": {"budget": 2, "decay": 1}},
            {"name": "format_reward", "weight": 0.1},
        ],
    }
    cfg = resolve_train_config({**cfg.resolved, "reward": reward}, external_inputs=True)
    inputs = _inputs()
    del inputs["reward_fn"]
    trainers = []
    backend = Backend()
    backend.slots_per_worker = 2
    pipeline.train_grpo(cfg, **inputs, generation_backend=backend, trainer_factory=_capture_trainers(trainers))
    logs = trainers[0].state.log_history[-1]
    assert logs["reward/length_reward/mean"] == -0.5
    assert logs["reward/length_reward/coverage"] == 1
    assert logs["reward/mean"] == -0.25
    assert len(backend.generations) == 1
    resumed = replace(cfg, resolved={**cfg.resolved, "resume_from_checkpoint": str(tmp_path / "checkpoint-1")})
    resumed.resolved["reward"]["functions"][0]["weight"] = 1.0
    with pytest.raises(ValueError, match="unchanged"):
        pipeline.train_grpo(resumed, **inputs, generation_backend=Backend())


def test_duplicate_sample_identity_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        RewardManager([resolve_reward("gsm8k_reward")]).score([samples()[0]] * 2)


def test_background_failure_aborts_before_update(tmp_path):
    def broken(completions, solution):
        raise RuntimeError("judge unavailable")

    backend = Backend()
    inputs = _inputs()
    inputs["reward_fn"] = RewardManager.from_functions(broken, workers=1)
    with pytest.raises(RuntimeError, match="judge unavailable"):
        pipeline.train_grpo(_config(tmp_path, steps=1), **inputs, generation_backend=backend)
    assert len(backend.weights) == 1  # Only the initial policy was published.
