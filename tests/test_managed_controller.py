"""Managed CPU control with real subprocesses, a tiny causal LM and synthetic rollout."""

import json
import os
from dataclasses import asdict

import pytest
import torch
from accelerate import Accelerator

from kirl.algorithms import GRPOTrainer, PPOTrainer
from kirl.config import resolve_train_config
from kirl.pipeline.train import train_grpo, train_ppo
from kirl.runtime import ControllerSnapshot, RLController, RLState, worker
from tests.test_grpo_pipeline import Backend, _capture_trainers, _config, _inputs


def config(path, algo="grpo", *, mode="managed", recompute=False, **kwargs):
    raw = _config(path, accumulation=3, **kwargs).resolved
    raw["controller_mode"] = mode
    raw["algo"] = {"name": algo, "beta": 0.1, "recompute_old_log_probs": recompute}
    if algo == "grpo":
        raw["algo"]["group_size"] = 2
    return resolve_train_config(raw, external_inputs=True)


@pytest.mark.parametrize("name,train,trainer_type", [("ppo", train_ppo, PPOTrainer), ("grpo", train_grpo, GRPOTrainer)])
@pytest.mark.parametrize("recompute", [False, True])
def test_managed_matches_local_updates(tmp_path, name, train, trainer_type, recompute, monkeypatch):
    trainers = []

    def factory(**kwargs):
        trainers.append(trainer_type(**kwargs))
        return trainers[-1]

    def run(mode):
        backend = Backend()
        backend.slots_per_worker = 3
        result = train(
            config(tmp_path / mode, name, mode=mode, recompute=recompute, steps=3),
            **_inputs(),
            generation_backend=backend,
            trainer_factory=factory,
        )
        assert [version for version, _ in backend.generations] == [1, 2, 3]
        return result

    local = run("local")

    def forbidden(*args, **kwargs):
        raise AssertionError("managed worker instantiated a local controller")

    monkeypatch.setattr(RLController, "__init__", forbidden)
    managed = run("managed")
    assert managed.rl_state == local.rl_state == RLState(3, 3, 3, 8 if name == "ppo" else 16)
    assert managed.metrics["train_loss"] == local.metrics["train_loss"]
    torch.testing.assert_close(trainers[0].model.state_dict(), trainers[1].model.state_dict(), rtol=0, atol=0)
    snapshot = trainers[1].controller
    assert isinstance(snapshot, ControllerSnapshot)
    assert snapshot.checkpoint() == managed.rl_state
    assert snapshot.pid > 0 and snapshot.pid != os.getpid()
    with pytest.raises(ProcessLookupError):
        os.kill(snapshot.pid, 0)


def test_one_command_per_accumulation_window_and_skip(tmp_path, monkeypatch):
    commands = []
    original_send = worker.send
    popen = worker.subprocess.Popen
    launches = []

    def check_driver(args, **kwargs):
        if "kirl.runtime.managed" in args:
            env = kwargs["env"]
            assert env["CUDA_VISIBLE_DEVICES"] == ""
            assert not {"RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"}.intersection(env)
            launches.append(args)
        return popen(args, **kwargs)

    def record(stream, **message):
        # The only data returned at collection is one completion count per microbatch.
        if "op" in message:
            commands.append((message["op"], message["result"]))
        original_send(stream, **message)

    skips = iter([True, False])
    monkeypatch.setattr(worker.subprocess, "Popen", check_driver)
    monkeypatch.setattr(worker, "send", record)
    monkeypatch.setattr(Accelerator, "optimizer_step_was_skipped", property(lambda _: next(skips)))
    backend = Backend()
    result = train_grpo(config(tmp_path), **_inputs(), generation_backend=backend)
    assert len(launches) == 1
    assert [op for op, _ in commands] == [
        "start",
        "prepare",
        "collect",
        "update",
        "commit",
        "prepare",
        "collect",
        "update",
        "publish",
        "commit",
        "end",
    ]
    assert [value for op, value in commands if op == "collect"] == [[2, 2, 2]] * 2
    assert result.rl_state == RLState(2, 1, 1, 12)
    assert len(backend.weights) == 2  # initial publication and one successful step


@pytest.mark.parametrize("first_mode,second_mode", [("local", "managed"), ("managed", "managed"), ("managed", "local")])
def test_resume_managed_from_completed_round(tmp_path, first_mode, second_mode):
    trainers = []

    def run(cfg):
        return train_grpo(cfg, **_inputs(), generation_backend=Backend(), trainer_factory=_capture_trainers(trainers))

    expected = run(config(tmp_path / "full", mode="local"))
    first = run(config(tmp_path / "first", mode=first_mode, steps=1, save=True))
    path = tmp_path / "first/checkpoint-1"
    assert json.loads((path / "rl_state.json").read_text()) == asdict(first.rl_state)
    result = run(config(tmp_path / "resume", mode=second_mode, resume=path))
    assert result.rl_state == expected.rl_state == RLState(2, 2, 2, 12)
    torch.testing.assert_close(trainers[0].model.state_dict(), trainers[-1].model.state_dict(), rtol=0, atol=0)


def test_failed_publish_blocks_commit_and_closes_driver(tmp_path):
    trainers = []

    class FailPublish(Backend):
        def update_weight(self, params):
            if self.version:
                raise RuntimeError("lost weight acknowledgement")
            super().update_weight(params)

    backend = FailPublish()
    with pytest.raises(RuntimeError, match="lost weight acknowledgement"):
        train_grpo(
            config(tmp_path, save=True),
            **_inputs(),
            trainer_factory=_capture_trainers(trainers),
            generation_backend=backend,
        )
    snapshot = trainers[0].controller
    assert snapshot.state == RLState()
    with pytest.raises(RuntimeError, match="publishing"):
        snapshot.checkpoint()
    assert not list(tmp_path.glob("checkpoint-*"))
    assert len(backend.generations) == 3
    with pytest.raises(ProcessLookupError):
        os.kill(snapshot.pid, 0)
