"""Run alone with two torchrun ranks. Uses CPU DDP and an in-process rollout backend.

    torchrun --master-addr=127.0.0.1 --nproc-per-node=2 -m pytest -q tests/test_managed_distributed.py

On macOS set GLOO_SOCKET_IFNAME=lo0.
"""

import json
import os
from datetime import timedelta
from pathlib import Path

import pytest
import torch.distributed as dist
from accelerate import Accelerator
from torch.nn.parallel import DistributedDataParallel
from transformers import TrainerCallback

from kirl.config import resolve_train_config
from kirl.engine.checkpoint import run_on_main
from kirl.pipeline.train_ppo import train_ppo
from kirl.runtime import RLController, RLState
from tests.test_grpo_pipeline import Backend, _capture_trainers, _config, _inputs, pipeline

pytestmark = pytest.mark.skipif(
    os.environ.get("WORLD_SIZE") != "2" or os.environ.get("LOCAL_WORLD_SIZE") != "2",
    reason="run with two local torchrun ranks",
)


@pytest.fixture(scope="module", autouse=True)
def training_group():
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.fixture
def managed_config(tmp_path):
    root = run_on_main(None, lambda: str(tmp_path))
    raw = _config(root, steps=4, accumulation=3, beta=0).resolved
    raw["training_args"]["ddp_timeout"] = 60
    return resolve_train_config({**raw, "controller_mode": "managed"}, external_inputs=True)


def test_one_cpu_controller_drives_both_training_ranks(managed_config, monkeypatch):
    def unexpected_local_loop(*args, **kwargs):
        raise AssertionError("a training rank ran the RL control loop")

    monkeypatch.setattr(RLController, "fit", unexpected_local_loop)
    monkeypatch.setattr(RLController, "fit_group", unexpected_local_loop)
    monkeypatch.setattr(RLController, "run_round", unexpected_local_loop)
    trainers, rounds = [], []

    class StopOnSecondRank(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            controller = trainers[0].controller
            rounds.append((controller.pid, controller.state))
            if state.global_step == 2 and dist.get_rank() == 1:
                control.should_log = control.should_training_stop = True

        def on_log(self, args, state, control, logs=None, **kwargs):
            if "loss" in logs and dist.get_rank() == 1:
                control.should_save = True

    backend = Backend()
    result = pipeline.train_grpo(
        managed_config,
        **_inputs(),
        generation_backend=backend,
        trainer_factory=_capture_trainers(trainers),
        callbacks=[StopOnSecondRank()],
    )
    trainer = trainers[0]
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, (os.getpid(), rounds))

    # Both ranks see the same controller PID and committed counters, even on a short final window.
    assert len(reports) == 2
    controller_pid = rounds[0][0]
    assert controller_pid > 0
    for worker_pid, history in reports:
        assert worker_pid != controller_pid
        assert history == [(controller_pid, RLState(1, 1, 1, 12)), (controller_pid, RLState(2, 2, 2, 16))]
    assert isinstance(trainer.model_wrapped, DistributedDataParallel)
    assert [v for v, _ in backend.generations] == [1, 1, 1, 2]
    assert result.policy_version == 3
    assert result.rl_state == RLState(2, 2, 2, 16)
    assert [row["step"] for row in trainer.state.log_history if "loss" in row] == [2]
    snapshot = Path(managed_config.resolved["output_dir"]) / "checkpoint-2" / "rl_state.json"
    assert RLState(**json.loads(snapshot.read_text())) == result.rl_state


def test_failed_rollout_aborts_both_ranks_before_update(managed_config):
    class FailingBackend(Backend):
        def generate(self, *args, **kwargs):
            if dist.get_rank() == 1:
                raise RuntimeError("rank 1 rollout failed")
            return super().generate(*args, **kwargs)

    backend = FailingBackend()
    with pytest.raises(RuntimeError, match="rank 1 rollout failed"):
        pipeline.train_grpo(managed_config, **_inputs(), generation_backend=backend)
    assert backend.version == 1  # Only initial publication.


def test_optimizer_skip_must_agree_before_publish(managed_config, monkeypatch):
    # Inject a divergent skip report after DDP backward, without skipping any collective.
    monkeypatch.setattr(Accelerator, "optimizer_step_was_skipped", property(lambda _: dist.get_rank() == 1))
    backend = Backend()
    with pytest.raises(RuntimeError, match="disagree on optimizer skip"):
        pipeline.train_grpo(managed_config, **_inputs(), generation_backend=backend)
    assert backend.version == 1


@pytest.mark.parametrize("backbone,recompute", [("independent", False), ("independent", True), ("shared", True)])
def test_ppo_stops_before_rollout_when_one_epoch_callback_requests_it(managed_config, backbone, recompute):
    class StopBeforeNextEpoch(TrainerCallback):
        def on_epoch_begin(self, args, state, control, **kwargs):
            if state.global_step > 0 and dist.get_rank() == 1:
                control.should_training_stop = True

    cfg = resolve_train_config(
        {
            **managed_config.resolved,
            "algo": {"name": "ppo", "recompute_old_log_probs": recompute, "critic_backbone": backbone},
        },
        external_inputs=True,
    )
    backend = Backend()
    result = train_ppo(cfg, **_inputs(), generation_backend=backend, callbacks=[StopBeforeNextEpoch()])
    assert result.rl_state == RLState(2, 2, 2, 8)
    assert [version for version, _ in backend.generations] == [1, 1, 1, 2]
    assert backend.version == 3


def test_mismatched_collective_paths_fail_before_initial_publish(managed_config):
    backend = Backend()
    if dist.get_rank() == 1:
        backend.slots_per_worker = 2
    with pytest.raises(RuntimeError, match="disagree on initial state or training layout"):
        pipeline.train_grpo(managed_config, **_inputs(), generation_backend=backend)
    assert backend.version == 0
