"""Stage 6: Exercise the public path with a real tiny Trainer and no vLLM/GPU."""

import json
from dataclasses import replace

import pytest
import torch

from kirl.algorithms.grpo import GRPOTrainer
from kirl.config import resolve_train_config
from kirl.datasets import BaseDataset
from kirl.pipeline import train_grpo as pipeline
from kirl.profiler import NullProbe
from kirl.runtime import RLState
from tests.test_fsdp_reference import RecordingBackend, _length_reward, _model, _tokenizer


class Backend(RecordingBackend):
    def __init__(self):
        super().__init__()
        self.version = 0
        self.weights = []
        self.generations = []
        self.closed = 0

    def update_weight(self, params):
        self.weights.append({name: value.detach().clone() for name, value in params})
        self.version += 1

    def generate(self, prompt_token_ids, config):
        # A worker must see caller/restored policy weights before its first request.
        assert self.weights, "rollout preceded the initial weight publication"
        self.generations.append((self.version, config))
        return super().generate(prompt_token_ids, config)

    def close(self):
        self.closed += 1


class OwnedProbe(NullProbe):
    def __init__(self, *, fail_close=False):
        super().__init__()
        self.closed = 0
        self.fail_close = fail_close

    def close(self):
        self.closed += 1
        if self.fail_close:
            raise RuntimeError("probe cleanup failed")


def _config(output, *, steps=2, accumulation=1, resume=None, save=False, beta=0.1,
            optimizer_name="adamw"):
    return resolve_train_config({
        "engine": {"name": "ddp", "model_id": "caller-owned-tiny-model", "compute_dtype": "float32",
                   "learning_rate": 1e-2, "lr_scheduler": "constant", "warmup_steps": 0,
                   "optimizer": optimizer_name},
        "dataset": {"name": "custom-tiny-task"},
        "reward": {"type": "custom-length"},
        "rollout": {"gpu_memory_utilization": 0.25},
        "algo": {"group_size": 2, "beta": beta},
        "generation": {"max_new_tokens": 4, "top_k": 12, "stop": ["DONE"],
                       "stop_token_ids": [7], "ignore_eos": True},
        "seed": 42, "deterministic": False, "num_steps": steps,
        "batch_size": 1, "gradient_accumulation_steps": accumulation,
        "save_interval": 1, "output_dir": str(output),
        "resume_from_checkpoint": str(resume) if resume is not None else None,
        "training_args": {"use_cpu": True, "report_to": "none", "disable_tqdm": True,
                          "save_strategy": "steps" if save else "no", "logging_strategy": "no",
                          "dataloader_pin_memory": False},
    }, external_inputs=True)


def _inputs(model=None):
    return dict(model=_model() if model is None else model, tokenizer=_tokenizer(),
                train_dataset=BaseDataset([{"prompt": "w1 w2", "solution": "w3"}] * 8),
                reward_fn=_length_reward)


def _capture_trainers(storage):
    def build(**kwargs):
        trainer = GRPOTrainer(**kwargs)
        storage.append(trainer)
        return trainer
    return build


@pytest.mark.parametrize("accumulation", [1, 2])
def test_real_training_initial_publish_accumulation_and_borrowed_resources(tmp_path, accumulation):
    model, backend, probe = _model(), Backend(), OwnedProbe()
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    trainers = []
    result = pipeline.train_grpo(
        _config(tmp_path, accumulation=accumulation), **_inputs(model),
        generation_backend=backend, probe=probe, trainer_factory=_capture_trainers(trainers),
    )
    assert result.global_step == 2
    assert result.rl_state == RLState(2, 2, 2, 4 * accumulation)
    assert result.policy_version == 3  # Initial publication plus two optimizer updates.
    assert len(backend.weights) == 3
    assert len(backend.generations) == 2 * accumulation
    assert [version for version, _ in backend.generations] == [1] * accumulation + [2] * accumulation
    assert backend.closed == probe.closed == 0
    assert result.export_dir is None
    assert "train_loss" in result.metrics
    assert torch.isfinite(torch.tensor(result.metrics["train_loss"]))
    for name, initial in backend.weights[0].items():
        torch.testing.assert_close(initial, before[name], rtol=0, atol=0)
    assert any(not torch.equal(before[name], value) for name, value in backend.weights[-1].items())
    for name, frozen in trainers[0].reference_model.named_parameters():
        assert not frozen.requires_grad
        torch.testing.assert_close(frozen, before[name], rtol=0, atol=0)
    generation = backend.generations[0][1]
    assert generation.top_k == 12
    assert generation.stop == ("DONE",)
    assert generation.stop_token_ids == (7,)
    assert generation.seed == 42
    assert generation.ignore_eos is True
    assert (tmp_path / "runtime_versions.json").is_file()


def test_owned_resources_close_on_success(tmp_path, monkeypatch):
    backend, probe = Backend(), OwnedProbe()
    monkeypatch.setattr(pipeline, "create_probe", lambda *a, **kw: probe)
    monkeypatch.setattr(pipeline, "_make_backend", lambda *a, **kw: backend)
    pipeline.train_grpo(_config(tmp_path, steps=1), **_inputs())
    assert backend.closed == probe.closed == 1


def test_factory_failure_closes_every_owned_resource_preserving_error(tmp_path, monkeypatch):
    backend, probe = Backend(), OwnedProbe(fail_close=True)
    monkeypatch.setattr(pipeline, "create_probe", lambda *a, **kw: probe)
    monkeypatch.setattr(pipeline, "_make_backend", lambda *a, **kw: backend)

    def broken_factory(**kwargs):
        raise ValueError("trainer construction failed")

    with pytest.warns(RuntimeWarning, match="probe cleanup failed"):
        with pytest.raises(ValueError, match="trainer construction failed"):
            pipeline.train_grpo(_config(tmp_path), **_inputs(), trainer_factory=broken_factory)
    assert backend.closed == probe.closed == 1


def test_backend_startup_failure_still_closes_created_probe(tmp_path, monkeypatch):
    probe = OwnedProbe()
    monkeypatch.setattr(pipeline, "create_probe", lambda *a, **kw: probe)

    def broken_backend(*args, **kwargs):
        raise RuntimeError("worker startup failed")

    monkeypatch.setattr(pipeline, "_make_backend", broken_backend)
    with pytest.raises(RuntimeError, match="worker startup failed"):
        pipeline.train_grpo(_config(tmp_path), **_inputs())
    assert probe.closed == 1


def test_training_failure_leaves_borrowed_resources_open(tmp_path):
    class BrokenBackend(Backend):
        def generate(self, *args, **kwargs):
            raise RuntimeError("rollout failed")

    backend, probe = BrokenBackend(), OwnedProbe()
    with pytest.raises(RuntimeError, match="rollout failed"):
        pipeline.train_grpo(_config(tmp_path), **_inputs(), generation_backend=backend, probe=probe)
    assert backend.closed == probe.closed == 0


def test_save_resume_matches_uninterrupted_training_and_rejects_new_reference(tmp_path):
    # Stage 6: Actual optimizer/scheduler/RNG checkpoints, not a mocked resume call.
    full_model = _model()
    full_trainers = []
    pipeline.train_grpo(_config(tmp_path / "full", accumulation=2), **_inputs(full_model),
                        generation_backend=Backend(), probe=NullProbe(),
                        trainer_factory=_capture_trainers(full_trainers))

    first_model, first_backend = _model(), Backend()
    pipeline.train_grpo(_config(tmp_path / "split", steps=1, accumulation=2, save=True),
                        **_inputs(first_model), generation_backend=first_backend, probe=NullProbe())
    checkpoint = tmp_path / "split" / "checkpoint-1"
    manifest = json.loads((checkpoint / "kirl_resume.json").read_text(encoding="utf-8"))
    assert manifest["reference_sha256"]

    resumed_model, resumed_backend, resumed_trainers = _model(), Backend(), []
    resumed = pipeline.train_grpo(
        _config(tmp_path / "resumed", accumulation=2, resume=checkpoint), **_inputs(resumed_model),
        generation_backend=resumed_backend, probe=NullProbe(),
        trainer_factory=_capture_trainers(resumed_trainers),
    )
    assert resumed.rl_state == full_trainers[0].controller.state == RLState(2, 2, 2, 8)
    assert resumed.global_step == 2
    assert resumed.policy_version == 2  # New worker starts with restored policy, then one update.
    for name, restored in resumed_backend.weights[0].items():
        torch.testing.assert_close(restored, first_backend.weights[-1][name], rtol=0, atol=0)
    for name, final in resumed_model.named_parameters():
        torch.testing.assert_close(final, dict(full_model.named_parameters())[name], rtol=1e-6, atol=1e-7)
    assert resumed_trainers[0].lr_scheduler.state_dict() == full_trainers[0].lr_scheduler.state_dict()
    full_optimizer, resumed_optimizer = full_trainers[0].optimizer.state_dict(), resumed_trainers[0].optimizer.state_dict()
    for param_id, full_state in full_optimizer["state"].items():
        for name, value in full_state.items():
            torch.testing.assert_close(resumed_optimizer["state"][param_id][name], value)

    changed_reference = _model()
    with torch.no_grad():
        next(changed_reference.parameters()).add_(0.25)
    untouched_backend = Backend()
    with pytest.raises(ValueError, match="original reference"):
        pipeline.train_grpo(_config(tmp_path / "bad", resume=checkpoint), **_inputs(changed_reference),
                            generation_backend=untouched_backend, probe=NullProbe())
    assert untouched_backend.weights == []
    with pytest.raises(ValueError, match="unchanged"):
        pipeline.train_grpo(_config(tmp_path / "wrong-optimizer", resume=checkpoint, optimizer_name="sgd"),
                            **_inputs(), generation_backend=untouched_backend, probe=NullProbe())
    assert untouched_backend.weights == []


def test_hf_export_cannot_be_used_as_resume_checkpoint(tmp_path):
    export = tmp_path / "hf-export"
    _model().save_pretrained(export)
    backend = Backend()
    with pytest.raises(ValueError, match="not an HF export"):
        pipeline.train_grpo(_config(tmp_path / "output", resume=export), **_inputs(),
                            generation_backend=backend, probe=NullProbe())
    assert backend.weights == []


def test_public_entry_exports_a_reloadable_model_and_tokenizer(tmp_path):
    from transformers import AutoTokenizer, LlamaForCausalLM

    model = _model()
    destination = tmp_path / "export"
    result = pipeline.train_grpo(
        _config(tmp_path / "run", steps=1), **_inputs(model),
        generation_backend=Backend(), probe=NullProbe(), export_dir=destination,
        export_metadata={"task": "custom-length"},
    )
    assert result.export_dir == destination.resolve()
    loaded = LlamaForCausalLM.from_pretrained(destination)
    for name, value in loaded.named_parameters():
        torch.testing.assert_close(value, dict(model.named_parameters())[name], rtol=0, atol=0)
    tokenizer = AutoTokenizer.from_pretrained(destination)
    assert tokenizer.encode("w1 w2") == _tokenizer().encode("w1 w2")


@pytest.mark.parametrize("options", [
    {"eval_strategy": "steps"},
    {"evaluation_strategy": "steps"},
    {"eval_on_start": True},
    {"load_best_model_at_end": True},
    {"save_strategy": "best"},
    {"save_only_model": True},
])
def test_experiment_only_modes_rejected_before_creating_resources(tmp_path, monkeypatch, options):
    config = _config(tmp_path)
    config = replace(config, training_args={**config.training_args, **options})

    def unexpected(*args, **kwargs):
        raise AssertionError("Unsupported modes must fail before resource creation")

    monkeypatch.setattr(pipeline, "create_probe", unexpected)
    monkeypatch.setattr(pipeline, "_make_backend", unexpected)
    with pytest.raises((ValueError, NotImplementedError)):
        pipeline.train_grpo(config, **_inputs())


def test_default_ipc_rejects_fsdp_parameter_offload_before_resources(tmp_path, monkeypatch):
    config = resolve_train_config({
        "engine": {"name": "fsdp", "model_id": "tiny", "sharding_strategy": "FULL_SHARD",
                   "compute_dtype": "float32", "cpu_offload": True},
        "rollout": {"gpu_memory_utilization": 0.25}, "output_dir": str(tmp_path),
        "training_args": {"use_cpu": True, "report_to": "none"},
    }, external_inputs=True)

    def unexpected(*args, **kwargs):
        raise AssertionError("Unsupported offload must fail before resource creation")

    monkeypatch.setattr(pipeline, "create_probe", unexpected)
    monkeypatch.setattr(pipeline, "_make_backend", unexpected)
    with pytest.raises((ValueError, NotImplementedError), match="offload"):
        pipeline.train_grpo(config, **_inputs())


def test_short_round_and_evaluation_do_not_mix(tmp_path):
    inputs = _inputs()
    inputs["train_dataset"] = BaseDataset([{"prompt": "w1", "solution": "w3"}] * 3)
    trainers = []
    backend = Backend()
    backend.slots_per_worker = 2
    result = pipeline.train_grpo(
        _config(tmp_path, accumulation=2), **inputs, eval_dataset=inputs["train_dataset"],
        generation_backend=backend, trainer_factory=_capture_trainers(trainers),
    )
    assert result.rl_state == RLState(2, 2, 2, 6)
    assert len(backend.generations) == 2
    trainer = trainers[0]
    assert "eval_loss" in trainer.evaluate()
    assert trainer.controller.checkpoint() == result.rl_state
    assert backend.version == 3


def test_reported_skip_preserves_logical_policy_across_resume(tmp_path, monkeypatch):
    from accelerate import Accelerator

    backend = Backend()
    with monkeypatch.context() as patch:
        # Simulate only the skip signal at the Trainer/Accelerate boundary.
        patch.setattr(Accelerator, "optimizer_step_was_skipped", property(lambda self: True))
        first = pipeline.train_grpo(_config(tmp_path, steps=1, save=True), **_inputs(),
                                    generation_backend=backend)
    assert first.rl_state == RLState(1, 0, 0, 2)
    assert len(backend.weights) == 1
    resumed = pipeline.train_grpo(_config(tmp_path / "next", resume=tmp_path / "checkpoint-1"),
                                  **_inputs(), generation_backend=Backend())
    assert resumed.rl_state == RLState(2, 1, 1, 4)


def test_native_controller_drives_grpo_without_transformers_trainer(tmp_path, monkeypatch):
    from transformers import Trainer
    from kirl.algorithms.sft import SFTTrainer
    from kirl.runtime import RLController

    assert not issubclass(GRPOTrainer, Trainer)
    assert issubclass(SFTTrainer, Trainer)
    rounds = []
    original = RLController.run_round

    def record(self, runtime, window):
        rounds.append((self.state.round_id, len(window)))
        return original(self, runtime, window)

    monkeypatch.setattr(RLController, "run_round", record)
    inputs = _inputs()
    inputs["train_dataset"] = BaseDataset([{"prompt": "w1", "solution": "w3"}] * 5)
    result = pipeline.train_grpo(_config(tmp_path, steps=4, accumulation=2),
                                 **inputs, generation_backend=Backend())
    assert rounds == [(0, 2), (1, 2), (2, 1), (3, 2)]
    assert result.rl_state == RLState(4, 4, 4, 14)


def test_native_checkpoint_restores_shuffle_rng_and_scheduler(tmp_path):
    import random
    import numpy as np

    class TraceBackend(Backend):
        def __init__(self):
            super().__init__()
            self.trace = []

        def generate(self, prompt_token_ids, config):
            self.trace.append((prompt_token_ids, random.random(), np.random.rand(), torch.rand(()).item()))
            return super().generate(prompt_token_ids, config)

    def run(name, resume=None):
        backend = TraceBackend()
        inputs = _inputs()
        inputs["train_dataset"] = BaseDataset(
            [{"prompt": f"w1 w{i}", "solution": "w3"} for i in range(1, 6)]
        )
        cfg = _config(tmp_path / name, steps=4, accumulation=2, save=True, resume=resume)
        cfg = replace(cfg, training_args={**cfg.training_args, "lr_scheduler_type": "linear"})
        pipeline.train_grpo(cfg, **inputs, generation_backend=backend)
        return backend

    full = run("full")
    resumed = run("resumed", tmp_path / "full" / "checkpoint-1")
    assert resumed.trace == full.trace[2:]
    torch.testing.assert_close(full.weights[-1], resumed.weights[-1], rtol=0, atol=0)
