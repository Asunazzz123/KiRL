"""Stage 6: Runtime config preserves recipe inputs without initializing devices."""

import sys
from pathlib import Path

import hydra
import pytest

from kirl.config import register_configs, resolve_train_config


def _config(**updates):
    config = {
        "engine": {"name": "ddp", "model_id": "tiny-local-model", "compute_dtype": "float32"},
        "rollout": {"gpu_memory_utilization": 0.25},
        "dataset": {"name": "custom-task"},
        "reward": {"type": "custom-reward"},
        "training_args": {"use_cpu": True, "report_to": "none", "save_strategy": "no"},
    }
    config.update(updates)
    return config


def test_external_inputs_need_no_dataset_file_or_registry(tmp_path):
    config = resolve_train_config(_config(), external_inputs=True, base_dir=tmp_path)
    assert config.resolved["dataset"]["train_path"] is None
    assert config.training_args["remove_unused_columns"] is False
    assert config.training_args["use_cpu"] is True
    assert config.resolved["rollout"]["backend"] == "vllm_ipc"
    assert config.ipc_options["allowed_missing_prefixes"] == ()
    assert "worker_python" not in config.ipc_options


def test_worker_python_preserves_virtualenv_symlink(tmp_path):
    interpreter = tmp_path / "worker" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    for path in (interpreter, interpreter.relative_to(tmp_path)):
        config = resolve_train_config(
            _config(ipc={"worker_python": str(path)}), external_inputs=True, base_dir=tmp_path,
        )
        assert config.ipc_options["worker_python"] == str(interpreter)


def test_recipe_resolution_still_requires_a_dataset_path():
    with pytest.raises(ValueError, match="train_path"):
        resolve_train_config(_config(dataset={"name": "gsm8k"}, reward={"type": "gsm8k_reward"}))


def test_fsdp2_and_optimizer_placement_remain_independent():
    config = resolve_train_config(_config(
        engine={"name": "fsdp", "model_id": "tiny", "sharding_strategy": "FULL_SHARD",
                "fsdp_version": 2, "transformer_layer_cls_to_wrap": ["LlamaDecoderLayer"],
                "activation_checkpointing": True, "cpu_ram_efficient_loading": False},
        optimizer={"mode": "hybrid", "cpu_ratio": 1.0, "sub_group_size": 16_000_000},
    ), external_inputs=True)
    assert config.training_args["fsdp"] == "full_shard auto_wrap"
    assert config.training_args["fsdp_config"] == {
        "version": 2, "cpu_offload": False, "activation_checkpointing": True,
        "cpu_ram_efficient_loading": False, "transformer_layer_cls_to_wrap": ["LlamaDecoderLayer"],
    }
    optimizer_cls, options = config.optimizer_cls_and_kwargs
    assert optimizer_cls.__name__ == "HybridDeviceOptimizer"
    assert options["optimizer_cls"].__name__ == "AdamW"
    assert options["cpu_ratio"] == 1.0
    assert options["sub_group_size"] == 16_000_000
    assert "optim" not in config.training_args


def test_native_optimizer_and_sampling_options_preserved():
    config = resolve_train_config(_config(
        generation={"top_k": 12, "stop": ["DONE"], "stop_token_ids": [7], "ignore_eos": True},
        seed=23,
    ), external_inputs=True)
    assert config.training_args["optim"] == "adamw_torch"
    assert config.optimizer_cls_and_kwargs is None
    assert config.generation_config["seed"] == 23
    assert config.generation_config["stop"] == ("DONE",)
    assert config.generation.top_k == 12
    assert config.generation.stop_token_ids == (7,)
    assert config.generation.ignore_eos is True


@pytest.mark.parametrize("algo", ["grpo", "ppo"])
def test_old_log_probs_default_to_rollout_and_support_actor_recomputation(algo):
    config = resolve_train_config(_config(algo={"name": algo}), external_inputs=True)
    assert config.algo_config["recompute_old_log_probs"] is False
    assert config.generation.return_logprobs is True

    config.resolved["algo"]["recompute_old_log_probs"] = True
    enabled = resolve_train_config(config.resolved, external_inputs=True)
    assert enabled.algo_config["recompute_old_log_probs"] is True
    assert enabled.generation.return_logprobs is False
    assert enabled.generation_config == config.generation_config


@pytest.mark.parametrize("algo", ["grpo", "ppo"])
def test_old_log_probs_hydra_override(algo):
    register_configs()
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        config = hydra.compose(config_name="train", overrides=[f"algo={algo}", "algo.recompute_old_log_probs=true"])
    resolved = resolve_train_config(config)
    assert resolved.algo_config["recompute_old_log_probs"] is True
    assert resolved.generation.return_logprobs is False


@pytest.mark.parametrize("invalid", [0, 1, "false", "true", None, [], {}])
def test_recompute_old_log_probs_rejects_non_bool(invalid):
    with pytest.raises(ValueError, match="algo.recompute_old_log_probs"):
        resolve_train_config(_config(algo={"recompute_old_log_probs": invalid}), external_inputs=True)


def test_recompute_old_log_probs_not_an_sft_option():
    sft = resolve_train_config(_config(algo={"name": "sft"}), external_inputs=True)
    assert "recompute_old_log_probs" not in sft.algo_config
    assert sft.generation.return_logprobs is True
    with pytest.raises(ValueError, match="algo.recompute_old_log_probs"):
        resolve_train_config(_config(algo={"name": "sft", "recompute_old_log_probs": True}), external_inputs=True)


@pytest.mark.parametrize("updates,match", [
    ({"rollout": {"gpu_memory_utilization": 0.25, "tensor_parallel_size": 2}}, "tensor_parallel_size=1"),
    ({"ipc": {"chunk_bytes": 4}}, "ipc.chunk_bytes"),
    ({"ipc": {"rpc_timeout": 0}}, "ipc.rpc_timeout"),
    ({"ipc": {"allowed_missing_prefixes": [""]}}, "nonempty strings"),
    ({"training_args": {"remove_unused_columns": True}}, "dedicated config fields"),
    ({"training_args": {"learning_rate": 0.7}}, "dedicated config fields"),
    ({"training_args": {"fsdp": "full_shard"}}, "dedicated config fields"),
    ({"num_steps": 0}, "num_steps"),
    ({"engine": {"name": "fsdp", "model_id": "tiny", "sharding_strategy": "NO_SHARD",
                 "fsdp_version": 2}}, "FSDP2 does not support NO_SHARD"),
    ({"optimizer": {"mode": "hybrid", "cpu_ratio": 1.1}}, "cpu_ratio"),
    ({"optimizer": {"mode": "hybrid", "kwargs": {"lr": 1.0}}}, "dedicated configuration fields"),
])
def test_unsupported_runtime_options_fail_during_resolution(updates, match):
    with pytest.raises(ValueError, match=match):
        resolve_train_config(_config(**updates), external_inputs=True)


@pytest.mark.parametrize("algo", ["sft", "grpo"])
def test_epoch_driven_recipes_keep_negative_max_steps(algo):
    config = resolve_train_config(_config(
        algo={"name": algo}, num_steps=-1, training_args={"num_train_epochs": 1},
    ), external_inputs=True)
    assert config.training_args["max_steps"] == -1
    assert config.training_args["num_train_epochs"] == 1


def test_config_resolution_does_not_touch_cuda_or_load_vllm(monkeypatch):
    import torch

    def unexpected(*args, **kwargs):
        raise AssertionError("Config resolution must not initialize a runtime")

    monkeypatch.setattr(torch.cuda, "set_device", unexpected)
    monkeypatch.setattr(torch.cuda, "init", unexpected)
    before = "vllm" in sys.modules
    resolve_train_config(_config(), external_inputs=True)
    assert ("vllm" in sys.modules) == before
