"""Select the online controller independently of the model and training settings."""

from pathlib import Path

import hydra
import pytest
from omegaconf import OmegaConf

from examples.qwen35_rl.training import experiment_config
from kirl.config import register_configs, resolve_train_config
from tests.test_train_config import _config


@pytest.mark.parametrize("algo", ["grpo", "ppo"])
def test_controller_selection_preserves_training_and_sampling(tmp_path, algo):
    raw = _config(algo={"name": algo})
    default = resolve_train_config(raw, external_inputs=True)
    managed = resolve_train_config({**raw, "controller_mode": "managed"}, external_inputs=True)
    assert default.resolved["controller_mode"] == "local"
    assert managed.resolved["controller_mode"] == "managed"
    assert managed.training_args == default.training_args
    assert managed.algo_config == default.algo_config
    assert managed.generation_config == default.generation_config
    recipe = experiment_config("qwen", tmp_path, 1, 1e-6, "fullgpu", stage=algo, controller_mode="managed")
    assert recipe.resolved["controller_mode"] == "managed"


@pytest.mark.parametrize("algo, mode", [("ppo", "other"), ("sft", "managed"), ("dpo", "managed")])
def test_invalid_controller_mode(algo, mode):
    with pytest.raises(ValueError, match="controller_mode"):
        resolve_train_config(_config(algo={"name": algo}, controller_mode=mode), external_inputs=True)


def test_hydra_controller_override():
    register_configs()
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        train = hydra.compose(config_name="train", overrides=["controller_mode=managed"])
        task = hydra.compose(config_name="task_gsm8k", overrides=["stages.grpo.config.controller_mode=managed"])
    assert resolve_train_config(train).resolved["controller_mode"] == "managed"
    task = OmegaConf.to_container(task, resolve=True, throw_on_missing=True)
    stage = OmegaConf.merge(task["shared"], task["stages"]["grpo"]["config"])
    assert resolve_train_config(stage).resolved["controller_mode"] == "managed"
