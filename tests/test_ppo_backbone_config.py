"""PPO backbone selection across the Hydra and staged training entry points."""

from pathlib import Path

import hydra
import pytest
from omegaconf import OmegaConf

from kirl.config import register_configs, resolve_train_config
from tests.test_train_config import _config


@pytest.mark.parametrize(
    "overrides, expected",
    [([], None), (["algo=ppo"], "independent"), (["algo=ppo", "algo.critic_backbone=shared"], "shared")],
)
def test_backbone_hydra(overrides, expected):
    register_configs()
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        raw = hydra.compose(config_name="train", overrides=overrides)
    config = resolve_train_config(raw)
    if expected is None:
        assert config.algo_config["name"] == "grpo"
        assert "critic_backbone" not in config.algo_config
        assert "critic_backbone" not in config.resolved["algo"]
    else:
        assert raw.algo.critic_backbone == expected
        assert config.algo_config["critic_backbone"] == expected
        assert config.resolved["algo"]["critic_backbone"] == expected


def test_ppo_backbone_task_default_and_stage_override(tmp_path, monkeypatch):
    from kirl.pipeline import train

    task = {
        "task": "backbone",
        "shared": {
            "engine": {"name": "ddp", "model_id": "tiny"},
            "dataset": {"train_path": "samples.jsonl"},
            "rollout": {"gpu_memory_utilization": 0.25},
        },
        "stages": {
            "ppo": {},
            "second": {"kind": "ppo", "config": {"algo": {"critic_backbone": "shared"}}},
        },
    }
    seen = []

    def capture(kind, config, paths, *args):
        seen.append((kind, config.algo_config["critic_backbone"]))
        return paths.models / "final"

    monkeypatch.setattr(train, "_train", capture)
    run = train.run_task(task, base_dir=tmp_path)
    assert seen == [("ppo", "independent"), ("ppo", "shared")]
    assert OmegaConf.load(run / "ppo.resolved.yaml").algo.critic_backbone == "independent"
    assert OmegaConf.load(run / "second.resolved.yaml").algo.critic_backbone == "shared"


@pytest.mark.parametrize("invalid", ["separate", "", None, True, 1, [], {}])
def test_invalid_ppo_backbone(invalid):
    with pytest.raises(ValueError, match=r"algo\.critic_backbone"):
        resolve_train_config(_config(algo={"name": "ppo", "critic_backbone": invalid}), external_inputs=True)


@pytest.mark.parametrize("name", ["grpo", "sft", "dpo"])
def test_backbone_only_applies_to_ppo(name):
    config = resolve_train_config(_config(algo={"name": name}), external_inputs=True)
    assert "critic_backbone" not in config.algo_config
    assert "critic_backbone" not in config.resolved["algo"]
    with pytest.raises(ValueError, match=r"algo\.critic_backbone"):
        resolve_train_config(_config(algo={"name": name, "critic_backbone": "shared"}), external_inputs=True)
