"""Stage 6: preserve Qwen experiment configuration and SFT provenance boundaries."""
import json

import pytest

pytest.importorskip("transformers")
from examples.qwen35_rl.training import experiment_config, require_sft_export


@pytest.mark.parametrize("mode", ["fullgpu", "cpu-offload"])
def test_recipe_optimizer_placement_does_not_offload_fsdp_parameters(tmp_path, mode):
    config = experiment_config("qwen-source", tmp_path, 2, 1e-6, mode)
    assert config.training_args["fsdp_config"]["version"] == 2
    assert config.resolved["engine"]["param_dtype"] == "bfloat16"
    assert config.training_args["fsdp_config"]["cpu_offload"] is False
    assert config.training_args["fsdp_config"]["transformer_layer_cls_to_wrap"] == ["Qwen3_5DecoderLayer"]
    assert "offload" not in config.training_args["fsdp"].split()
    if mode == "fullgpu":
        assert config.optimizer_cls_and_kwargs is None
        assert config.training_args["optim"] == "adamw_torch"
    else:
        assert config.optimizer_cls_and_kwargs[1]["cpu_ratio"] == 1.0
        assert config.optimizer_cls_and_kwargs[1]["sub_group_size"] == 16_000_000
    assert config.rollout.max_model_len == 1024
    assert config.ipc_options["allowed_missing_prefixes"] == ("model.visual.",)


@pytest.mark.parametrize("stage", ["sft", "grpo", "ppo"])
def test_recipe_preserves_one_epoch_mode(tmp_path, stage):
    config = experiment_config("qwen-source", tmp_path, -1, 1e-6, "fullgpu", stage=stage)
    assert config.training_args["max_steps"] == -1
    assert config.training_args["num_train_epochs"] == 1


@pytest.mark.parametrize("stage", ["grpo", "ppo"])
def test_qwen_actor_scoring_disables_rollout_logprobs(tmp_path, stage):
    config = experiment_config("qwen-source", tmp_path, 2, 1e-6, "fullgpu", stage=stage,
                               recompute_old_log_probs=True)
    assert config.algo_config["recompute_old_log_probs"] is True
    assert config.generation.return_logprobs is False


@pytest.mark.parametrize("beta", [0.0, 0.01])
def test_ppo_tp1_budget_preserves_learner_and_reference_settings(tmp_path, beta):
    config = experiment_config(
        "qwen-source", tmp_path, 5, 1e-6, "fullgpu", stage="ppo", group_size=2,
        completion_tokens=128, enforce_eager=True, gpu_memory_utilization=0.12, beta=beta,
    )
    assert config.rollout.tensor_parallel_size == 1
    assert config.rollout.gpu_memory_utilization == config.resolved["rollout"]["gpu_memory_utilization"] == 0.12
    assert config.rollout.max_num_seqs == config.generation.num_return_sequences == 2
    assert config.algo_config["name"] == "ppo"
    assert config.algo_config["beta"] == beta
    assert config.algo_config["advantage_normalization"] == "global"
    assert config.training_args["fsdp_config"]["version"] == 2
    assert config.training_args["save_strategy"] == "no"


def test_sft_manifest_requires_matching_run_optimizer_and_stage(tmp_path):
    manifest = {"run_id": "run-a", "optimizer": "fullgpu", "stage": "sft", "steps": 2}
    path = tmp_path / "kirl-stage.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    require_sft_export(tmp_path, "run-a", "fullgpu")
    for changed in ({"run_id": "run-b"}, {"optimizer": "cpu-offload"}, {"stage": "rl"}):
        path.write_text(json.dumps({**manifest, **changed}), encoding="utf-8")
        with pytest.raises(ValueError, match="does not belong"):
            require_sft_export(tmp_path, "run-a", "fullgpu")


@pytest.mark.parametrize("slots", [None, 4])
@pytest.mark.parametrize("options, eager", [({}, False), ({"enforce_eager": True}, True)])
def test_rollout_execution_mode(tmp_path, slots, options, eager):
    config = experiment_config("qwen-source", tmp_path, 2, 1e-6, "fullgpu",
                               slots_per_worker=slots, **options)
    assert config.resolved["rollout"]["enforce_eager"] is eager
    assert config.rollout.enforce_eager is eager
    assert not config.training_args.get("torch_compile", False)


def test_worker_reports_resolved_execution_modes():
    from types import SimpleNamespace

    from kirl.engine.inference.vllm_ipc_worker import _execution_settings

    compilation = SimpleNamespace(mode=SimpleNamespace(name="VLLM_COMPILE"), backend="inductor",
                                  cudagraph_mode=SimpleNamespace(name="FULL_AND_PIECEWISE"),
                                  cudagraph_capture_sizes=[1, 2, 4])
    config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=False), compilation_config=compilation)
    settings = _execution_settings(SimpleNamespace(llm_engine=SimpleNamespace(vllm_config=config)))
    assert settings["compile_mode"] == "VLLM_COMPILE"
    assert settings["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert settings["capture_sizes"] == [1, 2, 4]
