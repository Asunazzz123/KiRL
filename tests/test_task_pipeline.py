import json

import pytest

from kirl.pipeline.artifacts import build_run_report
from kirl.pipeline.train import run_task
from tests.test_fsdp_reference import _model, _tokenizer
from tests.test_grpo_pipeline import Backend


@pytest.mark.parametrize("controller_mode", ["local", "managed"])
def test_sft_grpo_task_handoff_and_offline_report(tmp_path, monkeypatch, controller_mode):
    from kirl.pipeline import train_grpo as train

    backend = Backend()
    monkeypatch.setattr(train, "_make_backend", lambda *args: backend)
    model = tmp_path / "initial"
    _model().save_pretrained(model)
    _tokenizer().save_pretrained(model)
    (tmp_path / "samples.jsonl").write_text('{"question":"w1", "answer":"w2 #### 3"}\n' * 4)
    evaluation = {"every_steps": 1, "generation": {"max_new_tokens": 2, "do_sample": False}}
    task = {
        "task": "tiny",
        "output": {"root": "runs", "run_id": "trial", "roots": {"checkpoints": "disk"}},
        "shared": {
            "dataset": {"train_path": "samples.jsonl", "eval_path": "samples.jsonl"},
            "engine": {"name": "ddp", "model_id": "./initial", "compute_dtype": "float32"},
            "training_args": {"use_cpu": True, "report_to": "none", "dataloader_pin_memory": False},
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "num_steps": 2,
            "save_interval": 1,
            "log_interval": 1,
            "profiler": {"global": {"mode": "basic"}},
        },
        "stages": {
            "sft": {"evaluation": evaluation},
            "grpo": {
                "config": {
                    "controller_mode": controller_mode,
                    "engine": {"model_id": "artifact:sft/best"},
                    "num_steps": 1,
                    "rollout": {"gpu_memory_utilization": 0.25},
                    "algo": {"group_size": 2},
                    "generation": {"max_new_tokens": 2},
                }
            },
            "test": {
                "kind": "evaluate",
                "config": {"engine": {"model_id": "artifact:grpo/final"}},
                "evaluation": evaluation,
            },
        },
    }
    run = run_task(task, base_dir=tmp_path)
    stages = json.loads((run / "manifest.json").read_text())["stages"]
    assert [row["step"] for row in stages["sft"]["evaluations"]] == [1, 2]
    assert stages["test"]["evaluations"][0]["examples"] == 4
    assert (tmp_path / "disk/tiny/trial/grpo/checkpoints/checkpoint-1/kirl_resume.json").exists()
    assert (run / "stages/sft/logs/train-rank0.log").stat().st_size
    grpo_log = (run / "stages/grpo/logs/train-rank0.log").read_text()
    assert ("CPU RLController pid=" in grpo_log) == (controller_mode == "managed")
    assert stages["test"]["status"] == "completed"
    assert backend.closed == 1
    result = json.loads(build_run_report(run).read_text())
    assert any("loss" in row for row in result["stages"]["grpo"]["history"])
    assert json.loads((run / "reports/sft-profile.json").read_text())["stages"]
    with pytest.raises(RuntimeError, match="FileExistsError"):
        run_task(task, base_dir=tmp_path)
