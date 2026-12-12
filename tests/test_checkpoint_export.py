"""Stage 6: real CPU exports plus failure/restore contracts without CUDA."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaForCausalLM, Trainer, TrainingArguments

from kirl.engine.checkpoint import CheckpointManager, export_hf_model, run_on_main, _validate_hf_export
from tests.test_fsdp_reference import _model, _tokenizer


@pytest.fixture
def trainer(tmp_path):
    return Trainer(model=_model(), processing_class=_tokenizer(), args=TrainingArguments(
        output_dir=str(tmp_path / "trainer"), use_cpu=True, report_to="none"))


def test_export_reloads_weights_tokenizer_and_preserves_unrelated_files(trainer, tmp_path):
    destination = tmp_path / "export"
    destination.mkdir()
    (destination / "experiment.log").write_text("preserved", encoding="utf-8")
    trainer.state.global_step = 7
    path = export_hf_model(trainer, destination, metadata={"recipe": "custom", "complete": False})
    loaded = LlamaForCausalLM.from_pretrained(path)
    for name, value in trainer.model.state_dict().items():
        assert torch.equal(value.cpu(), loaded.state_dict()[name].cpu())
    assert (path / "tokenizer_config.json").is_file()
    manifest = json.loads((path / "kirl_metadata.json").read_text())
    assert manifest["artifact_type"] == "hf_model_export"
    assert manifest["complete"] is True and manifest["step"] == 7
    assert manifest["recipe"] == "custom"
    assert (path / "experiment.log").read_text() == "preserved"
    assert not (path / "optimizer.pt").exists()
    assert not (path / "trainer_state.json").exists()
    with pytest.raises(RuntimeError, match="Existing model export"):
        export_hf_model(trainer, path)


@pytest.mark.parametrize("failure", [None, "gather", "write"])
def test_fsdp_settings_restored_on_success_and_errors(trainer, tmp_path, monkeypatch, failure):
    originals = dict(state_dict_type=object(), state_dict_config=object(), optim_state_dict_config=object())
    plugin = SimpleNamespace(**originals)
    def switch(kind):
        assert kind == "FULL_STATE_DICT"
        for name in originals:
            setattr(plugin, name, object())
    plugin.set_state_dict_type = switch
    def gather(model):
        assert plugin.state_dict_type is not originals["state_dict_type"]
        if failure == "gather":
            raise RuntimeError("gather failed")
        return model.state_dict()
    monkeypatch.setattr(trainer, "is_fsdp_enabled", True)
    monkeypatch.setattr(trainer, "accelerator", SimpleNamespace(
        state=SimpleNamespace(fsdp_plugin=plugin), get_state_dict=gather))
    if failure == "write":
        def fail(path, state_dict):
            Path(path, "config.json").write_text("{}")
            raise OSError("disk full")
        monkeypatch.setattr(trainer, "_save", fail)
    destination = tmp_path / "export"
    if failure:
        with pytest.raises(RuntimeError, match="gather failed|disk full"):
            export_hf_model(trainer, destination)
        assert not (destination / "kirl_metadata.json").exists()
    else:
        export_hf_model(trainer, destination)
    for name, value in originals.items():
        assert getattr(plugin, name) is value
    assert not list(tmp_path.glob(".export.export-*"))


def test_incomplete_shard_inventory_is_rejected(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"present")
    with pytest.raises(RuntimeError, match="Missing or invalid weight shard"):
        _validate_hf_export(tmp_path, tokenizer_required=False)


def test_main_write_error_is_broadcast_and_raised_on_peer(trainer, monkeypatch):
    import torch.distributed as dist
    messages = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    def broadcast(payload, src):
        assert src == 0
        if messages:
            payload[0] = messages[0]
        else:
            messages.append(payload[0])
    monkeypatch.setattr(dist, "broadcast_object_list", broadcast)
    def fail():
        raise OSError("disk unavailable")
    with pytest.raises(RuntimeError, match="disk unavailable"):
        run_on_main(trainer, fail)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    with pytest.raises(RuntimeError, match="disk unavailable"):
        run_on_main(trainer, lambda: pytest.fail("peer must not write"))


def test_checkpoint_manager_exports_metadata_without_claiming_resume(trainer, tmp_path):
    trainer.state.global_step = 3
    manager = CheckpointManager(trainer, algo="grpo", algo_config={"beta": 0.1})
    path = manager.save(tmp_path / "step-3", 3, {"reward/mean": 0.5})
    metadata = manager.load_metadata(path)
    assert metadata["algo"] == "grpo" and metadata["artifact_type"] == "hf_model_export"
    assert metadata["step"] == 3 and manager.best_checkpoint == path
    assert not (path / "optimizer.pt").exists()


def test_missing_tokenizer_or_model_config_never_marks_success(trainer, tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "_save", lambda path, state_dict: None)
    with pytest.raises(RuntimeError, match="missing config.json"):
        export_hf_model(trainer, tmp_path / "bad")
    assert not (tmp_path / "bad" / "kirl_metadata.json").exists()
