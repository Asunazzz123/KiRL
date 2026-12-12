"""Stage 6: run with two CUDA ranks, no model downloads or vLLM required.

    torchrun --standalone --nproc_per_node=2 -m pytest -q tests/test_checkpoint_export_distributed.py

This is real DDP/FSDP acceptance coverage, skipped on CPU-only environments.
Each rank can have its own pytest temp directory; export paths are broadcast.
"""
import os
from pathlib import Path

import pytest
import torch
from accelerate.state import AcceleratorState, GradientState
from transformers import LlamaForCausalLM, TrainerCallback, TrainingArguments

from kirl.algorithms.grpo import GRPOTrainer
from kirl.datasets import BaseDataset
from kirl.engine.checkpoint import export_hf_model, run_on_main
from tests.test_fsdp_reference import _model, _tokenizer, _length_reward, RecordingBackend

pytestmark = pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 2 or torch.cuda.device_count() < 2,
    reason="requires torchrun and two CUDA devices",
)


@pytest.mark.parametrize("mode", ["ddp", "fsdp1", "fsdp2"])
def test_export_mid_training_reload_and_rank_zero_failure(mode, tmp_path, monkeypatch):
    AcceleratorState._reset_state()
    GradientState._reset_state()
    fsdp = {} if mode == "ddp" else dict(fsdp="full_shard auto_wrap", fsdp_config={
        "version": int(mode[-1]), "transformer_layer_cls_to_wrap": ["LlamaDecoderLayer"],
        "activation_checkpointing": True, "cpu_ram_efficient_loading": False,
    })
    trainer = GRPOTrainer(
        _model(), reward_fn=_length_reward,
        train_dataset=BaseDataset([{"prompt": "w1 w2", "solution": "w3"}] * 8),
        processing_class=_tokenizer(), generation_backend=RecordingBackend(),
        algo_config={"beta": 0.1, "group_size": 2},
        args=TrainingArguments(output_dir=str(tmp_path / mode), max_steps=2,
            per_device_train_batch_size=1, learning_rate=1e-2, remove_unused_columns=False,
            report_to="none", save_strategy="no", logging_strategy="no", **fsdp),
    )
    destination = Path(run_on_main(trainer, lambda: str(tmp_path / f"{mode}-export")))
    restored = []

    class MidTrainingExport(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step != 1:
                return
            plugin = getattr(trainer.accelerator.state, "fsdp_plugin", None)
            names = ("state_dict_type", "state_dict_config", "optim_state_dict_config")
            before = {name: getattr(plugin, name) for name in names} if plugin else {}
            export_hf_model(trainer, destination)
            restored.append(all(getattr(plugin, name) is value for name, value in before.items()))
            # Gather remains collective; loading/comparison are CPU-only rank-zero work.
            full = trainer.accelerator.get_state_dict(trainer.model_wrapped)
            def check_reload():
                loaded = LlamaForCausalLM.from_pretrained(destination)
                for name, tensor in full.items():
                    torch.testing.assert_close(loaded.state_dict()[name], tensor.cpu(), rtol=0, atol=0)
            run_on_main(trainer, check_reload)

    trainer.add_callback(MidTrainingExport())
    result = trainer.train()
    assert trainer.is_fsdp_enabled == (mode != "ddp")
    assert restored == [True]
    assert trainer.state.global_step == 2 and torch.isfinite(torch.tensor(result.training_loss))

    def fail_write(*args, **kwargs):
        raise PermissionError("injected rank-zero serialization failure")
    monkeypatch.setattr(trainer, "_save", fail_write)
    with pytest.raises(RuntimeError, match="injected rank-zero"):
        export_hf_model(trainer, destination.with_name(destination.name + "-failure"))
    # A subsequent collective proves all ranks observed and left the error path.
    trainer.accelerator.wait_for_everyone()
