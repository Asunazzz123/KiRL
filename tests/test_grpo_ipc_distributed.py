"""Stage 6: opt-in, real two-GPU IPC/FSDP2/export acceptance without downloads.

Run this module alone under torchrun. Set KIRL_VLLM_PYTHON to the worker
interpreter and KIRL_IPC_TEST_DIR to a fresh shared directory on the node.
"""
import os
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from accelerate.state import AcceleratorState, GradientState
from torch.distributed.fsdp import FSDPModule
from transformers import LlamaConfig, LlamaForCausalLM, TrainerCallback

from kirl.algorithms.grpo import GRPOTrainer
from kirl.config import resolve_train_config
from kirl.datasets import BaseDataset
from kirl.engine.checkpoint import export_hf_model
from kirl.pipeline.train import train_grpo
from tests.test_fsdp_reference import _tokenizer

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or torch.cuda.device_count() < 2
    or int(os.environ.get("WORLD_SIZE", "0")) != 2
    or not os.environ.get("KIRL_VLLM_PYTHON") or not os.environ.get("KIRL_IPC_TEST_DIR"),
    reason="needs Linux, two CUDA ranks, KIRL_VLLM_PYTHON and shared KIRL_IPC_TEST_DIR",
)


def _shards(model):
    # Stage 6: compare local shards even when the last reference forward kept a root unsharded.
    for module in reversed(list(model.modules())):
        if isinstance(module, FSDPModule):
            module.reshard()
    return [p.detach().to_local().clone() if hasattr(p, "to_local") else p.detach().clone()
            for p in model.parameters()]


@pytest.fixture(scope="module", autouse=True)
def training_group():
    # Recreating the default NCCL group between parametrized cases can race
    # the other rank's teardown and reuse stale rendezvous keys.
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    owned_group = not dist.is_initialized()
    if owned_group:
        dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        yield
    finally:
        if owned_group and dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("slots", [None, 2])
@pytest.mark.parametrize("controller_mode", ["local", "managed"])
def test_real_ipc_initial_sync_update_and_export(slots, controller_mode):
    AcceleratorState._reset_state(reset_partial_state=True)
    GradientState._reset_state()
    rank = int(os.environ["RANK"])
    root = Path(os.environ["KIRL_IPC_TEST_DIR"])
    if controller_mode == "managed":
        root = root / "managed"
        root.mkdir(exist_ok=True)
    if slots is not None:
        root = root / "slots"
        root.mkdir(exist_ok=True)
    source = root / "initial-model"
    tokenizer = _tokenizer()
    try:
        # Stage 6: the model and tokenizer are created locally, with no Hub access.
        error = [None]
        if rank == 0:
            try:
                torch.manual_seed(7)
                initial = LlamaForCausalLM(LlamaConfig(
                    vocab_size=len(tokenizer), hidden_size=128, intermediate_size=256,
                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                    max_position_embeddings=64, tie_word_embeddings=False,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                ))
                initial.save_pretrained(source)
                tokenizer.save_pretrained(source)
            except Exception as exc:  # noqa: BLE001 - propagate any setup failure to both ranks before startup
                error[0] = repr(exc)
        dist.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise RuntimeError(error[0])
        model = LlamaForCausalLM.from_pretrained(source)
        config = resolve_train_config({
            "controller_mode": controller_mode,
            "output_dir": str(root / "trainer"), "num_steps": 2, "batch_size": 1,
            "gradient_accumulation_steps": 2, "deterministic": False,
            "engine": {"name": "fsdp", "model_id": str(source), "fsdp_version": 2,
                       "sharding_strategy": "FULL_SHARD", "compute_dtype": "bfloat16",
                       "transformer_layer_cls_to_wrap": ["LlamaDecoderLayer"],
                       "activation_checkpointing": True, "learning_rate": 1e-3,
                       "warmup_steps": 0, "lr_scheduler": "constant"},
            "algo": {"group_size": 2, "beta": 0.01},
            "generation": {"max_new_tokens": 4, "ignore_eos": True},
            "rollout": {"gpu_memory_utilization": 0.15, "max_model_len": 64,
                        "max_num_seqs": 2, "max_num_batched_tokens": 64, "enforce_eager": True},
            "ipc": {"slots_per_worker": slots, "worker_python": os.environ["KIRL_VLLM_PYTHON"], "chunk_bytes": 65536},
            "training_args": {"report_to": "none", "save_strategy": "no"},
        }, external_inputs=True)
        observed = {"versions": []}

        def factory(**kwargs):
            trainer = GRPOTrainer(**kwargs)
            observed["trainer"] = trainer
            backend = kwargs["generation_backend"]
            generate = backend.generate

            def record_generate(*args, **kw):
                observed["versions"].append(backend.version)
                return generate(*args, **kw)

            backend.generate = record_generate

            class InspectExport(TrainerCallback):
                def on_train_begin(self, args, state, control, **unused):
                    observed["reference"] = _shards(trainer.reference_model)

                def on_step_end(self, args, state, control, **unused):
                    if state.global_step == 1:
                        plugin = trainer.accelerator.state.fsdp_plugin
                        previous = (plugin.state_dict_type, plugin.state_dict_config, plugin.optim_state_dict_config)
                        export_hf_model(trainer, root / "intermediate")
                        current = (plugin.state_dict_type, plugin.state_dict_config, plugin.optim_state_dict_config)
                        observed["restored"] = all(a is b for a, b in zip(previous, current))

                def on_train_end(self, args, state, control, **unused):
                    after = _shards(trainer.reference_model)
                    observed["reference_unchanged"] = all(torch.equal(a, b)
                        for a, b in zip(observed["reference"], after))

            trainer.add_callback(InspectExport())
            return trainer

        result = train_grpo(config, model=model, tokenizer=tokenizer,
            train_dataset=BaseDataset([{"prompt": "w1 w2", "solution": ""}] * 16),
            reward_fn=lambda texts, solutions: [float(i % 2) for i in range(len(texts))],
            trainer_factory=factory, export_dir=root / "final-model")
        trainer = observed["trainer"]
        # All ranks finish gather before assertions, so assertion failures cannot strand peers.
        reloaded = LlamaForCausalLM.from_pretrained(root / "final-model")
        expected = dict(reloaded.named_parameters())
        same = True
        with trainer._policy_params_for_rollout() as params:
            for name, tensor in params:
                same = same and torch.equal(tensor.detach().cpu().float(), expected[name].float())
        verdict = {"steps": result.global_step, "version": result.policy_version,
                   "versions": observed["versions"], "restored": observed["restored"],
                   "reference": observed["reference_unchanged"], "export_matches": same,
                   "closed": trainer._generation_backend._process is None}
        verdicts = [None] * dist.get_world_size()
        dist.all_gather_object(verdicts, verdict)
        for item in verdicts:
            assert item["steps"] == 2 and item["version"] == 3
            assert item["versions"] == ([1, 2] if slots else [1, 1, 2, 2])
            assert item["restored"] and item["reference"] and item["export_matches"] and item["closed"]
    finally:
        AcceleratorState._reset_state(reset_partial_state=True)
        GradientState._reset_state()
