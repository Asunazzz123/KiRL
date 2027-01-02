"""Regression for decoder activation recomputation with a cache-enabled causal LM."""

import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing,
    checkpoint_wrapper,
)

from kirl.algorithms import GRPOTrainer
from kirl.config import resolve_train_config
from kirl.pipeline.train import train_grpo
from tests.test_grpo_pipeline import Backend, _config, _inputs


def test_grpo_disables_kv_cache_during_scoring_and_checkpointed_backward(tmp_path):
    raw = _config(tmp_path, steps=1, beta=0.1).resolved
    raw["algo"]["recompute_old_log_probs"] = True
    config = resolve_train_config(raw, external_inputs=True)
    inputs = _inputs()
    model = inputs["model"]
    model.config.use_cache = True
    before = model.model.embed_tokens.weight.detach().clone()
    forwards = []

    def record(module, args, output):
        forwards.append((module is model, torch.is_grad_enabled(), output.past_key_values is None))

    def factory(**kwargs):
        trainer = GRPOTrainer(**kwargs)
        # Mirror the decoder wrappers used by FSDP without requiring a CUDA device.
        decoder = type(model.model.layers[0])
        apply_activation_checkpointing(
            model, checkpoint_wrapper_fn=checkpoint_wrapper, check_fn=lambda layer: isinstance(layer, decoder)
        )
        model.register_forward_hook(record)
        trainer.reference_model.register_forward_hook(record)
        return trainer

    result = train_grpo(config, **inputs, trainer_factory=factory, generation_backend=Backend())
    assert result.rl_state.optimizer_step == 1
    assert not torch.equal(before, model.model.embed_tokens.weight)
    # Old actor, differentiable policy, frozen reference. Keep the caller's generation default.
    assert forwards == [(True, False, True), (True, True, True), (False, False, True)]
    assert model.config.use_cache is True
