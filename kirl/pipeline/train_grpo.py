"""Stage 5: compatibility import path for the object-based GRPO entry.

The old GSM8K config-only recipe moved to examples/gsm8k_grpo.py.
Pass model, tokenizer, train_dataset and reward_fn explicitly here.
"""
from .train import GRPOTrainResult, train_grpo

run_grpo = train_grpo

__all__ = ["GRPOTrainResult", "train_grpo", "run_grpo"]
