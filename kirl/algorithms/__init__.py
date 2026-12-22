"""Algorithm module for pluggable RL algorithms."""

from __future__ import annotations

from .base import _BaseTrainer
from .grpo import GRPOAlgorithm, GRPOTrainer
from .sft import SFTTrainer

__all__ = [
    "_BaseTrainer",
    "GRPOAlgorithm",
    "GRPOTrainer",
    "SFTTrainer",
]
