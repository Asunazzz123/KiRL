"""Portable implementations, also used as numerical baselines in tests."""

from .causal_conv1d import causal_conv1d
from .entropy import entropy
from .gae import gae
from .gated_norm import rms_norm_gated
from .gdn import chunk_gated_delta_rule
from .logprob import logprob, logprob_entropy

__all__ = ["causal_conv1d", "chunk_gated_delta_rule", "entropy", "gae", "logprob", "logprob_entropy", "rms_norm_gated"]
