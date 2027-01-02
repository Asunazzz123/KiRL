"""Public KiRL operators. CUDA extensions and Triton are optional."""

from ._dispatch import load_cuda_ops, resolve_backend
from .causal_conv1d import causal_conv1d
from .entropy import entropy
from .gae import gae
from .gated_norm import rms_norm_gated
from .gdn import chunk_gated_delta_rule
from .logprob import logprob, logprob_entropy
from .qwen35 import configure_qwen35_ops

__all__ = [
    "causal_conv1d",
    "chunk_gated_delta_rule",
    "configure_qwen35_ops",
    "entropy",
    "gae",
    "load_cuda_ops",
    "logprob",
    "logprob_entropy",
    "resolve_backend",
    "rms_norm_gated",
]
