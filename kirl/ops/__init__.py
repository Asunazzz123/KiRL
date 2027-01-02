"""Public KiRL operators. CUDA extensions and Triton are optional."""

from ._dispatch import load_cuda_ops, resolve_backend
from .entropy import entropy
from .gae import gae
from .logprob import logprob, logprob_entropy

__all__ = [
    "entropy",
    "gae",
    "load_cuda_ops",
    "logprob",
    "logprob_entropy",
    "resolve_backend",
]
