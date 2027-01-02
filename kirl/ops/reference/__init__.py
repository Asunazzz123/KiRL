"""Portable implementations, also used as numerical baselines in tests."""

from .entropy import entropy
from .gae import gae
from .logprob import logprob, logprob_entropy

__all__ = ["entropy", "gae", "logprob", "logprob_entropy"]
