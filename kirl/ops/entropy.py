"""Token-level categorical entropy."""

import torch

from .logprob import _score


def entropy(logits: torch.Tensor, *, backend=None) -> torch.Tensor:
    """Reduce the vocabulary dimension of unnormalized logits to entropy in nats."""
    return _score(logits, None, True, backend)[1]
