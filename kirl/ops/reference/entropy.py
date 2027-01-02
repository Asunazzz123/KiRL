"""Categorical entropy with the zero probability contribution defined as zero."""

import torch


def from_log_probs(log_probs: torch.Tensor) -> torch.Tensor:
    return -(log_probs.exp() * log_probs.masked_fill(log_probs.isneginf(), 0)).sum(dim=-1)


def entropy(logits: torch.Tensor) -> torch.Tensor:
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    return from_log_probs(logits.log_softmax(dim=-1, dtype=dtype))
