"""One log-softmax for sampled-token scores and the optional entropy bonus."""

import torch

from .entropy import from_log_probs


def logprob_entropy(logits: torch.Tensor, actions: torch.Tensor, *, with_entropy: bool = True):
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    log_probs = logits.log_softmax(dim=-1, dtype=dtype)
    selected = log_probs.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
    return selected, from_log_probs(log_probs) if with_entropy else None


def logprob(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    return logprob_entropy(logits, actions, with_entropy=False)[0]
