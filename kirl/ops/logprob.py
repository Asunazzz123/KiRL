"""Selected log probabilities and entropy without retaining a full probability tensor."""

import torch
from torch.autograd.function import once_differentiable

from . import reference
from ._dispatch import kernels, resolve_backend


class _LogProbEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, actions, with_entropy, backend):
        ctx.set_materialize_grads(False)
        ctx.backend = backend
        with torch.cuda.device(logits.device):
            lp, ent, row_stats = kernels(backend).logprob_entropy(logits, actions, with_entropy)
        ctx.save_for_backward(logits, actions, row_stats, ent)
        return lp, ent

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_lp, grad_ent):
        logits, actions, row_stats, ent = ctx.saved_tensors
        with torch.cuda.device(logits.device):
            grad = kernels(ctx.backend).logprob_entropy_backward(
                logits,
                actions,
                row_stats,
                ent,
                grad_lp.contiguous() if grad_lp is not None else None,
                grad_ent.contiguous() if grad_ent is not None else None,
            )
        return grad, None, None, None


def _score(logits, actions, with_entropy, backend):
    if logits.ndim < 1 or logits.shape[-1] == 0 or not logits.is_floating_point():
        raise ValueError("logits must have floating shape [..., V] with V > 0")
    if actions is not None:
        if actions.device != logits.device or actions.shape != logits.shape[:-1]:
            raise ValueError("actions must match logits.shape[:-1] and be on the same device")
        if actions.dtype not in (torch.int32, torch.int64):
            raise TypeError("actions must be int32 or int64")
    selected = resolve_backend(logits, backend)
    if selected == "torch" or not logits.numel():
        if actions is None:
            return None, reference.entropy(logits)
        return reference.logprob_entropy(logits, actions, with_entropy=with_entropy)
    shape = logits.shape[:-1]
    # [:, prompt_width-1:-1] is dense within a batch item only. A blanket
    # reshape here would copy every vocabulary row before the reduction.
    width = logits.shape[-1]
    if logits.ndim == 3 and (
        selected == "triton" or (logits.stride()[1:] == (width, 1) and logits.stride(0) >= logits.size(1) * width)
    ):
        rows = logits
    else:
        rows = logits.reshape(-1, width)
        if selected == "cuda":
            rows = rows.contiguous()
    ids = None
    if actions is not None:
        ids = actions.long().reshape(-1).contiguous()
        torch._assert_async(((ids >= 0) & (ids < logits.shape[-1])).all(), "action index outside vocabulary")
    lp, ent = _LogProbEntropy.apply(rows, ids, with_entropy, selected)
    return (lp.view(shape) if ids is not None else None, ent.view(shape) if with_entropy else None)


def logprob_entropy(logits: torch.Tensor, actions: torch.Tensor, *, with_entropy: bool = True, backend=None):
    """Return (log p(action), entropy or None) per token in FP32, preserving FP64 on the reference path."""
    if not isinstance(actions, torch.Tensor):
        raise TypeError("actions must be a tensor")
    return _score(logits, actions, with_entropy, backend)


def logprob(logits: torch.Tensor, actions: torch.Tensor, *, backend=None) -> torch.Tensor:
    """Select one action per row of unnormalized logits."""
    return logprob_entropy(logits, actions, with_entropy=False, backend=backend)[0]
