"""Optional fused RMSNorm and SiLU gate for Qwen3.5 linear attention."""

import math

import torch

from .gdn import _check_inputs, _use_fla
from .reference.gated_norm import rms_norm_gated as _torch_norm


def rms_norm_gated(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, *, backend: str = "auto"
) -> torch.Tensor:
    """Normalize the last axis, apply a learned channel scale, then multiply by SiLU(gate)."""
    _check_inputs(x, gate, weight)
    if x.ndim < 1 or x.numel() == 0 or gate.shape != x.shape or weight.shape != (x.shape[-1],):
        raise ValueError("Expected x and gate [...,D] and weight [D]")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    supported = x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32) and x.dtype == gate.dtype
    if _use_fla(backend, supported):
        try:
            from fla.modules.fused_norm_gate import rms_norm_gated as fla_norm
        except ImportError:
            if backend == "fla":
                raise
        else:
            return fla_norm(x, gate, weight, None, activation="silu", eps=eps)
    return _torch_norm(x, gate, weight, eps)
