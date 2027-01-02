"""Depthwise convolution on [batch, channels, length] as used by Qwen3.5."""

import torch

from .gdn import _check_inputs, _check_offsets
from .reference.causal_conv1d import causal_conv1d as _torch_conv


def causal_conv1d(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    *,
    cu_seqlens: torch.Tensor | None = None,
    backend: str = "auto",
) -> torch.Tensor:
    """Apply a [C,W] kernel and optional SiLU. Packed segments have separate zero histories."""
    x = hidden_states
    _check_inputs(x, weight, bias)
    if backend not in ("auto", "torch", "fla", "causal_conv1d"):
        raise ValueError("backend must be auto, torch, fla or causal_conv1d")
    if x.ndim != 3 or weight.ndim != 2 or x.numel() == 0 or weight.numel() == 0 or x.size(1) != weight.size(0):
        raise ValueError("Expected nonempty input [B,C,T] and weight [C,W]")
    if bias is not None and (bias.shape != (x.size(1),) or bias.dtype != weight.dtype):
        raise ValueError("Expected bias [C] with the weight dtype")
    if activation not in (None, "silu", "swish"):
        raise ValueError("activation must be None, silu or swish")
    _check_offsets(cu_seqlens, x, x.size(2))
    accelerated = x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32) and weight.dtype == x.dtype
    native = accelerated and cu_seqlens is None and weight.size(-1) in (2, 3, 4)
    if backend == "causal_conv1d" and not native:
        raise ValueError("causal_conv1d requires dense CUDA input, matching dtypes and width 2, 3 or 4")
    if backend == "fla" and not accelerated:
        raise ValueError("FLA convolution requires CUDA input and matching dtypes")
    if native and backend in ("auto", "causal_conv1d"):
        try:
            from causal_conv1d import causal_conv1d_fn
        except ImportError:
            if backend == "causal_conv1d":
                raise
        else:
            if x.stride(-1) != 1 and (x.stride(1) != 1 or x.stride(-1) % 8 or x.size(1) % 8):
                x = x.contiguous()
            return causal_conv1d_fn(x, weight.contiguous(), bias, activation=activation)
    if accelerated and backend in ("auto", "fla"):
        try:
            from fla.modules.conv import causal_conv1d as fla_conv
        except ImportError:
            if backend == "fla":
                raise
        else:
            result, _ = fla_conv(x.transpose(1, 2), weight, bias, activation=activation, cu_seqlens=cu_seqlens)
            return result.transpose(1, 2)
    return _torch_conv(x, weight, bias, activation, cu_seqlens=cu_seqlens)
