"""Depthwise causal convolution without cross-sample leakage."""

import itertools

import torch
import torch.nn.functional as F


def causal_conv1d(hidden_states, weight, bias=None, activation=None, *, cu_seqlens=None):
    def segment(x):
        padded = F.pad(x.to(weight.dtype), (weight.size(1) - 1, 0))
        y = F.conv1d(padded, weight[:, None], bias, groups=weight.size(0))
        return (F.silu(y) if activation is not None else y).to(x.dtype)

    if cu_seqlens is None:
        return segment(hidden_states)
    bounds = cu_seqlens.tolist()
    return torch.cat([segment(hidden_states[..., a:b]) for a, b in itertools.pairwise(bounds)], dim=-1)
