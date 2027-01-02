"""Qwen3.5 RMS normalization followed by SiLU gating."""

import torch
import torch.nn.functional as F


def rms_norm_gated(x, gate, weight, eps=1e-6):
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    x_acc = x.to(dtype)
    norm = x_acc * torch.rsqrt(x_acc.square().mean(-1, keepdim=True) + eps)
    return (norm.to(x.dtype) * weight * F.silu(gate.to(dtype))).to(x.dtype)
