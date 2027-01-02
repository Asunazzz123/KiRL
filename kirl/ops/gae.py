"""Terminal generalized advantage estimation for token rewards."""

import torch

from . import reference
from ._dispatch import kernels, resolve_backend


@torch.no_grad()
def gae(rewards, values, mask, gamma=0.99, gae_lambda=0.95, *, backend=None):
    """Return detached FP32 (advantages, returns). Masked positions separate trajectories."""
    if rewards.ndim != 2 or rewards.shape != values.shape or values.shape != mask.shape:
        raise ValueError("Token rewards, values and mask must share shape [B, T]")
    if rewards.device != values.device or rewards.device != mask.device:
        raise ValueError("rewards, values and mask must be on the same device")
    if not rewards.is_floating_point() or not values.is_floating_point():
        raise TypeError("rewards and values must be floating point")
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda must be in [0, 1]")
    selected = resolve_backend(rewards, backend)
    if selected == "torch" or not rewards.numel():
        return reference.gae(rewards, values, mask, gamma, gae_lambda)
    with torch.cuda.device(rewards.device):
        return kernels(selected).gae(
            rewards.float().contiguous(), values.float().contiguous(), mask.bool().contiguous(), gamma, gae_lambda
        )
