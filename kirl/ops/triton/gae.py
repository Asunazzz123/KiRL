"""Segmented, reverse-time generalized advantage estimation on CUDA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compose(b0, a0, b1, a1):
    # Each lane represents A_t = b + a * A_{t+1}. Scan later timesteps first.
    return b1 + tl.where(a1 == 0, 0.0, a1 * b0), a1 * a0


@triton.jit
def _gae(rewards, values, mask, advantages, returns, length, gamma, decay, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * length
    lanes = tl.arange(0, BLOCK)
    carry = tl.full((), 0.0, tl.float32)
    for start in range(0, length, BLOCK):
        t = length - 1 - start - lanes
        idx = base + t
        valid = tl.load(mask + idx, t >= 0, other=0).to(tl.int1)
        has_next = tl.load(mask + idx + 1, (t >= 0) & (t + 1 < length), other=0).to(tl.int1)
        v = tl.load(values + idx, valid, other=0.0)
        next_v = tl.load(values + idx + 1, valid & has_next, other=0.0)
        r = tl.load(rewards + idx, valid, other=0.0)
        delta = r + gamma * next_v - v
        weight = tl.where(valid & has_next, decay, 0.0)
        intercept, slope = tl.associative_scan((delta, weight), axis=0, combine_fn=_compose)
        result = intercept + tl.where(slope == 0, 0.0, slope * carry)
        tl.store(advantages + idx, result, mask=t >= 0)
        tl.store(returns + idx, result + v, mask=t >= 0)
        carry = tl.sum(tl.where(lanes == BLOCK - 1, result, 0.0), axis=0)


def gae(rewards, values, mask, gamma, gae_lambda):
    batch, length = rewards.shape
    advantages = torch.empty_like(values)
    returns = torch.empty_like(values)
    if batch and length:
        block = max(32, min(1024, triton.next_power_of_2(length)))
        with torch.cuda.device(rewards.device):
            _gae[(batch,)](
                rewards,
                values,
                mask,
                advantages,
                returns,
                length,
                float(gamma),
                float(gamma * gae_lambda),
                block,
                num_warps=1 if block <= 128 else 4,
            )
    return advantages, returns
