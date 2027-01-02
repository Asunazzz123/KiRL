"""Entropy contributions for the fused vocabulary reduction and its VJP."""

import triton
import triton.language as tl


@triton.jit
def shifted_moment(weights, shifted):
    # A masked token contributes zero, including when its logit is -inf.
    return tl.sum(tl.where(weights > 0.0, weights * shifted, 0.0), axis=0)


@triton.jit
def entropy_gradient(prob, log_prob, entropy, upstream):
    # dH/dx_i = -p_i * (log p_i + H).
    return tl.where(prob > 0.0, -prob * (log_prob + entropy) * upstream, 0.0)
