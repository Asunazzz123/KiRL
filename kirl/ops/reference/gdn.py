"""Direct, differentiable gated delta recurrence used as the correctness oracle."""

import itertools

import torch


def _segment(query, key, value, g, beta, state):
    batch, length, heads, key_dim = key.shape
    value_heads = value.size(2)
    repeats = value_heads // heads
    if repeats > 1:
        query = query.repeat_interleave(repeats, dim=2)
        key = key.repeat_interleave(repeats, dim=2)
    if state is None:
        state = query.new_zeros(batch, value_heads, key_dim, value.size(-1))
    outputs = []
    for t in range(length):
        # A gated, rank-one error correction to each head's K x V memory.
        k = key[:, t, :, :, None]
        memory = state * g[:, t, :, None, None].exp()
        error = value[:, t] - (memory * k).sum(-2)
        state = memory + k * (beta[:, t, :, None] * error).unsqueeze(-2)
        outputs.append((query[:, t, :, :, None] * state).sum(-2))
    return torch.stack(outputs, dim=1), state


def chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    *,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    cu_seqlens=None,
):
    """Run the equivalent serial recurrence. State uses FP32, or FP64 for gradcheck."""
    dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    q, k, v, g, beta = (x.to(dtype) for x in (query, key, value, g, beta))
    if use_qk_l2norm_in_kernel:
        q, k = (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6) for x in (q, k))
    q = q * (q.size(-1) ** -0.5)
    state = initial_state.to(dtype) if initial_state is not None else None
    if cu_seqlens is None:
        result, state = _segment(q, k, v, g, beta, state)
    else:
        bounds = cu_seqlens.tolist()
        segments = []
        for i, (start, end) in enumerate(itertools.pairwise(bounds)):
            current = state[i : i + 1] if state is not None else None
            segments.append(_segment(*(x[:, start:end] for x in (q, k, v, g, beta)), current))
        result = torch.cat([out for out, _ in segments], dim=1)
        state = torch.cat([final for _, final in segments]) if output_final_state else None
    return result.to(query.dtype), state if output_final_state else None
