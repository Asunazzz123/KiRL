"""Reduce vocabulary tiles once for both sampled log probabilities and entropy."""

import torch
import triton
import triton.language as tl

from .entropy import entropy_gradient, shifted_moment


def _layout(logits):
    # A slice such as full[:, prompt_width - 1 : -1] has a gap between
    # responses. Flatten only the row indices, never the underlying logits.
    if logits.ndim == 2:
        rows, width = logits.shape
        length, gap = 1, None
    elif logits.ndim == 3:
        batch, length, width = logits.shape
        rows = batch * length
        gap = logits.stride(0) - length * logits.stride(1)
        if not gap or batch == 1:
            length, gap = 1, None
    else:
        raise ValueError("Triton logits must have shape [N, V] or [B, T, V]")
    return rows, width, (logits.stride(-2), logits.stride(-1), length, gap)


@triton.jit
def _row_ptr(logits, row, stride_row, length, gap):
    offset = row * stride_row
    # Triton specializes None, so a dense or ordinary 2D input has no division.
    if gap is not None:
        offset += (row // length) * gap
    return logits + offset


@triton.jit
def _finish(
    logits,
    actions,
    logprob,
    entropy,
    row_stats,
    rows,
    row,
    stride,
    width,
    maximum,
    mass,
    moment,
    WITH_ENTROPY: tl.constexpr,
):
    log_mass = tl.log(mass)
    # Adding a large common offset to log_mass would round away its low bits.
    tl.store(row_stats + row, maximum)
    tl.store(row_stats + row + rows, log_mass)
    if actions is not None:
        index = tl.load(actions + row)
        valid = (index >= 0) & (index < width)
        selected = tl.load(logits + tl.where(valid, index, 0) * stride).to(tl.float32)
        tl.store(logprob + row, tl.where(valid, (selected - maximum) - log_mass, float("nan")))
    if WITH_ENTROPY:
        tl.store(entropy + row, log_mass - moment / mass)


@triton.jit
def _reduce_tiles(
    logits,
    actions,
    logprob,
    entropy,
    row_stats,
    rows,
    maxima,
    masses,
    moments,
    stride_row,
    stride_vocab,
    length,
    gap,
    width,
    tiles,
    BLOCK: tl.constexpr,
    MULTI: tl.constexpr,
    WITH_ENTROPY: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // tiles
    cols = (pid % tiles) * BLOCK + tl.arange(0, BLOCK)
    base = _row_ptr(logits, row, stride_row, length, gap)
    x = tl.load(base + cols * stride_vocab, mask=cols < width, other=-float("inf")).to(tl.float32)
    maximum = tl.max(x, axis=0)
    # An all -inf tile inside an otherwise valid row has zero mass.
    shifted = x - tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = tl.exp(shifted)
    mass = tl.sum(weights, axis=0)
    moment = 0.0
    if WITH_ENTROPY:
        moment = shifted_moment(weights, shifted)
    if MULTI:
        tl.store(maxima + pid, maximum)
        tl.store(masses + pid, mass)
        if WITH_ENTROPY:
            tl.store(moments + pid, moment)
    else:
        _finish(
            base,
            actions,
            logprob,
            entropy,
            row_stats,
            rows,
            row,
            stride_vocab,
            width,
            maximum,
            mass,
            moment,
            WITH_ENTROPY,
        )


@triton.jit
def _merge_tiles(
    logits,
    actions,
    logprob,
    entropy,
    row_stats,
    rows,
    maxima,
    masses,
    moments,
    stride_row,
    stride_vocab,
    length,
    gap,
    width,
    tiles,
    BLOCK: tl.constexpr,
    WITH_ENTROPY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    idx = row * tiles + cols
    m = tl.load(maxima + idx, cols < tiles, other=-float("inf"))
    z = tl.load(masses + idx, cols < tiles, other=0.0)
    maximum = tl.max(m, axis=0)
    delta = tl.where(m == -float("inf"), 0.0, m - maximum)
    scale = tl.exp(delta)
    mass = tl.sum(z * scale, axis=0)
    moment = 0.0
    if WITH_ENTROPY:
        # Change each tile's origin from m to maximum before accumulating.
        local = tl.load(moments + idx, cols < tiles, other=0.0)
        moment = tl.sum(tl.where(scale > 0.0, scale * (local + z * delta), 0.0), axis=0)
    _finish(
        _row_ptr(logits, row, stride_row, length, gap),
        actions,
        logprob,
        entropy,
        row_stats,
        rows,
        row,
        stride_vocab,
        width,
        maximum,
        mass,
        moment,
        WITH_ENTROPY,
    )


@triton.jit
def _backward(
    logits,
    actions,
    row_stats,
    rows,
    entropy,
    grad_logprob,
    grad_entropy,
    grad_logits,
    stride_row,
    stride_vocab,
    length,
    gap,
    width,
    tiles,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // tiles
    cols = (pid % tiles) * BLOCK + tl.arange(0, BLOCK)
    base = _row_ptr(logits, row, stride_row, length, gap)
    x = tl.load(base + cols * stride_vocab, cols < width, other=-float("inf"))
    maximum = tl.load(row_stats + row)
    log_mass = tl.load(row_stats + row + rows)
    log_p = (x.to(tl.float32) - maximum) - log_mass
    p = tl.exp(log_p)
    grad = tl.full((BLOCK,), 0.0, tl.float32)
    if grad_logprob is not None:
        selected = cols == tl.load(actions + row)
        grad = (selected.to(tl.float32) - p) * tl.load(grad_logprob + row)
    if grad_entropy is not None:
        grad += entropy_gradient(p, log_p, tl.load(entropy + row), tl.load(grad_entropy + row))
    tl.store(grad_logits + row * width + cols, grad, cols < width)


def forward(logits, actions, with_entropy):
    rows, width, layout = _layout(logits)
    if not width:
        raise ValueError("Vocabulary must be nonempty")
    block = max(32, min(4096, triton.next_power_of_2(width)))
    tiles = triton.cdiv(width, block)
    options = {"device": logits.device, "dtype": torch.float32}
    lp = torch.empty(rows if actions is not None else 0, **options)
    entropy = torch.empty(rows if with_entropy else 0, **options)
    row_stats = torch.empty((2, rows), **options)
    if rows:
        # Keep O(rows * tiles) scalars rather than the full softmax.
        partials = (None, None, None)
        if tiles > 1:
            maximum = torch.empty(rows * tiles, **options)
            mass = torch.empty_like(maximum)
            moment = torch.empty_like(maximum) if with_entropy else None
            partials = (maximum, mass, moment)
        args = (logits, actions, lp, entropy, row_stats, rows, *partials, *layout, width, tiles)
        with torch.cuda.device(logits.device):
            _reduce_tiles[(rows * tiles,)](*args, block, tiles > 1, with_entropy, num_warps=4)
            if tiles > 1:
                size = max(32, triton.next_power_of_2(tiles))
                _merge_tiles[(rows,)](*args, size, with_entropy, num_warps=1 if size <= 128 else 4)
    return lp, entropy, row_stats


def backward(logits, actions, row_stats, entropy, grad_logprob, grad_entropy):
    rows, width, layout = _layout(logits)
    grad = torch.empty_like(logits, memory_format=torch.contiguous_format)
    if rows and width:
        block = max(32, min(2048, triton.next_power_of_2(width)))
        tiles = triton.cdiv(width, block)
        with torch.cuda.device(logits.device):
            _backward[(rows * tiles,)](
                logits,
                actions,
                row_stats,
                rows,
                entropy,
                grad_logprob,
                grad_entropy,
                grad,
                *layout,
                width,
                tiles,
                block,
                num_warps=4,
            )
    return grad
