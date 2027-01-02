"""Qwen3.5 gated delta rule. Optional FLA kernels are imported on first CUDA use."""

import torch

from .reference.gdn import chunk_gated_delta_rule as _torch_gdn


def _check_inputs(x, *others):
    if not x.is_floating_point() or any(not t.is_floating_point() for t in others if t is not None):
        raise TypeError("Model operator inputs must be floating point tensors")
    if any(t.device != x.device for t in others if t is not None):
        raise ValueError("All model operator inputs must be on the same device")


def _check_offsets(cu_seqlens, x, length):
    if cu_seqlens is None:
        return
    if x.size(0) != 1 or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError("Packed input requires batch size 1 and a vector of cumulative lengths")
    if cu_seqlens.device != x.device or cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError("cu_seqlens must contain int32 or int64 offsets on the input device")
    valid = (cu_seqlens[0] == 0) & (cu_seqlens[-1] == length) & (cu_seqlens[1:] > cu_seqlens[:-1]).all()
    if x.is_cuda:
        torch._assert_async(valid, "Invalid cu_seqlens")
    elif not valid:
        raise ValueError("cu_seqlens must increase strictly from zero to the input length")


def _use_fla(backend, supported):
    if backend not in ("auto", "torch", "fla"):
        raise ValueError("backend must be auto, torch or fla")
    if backend == "fla" and not supported:
        raise ValueError("Unsupported CUDA shape or dtype for the FLA backend")
    return supported and backend != "torch"


def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    backend: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute GDN for [B,T,H,K] Q/K, [B,T,HV,V] values and [B,T,HV] log decay and beta.

    HV must be a multiple of H. State has shape [N,HV,K,V], where N is B or
    the number of independent packed sequences. The reference path implements
    the same recurrence using standard autograd for small inputs.
    """
    _check_inputs(query, key, value, g, beta, initial_state)
    if query.ndim != 4 or key.shape != query.shape or value.ndim != 4 or value.shape[:2] != query.shape[:2]:
        raise ValueError("Expected Q/K [B,T,H,K] and values [B,T,HV,V]")
    if query.numel() == 0 or value.numel() == 0 or value.size(2) % query.size(2):
        raise ValueError("GDN requires nonempty dimensions and a multiple of the query head count")
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError("Q, K, V must use one dtype")
    if g.shape != value.shape[:-1] or beta.shape != g.shape:
        raise ValueError("Expected log decay and beta with shape [B,T,HV]")
    _check_offsets(cu_seqlens, query, query.size(1))
    n = query.size(0) if cu_seqlens is None else cu_seqlens.numel() - 1
    if initial_state is not None and initial_state.shape != (n, value.size(2), query.size(-1), value.size(-1)):
        raise ValueError("Expected initial_state [N,HV,K,V]")
    impl = _torch_gdn
    supported = query.is_cuda and query.dtype in (torch.float16, torch.bfloat16) and query.size(-1) <= 256
    if _use_fla(backend, supported):
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule as impl
        except ImportError:
            if backend == "fla":
                raise
    return impl(
        query,
        key,
        value,
        g,
        beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens,
    )
