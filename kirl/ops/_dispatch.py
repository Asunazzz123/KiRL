"""Lazy kernel selection. Importing KiRL never compiles code or probes CUDA."""

import os
from importlib.util import find_spec
from pathlib import Path

import torch


def _registered():
    return all(hasattr(torch.ops.kirl, op) for op in ("logprob_entropy", "logprob_entropy_backward", "gae"))


def load_cuda_ops(path: str | Path | None = None) -> None:
    """Load an explicitly built, trusted libkirl_ops.so once per process."""
    if _registered():
        return
    path = path or os.environ.get("KIRL_OPS_LIBRARY")
    if not path:
        raise RuntimeError("Build kirl/csrc and set KIRL_OPS_LIBRARY to the resulting libkirl_ops.so")
    torch.ops.load_library(str(Path(path).expanduser().resolve(strict=True)))
    if not _registered():
        raise RuntimeError(f"{path} did not register the KiRL CUDA operators")


def resolve_backend(tensor: torch.Tensor, backend: str | None = None) -> str:
    """Resolve a scoring/GAE backend without silently falling back in forced mode."""
    choice = os.environ.get("KIRL_OPS_BACKEND", "auto") if backend is None else backend
    if choice not in ("auto", "torch", "cuda", "triton"):
        raise ValueError("backend must be auto, torch, cuda or triton")
    if choice == "torch":
        return "torch"
    if not tensor.is_cuda or tensor.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        if choice == "auto":
            return "torch"
        raise ValueError(f"{choice} requires a CUDA tensor with dtype float32, bfloat16 or float16")
    if choice == "cuda" or (choice == "auto" and (_registered() or os.environ.get("KIRL_OPS_LIBRARY"))):
        load_cuda_ops()
        return "cuda"
    if find_spec("triton") is not None and torch.cuda.get_device_capability(tensor)[0] >= 8:
        return "triton"
    if choice == "triton":
        raise RuntimeError("The Triton backend requires Triton and a CUDA device with compute capability >= 8.0")
    return "torch"


def kernels(backend: str):
    if backend == "triton":
        from . import triton

        return triton
    if backend == "cuda":
        return torch.ops.kirl
    raise ValueError(f"No accelerated kernels for {backend}")
