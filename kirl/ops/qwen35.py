"""Opt in to KiRL kernels on specific Qwen3.5 layers before distributed wrapping."""

import inspect
from functools import partial
from types import FunctionType, MethodType

from torch import nn

from .causal_conv1d import causal_conv1d
from .gated_norm import rms_norm_gated
from .gdn import chunk_gated_delta_rule

_LAYERS = {
    "transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5GatedDeltaNet",
    "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.Qwen3_5MoeGatedDeltaNet",
}


def _conv(x, weight, bias, activation, *, backend, cu_seq_lens_q=None, seq_idx=None, **_):
    if seq_idx is not None and cu_seq_lens_q is None:
        raise ValueError("Packed Qwen3.5 inputs require cu_seq_lens_q for both convolution and GDN")
    return causal_conv1d(x, weight, bias, activation, backend=backend, cu_seqlens=cu_seq_lens_q)


def _gdn(q, k, v, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel, cu_seqlens, *, backend, **_):
    return chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        backend=backend,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens,
    )


def _norm(self, hidden_states, gate):
    return rms_norm_gated(hidden_states, gate, self.weight, self.variance_epsilon, backend=self._kirl_gdn_backend)


def _auto_gdn(*args, hf, **kwargs):
    # HF's dense PyTorch fallback cannot reset state at packed sequence boundaries.
    if kwargs.get("cu_seqlens") is not None:
        return _gdn(*args, backend="auto", **kwargs)
    return hf(*args, **kwargs)


def _forward(layer_type, backend):
    # Transformers 5.22 resolves the two training kernels by module global name.
    # Keep its projection, cache and mask logic, but isolate the kernel bindings
    # in a private namespace. Never mutate the imported module or its classes.
    from transformers.integrations.accelerate import force_accelerate_hooks

    source = inspect.unwrap(layer_type.forward)
    required = {"causal_conv1d_fn", "torch_chunk_gated_delta_rule"}
    if not isinstance(source, FunctionType) or not required.issubset(source.__code__.co_names):
        raise RuntimeError("Unsupported Transformers Qwen3.5 forward. Expected the 5.22 training kernel interface.")
    namespace = source.__globals__.copy()
    namespace["causal_conv1d_fn"] = partial(_conv, backend=backend)
    if backend == "auto":
        namespace["torch_chunk_gated_delta_rule"] = partial(_auto_gdn, hf=namespace["torch_chunk_gated_delta_rule"])
    else:
        namespace["torch_chunk_gated_delta_rule"] = partial(_gdn, backend=backend)
    forward = FunctionType(source.__code__, namespace, source.__name__, source.__defaults__, source.__closure__)
    forward.__kwdefaults__ = source.__kwdefaults__
    return force_accelerate_hooks("conv1d")(forward)


def configure_qwen35_ops(model: nn.Module, backend: str = "auto") -> int:
    """Select kernels on this model only. Call after loading and before FSDP/compilation.

    "hf" restores the class methods. "auto" keeps HF's dense GDN dispatch and
    auto-selects KiRL convolution and norm kernels. "torch" forces KiRL's
    small-input reference, and "fla" forces FLA for all three operations.
    The returned count is the number of dense or MoE GDN layers found.
    """
    if backend not in ("auto", "torch", "fla", "hf"):
        raise ValueError("Qwen3.5 backend must be auto, torch, fla or hf")
    layers = [m for m in model.modules() if f"{type(m).__module__}.{type(m).__name__}" in _LAYERS]
    if not layers:
        raise ValueError("No supported Transformers Qwen3.5 GatedDeltaNet layers found")
    # Preflight every layer so a failed configuration cannot leave half the
    # decoder modified. Instance methods rebind to the correct owner on deepcopy.
    bindings = {}
    for layer in layers:
        norm = getattr(layer, "norm", None)
        if not hasattr(norm, "variance_epsilon") or getattr(norm, "activation", None) != "silu":
            raise RuntimeError("Unsupported Qwen3.5 gated norm. Expected the Transformers 5.22 SiLU norm.")
        if not hasattr(norm, "_kirl_gdn_backend") and ("forward" in vars(layer) or "forward" in vars(norm)):
            raise RuntimeError("Configure Qwen3.5 operators before installing other forward wrappers")
        if backend != "hf" and type(layer) not in bindings:
            bindings[type(layer)] = _forward(type(layer), backend)
    for layer in layers:
        if backend == "hf":
            if hasattr(layer.norm, "_kirl_gdn_backend"):
                del layer.forward, layer.norm.forward, layer.norm._kirl_gdn_backend
        else:
            layer.forward = MethodType(bindings[type(layer)], layer)
            layer.norm._kirl_gdn_backend = backend
            layer.norm.forward = MethodType(_norm, layer.norm)
    return len(layers)
