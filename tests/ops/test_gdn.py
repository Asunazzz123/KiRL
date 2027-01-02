"""Gated DeltaNet training operators: recurrence, packed boundaries and gradients."""

from copy import deepcopy
from importlib.util import find_spec

import pytest
import torch

from kirl.ops.causal_conv1d import causal_conv1d
from kirl.ops.gated_norm import rms_norm_gated
from kirl.ops.gdn import chunk_gated_delta_rule
from kirl.ops.qwen35 import configure_qwen35_ops


def _inputs(batch, length, *, heads=2, width=3, dtype=torch.float64, device="cpu"):
    torch.manual_seed(17)

    def draw(*shape):
        return torch.randn(*shape, dtype=dtype, device=device)

    return (
        draw(batch, length, 1, width),
        draw(batch, length, 1, width),
        draw(batch, length, heads, width),
        -draw(batch, length, heads).abs(),
        draw(batch, length, heads).sigmoid(),
        draw(batch, heads, width, width),
    )


def _gdn(q, k, v, g, b, state, **kw):
    return chunk_gated_delta_rule(
        q, k, v, g, b, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True, **kw
    )


def test_recurrence_gradients_and_cache_continuation():
    inputs = tuple(x.requires_grad_() for x in _inputs(1, 3))
    assert torch.autograd.gradcheck(_gdn, inputs, fast_mode=True)
    first, state = _gdn(*(x[:, :1] for x in inputs[:-1]), inputs[-1])
    rest, end = _gdn(*(x[:, 1:] for x in inputs[:-1]), state)
    full, target = _gdn(*inputs)
    torch.testing.assert_close(torch.cat((first, rest), dim=1), full)
    torch.testing.assert_close(end, target)
    assert end.shape == (1, 2, 3, 3)
    assert chunk_gated_delta_rule(*inputs[:-1])[1] is None


def test_packed_gdn_and_causal_conv_reset_each_sequence():
    q, k, v, g, beta, _ = _inputs(1, 6)
    offsets = torch.tensor([0, 2, 6], dtype=torch.int32)
    initial = torch.randn(2, 2, 3, 3, dtype=q.dtype)
    packed, final = _gdn(q, k, v, g, beta, initial, cu_seqlens=offsets)
    # W=3 makes any cross-boundary leak visible in the second sequence.
    x = torch.arange(12.0).reshape(1, 2, 6).requires_grad_()
    w = torch.ones(2, 3, requires_grad=True)
    convolved = causal_conv1d(x, w, cu_seqlens=offsets)
    torch.testing.assert_close(convolved[0, 0], torch.tensor([0.0, 1.0, 2.0, 5.0, 9.0, 12.0]))
    convolved[..., 2:].sum().backward()
    assert not x.grad[..., :2].count_nonzero()
    for i, region in enumerate((slice(0, 2), slice(2, 6))):
        out, state = _gdn(*(t[:, region] for t in (q, k, v, g, beta)), initial[i : i + 1])
        torch.testing.assert_close(packed[:, region], out)
        torch.testing.assert_close(final[i : i + 1], state)


def test_convolution_and_gate_gradients():
    x = torch.randn(1, 2, 3, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(2, 4, dtype=x.dtype, requires_grad=True)
    bias = torch.randn(2, dtype=x.dtype, requires_grad=True)
    assert torch.autograd.gradcheck(lambda *a: causal_conv1d(*a, activation="silu"), (x, weight, bias), fast_mode=True)
    gate = torch.randn_like(x, requires_grad=True)
    norm = torch.randn(3, dtype=x.dtype, requires_grad=True)
    assert torch.autograd.gradcheck(rms_norm_gated, (x, gate, norm), fast_mode=True)


def test_invalid_inputs_fail_before_dispatch():
    q, k, v, g, b, h = _inputs(1, 4)
    for offsets in ([0, 2, 3], [0, 3, 3, 4], [1, 2, 4], [0, 6, 4]):
        with pytest.raises(ValueError, match="cu_seqlens"):
            chunk_gated_delta_rule(q, k, v, g, b, cu_seqlens=torch.tensor(offsets))
    with pytest.raises(ValueError, match="initial_state"):
        _gdn(q, k, v, g, b, h[:, :1])
    with pytest.raises(ValueError, match="CUDA"):
        _gdn(q, k, v, g, b, h, backend="fla")
    with pytest.raises(ValueError, match="activation"):
        causal_conv1d(torch.ones(1, 2, 3), torch.ones(2, 4), activation="relu")
    with pytest.raises(ValueError, match="gate"):
        rms_norm_gated(q, k[..., :1], h.flatten())
    with pytest.raises(ValueError, match="Qwen3.5"):
        configure_qwen35_ops(torch.nn.Linear(2, 3))


def _layer(device="cpu", dtype=torch.float32):
    qwen = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"],
    )
    torch.manual_seed(3)
    return qwen.Qwen3_5GatedDeltaNet(config, 0).to(device=device, dtype=dtype)


def test_qwen_auto_packed_segments_are_independent():
    layer = _layer()
    x = torch.randn(1, 7, 64)
    configure_qwen35_ops(layer, "auto")
    packed = layer(x, cu_seq_lens_q=torch.tensor([0, 3, 7], dtype=torch.int32))
    configure_qwen35_ops(layer, "torch")
    expected = torch.cat((layer(x[:, :3]), layer(x[:, 3:])), dim=1)
    torch.testing.assert_close(packed, expected)


def test_qwen_binding_is_per_model_and_survives_deepcopy():
    original = _layer()
    layer = deepcopy(original)
    identities = {k: id(p) for k, p in layer.named_parameters()}
    assert configure_qwen35_ops(layer, "torch") == 1
    assert configure_qwen35_ops(layer, "torch") == 1
    assert layer.state_dict().keys() == original.state_dict().keys()
    assert {k: id(p) for k, p in layer.named_parameters()} == identities
    assert "forward" not in vars(original) and "forward" not in vars(original.norm)
    x = torch.randn(2, 7, 64)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]])
    clone = deepcopy(layer)
    assert clone.forward.__self__ is clone and clone.norm.forward.__self__ is clone.norm
    torch.testing.assert_close(layer(x, attention_mask=mask), clone(x, attention_mask=mask))
    clone(x, attention_mask=mask).sum().backward()
    assert clone.norm.weight.grad is not None and clone.in_proj_qkv.weight.grad is not None
    assert all(p.grad is None for p in layer.parameters())
    configure_qwen35_ops(layer, "hf")
    assert layer.forward.__func__ is original.forward.__func__
    assert layer.norm.forward.__func__ is original.norm.forward.__func__


@pytest.mark.skipif(
    find_spec("fla") is not None or find_spec("causal_conv1d") is not None,
    reason="Requires HF's native CPU fallback",
)
def test_qwen_torch_matches_transformers():
    layer = _layer()
    reference = deepcopy(layer)
    configure_qwen35_ops(layer, "torch")
    x = torch.randn(2, 8, 64)
    actual, expected = layer(x), reference(x)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    actual.sum().backward()
    expected.sum().backward()
    for p, r in zip(layer.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, r.grad, rtol=2e-4, atol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available() or find_spec("fla") is None, reason="Needs CUDA with FLA")
def test_qwen_fla_forward_and_gradients():
    accelerated = _layer("cuda", torch.bfloat16)
    reference = deepcopy(accelerated)
    configure_qwen35_ops(reference, "torch")
    configure_qwen35_ops(accelerated, "fla")
    x = torch.randn(2, 65, 64, device="cuda", dtype=torch.bfloat16)
    upstream = torch.randn_like(x)
    actual, expected = accelerated(x), reference(x)
    torch.testing.assert_close(actual, expected, atol=0.035, rtol=0.04)
    actual.backward(upstream)
    expected.backward(upstream)
    for (name, p), r in zip(accelerated.named_parameters(), reference.parameters(), strict=True):
        assert torch.isfinite(p.grad).all(), name
        error = (p.grad.float() - r.grad.float()).norm() / r.grad.float().norm().clamp_min(1e-6)
        assert error < 0.06, (name, error)


@pytest.mark.skipif(not torch.cuda.is_available() or find_spec("causal_conv1d") is None, reason="Needs causal-conv1d")
def test_native_causal_conv1d_forward_and_gradients():
    x = torch.randn(2, 17, 64, device="cuda", dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
    w = torch.randn(64, 4, device=x.device, dtype=x.dtype, requires_grad=True)
    a, b = [causal_conv1d(x, w, activation="silu", backend=backend) for backend in ("torch", "causal_conv1d")]
    grad = torch.randn_like(a)
    torch.testing.assert_close(a, b, atol=0.03, rtol=0.03)
    torch.testing.assert_close(
        torch.autograd.grad(a, (x, w), grad), torch.autograd.grad(b, (x, w), grad), atol=0.08, rtol=0.05
    )
