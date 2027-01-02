"""Check the public interface and all installed implementations against independent formulas."""

import importlib.util
import os

import pytest
import torch

from kirl.ops import entropy, gae, load_cuda_ops, logprob, logprob_entropy, resolve_backend


def _cases():
    yield "torch"
    if torch.cuda.is_available():
        if importlib.util.find_spec("triton") is not None:
            yield "triton"
        if os.environ.get("KIRL_OPS_LIBRARY"):
            yield "cuda"


@pytest.fixture(params=list(_cases()))
def impl(request):
    backend = request.param
    return backend, "cpu" if backend == "torch" else "cuda"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
# 4097 requires scalar loads. 4104 leaves one aligned BF16/FP16 pack in the last SM80 tile.
@pytest.mark.parametrize("vocab", [1, 31, 4096, 4097, 4104, 248320])
def test_fused_logprob_entropy(impl, vocab, dtype):
    backend, device = impl
    torch.manual_seed(426)
    # Prompt slicing produces gaps between each example's response rows.
    x = torch.randn(2, 4, vocab, device=device, dtype=dtype, requires_grad=True)
    y = x[:, 1:-1]
    a = torch.tensor([[0, vocab - 1], [vocab // 2, 0]], device=device)
    lp, ent = logprob_entropy(y, a, backend=backend)
    assert lp.dtype == ent.dtype == torch.float32
    z = y.float().log_softmax(-1)
    ref_lp = z.gather(-1, a.unsqueeze(-1)).squeeze(-1)
    ref_ent = -(z.exp() * z).sum(-1)
    torch.testing.assert_close(lp, ref_lp, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(ent, ref_ent, atol=2e-5, rtol=1e-5)
    weights = torch.randn(2, 2, 2, device=device)
    grad = torch.autograd.grad((lp, ent), x, tuple(weights))[0]
    expected = torch.autograd.grad((ref_lp, ref_ent), x, tuple(weights))[0]
    torch.testing.assert_close(grad, expected, atol=2e-5, rtol=0.01 if dtype != torch.float32 else 2e-5)


@pytest.mark.parametrize("which", ["entropy", "logprob", "lp_only", "ent_only"])
def test_individual_or_unused_output(impl, which):
    backend, device = impl
    x = torch.randn(13, 5, device=device).T.requires_grad_()
    a = torch.arange(5, dtype=torch.int32, device=device)
    if which == "entropy":
        result = entropy(x, backend=backend)
    elif which == "logprob":
        result = logprob(x, a, backend=backend)
    else:
        result = logprob_entropy(x, a, backend=backend)[int(which == "ent_only")]
    ref = torch.distributions.Categorical(logits=x)
    want = ref.entropy() if which in ("entropy", "ent_only") else ref.log_prob(a)
    torch.testing.assert_close(result, want)
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), x)[0], torch.autograd.grad(want.sum(), x)[0], atol=2e-6, rtol=1e-5
    )


def test_zero_probability_full_tile_and_unaligned_storage(impl):
    backend, device = impl
    x = torch.full((2 * 8192 + 1,), -torch.inf, device=device)[1:].view(2, 8192)
    x[:, -2:] = 0
    x.requires_grad_()
    a = torch.full((2,), 8191, device=device)
    lp, h = logprob_entropy(x, a, backend=backend)
    expected = torch.full_like(lp, 2).log()
    torch.testing.assert_close(lp, -expected)
    torch.testing.assert_close(h, expected)
    (lp + h).sum().backward()
    expected_grad = torch.zeros_like(x)
    expected_grad[:, -2] = -0.5
    expected_grad[:, -1] = 0.5
    torch.testing.assert_close(x.grad, expected_grad, atol=0, rtol=1e-6)


def test_unaligned_batch_stride_and_gradient(impl):
    backend, device = impl
    # Contiguous vocabulary rows, but an odd batch stride prohibits vector loads.
    x = torch.randn(2 * 8193, device=device).as_strided((2, 2, 4096), (8193, 4096, 1)).requires_grad_()
    ids = torch.tensor([[0, 4095], [7, 3481]], device=device)
    actual = logprob_entropy(x, ids, backend=backend)
    expected = logprob_entropy(x, ids, backend="torch")
    torch.testing.assert_close(actual, expected)
    got = torch.autograd.grad(sum(t.sum() for t in actual), x)[0]
    want = torch.autograd.grad(sum(t.sum() for t in expected), x)[0]
    torch.testing.assert_close(got, want)


def test_empty_and_scalar_outputs(impl):
    backend, device = impl
    x = torch.empty(3, 0, 7, device=device, requires_grad=True)
    a = torch.empty(3, 0, dtype=torch.long, device=device)
    lp, h = logprob_entropy(x, a, backend=backend)
    assert lp.shape == h.shape == a.shape
    (lp + h).sum().backward()
    x = torch.tensor([-1.0, 3.0], device=device)
    assert logprob(x, torch.tensor(1, device=device), backend=backend).ndim == 0
    assert entropy(x, backend=backend).ndim == 0


def test_reference_gradcheck():
    x = torch.randn(4, 13, dtype=torch.float64, requires_grad=True)
    a = torch.arange(4)
    assert torch.autograd.gradcheck(lambda y: logprob_entropy(y, a, backend="torch"), (x,), fast_mode=True)


@pytest.mark.parametrize("width", [2, 4096, 8193])
def test_backward_ignores_large_common_offset(impl, width):
    backend, device = impl
    # float32 cannot represent 1e8 + log(2) separately from 1e8.
    x = torch.full((2, width), 1e8, device=device, requires_grad=True)
    ids = torch.tensor([0, width - 1], device=device)
    lp, h = logprob_entropy(x, ids, backend=backend)
    target = torch.full_like(h, width).log()
    torch.testing.assert_close(lp, -target)
    torch.testing.assert_close(h, target)
    expected = torch.full_like(x, -1 / width)
    expected[0, 0] += 1
    expected[1, -1] += 1
    torch.testing.assert_close(torch.autograd.grad((lp + h).sum(), x)[0], expected, rtol=2e-5, atol=1e-6)


@pytest.mark.parametrize("length", [0, 1, 31, 33, 128, 1031, 2049])
@pytest.mark.parametrize("gamma,lam", [(0.0, 1.0), (0.99, 0.95), (1.0, 1.0)])
def test_segmented_gae(impl, length, gamma, lam):
    backend, device = impl
    torch.manual_seed(254)
    r, v = torch.randn(2, 4, length * 2)[:, :, ::2].unbind()
    mask = torch.rand_like(r) > 0.18
    mask[0] = False
    mask[1] = True
    r[~mask] = torch.nan
    v[~mask] = torch.nan
    adv, returns = gae(r.to(device), v.to(device).requires_grad_(), mask.to(device), gamma, lam, backend=backend)
    assert not adv.requires_grad and not returns.requires_grad
    # Independent CPU oracle, accumulating in double precision.
    expected = torch.zeros(4, length, dtype=torch.double)
    base = v.double().masked_fill(~mask, 0.0)
    for t in range(length - 1, -1, -1):
        next_adv = expected[:, t + 1] if t + 1 < length else 0.0
        next_value = base[:, t + 1] if t + 1 < length else 0.0
        expected[:, t] = torch.where(
            mask[:, t], r[:, t].double() + gamma * (next_value + lam * next_adv) - base[:, t], 0.0
        )
    for got, want in ((adv, expected), (returns, expected + base)):
        assert got.dtype == torch.float32 and got.shape == r.shape
        torch.testing.assert_close(got.cpu(), want.float(), atol=1e-4, rtol=2e-5)
        assert not got.cpu()[~mask].count_nonzero()


def test_backend_selection_and_validation(monkeypatch):
    x = torch.randn(2, 4)
    a = torch.zeros(2, dtype=torch.long)
    assert resolve_backend(x, "auto") == "torch"
    monkeypatch.setenv("KIRL_OPS_BACKEND", "invalid")
    with pytest.raises(ValueError, match="backend"):
        entropy(x)
    assert entropy(x, backend="torch").shape == (2,)
    monkeypatch.delenv("KIRL_OPS_BACKEND")
    for name in ["triton", "cuda"]:
        with pytest.raises(ValueError, match="CUDA"):
            logprob(x, a, backend=name)
    with pytest.raises(TypeError):
        logprob(x, a.float())
    with pytest.raises(ValueError):
        logprob(x, a[1:])
    with pytest.raises(ValueError):
        entropy(x[:, :0])
    with pytest.raises(ValueError):
        gae(x, x.t(), x)
    with pytest.raises(ValueError):
        gae(x, x, x, 1.1)


@pytest.mark.skipif(not torch.cuda.is_available() or not os.getenv("KIRL_OPS_LIBRARY"), reason="native CUDA required")
def test_raw_cuda_contract_and_current_stream():
    load_cuda_ops()
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(32, 1024, device="cuda")
        a = torch.arange(32, device="cuda")
        with pytest.raises(RuntimeError):
            torch.ops.kirl.logprob_entropy(x, a.int(), False)
        with pytest.raises(RuntimeError):
            torch.ops.kirl.logprob_entropy(x.t(), a, False)
        out = torch.ops.kirl.logprob_entropy(x, a, False)
        torch.testing.assert_close(out[0], logprob(x, a, backend="torch"))
        assert out[1].numel() == 0
        maximum, log_mass = out[2].unbind()
        torch.testing.assert_close(maximum, x.amax(-1))
        torch.testing.assert_close(log_mass, (x - maximum[:, None]).logsumexp(-1))
