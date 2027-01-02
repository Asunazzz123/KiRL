"""Time one Qwen3.5 GatedDeltaNet layer with reproducible, synthetic inputs.

Run one backend per process, e.g. from the KiRL root:
    PYTHONPATH=. .venv/bin/python benchmark/ops/bench_gdn.py --backend torch
    PYTHONPATH=. .venv/bin/python benchmark/ops/bench_gdn.py --model /path/to/qwen \
        --device cuda --backend fla --batch 8 --length 256 --warmup 5 --iterations 20

The model directory supplies dimensions only. No model checkpoint is loaded.
"""

import argparse
import hashlib
import json
import statistics
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from transformers import AutoConfig

from kirl.ops import configure_qwen35_ops


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def make_layer(args):
    if args.model is None:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

        config = Qwen3_5TextConfig(
            hidden_size=64,
            intermediate_size=128,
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
    else:
        config = AutoConfig.from_pretrained(str(args.model), local_files_only=True).get_text_config()
    if config.model_type == "qwen3_5_text":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet as Layer
    elif config.model_type == "qwen3_5_moe_text":
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet as Layer
    else:
        raise ValueError(f"Expected a Qwen3.5 model directory, got {config.model_type}")

    # Seed after the optional imports. Generate all random inputs on the CPU.
    torch.manual_seed(args.seed)
    layer = Layer(config, config.layer_types.index("linear_attention"))
    with torch.no_grad():
        # A_log is initialized from log(U[0,16]). Exclude a potential zero.
        layer.A_log.uniform_(0.1, 16).log_()
    if args.backend != "hf" and configure_qwen35_ops(layer, backend=args.backend) != 1:
        raise RuntimeError("Expected exactly one Qwen3.5 GDN layer")
    shape = (args.batch, args.length, config.hidden_size)
    return layer, torch.randn(shape), torch.randn(shape)


def fingerprint(tensors):
    digest = hashlib.sha256()
    for t in tensors:
        if not torch.isfinite(t).all():
            raise ValueError("Non-finite benchmark input or weight")
        digest.update(t.detach().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def measure(layer, x, upstream, *, train, warmup, iterations):
    cuda = x.is_cuda
    layer.train(train)
    times, peaks = [], []
    if cuda:
        marks = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for i in range(warmup + iterations):
        layer.zero_grad(set_to_none=True)
        x.grad = None
        if cuda:
            torch.cuda.synchronize(x.device)
            base = torch.cuda.memory_allocated(x.device)
            torch.cuda.reset_peak_memory_stats(x.device)
        with torch.set_grad_enabled(train):
            if cuda:
                marks[0].record()
            else:
                t0 = time.perf_counter()
            y = layer(x)
            if cuda:
                marks[1].record()
            else:
                t1 = time.perf_counter()
            if train:
                y.backward(upstream)
                if cuda:
                    marks[2].record()
                else:
                    t2 = time.perf_counter()
        if cuda:
            marks[2 if train else 1].synchronize()
            forward = marks[0].elapsed_time(marks[1])
            backward = marks[1].elapsed_time(marks[2]) if train else 0
            if i >= warmup:
                peaks.append(torch.cuda.max_memory_allocated(x.device) - base)
        else:
            forward = (t1 - t0) * 1e3
            backward = (t2 - t1) * 1e3 if train else 0
        if i >= warmup:
            times.append((forward, backward))
        if i + 1 < warmup + iterations:
            del y

    # Inspect only after timing. Do not include metric reductions in allocator peaks.
    if not torch.isfinite(y).all():
        raise RuntimeError("Non-finite GDN output")
    total = [f + b for f, b in times]
    result = {
        "forward_ms": statistics.mean(f for f, _ in times),
        "backward_ms": statistics.mean(b for _, b in times) if train else None,
        "total_ms": statistics.mean(total),
        "median_total_ms": statistics.median(total),
        "peak_extra_bytes": max(peaks) if cuda else None,
        "output_rms": y.detach().float().square().mean().sqrt().item(),
        "samples_ms": times,
    }
    if train:
        for name, t in [("input", x), *layer.named_parameters()]:
            if t.grad is None or not torch.isfinite(t.grad).all():
                raise RuntimeError(f"Missing or non-finite gradient in {name}")
        result["input_grad_rms"] = x.grad.float().square().mean().sqrt().item()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="Local HF Qwen3.5 directory. Omit for a tiny test layer.")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--backend", choices=["hf", "torch", "fla", "auto"], default="hf")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--length", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if min(args.batch, args.length, args.iterations) < 1 or args.warmup < 0:
        p.error("batch, length and iterations must be positive, warmup must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    dtype = getattr(torch, args.dtype or ("bfloat16" if args.device == "cuda" else "float32"))
    layer, x, upstream = make_layer(args)
    layer, x, upstream = layer.to(dtype), x.to(dtype), upstream.to(dtype)
    report = {
        "backend": args.backend,
        "model": str(args.model) if args.model else "tiny",
        "layer": type(layer).__name__,
        "parameters": sum(t.numel() for t in layer.parameters()),
        "weights_sha256": fingerprint(layer.parameters()),
        "inputs_sha256": fingerprint([x, upstream]),
        "shape": list(x.shape),
        "seed": args.seed,
        "dtype": str(dtype),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "packages": {
            pkg: package_version(pkg)
            for pkg in ("torch", "transformers", "triton", "flash-linear-attention", "causal-conv1d")
        },
        "warmup": args.warmup,
        "iterations": args.iterations,
    }
    layer = layer.to(args.device)
    x = x.to(args.device).requires_grad_()
    upstream = upstream.to(args.device)
    for name, train in (("no_grad", False), ("training", True)):
        report[name] = measure(layer, x, upstream, train=train, warmup=args.warmup, iterations=args.iterations)
    text = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
