"""Microbenchmarks for per-token policy statistics and terminal GAE."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from kirl.ops import entropy, gae, logprob, logprob_entropy, resolve_backend


def measure(call, device, warmup, iterations):
    for _ in range(warmup):
        call()
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    # Measure synchronous call latency, including Python dispatch and any input copies.
    for _ in range(iterations):
        start = time.perf_counter()
        call()
        if cuda:
            torch.cuda.synchronize(device)
        samples.append(1e3 * (time.perf_counter() - start))
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "peak_extra_mib": (torch.cuda.max_memory_allocated(device) - before) / 2**20 if cuda else None,
    }


def run(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
    torch.manual_seed(args.seed)
    shape = (args.batch, args.length)
    report = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": torch.__version__,
        "args": {k: v for k, v in vars(args).items() if k != "output"},
        "results": [],
    }
    if set(args.ops) != {"gae"}:
        full = torch.randn(
            args.batch, args.length + args.offset, args.vocab, device=device, dtype=getattr(torch, args.dtype)
        )
        logits = full[:, args.offset :, :].detach().requires_grad_()
        actions = torch.randint(args.vocab, shape, device=device)
        upstream = torch.randn(*shape, device=device)
    rewards = torch.randn(*shape, device=device)
    values = torch.randn_like(rewards)
    mask = torch.rand(*shape, device=device) > 0.1

    for op in args.ops:
        for backend in args.backends:
            if backend == "eager" and op == "gae":
                continue
            chosen = backend if backend == "eager" else resolve_backend(rewards if op == "gae" else logits, backend)

            def score(op=op, backend=backend):
                if op == "gae":
                    return gae(rewards, values, mask, backend=backend)
                if backend == "eager":
                    # Original dense PPO scoring, for finite logits.
                    dist = logits.float().log_softmax(-1)
                    lp = dist.gather(-1, actions.unsqueeze(-1)).squeeze(-1) if op != "entropy" else None
                    h = -(dist.exp() * dist).sum(-1) if op != "logprob" else None
                    return tuple(v for v in (lp, h) if v is not None)
                if op == "logprob":
                    return (logprob(logits, actions, backend=backend),)
                if op == "entropy":
                    return (entropy(logits, backend=backend),)
                return logprob_entropy(logits, actions, backend=backend)

            def training_step(score=score):
                outs = score()
                torch.autograd.grad(outs, logits, (upstream,) * len(outs))

            for mode in ["forward"] if op == "gae" else ["forward", "forward_backward"]:
                fn = torch.no_grad()(score) if mode == "forward" else training_step
                row = {
                    "operator": op,
                    "backend": chosen,
                    "mode": mode,
                    **measure(fn, device, args.warmup, args.iterations),
                }
                report["results"].append(row)
                print(json.dumps(row), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--offset", type=int, default=0, help="Extra prompt rows sliced off each batch item")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument(
        "--backends", nargs="+", choices=["eager", "auto", "torch", "cuda", "triton"], default=["eager", "auto"]
    )
    p.add_argument("--ops", nargs="+", choices=["logprob", "entropy", "fused", "gae"], default=["fused", "gae"])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if min(args.batch, args.length, args.vocab, args.iterations) < 1 or min(args.offset, args.warmup) < 0:
        p.error("batch, length, vocab and iterations must be positive, offset and warmup nonnegative")
    report = run(args)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
