"""Two-GPU PPO feasibility experiment. Run via torchrun from the repo root."""

import argparse
import json
import os
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule
from transformers import TrainerCallback

from examples.qwen35_rl.training import experiment_config, load_model
from kirl.algorithms.ppo import PPOTrainer
from kirl.datasets import BaseDataset
from kirl.pipeline.models import load_tokenizer
from kirl.pipeline.train import train_ppo
from kirl.profiler.probe import NullProbe


def local(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def footprint(tensors):
    sizes = Counter()
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            shard = local(tensor)
            sizes[f"{shard.device.type}/{shard.dtype}"] += shard.nbytes
    return dict(sizes)


def sample(module):
    return {name: local(p.detach()).flatten()[:64].cpu().clone() for name, p in module.named_parameters()}


def reshard_reference(reference):
    for module in reversed(list(reference.modules())):
        if isinstance(module, FSDPModule):
            module.reshard()


class Audit(NullProbe, TrainerCallback):
    """Synchronize at non-overlapping boundaries. Device usage includes all processes."""

    phases = frozenset(
        {
            "fsdp.wrap",
            "weight_sync.initial",
            "ppo.rollout",
            "ppo.reward",
            "ppo.old_values",
            "ppo.old_log_prob",
            "ppo.reference_forward",
            "reference.reshard",
            "train.microstep",
            "train.optimizer",
            "weight_sync",
        }
    )

    def __init__(self, output, rank):
        super().__init__(rank=rank, algorithm="ppo")
        self.file = output / f"audit-rank{rank}.jsonl"
        self.step_id = 0

    def write(self, event, **data):
        row = dict(event=event, step=self.step_id, time=time.time(), **data)
        with self.file.open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)

    @staticmethod
    def memory():
        free, total = torch.cuda.mem_get_info()
        return {
            "allocated": torch.cuda.memory_allocated(),
            "reserved": torch.cuda.memory_reserved(),
            "device_used": total - free,
        }

    @contextmanager
    def stage(self, name):
        if name not in self.phases:
            yield
            return
        torch.cuda.synchronize()
        before = self.memory()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        yield
        torch.cuda.synchronize()
        self.write(
            name,
            seconds=time.monotonic() - start,
            before=before,
            after=self.memory(),
            peak=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )

    def metric(self, name, value, **kwargs):
        if name.startswith("vllm.ipc"):
            self.write(name, value=value)

    def on_train_begin(self, args, state, control, model, **kwargs):
        self.ref = self.trainer.reference_model if self.trainer.algo_config["beta"] else None
        self.before = sample(model)
        self.ref_before = sample(self.ref) if self.ref is not None else {}
        if self.ref is not None and (self.ref.training or any(p.requires_grad for p in self.ref.parameters())):
            raise RuntimeError("Reference was not frozen")
        self.write(
            "ready",
            pid=os.getpid(),
            policy=footprint(model.actor.parameters()),
            critic=footprint(p for name, p in model.named_parameters() if name.startswith(("critic.", "value_head."))),
            value_head=footprint(model.value_head.parameters()),
            reference=footprint(self.ref.parameters()) if self.ref is not None else {},
            version=self.trainer._generation_backend.version,
            **self.memory(),
        )

    def on_step_begin(self, args, state, control, **kwargs):
        self.step_id = state.global_step + 1
        self.started = time.monotonic()
        self.write("begin", **self.memory())

    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        self.write("gradients", sizes=footprint(p.grad for p in model.parameters()))

    def on_step_end(self, args, state, control, optimizer, **kwargs):
        torch.cuda.synchronize()
        seconds = time.monotonic() - self.started
        self.write(
            "end",
            seconds=seconds,
            version=self.trainer._generation_backend.version,
            optimizer=footprint(v for entry in optimizer.state.values() for v in entry.values()),
            **self.memory(),
        )

    def on_log(self, args, state, control, logs, **kwargs):
        self.write("metrics", metrics=logs)

    def on_train_end(self, args, state, control, model, **kwargs):
        if self.ref is not None:
            reshard_reference(self.ref)
            if any(not torch.equal(self.ref_before[n], p) for n, p in sample(self.ref).items()):
                raise RuntimeError("Reference samples changed")
        changed = Counter(n.split(".")[0] for n, p in sample(model).items() if not torch.equal(self.before[n], p))
        # FSDP may give one rank an empty shard of the scalar value head.
        components = ["actor", "value_head"]
        if model.critic is not None:
            components.append("critic")
        counts = torch.tensor([changed[name] for name in components], device=args.device)
        dist.all_reduce(counts)
        self.write(
            "check",
            components=components,
            changed_local=dict(changed),
            changed_global=counts.tolist(),
            reference_samples=len(self.ref_before),
        )
        # A zero-initialized value head gives its independent backbone zero gradient at step one.
        if not counts[:2].gt(0).all():
            raise RuntimeError("Expected both actor and value head to change")


class AuditedPPO(PPOTrainer):
    def __init__(self, *, release_reference, **kwargs):
        super().__init__(**kwargs)
        self.release_reference = release_reference

    def collect(self, window, state):
        yield from super().collect(window, state)
        # The controller drains the window before training. No reference
        # activations or gradients are needed by the learner from here on.
        if self.release_reference:
            with self._probe.stage("reference.reshard"):
                reshard_reference(self.reference_model)

    def compute_loss(self, model, inputs, **kwargs):
        batch = inputs["experience"]
        if self._generation_backend.version != batch.policy_version + 1:
            raise RuntimeError("Rollout revision mismatch")
        self._probe.write(
            "samples",
            tokens=batch.rollout.response_mask.sum(1).tolist(),
            rewards=batch.rollout.rewards.tolist(),
            version=batch.policy_version,
        )
        loss = super().compute_loss(model, inputs, **kwargs)
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Non-finite PPO loss")
        return loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rollout-python", required=True)
    parser.add_argument("--controller-mode", choices=("local", "managed"), default="local")
    parser.add_argument(
        "--critic-backbone",
        choices=("independent", "shared"),
        help="Override the PPO default. Use shared to reproduce the original two-GPU experiment.",
    )
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--group-size", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--budget", type=float, default=0.25)
    parser.add_argument("--optimizer", choices=("fullgpu", "cpu-offload"), default="fullgpu")
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument(
        "--recompute-old-log-probs",
        action="store_true",
        help="Compute old policy scores with the training actor before GAE",
    )
    parser.add_argument(
        "--reshard-reference",
        action="store_true",
        help="Reshard the frozen FSDP2 reference after each collection window",
    )
    args = parser.parse_args()
    if args.reshard_reference and not args.beta:
        parser.error("--reshard-reference needs a positive beta")
    if int(os.environ["WORLD_SIZE"]) != 2:
        parser.error("Use two torchrun ranks")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    args.output.mkdir(exist_ok=True, parents=True)
    audit = Audit(args.output, rank)
    audit.file.touch(exist_ok=False)
    tokenizer = load_tokenizer(args.model, "left")
    samples = []
    for row in json.loads(args.data.read_text()):
        prompt = f'Question: {row["question"]}\nShow the calculation and end with "#### <answer>".\nAnswer:'
        if len(tokenizer.encode(prompt)) <= 512:
            samples.append({"prompt": prompt, "solution": row["answer"].rsplit("####", 1)[-1].strip()})
    if len(samples) < 2 * args.steps:
        raise ValueError("Need enough GSM8K rows for one pass")
    cfg = experiment_config(
        args.model,
        args.output / "trainer",
        args.steps,
        1e-6,
        args.optimizer,
        stage="ppo",
        critic_backbone=args.critic_backbone,
        controller_mode=args.controller_mode,
        group_size=args.group_size,
        completion_tokens=args.tokens,
        worker_python=args.rollout_python,
        enforce_eager=True,
        gpu_memory_utilization=args.budget,
        beta=args.beta,
        recompute_old_log_probs=args.recompute_old_log_probs,
    )
    if rank == 0:
        (args.output / "config.json").write_text(json.dumps(cfg.resolved, indent=2))
        (args.output / "arguments.json").write_text(json.dumps(vars(args), indent=2, default=str))

    def factory(**kwargs):
        audit.trainer = AuditedPPO(release_reference=args.reshard_reference, **kwargs)
        return audit.trainer

    try:
        result = train_ppo(
            cfg,
            model=load_model(args.model),
            tokenizer=tokenizer,
            train_dataset=BaseDataset(samples),
            trainer_factory=factory,
            callbacks=[audit],
            probe=audit,
            log_dir=args.output,
        )
        rl = result.rl_state
        if (rl.round_id, rl.optimizer_step, rl.policy_version, result.policy_version) != (
            args.steps,
            args.steps,
            args.steps,
            args.steps + 1,
        ) or rl.consumed_samples != args.steps * 2 * args.group_size:
            raise RuntimeError(f"Unexpected counters: {rl}, worker revision {result.policy_version}")
        audit.write("result", state=asdict(rl), worker_version=result.policy_version, **result.metrics)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
