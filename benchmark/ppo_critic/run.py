"""Online PPO comparison on two FSDP2 ranks. Run joint first to freeze the evaluation set."""

import argparse
import hashlib
import json
import os
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import TrainerCallback

from examples.qwen35_rl.training import experiment_config, load_model
from examples.train_ppo_qwen35_4b import local, reshard_reference
from kirl.algorithms import PPOTrainer
from kirl.config import resolve_train_config
from kirl.datasets import BaseDataset
from kirl.engine.inference.base import GenerationOutput
from kirl.pipeline.models import load_tokenizer
from kirl.pipeline.train import train_ppo
from kirl.rollout.runtime import RolloutRuntime


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2))


def training_ids(steps):
    """The original probe occupies the 16 examples immediately after the first 10 steps."""
    return [i if i < 40 else i + 16 for i in range(4 * steps)]


class ReplayPrefix(RolloutRuntime):
    """Replay only the saved tokens. Score, backpropagate and publish every step as usual."""

    def __init__(self, rollout, tracker):
        super().__init__(rollout.backend, rollout.config, rollout.tokenizer)
        self.tracker = tracker

    def generate(self, prompts, window, offset):
        step = self.tracker.trainer.controller.state.round_id + 1
        if step >= len(self.tracker.replay):
            return super().generate(prompts, window, offset)
        if window is not None or offset or self.config.return_logprobs:
            raise ValueError("Replay expects one microbatch, no slots and recomputed log probabilities")
        data = self.tracker.replay[step]["train"]
        assert [self.tracker.ids[p] for p in prompts] == data["ids"]
        group = self.config.num_return_sequences
        assert len(data["lengths"]) == len(prompts) * group
        actions, start, outputs = data["actions"], 0, []
        for i, length in enumerate(data["lengths"]):
            assert 0 < length <= self.config.max_new_tokens
            outputs.append(GenerationOutput(i // group, tuple(actions[start : start + length])))
            start += length
        assert start == len(actions)
        return outputs


def pack(entry, values):
    """Use row-major, valid-token-only vectors for all comparisons."""
    mask = entry["mask"].bool()
    return {
        "ids": entry["indices"],
        "lengths": mask.sum(1).tolist(),
        "scores": entry["scores"].tolist(),
        "actions": entry["tokens"][mask].tolist(),
        "target": entry["returns"][mask].tolist(),
        "v": values[mask].tolist(),
    }


class Track(TrainerCallback):
    def __init__(self, rows, out, probes, rank, mode):
        self.rows, self.out, self.probes, self.rank, self.mode = rows, out, probes, rank, mode
        self.ids = {r["prompt"]: r["id"] for r in rows}
        self.path = out / f"rank-{rank}.jsonl"
        self.path.touch(exist_ok=False)
        self.fixed = []
        self.grad = {}
        self.replay = []

    @torch.no_grad()
    def fixed_examples(self):
        # Reserve 16 unseen prompts. Only the initial policy generates this panel.
        for start in range(40 + 2 * self.rank, 56, 4):
            indices = [start, start + 1]
            prompts = [self.rows[i]["prompt"] for i in indices]
            path = self.probes / f"{start:02d}.json"
            if not path.exists():
                if self.mode != "joint" or self.replay:
                    raise RuntimeError("Run joint first to create the fixed probe set")
                data, samples = self.trainer.rollout.generate_batch(prompts, [self.rows[i]["label"] for i in indices])
                scores = self.trainer.reward_controller.score(samples).scores
                mask = data.response_mask
                # pi_0 == ref, V_0 == 0. Freeze these lambda returns for every later evaluation.
                rewards = torch.zeros_like(mask)
                rewards.scatter_(1, mask.long().sum(1, keepdim=True) - 1, torch.tensor(scores)[:, None].float())
                _, targets = self.trainer.algorithm.compute_gae(rewards, torch.zeros_like(mask), mask)
                write(
                    path,
                    {
                        "indices": indices,
                        "scores": scores,
                        "tokens": data.completion_ids.tolist(),
                        "mask": mask.tolist(),
                        "returns": targets.tolist(),
                    },
                )
            row = json.loads(path.read_text())
            assert row.pop("indices") == indices
            self.fixed.append(dict(indices=indices, prompts=prompts, **{k: torch.tensor(v) for k, v in row.items()}))

    @torch.no_grad()
    def values(self, row):
        t = self.trainer
        _, ids, mask, width = t._policy_inputs(row["prompts"], row["tokens"], row["mask"])
        with t.accelerator.autocast():
            _, values = t.model_wrapped(ids, mask, width)
        return values.cpu()

    @torch.no_grad()
    def inspect(self, step, train=None):
        t = self.trainer
        model = t.model_wrapped
        was_training = model.training
        model.eval()
        fixed = [pack(row, self.values(row)) for row in self.fixed]
        result = {
            "step": step,
            "rank": self.rank,
            "pid": os.getpid(),
            "driver": t.controller.pid,
            "fixed": fixed,
            "state": asdict(t.controller.state),
            "version": t._generation_backend.version,
        }
        if train is not None:
            result["train"] = pack(train, self.values(train))
            result["train"]["before"] = train["before"][train["mask"].bool()].tolist()
            result["gradient"] = self.grad
            self.grad = {}
        # Return the model to sharded form before inspecting the (possibly empty) value head shard.
        reshard_reference(model)
        model.train(was_training)
        head = torch.cat([local(p.detach()).float().flatten() for p in model.value_head.parameters()])
        result["head"] = head.cpu().tolist()
        if step < len(self.replay):
            old = self.replay[step]
            for key in ("rank", "step", "state", "version"):
                assert result[key] == old[key], key
            for b, ref in zip(fixed, old["fixed"], strict=True):
                assert all(b[k] == ref[k] for k in ("ids", "lengths", "scores", "actions", "target"))
            if step:
                assert all(result["train"][k] == old["train"][k] for k in ("ids", "lengths", "scores", "actions"))
            result["replay_exact"] = all(result.get(k) == old.get(k) for k in ("head", "fixed", "train", "gradient"))
            print(f"replay rank={self.rank} step={step} exact={result['replay_exact']}", flush=True)
        result["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        if step:
            result["seconds_with_probe"] = time.perf_counter() - self.started
        with self.path.open("a") as f:
            print(json.dumps(result, allow_nan=False), file=f)
        print(
            f"mode={self.mode} rank={self.rank} step={step} version={result['version']} "
            f"driver={t.controller.pid} peak={result['peak_allocated_gib']:.2f} GiB",
            flush=True,
        )

    def on_train_begin(self, args, state, control, **kwargs):
        assert self.trainer.controller.pid != os.getpid()
        assert not any(p.requires_grad for p in self.trainer.reference_model.parameters())
        self.fixed_examples()
        self.inspect(0)

    def on_step_begin(self, args, state, control, **kwargs):
        self.started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()

    def on_step_end(self, args, state, control, **kwargs):
        self.inspect(state.global_step, self.current)

    def on_log(self, args, state, control, logs, **kwargs):
        if self.rank == 0:
            with (self.out / "metrics.jsonl").open("a") as f:
                print(json.dumps(dict(step=state.global_step, **logs), allow_nan=False), file=f)


class OrderedPPO(PPOTrainer):
    def _loader(self, dataset, *, train):
        loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=self.data_collator)
        return self.accelerator.prepare_data_loader(loader)

    def collect(self, window, state):
        assert len(window) == 1
        (batch,) = super().collect(window, state)
        t = self.tracker
        first = 4 * state.round_id + 2 * t.rank + (16 if state.round_id >= 10 else 0)
        assert [t.ids[p] for p in batch.prompts] == [first, first + 1]
        assert self._generation_backend.version == batch.policy_version + 1
        t.current = {
            "indices": [first, first + 1],
            "prompts": batch.prompts,
            "tokens": batch.completion_ids,
            "mask": batch.rollout.response_mask,
            "returns": batch.returns,
            "scores": batch.rollout.rewards,
            "before": batch.rollout.values,
        }
        reshard_reference(self.reference_model)
        yield batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("orthogonal", "independent", "joint", "reverse"))
    p.add_argument("output", type=Path)
    p.add_argument("--probes", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("/root/autodl-tmp/rlbench/train.jsonl"))
    p.add_argument("--model", default="/root/models/qwen35-4b-base")
    p.add_argument("--worker", default="/root/autodl-tmp/KiRL/.venv-rollout/bin/python")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--replay", type=Path, help="Previous results root containing per-mode rank logs")
    args = p.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 2 and args.steps > 0
    torch.cuda.set_device(rank)
    rows = [json.loads(line) for line in args.data.read_text().splitlines()]
    needed = max(56, 4 * args.steps + 16)
    assert len(rows) >= needed and [r["id"] for r in rows[:needed]] == list(range(needed))
    rows = rows[:needed]
    assert len({r["prompt"] for r in rows}) == needed
    args.probes.mkdir(exist_ok=True, parents=True)
    args.output.mkdir(exist_ok=True, parents=True)
    tracker = Track(rows, args.output, args.probes, rank, args.mode)
    if args.replay:
        old = args.replay / args.mode
        tracker.replay = [json.loads(line) for line in (old / f"rank-{rank}.jsonl").read_text().splitlines()]
        prior_steps = json.loads((old / f"result-{rank}.json").read_text())["global_step"]
        assert 0 < prior_steps < args.steps and len(tracker.replay) == prior_steps + 1
        assert [r["step"] for r in tracker.replay] == list(range(prior_steps + 1))
    samples = BaseDataset(
        [{"prompt": rows[i]["prompt"], "solution": rows[i]["label"]} for i in training_ids(args.steps)]
    )
    cfg = experiment_config(
        args.model,
        args.output / "trainer",
        args.steps,
        1e-6,
        "fullgpu",
        stage="ppo",
        # All four runs start with the historical wrapper. Independent installs its own critic and AdamW.
        critic_backbone="shared",
        controller_mode="managed",
        group_size=4,
        completion_tokens=128,
        worker_python=args.worker,
        enforce_eager=True,
        gpu_memory_utilization=0.15,
        beta=0.01,
        recompute_old_log_probs=True,
    ).resolved
    cfg["batch_size"] = 2
    cfg["dataset"]["shuffle"] = False
    cfg["rollout"]["max_num_seqs"] = 8
    cfg = resolve_train_config(cfg, external_inputs=True)
    if rank == 0:
        write(
            args.output / "config.json",
            {
                "mode": args.mode,
                "sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
                "replay_steps": max(0, len(tracker.replay) - 1),
                "config": cfg.resolved,
            },
        )

    def factory(**kw):
        if args.mode == "joint":
            trainer = OrderedPPO(**kw)
        else:
            from variants import experiment_trainer

            trainer = experiment_trainer(OrderedPPO, args.mode, kw)
        tracker.trainer = trainer
        trainer.tracker = tracker
        if tracker.replay:
            trainer.rollout = ReplayPrefix(trainer.rollout, tracker)
        return trainer

    try:
        result = train_ppo(
            cfg,
            model=load_model(args.model),
            tokenizer=load_tokenizer(args.model, "left"),
            train_dataset=samples,
            trainer_factory=factory,
            callbacks=[tracker],
            log_dir=args.output,
        )
        s = result.rl_state
        assert s.optimizer_step == s.policy_version == s.round_id == args.steps
        assert result.policy_version == args.steps + 1 and s.consumed_samples == 16 * args.steps
        write(args.output / f"result-{rank}.json", asdict(result))
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
