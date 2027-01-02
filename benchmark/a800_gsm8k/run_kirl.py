"""Two-rank synchronous benchmark with a fixed cross-framework prompt order."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist

from examples.qwen35_rl.training import experiment_config, load_model
from examples.train_ppo_qwen35_4b import Audit, reshard_reference, sample
from kirl.algorithms import GRPOTrainer, PPOTrainer
from kirl.config import resolve_train_config
from kirl.datasets import BaseDataset
from kirl.pipeline.models import load_tokenizer
from kirl.pipeline.train import train_grpo, train_ppo


class Timing(Audit):
    phases = Audit.phases | {
        "grpo.rollout",
        "grpo.reward",
        "grpo.reference_forward",
        "grpo.old_log_prob",
        "grpo.policy_forward",
        "ppo.policy_forward",
        "advantages",
    }

    def on_train_begin(self, args, state, control, model, **kwargs):
        if isinstance(self.trainer, PPOTrainer):
            super().on_train_begin(args, state, control, model, **kwargs)
            if self.trainer.algo_config["critic_backbone"] == "independent":
                self._check_roles(model)
            return
        self.ref = self.trainer.reference_model
        assert not self.ref.training and not any(p.requires_grad for p in self.ref.parameters())
        self.before, self.ref_before = sample(model), sample(self.ref)
        self.write("ready", version=self.trainer._generation_backend.version, **self.memory())

    def _check_roles(self, model):
        # Empty DTensor shards can have identical storage pointers. Compare parameter identities.
        actor = {id(p) for p in model.actor.parameters() if p.requires_grad}
        critic = {id(p) for p in model.critic.parameters() if p.requires_grad}
        head = {id(p) for p in model.value_head.parameters() if p.requires_grad}
        assert actor and critic and head and actor.isdisjoint(critic | head) and critic.isdisjoint(head)
        groups = self.trainer.optimizer.param_groups
        params = [id(p) for g in groups for p in g["params"]]
        assert set(params) == actor | critic | head and len(params) == len(set(params))
        for group in groups:
            ids = {id(p) for p in group["params"]}
            assert ids <= actor or ids <= (critic | head)
        self.write(
            "topology",
            controller_pid=getattr(self.trainer.controller, "pid", os.getpid()),
            rank_pid=os.getpid(),
            actor=len(actor),
            critic=len(critic),
            head=len(head),
            optimizer_groups=len(groups),
        )

    def on_train_end(self, args, state, control, model, **kwargs):
        if isinstance(self.trainer, PPOTrainer):
            return super().on_train_end(args, state, control, model, **kwargs)
        reshard_reference(self.ref)
        assert all(torch.equal(self.ref_before[n], p) for n, p in sample(self.ref).items())
        changed = sum(not torch.equal(self.before[n], p) for n, p in sample(model).items())
        count = torch.tensor([changed], device=args.device)
        dist.all_reduce(count)
        self.write("check", changed_global=count.tolist(), reference_samples=len(self.ref_before))
        assert count.item() > 0


class Ordered:
    def _loader(self, dataset, *, train):
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.args.per_device_train_batch_size, shuffle=False, collate_fn=self.data_collator
        )
        return self.accelerator.prepare_data_loader(loader)

    def compute_loss(self, model, inputs, **kwargs):
        b = inputs["experience"]
        assert self._generation_backend.version == b.policy_version + 1
        ids = [self._probe.ids[p] for p in b.prompts]
        first = 4 * (self._probe.step_id - 1) + 2 * dist.get_rank()
        assert ids == [first, first + 1], ids
        old = b.rollout.old_log_probs
        mask = b.rollout.response_mask.bool()
        assert not old.requires_grad and old.shape == mask.shape and torch.isfinite(old).all()
        assert not old[~mask].count_nonzero()
        self._probe.write(
            "samples",
            ids=ids,
            tokens=b.rollout.response_mask.sum(1).tolist(),
            rewards=b.rollout.rewards.tolist(),
            version=b.policy_version,
            rollout_logprobs_requested=self._generation_config.return_logprobs,
            action_ids=b.completion_ids[mask].tolist(),
            old_log_probs=old[mask].tolist(),
        )
        loss = super().compute_loss(model, inputs, **kwargs)
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Non-finite loss")
        return loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("algo", choices=("grpo", "ppo"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="/root/models/qwen35-4b-base")
    parser.add_argument("--data", default="../train.jsonl", type=Path)
    parser.add_argument("--worker", default="/root/autodl-tmp/KiRL/.venv-rollout/bin/python")
    parser.add_argument("--steps", default=20, type=int)
    parser.add_argument("--controller-mode", choices=("local", "managed"), default="local")
    parser.add_argument("--critic-backbone", choices=("shared", "independent"), help="PPO benchmark default: shared")
    parser.add_argument(
        "--recompute-old-log-probs", action="store_true", help="Score sampled actions with the pre-update actor"
    )
    args = parser.parse_args()
    if args.algo != "ppo" and args.critic_backbone is not None:
        parser.error("--critic-backbone requires ppo")
    assert int(os.environ["WORLD_SIZE"]) == 2
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    args.output.mkdir(parents=True, exist_ok=True)
    probe = Timing(args.output, rank)
    probe.logging_context["algorithm"] = args.algo
    probe.file.touch(exist_ok=False)
    data = [json.loads(line) for line in args.data.read_text().splitlines()]
    probe.ids = {d["prompt"]: d["id"] for d in data}
    assert len(probe.ids) >= 4 * args.steps
    samples = BaseDataset([{"prompt": d["prompt"], "solution": d["label"]} for d in data])
    cfg = experiment_config(
        args.model,
        args.output / "trainer",
        args.steps,
        1e-6,
        "fullgpu",
        stage=args.algo,
        critic_backbone=(args.critic_backbone or "shared") if args.algo == "ppo" else None,
        controller_mode=args.controller_mode,
        group_size=4,
        completion_tokens=128,
        worker_python=args.worker,
        enforce_eager=True,
        gpu_memory_utilization=0.15,
        beta=0.01,
        recompute_old_log_probs=args.recompute_old_log_probs,
    ).resolved
    cfg["batch_size"] = 2
    cfg["dataset"]["shuffle"] = False
    cfg["rollout"]["max_num_seqs"] = 8
    cfg = resolve_train_config(cfg, external_inputs=True)
    if rank == 0:
        (args.output / "config.json").write_text(json.dumps(cfg.resolved, indent=2))
    train, base = (train_ppo, PPOTrainer) if args.algo == "ppo" else (train_grpo, GRPOTrainer)

    class Trainer(Ordered, base):
        pass

    def factory(**kwargs):
        probe.trainer = Trainer(**kwargs)
        assert probe.trainer._generation_config.return_logprobs is not args.recompute_old_log_probs
        algorithm = probe.trainer.algorithm
        name = "targets" if args.algo == "ppo" else "advantages"
        setattr(algorithm, name, probe.stage("advantages")(getattr(algorithm, name)))
        return probe.trainer

    try:
        result = train(
            cfg,
            model=load_model(args.model),
            tokenizer=load_tokenizer(args.model, "left"),
            train_dataset=samples,
            trainer_factory=factory,
            callbacks=[probe],
            probe=probe,
            log_dir=args.output,
        )
        rl = result.rl_state
        assert (rl.round_id, rl.optimizer_step, rl.policy_version, rl.consumed_samples) == (
            args.steps,
            args.steps,
            args.steps,
            16 * args.steps,
        )
        assert result.policy_version == args.steps + 1
        if args.critic_backbone == "independent":
            assert set(probe.trainer.optimizer.state) == {
                p for p in probe.trainer.model.parameters() if p.requires_grad
            }
        probe.write("result", state=asdict(rl), worker_version=result.policy_version, **result.metrics)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
