"""Two-A800 full-parameter Qwen3.5-4B-Base GRPO experiment.

Use examples/qwen35_rl/run.sh to launch two training ranks with torchrun.
The vLLM interpreter is isolated from the Trainer interpreter.
"""
import argparse
import json
import os
import re
import sys
from contextlib import ExitStack
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from qwen35_rl.backend import AuditedVLLMIPCBackend
from qwen35_rl.phase_profile import PhaseTiming
from qwen35_rl.training import experiment_config, export_model, load_model, require_sft_export
from torch.distributed.fsdp import FSDPModule
from transformers import AutoTokenizer, TrainerCallback

from kirl.algorithms.grpo import GRPOTrainer
from kirl.datasets import BaseDataset
from kirl.pipeline.train import train_grpo
from kirl.profiler import ProfilerConfig, create_probe


def numeric_answer(text):
    tail = text.rsplit('####', 1)[-1] if '####' in text else text
    numbers = re.findall(r'-?\d[\d,]*(?:\.\d+)?', tail)
    if not numbers:
        return None
    try:
        return Decimal(numbers[-1].replace(',', ''))
    except InvalidOperation:
        return None


class ExperimentLog(TrainerCallback):
    def __init__(self, output, rank):
        self.path = Path(output) / f'metrics-rank{rank}.jsonl'
        self.trainer = None
        self.before = None
        self.successful_updates = 0

    def write(self, event, **values):
        with self.path.open('a') as f:
            f.write(json.dumps({'event': event, **values}, default=str) + '\n')

    def sample(self, module=None):
        # Fixed bounded samples of every local shard, no full-state copy.
        return [p.detach().to_local().flatten()[:32].cpu().clone()
                if hasattr(p, 'to_local') else p.detach().flatten()[:32].cpu().clone()
                for p in (module if module is not None else self.trainer.model_wrapped).parameters()]

    def reference_sample(self):
        reference = self.trainer.reference_model
        for module in reversed(list(reference.modules())):
            if isinstance(module, FSDPModule):
                module.reshard()
        return self.sample(reference)

    def on_train_begin(self, args, state, control, **kwargs):
        self.before = self.sample()
        self.reference_before = self.reference_sample()
        self.write('train_begin', reference_frozen=not any(
            p.requires_grad for p in self.trainer.reference_model.parameters()))

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.write('metrics', step=state.global_step, metrics=logs,
                   cuda_peak_bytes=torch.cuda.max_memory_allocated(),
                   memory_current=Path('/sys/fs/cgroup/memory.current').read_text().strip())

    def on_step_end(self, args, state, control, **kwargs):
        # Stage 5: count actual optimizer updates, excluding overflow skips.
        if not self.trainer.accelerator.optimizer_step_was_skipped:
            self.successful_updates += 1

    def on_train_end(self, args, state, control, **kwargs):
        after = self.sample()
        changed = sum(not torch.equal(a, b) for a, b in zip(self.before, after))
        reference_unchanged = all(torch.equal(a, b) for a, b in zip(
            self.reference_before, self.reference_sample()))
        self.write('train_end', step=state.global_step, changed_parameter_samples=changed,
                   reference_samples_unchanged=reference_unchanged)
        if not reference_unchanged:
            raise RuntimeError('Frozen reference parameter samples changed')
        if self.trainer._generation_backend.version != self.successful_updates + 1:
            raise RuntimeError('Initial policy or optimizer updates were not acknowledged by vLLM')


class AuditedGRPOTrainer(GRPOTrainer):
    timing = None

    def _run_rollout(self, *args, **kwargs):
        if self.timing is None:
            return super()._run_rollout(*args, **kwargs)
        with self._probe.stage("rollout"):
            result = super()._run_rollout(*args, **kwargs)
        self.timing.rollout_complete(result[0].response_mask)
        return result

    def compute_loss(self, *args, **kwargs):
        # Stage 5: initial publication precedes rollout; IPC verifies each required version.
        if self._generation_backend.version < 1:
            raise RuntimeError('Rollout worker has not received the initial policy')
        loss = super().compute_loss(*args, **kwargs)
        if not torch.isfinite(loss).all():
            raise FloatingPointError('GRPO loss is not finite')
        return loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--checkpoint-dir', type=Path,
                   help='Trainer output directory, separate from profiling logs')
    p.add_argument('--rollout-python', required=True)
    p.add_argument('--controller-mode', choices=('local', 'managed'), default='local')
    p.add_argument('--enforce-eager', action='store_true',
                   help='Disable vLLM torch.compile and CUDA Graphs for the rollout baseline')
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--group-size', type=int, default=4)
    p.add_argument('--recompute-old-log-probs', action='store_true',
                   help='Score sampled responses with the training actor before the update')
    p.add_argument('--completion-tokens', type=int, default=256)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--slots-per-worker', type=int, help='Enable centralized rollout with this many sequences per GPU')
    p.add_argument('--gradient-accumulation-steps', type=int, default=1)
    p.add_argument('--optimizer', choices=('fullgpu', 'cpu-offload'), default='fullgpu')
    p.add_argument('--sft-run-id')
    a = p.parse_args()
    if a.sft_run_id:
        if a.checkpoint_dir is None:
            p.error('--sft-run-id requires --checkpoint-dir')
        require_sft_export(Path(a.model), a.sft_run_id, a.optimizer)
    if a.profile and int(os.environ.get('WORLD_SIZE', '1')) != 2:
        p.error('--profile requires two ranks')
    rank = int(os.environ['LOCAL_RANK'])
    torch.set_num_threads(8)
    torch.cuda.set_device(rank)
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / f'arguments-rank{rank}.json').write_text(json.dumps(vars(a), indent=2, default=str))
    tokenizer = AutoTokenizer.from_pretrained(a.model, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    raw = json.loads(Path(a.data).read_text())
    samples = []
    for row in raw:
        prompt = f"Question: {row['question']}\nAnswer:"
        if not a.sft_run_id:
            prompt = ('Solve the math problem. Show the calculation and end with "#### <answer>".\n'
                      'Question: If you have 2 apples and get 3 more, how many apples do you have?\n'
                      'Answer: 2 + 3 = 5.\n#### 5\n\n' + prompt)
        if len(tokenizer.encode(prompt)) <= 512:
            samples.append({'prompt': prompt, 'solution': row['answer']})
    if len(samples) < 2:
        raise ValueError('Insufficient bounded training samples')
    audit = ExperimentLog(output, rank)
    def reward(texts, solutions):
        scores = [float(numeric_answer(t) is not None and numeric_answer(t) == numeric_answer(s))
                  for t, s in zip(texts, solutions)]
        groups = [scores[i:i+a.group_size] for i in range(0, len(scores), a.group_size)]
        audit.write('reward', scores=scores, groups_with_signal=sum(len(set(g)) > 1 for g in groups))
        return scores
    config = experiment_config(a.model, a.checkpoint_dir or output / 'trainer',
                               a.steps, 1e-6, a.optimizer, group_size=a.group_size,
                               completion_tokens=a.completion_tokens, worker_python=a.rollout_python,
                               slots_per_worker=a.slots_per_worker, enforce_eager=a.enforce_eager,
                               controller_mode=a.controller_mode,
                               recompute_old_log_probs=a.recompute_old_log_probs,
                               gradient_accumulation_steps=a.gradient_accumulation_steps)
    group_was_initialized = torch.distributed.is_initialized()
    try:
        # Stage 5: this recipe owns its injected audit backend and probe.
        with ExitStack() as resources:
            probe = resources.enter_context(create_probe(
                ProfilerConfig(mode="basic" if a.profile else "off", all_ranks=True,
                               output_dir=str(output / "profile")),
                run_id="qwen35", rank=rank, algorithm="grpo"))
            backend = AuditedVLLMIPCBackend(config.rollout, output=output, rank=rank,
                                            device=torch.device("cuda", rank), probe=probe,
                                            **config.ipc_options)
            resources.callback(backend.close)

            def trainer_factory(**kwargs):
                trainer = AuditedGRPOTrainer(**kwargs)
                if a.profile:
                    trainer.timing = PhaseTiming(probe)
                    trainer.add_callback(trainer.timing)
                audit.trainer = trainer
                trainer.add_callback(audit)
                if a.sft_run_id:
                    class ExportStage(TrainerCallback):
                        def on_train_end(self, args, state, control, **unused):
                            export_model(trainer, a.checkpoint_dir, a.sft_run_id, a.optimizer, 'rl')
                    trainer.add_callback(ExportStage())
                return trainer

            result = train_grpo(config, model=load_model(a.model), tokenizer=tokenizer,
                                train_dataset=BaseDataset(samples), reward_fn=reward,
                                generation_backend=backend, probe=probe, trainer_factory=trainer_factory)
            audit.write('result', metrics=result.metrics, policy_version=result.policy_version)
    finally:
        if not group_was_initialized and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
