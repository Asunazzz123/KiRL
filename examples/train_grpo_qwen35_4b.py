"""Two-A800 full-parameter Qwen3.5-4B-Base GRPO experiment.

Launch with torchrun (two ranks); see docs/qwen35-4b-rl.md.
The vLLM interpreter is isolated from the Trainer interpreter.
"""
import argparse
import json
import os
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, TrainerCallback, TrainingArguments
from kirl.algorithms.grpo import GRPOTrainer
from kirl.datasets import BaseDataset
from qwen35_rl.backend import IsolatedVLLMBackend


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

    def write(self, event, **values):
        with self.path.open('a') as f:
            f.write(json.dumps({'event': event, **values}, default=str) + '\n')

    def sample(self, module=None):
        # Fixed bounded samples of every local shard, no full-state copy.
        return [p.detach().to_local().flatten()[:32].cpu().clone()
                if hasattr(p, 'to_local') else p.detach().flatten()[:32].cpu().clone()
                for p in (module if module is not None else self.trainer.model_wrapped).parameters()]

    def on_train_begin(self, args, state, control, **kwargs):
        self.before = self.sample()
        self.reference_before = self.sample(self.trainer.reference_model)
        self.write('train_begin', reference_frozen=not any(
            p.requires_grad for p in self.trainer.reference_model.parameters()))

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.write('metrics', step=state.global_step, metrics=logs,
                   cuda_peak_bytes=torch.cuda.max_memory_allocated(),
                   memory_current=Path('/sys/fs/cgroup/memory.current').read_text().strip())

    def on_train_end(self, args, state, control, **kwargs):
        after = self.sample()
        changed = sum(not torch.equal(a, b) for a, b in zip(self.before, after))
        reference_unchanged = all(torch.equal(a, b) for a, b in zip(
            self.reference_before, self.sample(self.trainer.reference_model)))
        self.write('train_end', step=state.global_step, changed_parameter_samples=changed,
                   reference_samples_unchanged=reference_unchanged)
        if not reference_unchanged:
            raise RuntimeError('Frozen reference parameter samples changed')


class AuditedGRPOTrainer(GRPOTrainer):
    def compute_loss(self, *args, **kwargs):
        if self._generation_backend.version != self.state.global_step:
            raise RuntimeError('Rollout worker policy version is stale')
        loss = super().compute_loss(*args, **kwargs)
        if not torch.isfinite(loss).all():
            raise FloatingPointError('GRPO loss is not finite')
        return loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--rollout-python', required=True)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--group-size', type=int, default=4)
    p.add_argument('--completion-tokens', type=int, default=256)
    a = p.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.set_num_threads(8)
    torch.cuda.set_device(rank)
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / f'arguments-rank{rank}.json').write_text(json.dumps(vars(a), indent=2))
    tokenizer = AutoTokenizer.from_pretrained(a.model, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    raw = json.loads(Path(a.data).read_text())
    samples = []
    for row in raw:
        prompt = ('Solve the math problem. Show the calculation and end with "#### <answer>".\n'
                  'Question: If you have 2 apples and get 3 more, how many apples do you have?\n'
                  'Answer: 2 + 3 = 5.\n#### 5\n\nQuestion: ' + row['question'] + '\nAnswer:')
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
    backend = IsolatedVLLMBackend(a.model, output, a.rollout_python, rank)
    try:
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16,
            attn_implementation='sdpa', low_cpu_mem_usage=True)
        model.config.use_cache = False
        model.config.text_config.use_cache = False
        # Text-only RL: leave unused visual parameters frozen.
        for name, parameter in model.named_parameters():
            if name.startswith('model.visual.'):
                parameter.requires_grad_(False)
        args = TrainingArguments(output_dir=str(output / 'trainer'), max_steps=a.steps,
            per_device_train_batch_size=1, gradient_accumulation_steps=1,
            learning_rate=1e-6, lr_scheduler_type='constant', weight_decay=0.0,
            optim='adamw_torch',
            max_grad_norm=1.0, bf16=True, report_to='none', logging_steps=1,
            save_strategy='no', remove_unused_columns=False, seed=42, ddp_timeout=1800,
            dataloader_num_workers=0, dataloader_pin_memory=False,
            fsdp='full_shard auto_wrap',
            fsdp_config={'version': 2, 'cpu_offload': False,
                         'transformer_layer_cls_to_wrap': ['Qwen3_5DecoderLayer'],
                         'activation_checkpointing': True, 'cpu_ram_efficient_loading': False})
        trainer = AuditedGRPOTrainer(model, args=args, train_dataset=BaseDataset(samples),
            processing_class=tokenizer, generation_backend=backend, reward_fn=reward,
            algo_config={'group_size': a.group_size, 'beta': 0.01},
            generation_config={'max_new_tokens': a.completion_tokens, 'temperature': 1.0, 'top_p': 1.0})
        audit.trainer = trainer
        trainer.add_callback(audit)
        result = trainer.train()
        audit.write('result', metrics=result.metrics, policy_version=backend.version)
        if backend.version != a.steps:
            raise RuntimeError('Not all optimizer updates acknowledged by vLLM')
    finally:
        backend.close()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
