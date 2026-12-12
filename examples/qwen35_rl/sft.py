"""SFT on the GSM8K answer tokens, then export a loadable HF model."""
import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoTokenizer, TrainerCallback

from kirl.algorithms.sft import SFTTrainer
from kirl.datasets import BaseDataset
from kirl.profiler import ProfilerConfig, create_probe
from .training import export_model, experiment_config, load_model, optimizer_kwargs, training_args


class SFTTiming(TrainerCallback):
    def __init__(self, probe):
        self.probe = probe
        self.window = None

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.probe.step(state.global_step)
        self.window = self.probe.stage("sft.update")
        self.window.__enter__()

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.close()

    def close(self):
        if self.window is not None:
            self.window.__exit__(None, None, None)
            self.window = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    for name in ("data", "output", "checkpoint"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--optimizer", choices=("fullgpu", "cpu-offload"), required=True)
    parser.add_argument("--steps", type=int, default=-1)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = []
    for sample in json.loads(args.data.read_text()):
        prompt = tokenizer.encode(f"Question: {sample['question']}\nAnswer:", add_special_tokens=False)
        answer = tokenizer.encode(" " + sample["answer"], add_special_tokens=False)
        ids = prompt + answer + [tokenizer.eos_token_id]
        if len(ids) <= 1024:
            rows.append(dict(input_ids=ids, labels=[-100] * len(prompt) + ids[len(prompt):],
                             attention_mask=[1] * len(ids)))
    if len(rows) < 2:
        raise ValueError("Insufficient SFT samples")
    # Stage 5: SFT stays a recipe, sharing configuration and HF export with GRPO.
    config = experiment_config(args.model, args.checkpoint, args.steps, 1e-5,
                               args.optimizer, stage="sft")
    group_was_initialized = torch.distributed.is_initialized()
    try:
        with create_probe(ProfilerConfig(mode="basic", all_ranks=True, output_dir=str(args.output / "profile")),
                          run_id="sft", rank=rank, algorithm="sft") as probe:
            trainer = SFTTrainer(load_model(args.model), BaseDataset(rows),
                                 args=training_args(config),
                                 processing_class=tokenizer, probe=probe,
                                 **optimizer_kwargs(config))
            timing = SFTTiming(probe)
            trainer.add_callback(timing)
            try:
                result = trainer.train()
            finally:
                timing.close()
            if not torch.isfinite(torch.tensor(result.training_loss)):
                raise FloatingPointError("SFT loss is not finite")
            export_model(trainer, args.checkpoint, args.run_id, args.optimizer, "sft")
            if trainer.is_world_process_zero():
                args.output.mkdir(parents=True, exist_ok=True)
                (args.output / "result.json").write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")
    finally:
        if not group_was_initialized and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
