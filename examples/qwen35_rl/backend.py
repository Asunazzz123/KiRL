"""Qwen experiment audit records around KiRL's CUDA IPC transport."""
import json
from dataclasses import asdict
from pathlib import Path

from kirl.engine.inference.vllm_ipc import VLLMIPCBackend


class AuditedVLLMIPCBackend(VLLMIPCBackend):
    # Stage 5: keep experiment JSONL records outside the reusable IPC transport.
    def __init__(self, config, *, output, rank, **kwargs):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.rank = rank
        self.publications = 0
        super().__init__(config, log_path=self.output / f"vllm-rank{rank}.log", **kwargs)

    def generate(self, prompt_token_ids, config):
        rows = super().generate(prompt_token_ids, config)
        with (self.output / f"rollouts-rank{self.rank}.jsonl").open("a", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps({"policy_version": self.version, **asdict(row)}) + "\n")
        return rows

    def update_weight(self, named_params):
        count = 0

        def counted():
            nonlocal count
            for name, tensor in named_params:
                count += 1
                yield name, tensor

        super().update_weight(counted())
        self.publications += 1
        # Initial publication counts too; skipped optimizer updates do not.
        if self.version != self.publications:
            raise RuntimeError("Unexpected acknowledged IPC publication version")
        with (self.output / f"sync-rank{self.rank}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"policy_version": self.version, "parameters": count,
                                     "acknowledged": True}) + "\n")
