"""Generate grouped responses with optional scheduling across a whole window."""

from dataclasses import dataclass, replace

import torch

from ..engine.inference.base import GenerationBackend, GenerationConfig, GenerationOutput
from ..reward import RewardInput


@dataclass(frozen=True)
class GeneratedBatch:
    completion_ids: torch.Tensor
    response_mask: torch.Tensor
    old_log_probs: torch.Tensor


@dataclass
class RolloutWindow:
    prompts: list[str]
    outputs: list[GenerationOutput] | None = None


class RolloutRuntime:
    def __init__(self, backend: GenerationBackend, config: GenerationConfig, tokenizer):
        self.backend = backend
        self.config = config
        self.tokenizer = tokenizer

    def window(self, batches):
        if getattr(self.backend, "slots_per_worker", None) is not None:
            return RolloutWindow([p for prompts, _ in batches for p in prompts])
        return None

    def _generate(self, prompts):
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
        # EOS can double as padding. Only the attention mask distinguishes them.
        tokens = [ids[mask.bool()].tolist() for ids, mask in zip(enc["input_ids"], enc["attention_mask"])]
        return self.backend.generate(tokens, self.config)

    def generate(self, prompts, window: RolloutWindow | None, offset: int):
        if window is None:
            return self._generate(prompts)
        if window.outputs is None:
            window.outputs = self._generate(window.prompts)
        # SlotManager returns prompt-major order. Preserve microbatch-local padding.
        size = self.config.num_return_sequences
        return [
            replace(out, prompt_index=out.prompt_index - offset)
            for out in window.outputs[offset * size : (offset + len(prompts)) * size]
        ]

    def generate_batch(
        self,
        prompts: list[str],
        solutions: list[str],
        *,
        window: RolloutWindow | None = None,
        offset: int = 0,
    ) -> tuple[GeneratedBatch, list[RewardInput]]:
        """Return aligned training tensors and unpadded scoring inputs."""
        G = self.config.num_return_sequences
        tokenizer = self.tokenizer

        outputs = self.generate(prompts, window, offset)

        # Regroup: (B, G) of completion token ids and rollout log-probs.
        B = len(prompts)
        completions_by_prompt: list[list[list[int]]] = [[] for _ in range(B)]
        logprobs_by_prompt: list[list[tuple[float, ...]]] = [[] for _ in range(B)]
        if len(solutions) != B:
            raise ValueError("Each prompt requires a solution")
        for out in outputs:
            if (
                not 0 <= out.prompt_index < B
                or not out.completion_token_ids
                or (out.log_probs is None or len(out.log_probs) != len(out.completion_token_ids))
            ):
                raise ValueError("Invalid generation index or misaligned completion log probabilities")
            completions_by_prompt[out.prompt_index].append(list(out.completion_token_ids))
            logprobs_by_prompt[out.prompt_index].append(out.log_probs or ())

        if any(len(group) != G for group in completions_by_prompt):
            raise ValueError("Each prompt requires a complete reward group")

        # Pad completions to uniform length T across the whole batch.
        pad_id = tokenizer.pad_token_id
        T = max(len(ids) for group in completions_by_prompt for ids in group)
        padded_ids: list[list[int]] = []
        response_masks: list[list[int]] = []
        old_lp_rows: list[list[float]] = []
        for group_ids, group_lps in zip(completions_by_prompt, logprobs_by_prompt):
            for ids, lps in zip(group_ids, group_lps):
                pad_len = T - len(ids)
                padded_ids.append(ids + [pad_id] * pad_len)
                response_masks.append([1] * len(ids) + [0] * pad_len)
                old_lp_rows.append(list(lps) + [0.0] * pad_len)

        samples = [
            RewardInput(
                prompt=prompts[i],
                completion=tokenizer.decode(ids, skip_special_tokens=True),
                solution=solutions[i],
                group_id=offset + i,
                sample_id=j,
                token_ids=tuple(ids),
            )
            for i, group in enumerate(completions_by_prompt)
            for j, ids in enumerate(group)
        ]
        return GeneratedBatch(
            torch.tensor(padded_ids, dtype=torch.long),
            torch.tensor(response_masks, dtype=torch.float32),
            torch.tensor(old_lp_rows, dtype=torch.float32),
        ), samples
