"""SFT tokenizing collator: tokenize prompt+solution, mask prompt tokens in labels."""
from __future__ import annotations

from typing import Any

import torch


class SFTCollator:
    """Tokenize prompt+solution pairs for SFT with prompt-token label masking.

    Args:
        tokenizer: A HuggingFace PreTrainedTokenizerBase with encode() and
            eos_token / pad_token_id set.
        max_length: Maximum total sequence length (prompt + solution).
            Sequences longer than this are truncated from the right.
    """

    def __init__(self, tokenizer, max_length: int = 1024) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Collate a list of ``{"prompt": str, "solution": str}`` dicts.

        Returns:
            Dict with ``input_ids``, ``attention_mask``, and ``labels``
            tensors of shape ``[B, max_padded_len]``.  Label positions
            corresponding to prompt tokens are set to -100 so the loss
            ignores them.
        """
        input_ids_list: list[list[int]] = []
        attention_masks: list[list[int]] = []
        labels_list: list[list[int]] = []

        eos = getattr(self.tokenizer, "eos_token", "</s>") or "</s>"
        pad_id = self.tokenizer.pad_token_id or 0

        for sample in samples:
            prompt_ids: list[int] = self.tokenizer.encode(
                sample["prompt"], add_special_tokens=True
            )
            answer_ids: list[int] = self.tokenizer.encode(
                sample["solution"] + eos, add_special_tokens=False
            )

            # Truncate to max_length, keeping the full prompt if it already
            # exceeds max_length (better to have an overlong prompt than no answer).
            combined = (prompt_ids + answer_ids)[: self.max_length]
            prompt_len = min(len(prompt_ids), self.max_length)

            labels = [-100] * prompt_len + combined[prompt_len:]
            assert len(labels) == len(combined)

            input_ids_list.append(combined)
            labels_list.append(labels)
            attention_masks.append([1] * len(combined))

        # Right-pad all sequences to the longest in the batch.
        max_len = max(len(x) for x in input_ids_list)

        def _pad(seq: list[int], fill: int) -> list[int]:
            return seq + [fill] * (max_len - len(seq))

        input_ids = torch.tensor(
            [_pad(x, pad_id) for x in input_ids_list], dtype=torch.long
        )
        attention_mask = torch.tensor(
            [_pad(x, 0) for x in attention_masks], dtype=torch.long
        )
        labels = torch.tensor(
            [_pad(x, -100) for x in labels_list], dtype=torch.long
        )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
