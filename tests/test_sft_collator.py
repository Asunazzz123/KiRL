"""Tests for SFTCollator."""
import pytest
from unittest.mock import MagicMock
import torch
from kirl.datasets.sft_collator import SFTCollator


def _make_tokenizer(pad_token_id: int = 0, eos_token: str = "</s>"):
    tok = MagicMock()
    tok.pad_token_id = pad_token_id
    tok.eos_token = eos_token

    def encode(text, add_special_tokens=True):
        # Deterministic: each word → its length mod 100 as token id
        return [len(w) % 100 for w in text.split()]

    tok.encode = encode
    return tok


def test_labels_have_non_masked_tokens():
    tok = _make_tokenizer()
    collator = SFTCollator(tok, max_length=64)
    batch = collator([{"prompt": "What is 2 plus 2", "solution": "#### 4"}])
    assert (batch["labels"][0] != -100).any(), "labels must contain non-masked answer tokens"


def test_prompt_tokens_are_masked():
    tok = _make_tokenizer()
    collator = SFTCollator(tok, max_length=64)
    batch = collator([{"prompt": "question here", "solution": "answer"}])
    prompt_len = len(tok.encode("question here", add_special_tokens=True))
    # First prompt_len positions must all be -100
    assert (batch["labels"][0, :prompt_len] == -100).all()


def test_batch_same_length():
    tok = _make_tokenizer()
    collator = SFTCollator(tok, max_length=64)
    batch = collator([
        {"prompt": "short", "solution": "1"},
        {"prompt": "a longer question here with more words", "solution": "#### 42"},
    ])
    assert batch["input_ids"].shape[0] == 2
    assert batch["input_ids"].shape[1] == batch["labels"].shape[1]
    assert batch["input_ids"].shape[1] == batch["attention_mask"].shape[1]


def test_truncation_at_max_length():
    tok = _make_tokenizer()
    collator = SFTCollator(tok, max_length=5)
    batch = collator([{"prompt": "a b c d e f g", "solution": "h i j k l"}])
    assert batch["input_ids"].shape[1] <= 5


def test_padding_tokens_masked_in_labels():
    tok = _make_tokenizer()
    collator = SFTCollator(tok, max_length=64)
    batch = collator([
        {"prompt": "hi", "solution": "ok"},
        {"prompt": "much longer prompt here with extra words", "solution": "#### 99"},
    ])
    # Shorter sequence: padding positions should be -100 in labels
    lengths = batch["attention_mask"].sum(dim=1)
    short_idx = lengths.argmin().item()
    short_len = lengths[short_idx].item()
    max_len = batch["labels"].shape[1]
    if short_len < max_len:
        assert (batch["labels"][short_idx, short_len:] == -100).all()
