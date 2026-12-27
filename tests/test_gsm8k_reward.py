"""Tests for gsm8k_reward."""
import pytest
from kirl.reward.reward.gsm8k_reward import gsm8k_reward, _extract_gsm8k_answer


def test_correct():
    assert gsm8k_reward(["The answer is #### 42"], ["42"]) == [1.0]


def test_wrong():
    assert gsm8k_reward(["#### 7"], ["42"]) == [0.0]


def test_no_answer_in_completion():
    assert gsm8k_reward(["I don't know"], ["42"]) == [0.0]


def test_comma_numbers():
    assert gsm8k_reward(["#### 1,234"], ["1234"]) == [1.0]


def test_empty_completion():
    assert gsm8k_reward([""], ["42"]) == [0.0]


def test_length_mismatch():
    with pytest.raises(ValueError):
        gsm8k_reward(["a"], ["1", "2"])


def test_batch():
    completions = ["#### 1", "#### 2", "nope"]
    solutions = ["1", "99", "3"]
    assert gsm8k_reward(completions, solutions) == [1.0, 0.0, 0.0]


def test_extract_last_answer():
    # When multiple #### appear, last one wins
    assert _extract_gsm8k_answer("#### 5 then #### 10") == "10"


def test_negative_number():
    assert gsm8k_reward(["#### -3"], ["-3"]) == [1.0]
