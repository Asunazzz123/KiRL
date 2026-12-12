"""GSM8K string-match reward: extracts the #### final answer and compares exactly."""

import re
from typing import Any

_ANSWER_RE = re.compile(r"####\s*([-\d,\.]+)")


def _extract_gsm8k_answer(text: str) -> str | None:
    """Return the last #### number in *text*, stripped of commas and whitespace."""
    matches = _ANSWER_RE.findall(text)
    return matches[-1].replace(",", "").strip() if matches else None


def gsm8k_reward(
    completions: list[str],
    solution: list[str],
    **kwargs: Any,
) -> list[float]:
    """Return 1.0 if completion contains the correct #### answer, else 0.0.

    Args:
        completions: Model-generated text strings, one per rollout completion.
        solution: Reference answer strings from the dataset (the ``####`` part).
        **kwargs: Ignored; present for reward-function interface compatibility.

    Returns:
        List of float scores (0.0 or 1.0), same length as *completions*.

    Raises:
        ValueError: If *completions* and *solution* have different lengths.
    """
    if not isinstance(completions, list) or not isinstance(solution, list):
        raise TypeError("completions and solution must be lists")
    if len(completions) != len(solution):
        raise ValueError(
            f"completions and solution must have the same length "
            f"(got {len(completions)} vs {len(solution)})"
        )
    scores: list[float] = []
    for completion, ref in zip(completions, solution):
        pred = _extract_gsm8k_answer(completion)
        gold = ref.replace(",", "").strip()
        scores.append(1.0 if pred is not None and pred == gold else 0.0)
    return scores
