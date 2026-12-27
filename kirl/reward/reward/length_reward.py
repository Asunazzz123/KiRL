"""Optional penalty for tokens beyond a configured budget."""

from ..protocol import RewardInput


def length_reward(sample: RewardInput, *, budget: int, decay: int) -> float:
    """Linear penalty from zero at budget to -1 at budget + decay."""
    if type(budget) is not int or budget < 0 or type(decay) is not int or decay < 1:
        raise ValueError("length_reward requires integer budget >= 0 and decay > 0")
    return -min(1.0, max(0, len(sample.token_ids) - budget) / decay)
