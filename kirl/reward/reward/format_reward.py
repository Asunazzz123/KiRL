"""GSM8K final-line formatting, independent of answer correctness."""

import re

_FINAL_LINE = re.compile(r"####\s*[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def format_reward(completions, solution):
    return [float(_FINAL_LINE.fullmatch(text.strip().split("\n")[-1].strip()) is not None) for text in completions]
