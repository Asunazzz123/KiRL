"""Matches KiRL's default GSM8K exact-match scorer."""

import re

_ANSWER_RE = re.compile(r"####\s*([-\d,\.]+)")


def score(text, label):
    matches = _ANSWER_RE.findall(text)
    return float(bool(matches) and matches[-1].replace(",", "").strip() == str(label).replace(",", "").strip())
