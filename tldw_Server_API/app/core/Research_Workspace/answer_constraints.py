"""Constraints shared by focused workspace prompts and the offline evaluator."""

import re

_WORD_RANGE = re.compile(r"(?<![\w.,])(\d{1,5})\s*(?:[-–—]|to)\s*(\d{1,5})\s+words?\b", re.I)


def requested_word_range(instruction: str) -> tuple[int, int] | None:
    """Only apply a single, unambiguous prose range in the user's instruction."""
    matches = _WORD_RANGE.findall(instruction)
    if len(matches) != 1:
        return None
    lower, upper = map(int, matches[0])
    return (lower, upper) if 0 < lower <= upper <= 10000 else None


def prose_words(summary: str) -> int:
    """Exclude local citation chips, punctuation and numbered list markers."""
    text = re.sub(r"\[(?:P)?\d+\]", "", summary)
    return sum(1 for word in text.split() if re.search(r"\w", word) and not re.fullmatch(r"\d+\.", word))
