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


def brief_plan(bounds: tuple[int, int]) -> str:
    """Reserve room for qualifiers by targeting the middle of a short prose range."""
    low, high = bounds
    if low < 60 or high > 300:
        return ""
    target = (low + high) // 2
    count = max(3, round(target / 30))
    minimum = (low + count - 1) // count
    maximum = min(high // count, target // count + 2)
    if minimum >= maximum:
        return ""
    return (
        f"Plan {count} sentences of {minimum}–{maximum} prose words each. "
        "Include the contributor in the first substantive sentence if requested. "
        "Use the remaining space for the requested points and qualifications. "
        "Keep office initials from the passage. Drop optional examples before exceeding the limit. "
    )
