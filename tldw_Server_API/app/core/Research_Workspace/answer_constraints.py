"""Constraints shared by focused workspace prompts and the offline evaluator."""

import re

_WORD_RANGE = re.compile(r"(?<![\w.,])(\d{1,5})\s*(?:[-–—]|to)\s*(\d{1,5})\s+words?\b", re.I)
_PLAIN_LANGUAGE = re.compile(
    r"\b(?:non[- ]?(?:specialists?|experts?|technical)|lay(?:people|persons?| readers?| audience)|"
    r"general (?:audience|readers?|public)|beginners?|plain (?:english|language))\b", re.I,
)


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


def brief_plan(bounds: tuple[int, int] | None, *, instruction: str = "") -> str:
    """Choose a feasible sentence budget and preserve conditions even in a tight brief."""
    plain = bool(_PLAIN_LANGUAGE.search(instruction))
    if bounds is None:
        if not plain or not re.search(r"\b(?:summari[sz]e|summary|brief|overview)\b", instruction, re.I):
            return ""
    elif bounds[1] > 300:
        return ""
    guidance = (
        "Choose central points in source order within each requested topic. Use one idea per sentence. "
        "Prefer a direct condition on a central point over a separate anecdote. "
        "Keep the entire qualifying phrase with its action, including who qualifies, why and under "
        "what conditions. If it cannot fit, omit the optional detail instead of broadening it. "
        "Never replace a relationship between two groups with a compressed adjective. "
    )
    if plain:
        guidance += (
            "For a general reader, avoid unexplained abbreviations. Use the source's full name or "
            "a clear role instead. Omit technical lists unless requested. "
        )
    if bounds is None or bounds[0] < 60 or re.search(r"\bsentences?\b", instruction, re.I):
        return guidance
    low, high = bounds
    target = (low + high) // 2
    count = max(3, round(target / (20 if plain else 30)))
    minimum = (low + count - 1) // count
    maximum = min(high // count, target // count + 2)
    if minimum >= maximum:
        return guidance
    return (
        f"Plan {count} sentences of {minimum}–{maximum} prose words each. "
        "Include the contributor in the first substantive sentence if requested. "
        "Use the remaining space for the requested points and qualifications. "
        + guidance
    )
