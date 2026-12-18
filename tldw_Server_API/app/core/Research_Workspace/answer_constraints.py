"""Constraints shared by focused workspace prompts and the offline evaluator."""

import re

_WORD_RANGE = re.compile(r"(?<![\w.,])(\d{1,5})\s*(?:[-–—]|to)\s*(\d{1,5})\s+words?\b", re.I)
_PLAIN_LANGUAGE = re.compile(
    r"\b(?:non[- ]?(?:specialists?|experts?|technical)|lay(?:people|persons?| readers?| audience)|"
    r"general (?:audience|readers?|public)|beginners?|plain (?:english|language))\b", re.I,
)
_BRIEF = re.compile(r"\b(?:summari[sz]e|summary|brief|overview)\b", re.I)


def is_plain_brief(instruction: str, bounds: tuple[int, int] | None) -> bool:
    """Use the general-reader outline only for a requested short summary."""
    return (bounds is None or bounds[1] <= 300) and bool(
        _PLAIN_LANGUAGE.search(instruction) and _BRIEF.search(instruction)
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
    outline = is_plain_brief(instruction, bounds)
    if (bounds is None and not outline) or (bounds and bounds[1] > 300):
        return ""
    guidance = (
        "Build the brief around the central points. Use one idea per sentence. Explain each point, "
        "its rationale and how it works before adding any other topic. Prefer self-contained support. "
        "For a requested qualification, prefer an explicit rule with a trigger and consequence, "
        "such as a source sentence beginning with if or when. State both parts. "
        "Keep the entire qualifying phrase with its action, including the affected group and reason. "
        "If it cannot fit, omit the optional detail instead of broadening it. "
    )
    if plain:
        guidance += (
            "For a general reader, avoid unexplained abbreviations. Use the source's full name or "
            "a clear role instead. Skip peripheral examples, technical lists and metaphors unless "
            "requested. Keep relationships in full words, including both sides of a boundary. "
        )
    if outline:
        guidance += (
            "Outline one block per requested point. Divide the sentences among those blocks, "
            "reserving room for any requested qualification. Stay with those points until the end. "
            "Use spare words to explain why a point matters, without introducing a new topic. "
            "Name the contributor once when clear. Use familiar words and remove unexplained initials. "
            "Keep the whole noun phrase that defines a subgroup or a relationship, even if another "
            "detail must go. Avoid invented compound labels that can change which noun a phrase "
            "modifies. Check each sentence against "
            "its own cited text, then check the total prose length. "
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
