"""Narrow source-dependent scope checks shared by Claims and receipt reuse."""

import re
from collections.abc import Sequence

_PROGRAM = r"\b(programs?|initiatives?|projects?|campaigns?|measures?)\s+"
_GOAL = re.compile(_PROGRAM + r"(?:aimed at|with the (?:goal|aim) of)\s+([a-z]{3,}ing)\b", re.I)
_RESULT = re.compile(_PROGRAM + r"([a-z]{3,}ing)\b", re.I)


_OFFICE = re.compile(r"\bOffice of (?:the )?([A-Z][a-z]+(?: (?:and )?(?!Director\b)[A-Z][a-z]+){1,4})\b")
_DIRECTOR = re.compile(r"\b(O[A-Z]{2,5}) [Dd]irector\b")


def _director_mismatch(claim: str, passages: Sequence[str]) -> bool:
    """Check an expanded office name only when the source identifies a single office director."""
    if not re.search(r"\bdirector\b", claim, re.I):
        return False
    offices = list(_OFFICE.finditer(claim))
    if len(offices) != 1:
        return False
    office = offices[0]
    initials = "O" + "".join(word[0] for word in office[1].split() if word[0].isupper())
    titles = {name for source in passages for name in _DIRECTOR.findall(source)}
    if len(titles) != 1 or initials in titles:
        return False
    return not any(office[0].casefold() in source.casefold()
                   or re.search(r"\b" + re.escape(initials) + r"\b", source) for source in passages)


def scope_conflict(claim: str, passages: Sequence[str]) -> str | None:
    """Catch dropped purpose language without treating a separate result as a goal."""
    if _director_mismatch(claim, passages):
        return "Check the office initials against the director named in the passage"
    results = {(noun.lower(), verb.lower()) for noun, verb in _RESULT.findall(claim)}
    if not results:
        return None
    for passage in passages:
        for match in _GOAL.finditer(passage):
            noun, verb = match[1].lower(), match[2].lower()
            if (noun, verb) not in results:
                continue
            # Another occurrence of the action could supply independent evidence.
            # Leave those cases to semantic review, including inflected past tense.
            stem = verb[:-3]
            if stem[-1] == stem[-2]:
                stem = stem[:-1]
            action = re.compile(r"\b" + re.escape(stem) + r"\w*\b", re.I)
            if sum(len(action.findall(source)) for source in passages) == 1:
                return "Retain the stated goal. Cite a result before describing the program as achieving it"
    return None
