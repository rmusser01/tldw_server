"""Narrow source-dependent scope checks shared by Claims and receipt reuse."""

import re
from collections.abc import Sequence

_PROGRAM = r"\b(programs?|initiatives?|projects?|campaigns?|measures?)\s+"
_GOAL = re.compile(_PROGRAM + r"(?:aimed at|with the (?:goal|aim) of)\s+([a-z]{3,}ing)\b", re.I)
_RESULT = re.compile(_PROGRAM + r"([a-z]{3,}ing)\b", re.I)


_OFFICE = re.compile(r"\bOffice of (?:the )?([A-Z][a-z]+(?: (?:and )?(?!Director\b)[A-Z][a-z]+){1,4})\b")
_DIRECTOR = re.compile(r"\b(O[A-Z]{2,5}) [Dd]irector\b")

_REPRESENTATION = re.compile(
    r"\b(?:exclusive representation|choose (?:who represents|their (?:bargaining |negotiating )?representative))\b",
    re.I,
)
_JOIN_CHOICE = re.compile(
    r"\b(?:(?:(?:choose|decide) whether (?:or not )?to|no longer (?:have|need) to) "
    r"join (?:a |the |their )?(?:labor )?unions?|union membership (?:is |would be )?(?:optional|voluntary))\b", re.I,
)
_JOIN_RIGHT = re.compile(
    r"\b(?:right to join|may join|free to join|can opt out of (?:the )?union|voluntary (?:union )?membership|"
    r"(?:not (?:forced|required|obligated)|cannot be (?:forced|required)) to join)\b", re.I,
)
_CAPACITY = re.compile(
    r"\blimited (?:to no )?capacity to (?:measure|assess) (?:the )?[_*]*social[_*]*[- ]costs?\b", re.I,
)
_BLANKET_RESTRICTION = re.compile(
    r"\b(?:stay out of|(?:must|should|may) not (?:measure|assess)|(?:barred|prohibited) from (?:measuring|assessing)) "
    r"(?:(?:the|any|all) )?[_*]*social[_*]*[- ]costs?\b", re.I,
)
_CHOICE_RULES = (
    (_REPRESENTATION, "Identify the specific choice and whose obligation changes. Choosing a representative, "
     "joining an organization and requiring it to represent nonmembers are separate propositions."),
    (_CAPACITY, "Distinguish limited capacity to measure costs from a prohibition. Keep objections to political "
     "trade-offs specific to those assessments and distinguish proposals from current law."),
)


def revised_choice_scope(passages: Sequence[str]) -> bool:
    """The same source cues govern answer guidance, verification and receipt upgrades."""
    return any(pattern.search(source) for pattern, _ in _CHOICE_RULES for source in passages)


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
    """Check unsupported changes of object, scope and purpose across all cited passages."""
    if _director_mismatch(claim, passages):
        return "Check the office initials against the director named in the passage"
    if (_JOIN_CHOICE.search(claim)
            and any(_REPRESENTATION.search(p) for p in passages)
            and not any(_JOIN_CHOICE.search(p) or _JOIN_RIGHT.search(p) for p in passages)):
        return "Cite a change to membership rights. Choosing who represents workers does not establish one"
    if (_BLANKET_RESTRICTION.search(claim) and any(_CAPACITY.search(p) for p in passages)
            and not any(_BLANKET_RESTRICTION.search(p) for p in passages)):
        return "Cite the wider restriction. Limited capacity does not prohibit all assessments"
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


# These are prompts for closer reading, never evidence of a contradiction.
# Use the same triggers at generation, at review and when reusing a receipt.
SOURCE_RELATIONSHIPS = (
    *_CHOICE_RULES,
    (re.compile(r"\beither\b[^.!?;\n]{1,180}\bor\b", re.I),
     "Keep both alternatives. Membership in a group does not establish which alternative holds."),
    (re.compile(r"\b(?:outside|within the|except for|apart from) [\w-]+", re.I),
     "Preserve the exact boundary and what it modifies. Being outside a subgroup can still mean "
     "being inside its parent group."),
    (re.compile(r"\b([a-z]{3,}(?:ing|ed|s)) and [a-z]{3,}(?:ing|ed|s)\b[^!?]{1,240}?\b\1\b", re.I),
     "Check each verb against each object separately. If only one verb recurs, do not carry "
     "the other verb over to the new object."),
    (re.compile(r"\b(?:this|that) (?:idea|proposal|change|plan|option|approach)\b", re.I),
     "Name the specific action each judgment refers to. A new action in the next sentence "
     "can have a different assessment."),
    (re.compile(r"\b(?:(?:recommend|request|suggest)(?:s|ed|ing)?|propos(?:e[sd]?|ing)) that [^.!?;\n]{1,90}?"
                r"\b(?:authori[sz]e|require|direct|permit|allow|appoint|instruct)\b", re.I),
     "Identify the proposer, the authorizing actor and the performer separately."),
)


def source_review(passages: Sequence[str]) -> str:
    """Ask the verifier to check the cited relationships without presupposing a verdict."""
    rules = [rule for pattern, rule in SOURCE_RELATIONSHIPS if any(pattern.search(p) for p in passages)]
    if not rules:
        return ""
    return "Check each relevant source relationship against the claim. " + " ".join(rules)
