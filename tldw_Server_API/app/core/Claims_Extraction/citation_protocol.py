"""Keep conditional prompt changes and eligibility for receipt reuse in sync."""

import re

from .citation_syntax import CITATION_RUN

SUPPORT_PROTOCOL = "propositions-v26"
# Match the same personal reporting construction as the byline check.
WRITER_VERB = re.compile(r"\s+(?:writes|argues|advocates)\b")
_PRIORITY_ACTION = re.compile(r"\bprioriti[sz](?:e|es|ing)\b", re.I)
NAMED_FUND = re.compile(r"\b(?:(?:The|Return|Transfer|Use) )?((?:[A-Z][\w-]+ ){2,5}Fund)\b")
DESIGN_CONDITION = re.compile(r"\bunder (?:either|both|each|the proposed) (?:models?|plans?|options?)\b", re.I)
_COUNT = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
ORDERED_COUNTS = re.compile(
    r"\b([A-Z]{2,12})\s+and\s+(?:the\s+)?([A-Z]{2,12})\s+"
    r"(?:had|have|reported|recorded)\s+([a-z]{3,30}s)\s+of\s+(?:(?:about|approximately)\s+)?"
    rf"({_COUNT})\s+and\s+({_COUNT})\s+([a-z]+),?\s+respectively\b"
)
_INSTITUTION = r"(?:Center|Commission|Council|Committee|Board|Office|Agency|Department)"
NAMED_BODY = re.compile(
    rf"\b([A-Z][\w-]+) ({_INSTITUTION}) ((?:for|of|on) [A-Z][\w-]+(?: [A-Z][\w-]+){{1,3}})\b"
)
ASSIGNED_ACTION = re.compile(r"\b([A-Z][\w-]+) (?:(?:should|must) ([a-z]+)|(study))\b")
_V21 = re.compile(r"prioriti|forbids|prohibits|bars|bans", re.I)
# Include every "and" boundary affected by joint-subject parsing, even when
# the judge eventually sees only one of the independently checked clauses.
_SCOPE = re.compile(
    r"[,;]|\b(?:and|or|but|while|when|where|which|that|unless|if|until|only|any|every|"
    r"because|including|says|urges|recommends|argues|reports)\b", re.I,
)


def needs_scope_comparison(text: str) -> bool:
    """Identify coordination, qualifications and reported proposals in strict checks."""
    return bool(_SCOPE.search(text))


def needs_confirmation(text: str) -> bool:
    """Double-check complex summary prose, not short claims or structured extraction fields."""
    if any(field in text for field in ("Attributed to:", "Interpretation:", "Limitations:")):
        return False
    prose = CITATION_RUN.sub("", text).strip()
    if _PRIORITY_ACTION.search(prose):
        return True
    return needs_scope_comparison(prose) and (len(prose) >= 120 or bool(re.search(r"\b(?:every|any)\b", prose)))


def revised_scope(text: str) -> bool:
    """Identify claims affected by the revised comparison and editorial guidance."""
    return bool(re.search(r"\b(?:would|argues|byline|attributed|whereas|while)\b", text, re.I))


def compatible_finding(protocol: str | None, text: str) -> bool:
    """Admit only known protocols and only outside all subsequent change sets."""
    if protocol == SUPPORT_PROTOCOL:
        return True
    if WRITER_VERB.search(text) or _PRIORITY_ACTION.search(text) or re.search(r",\s+(?:while|whereas)\s+", text):
        return False
    if protocol == "propositions-v25":
        return True
    if DESIGN_CONDITION.search(text) or NAMED_FUND.search(text):
        return False
    if protocol == "propositions-v24":
        return True
    if (needs_confirmation(text) or revised_scope(text)
            or re.search(r"\b(?:chapter\s+\d+|consent|permission)\b|(?:[A-Z]\.){2,}", text, re.I)):
        return False
    if protocol == "propositions-v23":
        return True
    if ORDERED_COUNTS.search(text):
        return False
    if protocol == "propositions-v22":
        return True
    if protocol == "propositions-v20" and _V21.search(text):
        return False
    return (
        protocol in ("propositions-v20", "propositions-v21")
        and not needs_scope_comparison(text)
        and not NAMED_BODY.search(text)
        and not ASSIGNED_ACTION.search(text)
    )
