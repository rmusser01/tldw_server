"""Keep conditional prompt changes and eligibility for receipt reuse in sync."""

import re

SUPPORT_PROTOCOL = "propositions-v23"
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


def compatible_finding(protocol: str | None, text: str) -> bool:
    """Admit only known protocols and only outside all subsequent change sets."""
    if protocol == SUPPORT_PROTOCOL:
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
