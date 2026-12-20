"""Literal citation syntax shared by source verification and offline receipts."""

import re

# Join only adjacent bracket groups, optionally separated by one list delimiter.
# Sentence punctuation, words, ranges, bullets and blank lines are not separators.
CITATION_RUN = re.compile(
    r"\[[^\]\n]+\](?:[ \t]*(?:\r?\n[ \t]*)?(?:[,;][ \t]*(?:\r?\n[ \t]*)?)?\[[^\]\n]+\])*"
)
_PAGE = r"[1-9][0-9]*(?:[ \t]*[-–][ \t]*[1-9][0-9]*)?"
_ANNOTATED_NUMERIC = re.compile(
    r"(?:Source )?([1-9][0-9]*)[ \t]*,[ \t]*PDF pp?\.[ \t]*" + _PAGE
    + r"(?:[ \t]*[,;][ \t]*printed pp?\.[ \t]*" + _PAGE + r")?\Z"
)


def extract_citation_ids(text: str) -> list[str]:
    """Return literal IDs, recognizing only the bounded numeric PDF-location form.

    Unknown bracket content remains an unresolved ID; location text is ignored
    only when the entire canonical annotation matches. Citation ranges are never
    expanded and this function supplies no source or page authority.
    """
    ids = []
    for group in re.findall(r"\[([^\]\n]+)\]", text):
        annotated = _ANNOTATED_NUMERIC.fullmatch(group.strip())
        if annotated:
            ids.append(annotated[1])
        else:
            ids.extend(token.strip().removeprefix("Source ") for token in group.split(","))
    return list(dict.fromkeys(ids))


def qa_copy_key(text: str, ids: list[str]) -> tuple[str, tuple[str, ...]] | None:
    """Match answer prose to its evidence row within one resolved passage map."""
    if not ids or not all(re.fullmatch(r"P[1-9]\d*", key) for key in ids):
        return None
    suffix = CITATION_RUN.search(text)
    if not suffix or suffix.end() != len(text):
        return None
    # A period after the preceding citation belongs to the previous sentence.
    # Keep decimal points, case, internal punctuation and ordered evidence intact.
    body = text[:suffix.start()].rstrip()
    if body.startswith(". "):
        body = body[2:].lstrip()
    body = body.removesuffix(".")
    return (body, tuple(ids)) if body else None


def section_references(text: str) -> set[str]:
    """Collect literal evidence references, including malformed and passage-only IDs."""
    references = set(re.findall(r"\bE\d+(?:\.\d+)*\b", text))
    for match in CITATION_RUN.finditer(text):
        for token in extract_citation_ids(match.group()):
            if re.match(r"[EP]\d", token) or token.isdecimal():
                references.add(token)
    return references
