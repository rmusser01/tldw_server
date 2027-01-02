"""Literal citation syntax shared by source verification and offline receipts."""

import re
from collections.abc import Mapping
from typing import Any

import regex

# After a "[" with no "]" on its line, skip the line. Later "[" there cannot close either.
_CLOSE = r"(?:\]|(*SKIP)(*FAIL))"
_BRACKET = regex.compile(r"\[([^\]\n]+)" + _CLOSE)
# Join only adjacent bracket groups, optionally separated by one list delimiter.
# Sentence punctuation, words, ranges, bullets and blank lines are not separators.
CITATION_RUN = regex.compile(
    r"\[[^\]\n]+" + _CLOSE + r"(?:[ \t]*(?:\r?\n[ \t]*)?(?:[,;][ \t]*(?:\r?\n[ \t]*)?)?\[[^\]\n]+\])*"
)
_PAGE = r"([1-9][0-9]*)(?:[ \t]*[-–][ \t]*([1-9][0-9]*))?"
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
    for group in _BRACKET.findall(text):
        annotated = _ANNOTATED_NUMERIC.fullmatch(group.strip())
        if annotated:
            ids.append(annotated[1])
        else:
            ids.extend(token.strip().removeprefix("Source ") for token in group.split(","))
    return list(dict.fromkeys(ids))


def _pages(first: str, last: str | None) -> range:
    """Read "112–13" as 112 to 113. No document has a page number of ten digits."""
    last = last or first
    if len(last) < len(first):
        last = first[:len(first) - len(last)] + last
    return range(int(first[:10]), int(last[:10]) + 1)


def wrong_page(text: str, page_spans: Mapping[str, Any]) -> bool:
    """Compare annotated PDF and printed pages with the page spans of each cited ID.

    Only a full mismatch is wrong. A quote can come from one page of a longer cited
    passage, and evidence without page numbers or numeric page labels proves nothing.
    """
    for group in _BRACKET.findall(text):
        cited = _ANNOTATED_NUMERIC.fullmatch(group.strip())
        spans = page_spans.get(cited[1]) if cited else None
        if not cited or not isinstance(spans, list) or not all(isinstance(span, Mapping) for span in spans):
            continue
        numbers = [span.get("page_number") for span in spans]
        labels = [str(span.get("printed_page_label")) for span in spans]
        if all(type(number) is int for number in numbers):
            pages = _pages(cited[2], cited[3])
            if numbers and not any(number in pages for number in numbers):
                return True
        if cited[4] and all(re.fullmatch(r"[0-9]{1,9}", label) for label in labels):
            pages = _pages(cited[4], cited[5])
            if labels and not any(int(label) in pages for label in labels):
                return True
    return False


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


def bracket_groups(text: str) -> set[str]:
    """Collect what stands in brackets, without its spaces: "[8, 9]" and "[8,9]" are the same marker."""
    return {"".join(group.split()) for group in _BRACKET.findall(text)}


def section_references(text: str, source: str = "") -> set[str]:
    """Collect literal evidence references, including malformed and passage-only IDs.

    A small number in brackets can be a shortened ID or the source's own note marker.
    It is a marker only if the supplied source has the same bracket.
    """
    markers = bracket_groups(source)
    # Prose can say "E15 fuel" or "grade E4", so an ID outside brackets needs its dots.
    references = set(re.findall(r"\bE\d+(?:\.\d+)+\b", text))
    for group in _BRACKET.findall(text):
        # "[2015]" is a year. Beside an ID, every number is a shortened ID: "[E1.1.1, 2]".
        numbers = "".join(group.split())
        if all(token.isdecimal() for token in numbers.split(",")):
            if numbers not in markers:
                references.update(token for token in numbers.split(",") if re.fullmatch(r"[1-9]\d{0,2}", token))
            continue
        for token in extract_citation_ids(f"[{group}]"):
            if re.match(r"[EP]\d", token) or token.isdecimal():
                references.add(token)
    return references
