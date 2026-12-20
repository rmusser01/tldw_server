"""Interpret PDF typography only in the numeric guard's private copy of cited text."""

import re

_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d{1,15})(?:\.\d{1,9})?"
_SCALE = r"(?:thousand|million|billion)"
_EMPHASIS = re.compile(
    rf"(?<!\w)(\*\*|__|_|\*)({_NUMBER}[ \t]+(?:percent|{_SCALE}))\1(?!\w)", re.I,
)
_SPLIT_DECIMAL = re.compile(rf"(?<![\w.,])(\d+)[ \t]+\.(\d+)(?=[ \t]+{_SCALE}\b)", re.I)
_HYPHENATED = re.compile(rf"(?<=\d)-({_SCALE})(?=-[A-Za-z])", re.I)
# A compound adjective can end at the scale ("an under-$700-million estimate").
# Require the dollar sign here so URL slugs don't introduce scaled quantities.
COMPOUND_DOLLARS = re.compile(rf"(\${_NUMBER})-({_SCALE})\b(?!-[A-Za-z])", re.I)
_DOLLAR_RANGE = re.compile(
    rf"([$]{_NUMBER})([ \t]+to[ \t]+[$]{_NUMBER}[ \t]+)({_SCALE})\b", re.I,
)
_YEAR_RULE = re.compile(r"\b((?:19|20)\d{2})[ \t]+K(?=-[Pp]ercent\b)")
_LIST_ITEM = re.compile(r"^\d{1,3}[.)][ \t]+(?=[A-Za-z*])")
_CHAPTER = re.compile(r"\bchapter\s+\d+\b", re.I)
COLUMN_DOLLARS = re.compile(r"\(\$[ \t]*(thousand|million|billion|trillion)s?\)$", re.I)
_EXTRA_QUANTITY = re.compile(rf"\d(?:-{_SCALE}-|[ \t]+k\b)", re.I)


def numeric_copy(text: str, *, claim: bool = False) -> str:
    """Keep scales local to the quantity, without joining columns or unrelated clauses."""
    if claim:
        text = _LIST_ITEM.sub("", text)
    text = _EMPHASIS.sub(r"\2", text)
    text = _SPLIT_DECIMAL.sub(r"\1.\2", text)
    text = _HYPHENATED.sub(r" \1", text)
    text = COMPOUND_DOLLARS.sub(r"\1 \2", text)
    text = _DOLLAR_RANGE.sub(r"\1 \3\2\3", text)
    # Separate a named rule from the year. The guard reads a trailing K as thousand.
    return _YEAR_RULE.sub(r"\1 (K)", text)


def extra_quantity(text: str) -> bool:
    """Catch scales and year/kilo ambiguities missed by the general statistics classifier."""
    return bool(_EXTRA_QUANTITY.search(text))


def quantity_revision(claim: str, passages: list[str]) -> bool:
    """Invalidate only receipts that may have used the old numeric interpretation."""
    if extra_quantity(claim) or _CHAPTER.search(claim) or numeric_copy(claim, claim=True) != claim:
        return True
    return any(numeric_copy(p) != p or ("|" in p and "($" in p) for p in passages)
