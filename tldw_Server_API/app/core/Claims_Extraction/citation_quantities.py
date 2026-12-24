"""Interpret PDF typography only in the numeric guard's private copy of cited text."""

import re
from collections.abc import Iterator, Sequence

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


_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SPELLED = {word: value for value, word in enumerate(_ONES)} | {"dozen": 12, "decade": 10}
_SPELLED |= {ten + one: 10 * i + _SPELLED.get(one, 0) for i, ten in enumerate(_TENS, 2) for one in ("", *_ONES[1:10])}
_SPELLED_NUMBER = re.compile(rf"\b(?:(?:{'|'.join(_TENS)})(?:[- ]?(?:{'|'.join(_ONES[1:10])}))?|{'|'.join(_SPELLED)})\b", re.I)
_DIGITS = r"\d{1,3}(?:,\d{3})+|\d{1,15}"
_FIGURE = re.compile(
    r"(?:\b(?:((?i:since|in|by|until|before|after|from|during|through))|(?<![Aa]s of )((?:January|February|March|April|"
    rf"May|June|July|August|September|October|November|December)))\s+)?(?<![\w.,$€£/])({_DIGITS})(?![\w%]|[.,/]\d)"
    r"(?:[\s-]+([a-z]{3,}))?"
)
_NOT_COUNTED = {"and", "but", "for", "from", "has", "had", "have", "into", "may", "more", "not", "over", "than", "that",
                "the", "through", "until", "was", "were", "when", "which", "while", "who", "will", "with", "would",
                "percent", "thousand", "million", "billion", "trillion"}
_ABSENCE = re.compile(r"\b(?:not?|never|neither|nor|without|omits?|unanswered)\b|n['’]t\b", re.I)
_LIMIT = re.compile(r"\b(?:than|over|under|above|below|at least|at most|up to)\s+$", re.I)
_LARGE = re.compile(r"\b(?:hundred|thousand|million|billion)\b", re.I)
_CONVERSIONS = {7, 12, 24, 30, 52, 60, 365}


def _figures(text: str) -> Iterator[tuple[int, str, str, int | None]]:
    """Yield a count with its noun, or a date part with the word before it, the words shown and a count's offset."""
    for match in _FIGURE.finditer(text):
        lead, month, digits, noun = match.groups()
        value = int(digits.replace(",", ""))
        if month:
            yield value, month, f"{month} {digits}", None
        elif re.fullmatch(r"(?:19|20)\d\d", digits):
            if lead:
                yield value, lead.lower(), f"{lead} {digits}", None
        # A small count can be the reader's own count of listed items.
        elif value >= 10 and noun and noun not in _NOT_COUNTED:
            yield value, noun.rstrip("s"), " ".join(text[match.start(3):match.end()].split()), match.start(3)


def _miscopied(claimed: str, source: str) -> bool:
    """One wrong, missing, extra or moved digit, or a wrong number of zeros."""
    if claimed.rstrip("0") == source.rstrip("0") or sorted(claimed) == sorted(source):
        return True
    if len(claimed) == len(source):
        return sum(a != b for a, b in zip(claimed, source)) == 1
    short, long = sorted((claimed, source), key=len)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def miscopied_figure(claim: str, passages: Sequence[str]) -> str | None:
    """Find a count or date that the cited text gives for the same thing with different digits.

    A claim can round, convert, add up or count, so a number that is only missing from
    the cited text stays with the judge.
    """
    if _ABSENCE.search(claim):
        return None
    figures = list(_figures(claim))
    if not figures:
        return None
    source = "\n".join(passages)
    stated = {int(digits.replace(",", "")) for digits in re.findall(_DIGITS, source)}
    stated |= {_SPELLED[re.sub(r"[- ]", "", word.lower())] for word in _SPELLED_NUMBER.findall(source)}
    if len(stated) > 300:
        return None
    given: dict[str, dict[int, str]] = {}
    for value, key, shown, _ in _figures(source):
        given.setdefault(key, {})[value] = shown
    for value, key, shown, count_at in figures:
        others = given.get(key)
        if not others or value in stated or (count_at is not None and _LIMIT.search(claim, 0, count_at)):
            continue
        if value % 100 == 0 and _LARGE.search(source) or stated & {2 * value, 3 * value, 4 * value}:
            continue
        if any(value - n in stated or value + n in stated
               or (n and value % n == 0 and value // n in stated | _CONVERSIONS) for n in stated):
            continue
        for other, quote in others.items():
            rounded = count_at is not None and value % 10 == 0 and abs(value - other) * 5 <= other
            if abs(value - other) > 1 and not rounded and _miscopied(str(value), str(other)):
                return f"The cited text says “{quote}”, not “{shown}”"
    return None


def quantity_revision(claim: str, passages: list[str]) -> bool:
    """Invalidate only receipts that may have used the old numeric interpretation."""
    if extra_quantity(claim) or _CHAPTER.search(claim) or numeric_copy(claim, claim=True) != claim:
        return True
    return any(numeric_copy(p) != p or ("|" in p and "($" in p) for p in passages)
