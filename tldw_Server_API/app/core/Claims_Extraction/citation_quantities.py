"""Interpret PDF typography only in the numeric guard's private copy of cited text."""

import re
from collections.abc import Iterator, Sequence
from typing import NamedTuple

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
_SCALES = {"hundred": 100, "thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
_SCALED = re.compile(rf"(\d{{1,12}}(?:\.\d{{1,9}})?)[\s-]+({'|'.join(_SCALES)})\b", re.I)
_MONTH = "January|February|March|April|May|June|July|August|September|October|November|December"
_SPACE = "\u00a0\u2007\u2009\u202f "
_GROUPED = re.compile(rf"(?<!\d)\d{{1,3}}(?:[{_SPACE},.'’]\d{{3}}){{1,4}}(?!\d)")
_SPACED = re.compile(rf"(?<![\w.,$€£/])\d{{1,3}}(?:[{_SPACE}]\d{{3}}){{1,4}}(?![\w%]|[.,/]\d)")
# These numbers name something, so they count nothing: "Chapter 10 argues".
_LABEL = re.compile(
    r"\b(?:amendment|appendix|article|chapter|class|figure|grade|item|level|number|page|paragraph|part|"
    r"phase|rule|section|stage|step|table|title|type|volume)s?\s+$", re.I,
)
_DIGITS = r"\d{1,3}(?:[,\u202f]\d{3}){1,4}|\d{1,15}"
_FIGURE = re.compile(
    rf"(?:\b(?:((?i:since|in|by|until|before|after|from|during|through))|({_MONTH}))\s+)?"
    rf"(?<![\w.,$€£/])({_DIGITS})(?![\w%\u202f]|[.,/]\d)(?:[\s-]+([a-z]{{3,}}))?"
)
_NOT_COUNTED = {"and", "but", "for", "from", "has", "had", "have", "into", "may", "more", "not", "over", "than", "that",
                "the", "through", "until", "was", "were", "when", "which", "while", "who", "will", "with", "would",
                "percent", *_SCALES}
_SENTENCE = re.compile(r"(?<=[.!?;:])(?<!\b[A-Z]\.[A-Z]\.)\s+(?=[^a-z\s])|\n\s*\n")
_CLAUSE_END = re.compile(r",(?!\d)|[;:()]|\b(?:and|but|or|while|whereas)\b", re.I)
_WORD = re.compile(r"[^\W_]+")
_FUNCTION = {"a", "an", "the", "of", "to", "in", "on", "at", "by", "as", "for", "from", "with", "and", "that", "these",
             "those", "which", "is", "are", "was", "were", "be", "been", "has", "have", "had", "its", "their", "will",
             "would", "shall", "should", "must", "can", "about", "approximately", "around", "roughly", "nearly", "almost",
             "estimated"}
_NOT_EXACT = re.compile(
    r"\b(?:not?|never|neither|nor|without|omits?|unanswered|about|approximately|around|roughly|nearly|almost|some|circa|"
    r"estimated?|close|than|over|under|above|below|at (?:least|most)|up to|(?:many|much|few) as|average|mean|median|"
    r"typical(?:ly)?|total\w*|combined|together|altogether|overall|in all|sum|each|every|per)\b|n['’]t\b|[~≈±]", re.I,
)
# Amounts that _SPELLED and the arithmetic below cannot read.
_FRACTION = re.compile(r"\b(?:hal(?:f|ves)|thirds?|quarters?|fourths?|fifths?|sixths?|eighths?|tenths?|couple|pairs?|score|"
                       r"twice|doubl\w+|tripl\w+)\b", re.I)
_WORD_SCALE = re.compile(rf"(?<!\d\s)(?<!\d-)\b(?:{'|'.join(_SCALES)})s?\b|\d\s?(?:k|mn?|bn?)\b", re.I)
_TIME = {"second", "minute", "hour", "day", "week", "month", "year"}
_WORDED_TIME = re.compile(r"(?:\d\.\d+[\s-]+|(?<!\d\s)(?<!\d-)\b)(seconds|minute|hour|daily|day|week|fortnight|month|"
                          r"semester|quarter|year|annual|decade|centur)", re.I)
_DAYS = re.compile(r"\b(?:days?|weeks?|fortnights?|months?)\b", re.I)
_CONVERSIONS = {7, 12, 24, 30, 52, 60, 365}
_YEAR = r"(?:19|20)\d\d"


def _integer(digits: str) -> int:
    return int(re.sub(r"\D", "", digits))


def _numbers(text: str) -> list[int]:
    """Read plain numbers in digits or in words."""
    return [_integer(digits) for digits in re.findall(_DIGITS, text)] + [
        _SPELLED[re.sub(r"[- ]", "", word.lower())] for word in _SPELLED_NUMBER.findall(text)]


def _statement(sentence: str, start: int, end: int) -> str:
    """Return the sentence without its figure, up to the end of the clause that holds the figure."""
    stop = _CLAUSE_END.search(sentence, end)
    return sentence[:start] + " " + sentence[end:stop.start() if stop else None]


def _words(text: str) -> set[str]:
    """Compare statements by their numbers and content words, without inflections."""
    return {re.sub(r"(?<=..)(?:ing|ed|es|s|e)$", "", word) for word in _WORD.findall(text.casefold())
            if word not in _FUNCTION}


class _Figure(NamedTuple):
    value: int
    key: str  # A count's noun, or the word before a date part.
    shown: str
    counted: bool
    statement: str
    sentence: str


def _figures(text: str) -> Iterator[_Figure]:
    """Find each count and date part."""
    text = re.sub(r"\*+|__", "", text)
    text = _SPACED.sub(lambda m: re.sub(r"\s", "\u202f", m[0]), text)
    for sentence in _SENTENCE.split(text):
        found = list(_FIGURE.finditer(sentence))
        # More figures make a table or a list, not a statement.
        for match in found if len(found) <= 20 else ():
            lead, month, digits, noun = match.groups()
            value, start = _integer(digits), match.start(3)
            statement = _statement(sentence, start, match.end(3))
            if month:
                yield _Figure(value, month, f"{month} {digits}", False, statement, sentence)
            elif re.fullmatch(_YEAR, digits):
                if lead:
                    yield _Figure(value, lead.lower(), f"{lead} {digits}", False, statement, sentence)
            # A small count can be the reader's own count of listed items.
            elif (value >= 10 and noun and noun not in _NOT_COUNTED
                    and not _LABEL.search(sentence, max(0, start - 12), start)):
                yield _Figure(value, noun.rstrip("s"), sentence[start:match.end()], True, statement, sentence)


def _miscopied(claimed: str, source: str) -> bool:
    """One wrong, missing, extra or moved digit, or a wrong number of zeros."""
    if claimed.rstrip("0") == source.rstrip("0") or sorted(claimed) == sorted(source):
        return True
    if len(claimed) == len(source):
        return sum(a != b for a, b in zip(claimed, source)) == 1
    short, long = sorted((claimed, source), key=len)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def _worded(value: int, key: str, count: bool, source: str) -> bool:
    """Tell whether the source could give this figure in words, short form or another unit of time."""
    if _FRACTION.search(source) or value >= 100 and _WORD_SCALE.search(source):
        return True
    if count:
        return key in _TIME and any(unit.lower().rstrip("s") != key for unit in _WORDED_TIME.findall(source))
    if value >= 100:
        return bool(re.search(rf"(?<!\d){value % 100:02d}(?!\d)", source))
    return bool(_DAYS.search(source))


def miscopied_figure(claim: str, passages: Sequence[str]) -> str | None:
    """Find a count or date that the cited text gives with different digits in the same statement.

    A claim can round, convert, add up or count, and the source can spell a number out.
    Any figure that might follow from the source in such a way stays with the judge.
    """
    figures = list(_figures(claim))
    if not 0 < len(figures) <= 100:
        return None
    source = "\n\n".join(passages)
    stated = {*_numbers(source), *map(_integer, _GROUPED.findall(source))}
    stated |= {round(float(number) * _SCALES[scale.lower()]) for number, scale in _SCALED.findall(source)}
    if len(stated) > 300:
        return None
    keys = {figure.key for figure in figures}
    given = [(figure, _words(figure.statement)) for figure in _figures(source) if figure.key in keys]
    for value, key, shown, count, statement, _ in figures:
        # "1 250 people" can also be 250 people after a 1.
        if value in stated or ("\u202f" in shown and value % 1000 in stated) or _NOT_EXACT.search(statement):
            continue
        parts = stated | _CONVERSIONS if key in _TIME else stated
        if any(value - n in stated or value + n in stated or (n and value % n == 0 and value // n in parts) for n in stated):
            continue
        words = _words(statement)
        if len(words) < 2 or _worded(value, key, count, source):
            continue
        for other, other_words in given:
            gap = abs(value - other.value)
            if other.key != key or other_words != words or gap < 2 or not _miscopied(str(value), str(other.value)):
                continue
            rounded = value % 10 == 0 and gap * 5 <= other.value or value % 5 == 0 and gap <= 2
            # "15 offices, then 10 in 2020, then 20" also states 45 offices.
            total = sum(n for n in _numbers(other.sentence) if not re.fullmatch(_YEAR, str(n)))
            if not (count and (rounded or value == total)):
                return "The cited text says “{}”, not “{}”".format(*(" ".join(part.split()) for part in (other.shown, shown)))
    return None


def quantity_revision(claim: str, passages: list[str]) -> bool:
    """Invalidate only receipts that may have used the old numeric interpretation."""
    if extra_quantity(claim) or _CHAPTER.search(claim) or numeric_copy(claim, claim=True) != claim:
        return True
    return any(numeric_copy(p) != p or ("|" in p and "($" in p) for p in passages)
