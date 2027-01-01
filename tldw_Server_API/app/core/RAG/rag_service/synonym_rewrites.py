"""Literal, ordered synonym substitutions shared by RAG query providers."""

import re
from collections.abc import Iterable, Iterator


def term_pattern(terms: Iterable[str]) -> re.Pattern[str]:
    """Match complete literal terms, preferring the longest at the same position."""
    alternatives = "|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True) if term)
    return re.compile(r"(?<!\w)(?:" + (alternatives or r"(?!)") + r")(?!\w)", re.IGNORECASE)


def match_case(original: str, replacement: str) -> str:
    """Preserve uppercase and title-case tokens, including repeated occurrences."""
    if original.isupper():
        return replacement.upper()
    if original.istitle():
        return replacement.capitalize()
    return replacement


def synonym_rewrites(query: str, term: str, aliases: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Yield each distinct literal substitution in provider order."""
    pattern = term_pattern([term])
    seen = {query}
    for alias in aliases:
        if not alias or alias.casefold() == term.casefold():
            continue
        def replace_match(match: re.Match[str], replacement: str = alias) -> str:
            return match_case(match[0], replacement)

        rewritten = pattern.sub(replace_match, query)
        if rewritten not in seen:
            seen.add(rewritten)
            yield alias, rewritten
