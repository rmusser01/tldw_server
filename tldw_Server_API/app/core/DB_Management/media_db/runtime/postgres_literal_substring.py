"""PostgreSQL substring positions with Python's Unicode lower() semantics."""

import json
from functools import cache
from sys import maxunicode


@cache
def _lowercase_sources() -> tuple[dict[str, str], dict[str, str]]:
    """Index non-ASCII mappings from the running Python Unicode database."""
    simple: dict[str, str] = {}
    expansions: dict[str, str] = {}
    for point in range(128, maxunicode + 1):
        char = chr(point)
        lowered = char.lower()
        if lowered == char:
            continue
        if len(lowered) == 1:
            simple[lowered] = simple.get(lowered, "") + char
        else:
            expansions[char] = lowered
    return simple, expansions


def _character_class(points: list[int]) -> str:
    """Compact code point ranges for a PostgreSQL regexp under the C collation."""
    ranges: list[list[int]] = []
    for point in points:
        if ranges and ranges[-1][1] + 1 == point:
            ranges[-1][1] = point
        else:
            ranges.append([point, point])

    def literal(point: int) -> str:
        # ASCII includes punctuation with special meaning inside a bracket expression.
        return chr(point) if point > 127 else f"\\u{point:04x}"

    return "[" + "".join(literal(lo) if lo == hi else f"{literal(lo)}-{literal(hi)}" for lo, hi in ranges) + "]"


@cache
def _sigma_classes() -> tuple[list[int], list[int]]:
    """Use the running Unicode version to classify the context around a Greek sigma."""
    cased, ignorable = [], []
    for point in range(maxunicode + 1):
        char = chr(point)
        # Probe str.lower directly: a cased character triggers final sigma by itself.
        # An ignorable one instead carries through the preceding A's cased context.
        if (char + "Σ").lower().endswith("ς"):
            cased.append(point)
        elif ("A" + char + "Σ").lower().endswith("ς"):
            ignorable.append(point)
    return cased, ignorable


@cache
def _final_sigma_pattern() -> str:
    """A cased predecessor and no cased successor, skipping case-ignorable characters."""
    cased, ignorable = _sigma_classes()
    before, skip = _character_class(cased), _character_class(ignorable)
    return f"(?<={before}{skip}*)Σ(?!{skip}*{before})"


def _ascii_token_position(needle: str) -> tuple[str, tuple[str, ...]]:
    """Compare Unicode outputs using ASCII tokens when a database cannot store all Unicode.

    Each source character contributes its lowercase tokens or a barrier. Token delimiters
    prevent partial code point matches. Even an unrepresentable lowercase expansion can
    thus participate in a match without sending its characters as database text.
    """
    letters = set(needle)
    simple, expansions = _lowercase_sources()

    def token(char: str) -> str:
        return f"<{ord(char):x}>" if char in letters else "#"

    replacements = {char: token(char) for char in letters}
    for letter in letters:
        for source in simple.get(letter, ""):
            replacements[source] = token(letter)
        if "a" <= letter <= "z":
            replacements[letter.upper()] = token(letter)
    for source, lowered in expansions.items():
        if letters.intersection(lowered):
            replacements[source] = "".join(map(token, lowered))

    sigma = bool(letters.intersection("ςσ"))
    default = "#"
    if sigma:
        # Keep one context label per character until final sigmas have been resolved.
        cased, ignorable = _sigma_classes()
        labels = {chr(point): "C" for point in cased}
        labels.update((chr(point), "I") for point in ignorable)
        labels["Σ"] = "S"
        replacements = {
            char: labels.get(char, "N") + replacements.get(char, "#") + ";"
            for char in labels.keys() | replacements.keys()
        }
        default = "N#;"

    encoded = {char.encode("utf-8").hex(): value for char, value in replacements.items()}
    params = [json.dumps(encoded, separators=(",", ":")), default]
    expression = """(SELECT string_agg(COALESCE(?::jsonb ->> encode(convert_to(ch, 'UTF8'), 'hex'), ?), '' ORDER BY n)
        FROM unnest(string_to_array(keyword, NULL)) WITH ORDINALITY AS chars(ch, n))"""
    if sigma:
        expression = f"""translate(regexp_replace({expression} COLLATE "C", ?, ?, 'g'), 'CINS;', '')"""
        params.extend((r"(?<=[CS][^;]*;(?:I[^;]*;)*)S[^;]*;(?!(?:I[^;]*;)*[CS])", "C" + token("ς") + ";"))
    encoded_needle = "".join(map(token, needle))
    # Ordinary ASCII keywords can still use native lower and skip projection into tokens.
    ascii_position = "0"
    if needle.isascii():
        ascii_position = """strpos(lower(keyword COLLATE "C"), ?)"""
        params.insert(0, needle)
    expression = f"""CASE WHEN octet_length(convert_to(keyword, 'UTF8')) = char_length(keyword)
        THEN {ascii_position} ELSE strpos({expression} COLLATE "C", ?) END"""
    return expression, (*params, encoded_needle)


def postgres_lowered_position(query: str, *, unicode_text: bool = True) -> tuple[str, tuple[str, ...]]:
    """Classify matches as absent, prefix, or infix, without transferring candidate rows.

    Only characters that can contribute to the needle need conversion. An unrelated
    expansion may change the exact offset of an infix, which callers never use.
    """
    needle = query.lower()
    letters = set(needle)
    simple, expansions = _lowercase_sources()
    expression = 'keyword COLLATE "C"'
    params: list[str] = []

    # Final sigma is the context-sensitive mapping in Unicode's default lowercase rules.
    if letters.intersection("σς"):
        expression = """CASE WHEN strpos(keyword COLLATE "C", 'Σ') > 0
            THEN regexp_replace(keyword COLLATE "C", ?, 'ς', 'g') ELSE keyword COLLATE "C" END"""
        params.append(_final_sigma_pattern())

    # Native C-locale lower handles ASCII pairs efficiently, including full table scans.
    if any("a" <= letter <= "z" for letter in letters):
        expression = f"lower({expression})"

    # An expanding character (e.g. dotted İ) can contribute even one part of a match.
    for source, lowered in expansions.items():
        if letters.intersection(lowered):
            expression = f"replace({expression}, ?, ?)"
            params.extend((source, lowered))

    sources, targets = [], []
    for letter in sorted(letters.intersection(simple)):
        variants = simple[letter]
        sources.append(variants)
        targets.append(letter * len(variants))
    if sources:
        expression = f"translate({expression}, ?, ?)"
        params.extend(("".join(sources), "".join(targets)))

    if not unicode_text and (not needle.isascii() or any(not value.isascii() for value in params)):
        return _ascii_token_position(needle)
    return f"strpos({expression}, ?)", (*params, needle)
