"""Request-local, time-bounded overlap heuristics for dictionary statistics."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations, islice
from threading import Event
from time import monotonic
from typing import Any

import regex

from tldw_Server_API.app.core.Character_Chat import regex_safety
from tldw_Server_API.app.core.Character_Chat.constants import MAX_REGEX_MATCH_TIME_MS


@dataclass(frozen=True)
class ConflictReport:
    """Keep the detected count independent of the limited examples."""

    count: int
    inspected: int
    complete: bool
    examples: list[dict[str, Any]]


class _Scan:
    """Share one deadline and one approved matcher per rule across all comparisons."""

    def __init__(self, budget_seconds: float, cancelled: Event | None) -> None:
        self.deadline = monotonic() + budget_seconds
        self.cancelled = cancelled
        self.compiled: dict[tuple[str, int], regex.Pattern] = {}

    def timeout(self) -> float:
        """Check cancellation and give each match at most the remaining time."""
        remaining = self.deadline - monotonic()
        if remaining <= 0 or (self.cancelled is not None and self.cancelled.is_set()):
            raise TimeoutError
        return min(remaining, MAX_REGEX_MATCH_TIME_MS / 1000)

    def matcher(self, pattern: str) -> regex.Pattern:
        """Compile only on demand, including the flags in the cache key."""
        key = _parse_regex_pattern(pattern)
        if key not in self.compiled:
            self.timeout()
            self.compiled[key] = regex_safety.safe_compile_regex(*key)
        return self.compiled[key]


def _entry_pattern(entry_data: dict[str, Any]) -> str:
    return str(entry_data.get("pattern") or entry_data.get("key") or "")


def _entry_type(entry_data: dict[str, Any]) -> str:
    entry_type = str(entry_data.get("type") or "").strip().lower()
    if entry_type in {"literal", "regex"}:
        return entry_type
    pattern = _entry_pattern(entry_data)
    if pattern.startswith("/") and pattern.rfind("/") > 0:
        return "regex"
    return "literal"


def _parse_regex_pattern(raw_pattern: str) -> tuple[str, int]:
    """Parse /pattern/flags syntax into pattern body + Python flags."""
    if not raw_pattern:
        return "", 0
    pattern_body = raw_pattern
    flag_string = ""

    if raw_pattern.startswith("/") and raw_pattern.rfind("/") > 0:
        last_slash = raw_pattern.rfind("/")
        pattern_body = raw_pattern[1:last_slash]
        flag_string = raw_pattern[last_slash + 1 :]

    flags = 0
    if "i" in flag_string:
        flags |= re.IGNORECASE
    if "m" in flag_string:
        flags |= re.MULTILINE
    if "s" in flag_string:
        flags |= re.DOTALL
    if "x" in flag_string:
        flags |= re.VERBOSE

    return pattern_body, flags


def _regex_literal_prefix(raw_pattern: str) -> str:
    """Extract a simple literal prefix from a regex body when possible."""
    pattern_body, _ = _parse_regex_pattern(raw_pattern)
    if not pattern_body:
        return ""

    prefix_chars: list[str] = []
    escaped = False
    for char in pattern_body:
        if escaped:
            prefix_chars.append(char)
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char.isalnum() or char in {" ", "-", "_"}:
            prefix_chars.append(char)
            continue
        break
    return "".join(prefix_chars).strip()


def _regex_seed_samples(raw_pattern: str) -> list[str]:
    """Generate lightweight sample strings for overlap heuristics."""
    pattern_body, _ = _parse_regex_pattern(raw_pattern)
    tokens = re.findall(r"[A-Za-z0-9]{2,}", pattern_body)
    seeds: list[str] = ["sample", "test", "kcl", "kc123", "doctor"]
    for token in tokens[:4]:
        seeds.extend([token, token.lower(), token.upper(), f"x{token}y"])
    # Preserve insertion order while deduplicating
    return list(dict.fromkeys(seeds))


def _build_conflict(
    entry_a: dict[str, Any],
    entry_b: dict[str, Any],
    *,
    conflict_type: str,
    severity: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "entry_id_a": int(entry_a.get("id")),
        "entry_id_b": int(entry_b.get("id")),
        "pattern_a": _entry_pattern(entry_a),
        "pattern_b": _entry_pattern(entry_b),
        "type_a": _entry_type(entry_a),
        "type_b": _entry_type(entry_b),
        "conflict_type": conflict_type,
        "severity": severity,
        "reason": reason,
    }


def _detect_pair_conflict(scan: _Scan, entry_a: dict[str, Any], entry_b: dict[str, Any]) -> dict[str, Any] | None:
    type_a = _entry_type(entry_a)
    type_b = _entry_type(entry_b)
    pattern_a = _entry_pattern(entry_a)
    pattern_b = _entry_pattern(entry_b)

    if not pattern_a or not pattern_b:
        return None

    # literal-literal overlap
    if type_a == "literal" and type_b == "literal":
        normalized_a = pattern_a.casefold()
        normalized_b = pattern_b.casefold()
        if normalized_a == normalized_b:
            return _build_conflict(
                entry_a,
                entry_b,
                conflict_type="literal-literal",
                severity="high",
                reason="Both literal entries match the same text and may shadow one another.",
            )
        if normalized_a in normalized_b or normalized_b in normalized_a:
            return _build_conflict(
                entry_a,
                entry_b,
                conflict_type="literal-literal",
                severity="medium",
                reason="One literal is contained in the other, so processing order can change output.",
            )
        return None

    # literal-regex overlap
    if {type_a, type_b} == {"literal", "regex"}:
        literal_entry = entry_a if type_a == "literal" else entry_b
        regex_entry = entry_a if type_a == "regex" else entry_b
        literal_pattern = _entry_pattern(literal_entry)
        compiled_regex = scan.matcher(_entry_pattern(regex_entry))
        if compiled_regex.search(literal_pattern, timeout=scan.timeout()):
            full_match = compiled_regex.fullmatch(literal_pattern, timeout=scan.timeout()) is not None
            return _build_conflict(
                entry_a,
                entry_b,
                conflict_type="literal-regex",
                severity="high" if full_match else "medium",
                reason=(
                    "Regex pattern fully matches a literal pattern."
                    if full_match
                    else "Regex pattern overlaps with a literal pattern and may trigger on the same input."
                ),
            )
        return None

    # regex-regex overlap
    if type_a == "regex" and type_b == "regex":
        body_a, flags_a = _parse_regex_pattern(pattern_a)
        body_b, flags_b = _parse_regex_pattern(pattern_b)
        if body_a == body_b and flags_a == flags_b:
            return _build_conflict(
                entry_a,
                entry_b,
                conflict_type="regex-regex",
                severity="high",
                reason="Regex entries are identical and likely redundant.",
            )

        prefix_a = _regex_literal_prefix(pattern_a)
        prefix_b = _regex_literal_prefix(pattern_b)
        if prefix_a and prefix_b:
            normalized_prefix_a = prefix_a.casefold()
            normalized_prefix_b = prefix_b.casefold()
            if normalized_prefix_a.startswith(normalized_prefix_b) or normalized_prefix_b.startswith(
                normalized_prefix_a
            ):
                return _build_conflict(
                    entry_a,
                    entry_b,
                    conflict_type="regex-regex",
                    severity="low",
                    reason="Regex entries share a literal prefix and may overlap on similar text.",
                )

        regex_a = scan.matcher(pattern_a)
        regex_b = scan.matcher(pattern_b)
        samples = _regex_seed_samples(pattern_a) + _regex_seed_samples(pattern_b)
        for sample in samples[:16]:
            if regex_a.search(sample, timeout=scan.timeout()) and regex_b.search(sample, timeout=scan.timeout()):
                return _build_conflict(
                    entry_a,
                    entry_b,
                    conflict_type="regex-regex",
                    severity="low",
                    reason=f"Both regex entries match representative sample '{sample}'.",
                )
    return None


def analyze_pattern_conflicts(
    entries: list[dict[str, Any]], *, budget_seconds: float = 0.5, cancelled: Event | None = None
) -> ConflictReport:
    """Inspect at most 2,400 distinct pairs and return the 50 highest-priority examples."""
    scan = _Scan(budget_seconds, cancelled)
    conflicts = []
    inspected = 0
    complete = True
    indexed = (entry for entry in entries if entry.get("id") is not None)
    # The first 2,401 entries already provide 2,400 pairs with the first entry.
    max_pairs = 2400
    for entry_a, entry_b in combinations(islice(indexed, max_pairs + 1), 2):
        if inspected == max_pairs:
            complete = False
            break
        try:
            scan.timeout()
            inspected += 1
            conflict = _detect_pair_conflict(scan, entry_a, entry_b)
        except (TimeoutError, re.error, regex.error):
            complete = False
            break
        if conflict:
            conflicts.append(conflict)

    severity_weight = {"high": 3, "medium": 2, "low": 1}
    conflicts.sort(
        key=lambda item: (
            severity_weight.get(str(item.get("severity")), 0),
            int(item.get("entry_id_a", 0)),
            int(item.get("entry_id_b", 0)),
        ),
        reverse=True,
    )
    return ConflictReport(len(conflicts), inspected, complete, conflicts[:50])
