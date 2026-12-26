"""
Shared regex safety helpers for boundary and classifier patterns.

Provides lightweight checks to reject obviously dangerous constructs
and normalize flags consistently across modules.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Iterator
from typing import Any

import regex
from loguru import logger

_REGEX_SAFETY_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    ImportError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
    re.error,
    OverflowError,
    regex.error,
)

# Pre-compiled heuristics to catch catastrophic backtracking risks
_DANGEROUS_CHECKS = [
    re.compile(r"\([^)]*[+*]\)[+*?]"),  # (a+)+, (a*)*, (a+)?
    re.compile(r"\([^)]*[+*]\){"),  # (a+){n,m}
    re.compile(r"\(\w+\+\)\+"),  # (word+)+
    re.compile(r"\(\w+\*\)\*"),  # (word*)*
    re.compile(r"\(\w+\?\)\?"),  # (word?)?
]


def check_pattern(pattern: str, *, max_len: int = 256) -> str | None:
    """Return an error message if pattern appears dangerous/invalid, else None.

    - Enforces a maximum length.
    - Applies nested-quantifier heuristics to reduce ReDoS risk.
    - Ensures the pattern compiles under Python's re.
    """
    try:
        pat = str(pattern or "")
    except (TypeError, ValueError):
        return "Pattern must be a string"
    if not pat:
        return None
    if len(pat) > max_len:
        return f"Pattern too long (max {max_len})"
    try:
        for chk in _DANGEROUS_CHECKS:
            if chk.search(pat):
                return "Pattern contains potentially dangerous regex constructs (nested quantifiers/alternations)"
    except re.error:
        # Non-fatal, continue to compile test
        pass
    try:
        re.compile(pat)
    except re.error as e:
        return f"Invalid regex: {e}"
    return None


def compile_flags(flags_str: str, *, allowed: set[str] | None = None, max_len: int = 10) -> tuple[int, str | None]:
    """Map a flags string (e.g., "im") to re flags, enforcing an allowlist.

    Returns (flags_value, error_message). error_message is None if ok.
    """
    allowed = allowed or {"i", "m"}
    try:
        s = str(flags_str or "").lower()
    except (TypeError, ValueError):
        return (0, "Flags must be a string")
    if len(s) > max_len:
        return (0, f"Flags too long (max {max_len})")
    flags = 0
    for f in s:
        if f not in allowed:
            return (0, "Only 'i' and 'm' flags are allowed")
        if f == "i":
            flags |= re.IGNORECASE
        elif f == "m":
            flags |= re.MULTILINE
    return (flags, None)


def warn_ambiguity(pattern: str) -> str | None:
    """Return a warning string for patterns that are valid but ambiguous.

    Heuristics:
    - Pattern not anchored with ^ and contains a wide wildcard like ".*" or ".+".
    """
    try:
        pat = str(pattern or "")
    except (TypeError, ValueError):
        return None
    if not pat:
        return None
    # crude detection of ".*" or ".+" outside of character classes
    if "^" not in pat and (".*" in pat or ".+" in pat):
        return "Unanchored pattern with wide wildcard may overmatch"
    return None


# Optional RE2 support for safer regex execution
_re2 = None
try:  # pragma: no cover - optional dependency
    import re2 as _re2  # type: ignore
except ImportError:  # pragma: no cover - absence is fine
    _re2 = None


def _timeout_seconds() -> float | None:
    """Honor an explicit zero. Invalid configuration uses the chapter scanner's two-second default."""
    try:
        from tldw_Server_API.app.core.config import load_comprehensive_config

        config = load_comprehensive_config()
        seconds = float(config.get("Chunking", "regex_timeout_seconds", fallback="2"))
        if seconds == 0:
            return None
        if seconds > 0 and math.isfinite(seconds):
            return seconds
    except _REGEX_SAFETY_NONCRITICAL_EXCEPTIONS:
        logger.warning("Unable to read chunk template regex timeout, using default")
    return 2.0


def _matcher(pattern: re.Pattern[str], timeout: float | None) -> Any:
    """Keep stdlib semantics in disabled mode. Translate flags explicitly for timed execution."""
    if timeout is None:
        return pattern
    # In particular, re.ASCII and regex.ASCII have different numeric values.
    flags = regex.VERSION0
    for option in ("IGNORECASE", "MULTILINE", "DOTALL", "VERBOSE", "ASCII", "UNICODE"):
        if pattern.flags & getattr(re, option):
            flags |= getattr(regex, option)
    return regex.compile(pattern.pattern, flags)


class SearchRule:
    """Prepare once for a document and retire a failed rule for the rest of its lines."""

    def __init__(self, compiled: re.Pattern[str]) -> None:
        self.pattern = compiled.pattern
        self.timeout = _timeout_seconds()
        self._deadline: float | None = None
        try:
            self.matcher = _matcher(compiled, self.timeout)
        except _REGEX_SAFETY_NONCRITICAL_EXCEPTIONS:
            logger.warning("Unable to prepare chunk template search, skipping rule")
            self.matcher = None
            return
        # RE2 does not support an active matching deadline. Do not swap in
        # its untimed API when an administrator has configured a time limit.
        if self.timeout is None and _re2 is not None and not (compiled.flags & ~int(re.UNICODE)):
            try:
                if hasattr(_re2, "Options"):
                    options = _re2.Options()
                    options.log_errors = False
                    self.matcher = _re2.compile(self.pattern, options=options)
                else:
                    self.matcher = _re2.compile(self.pattern)
            except (*_REGEX_SAFETY_NONCRITICAL_EXCEPTIONS, getattr(_re2, "error", re.error)):
                # The already validated stdlib pattern remains available in disabled mode.
                logger.debug("Optional chunk regex engine declined a rule")

    def search(self, text: str) -> bool:
        """Stop on cumulative document deadline without retrying another engine or the next line."""
        if self.matcher is None:
            return False
        try:
            if self.timeout is None:
                return self.matcher.search(text) is not None
            if self._deadline is None:
                self._deadline = time.monotonic() + self.timeout
                remaining = self.timeout
            else:
                remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                self.matcher = None
                logger.warning("Chunk template search failed or timed out, skipping rule")
                return False
            return self.matcher.search(text, timeout=remaining) is not None
        except _REGEX_SAFETY_NONCRITICAL_EXCEPTIONS:
            self.matcher = None
            logger.warning("Chunk template search failed or timed out, skipping rule")
            return False


def safe_search(
    compiled_pat: re.Pattern[str] | SearchRule, text: str, *, timeout_env: str = "CHUNKING_REGEX_TIMEOUT"
) -> bool:
    """Search with the configured match deadline. timeout_env is retained for caller compatibility."""
    rule = compiled_pat if isinstance(compiled_pat, SearchRule) else SearchRule(compiled_pat)
    return rule.search(text)


def safe_sub(pattern: re.Pattern[str], replacement: str, text: str) -> str:
    """Return the unchanged input if the engine cannot finish the substitution."""
    try:
        timeout = _timeout_seconds()
        matcher = _matcher(pattern, timeout)
        result: str
        if timeout is None:
            result = matcher.sub(replacement, text)
        else:
            result = matcher.sub(replacement, text, timeout=timeout)
        return result
    except _REGEX_SAFETY_NONCRITICAL_EXCEPTIONS:
        logger.warning("Chunk template substitution failed or timed out, skipping rule")
        return text


def safe_finditer(pattern: re.Pattern[str], text: str) -> Iterator[Any]:
    """Keep the deadline on the entire iterator. Callers discard partial results on failure."""
    try:
        timeout = _timeout_seconds()
        matcher = _matcher(pattern, timeout)
        if timeout is None:
            yield from matcher.finditer(text)
        else:
            yield from matcher.finditer(text, timeout=timeout)
    except _REGEX_SAFETY_NONCRITICAL_EXCEPTIONS:
        raise ValueError("Chunk template iteration failed or timed out") from None
