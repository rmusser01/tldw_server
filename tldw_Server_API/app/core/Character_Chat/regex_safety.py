# regex_safety.py
"""
Shared regex safety utilities for the Character_Chat module.

This module provides functions to validate and compile regex patterns safely,
protecting against ReDoS (Regular Expression Denial of Service) attacks.
"""

import re
import time as _time_module

import regex  # Third-party regex engine with timeout support
from loguru import logger

from tldw_Server_API.app.core.Character_Chat.constants import (
    MAX_REGEX_COMPILE_TIME_MS,
    MAX_REGEX_LENGTH,
)

# Maximum allowed time (in milliseconds) for the validation test match
MAX_REGEX_VALIDATE_TIME_MS = 50
_REGEX_TIMEOUT_ERRORS = (TimeoutError, getattr(regex, "TimeoutError", TimeoutError))


# =============================================================================
# ReDoS Protection Constants
# =============================================================================

# Dangerous regex patterns that could cause catastrophic backtracking
DANGEROUS_REGEX_PATTERNS = [
    # Nested quantifiers with groups
    r"\(\.\*\)\+",  # (.*)+
    r"\(\.\+\)\+",  # (.+)+
    r"\(\.\*\)\*",  # (.*)*
    r"\(\.\+\)\*",  # (.+)*
    r"\(\[.*?\]\+\)\+",  # ([...]+)+
    r"\(\[.*?\]\*\)\+",  # ([...]*)+
    r"\(\?:.*\)\+\??\(",  # nested quantifiers with groups
    # Alternation with overlapping patterns
    r"\(\w\|\w\)\+",  # (a|a)+ style
    r"\(\.\|\.\)\+",  # (.|.)+ style
    # Nested groups with quantifiers
    r"\(\([^)]+\)\+\)\+",  # ((...)+ )+
    r"\(\([^)]+\)\*\)\+",  # ((...)* )+
    # Backreference with quantifier (can cause exponential time)
    r"\\1\+",  # \1+
    r"\\1\*",  # \1*
    # Additional dangerous patterns from world_book_manager
    r'(\+\+|\*\*|\{\d+,\d*\}\+)',  # Nested quantifiers like a++, a**, a{1,}+
    r'\([^)]*\+[^)]*\)\+',  # (a+)+ style patterns
    r'\([^)]*\*[^)]*\)\+',  # (a*)+ style patterns
    r'\([^)]*\{[^}]*\}[^)]*\)\+',  # (a{1,2})+ style patterns
]

# Maximum nesting depth for groups
MAX_GROUP_NESTING_DEPTH = 5

# Maximum number of quantifiers in a pattern
MAX_QUANTIFIER_COUNT = 10

# Test input size for bounded matching test
SAFE_TEST_INPUT_SIZE = 100


# =============================================================================
# Helper Functions
# =============================================================================

def count_quantifiers(pattern: str) -> int:
    """Count the number of quantifiers in a pattern.

    Args:
        pattern: The regex pattern to analyze

    Returns:
        Number of quantifiers found
    """
    # Match *, +, ?, {n}, {n,}, {n,m} but not escaped ones
    quantifier_pattern = r'(?<!\\)[*+?]|(?<!\\)\{[0-9,]+\}'
    return len(re.findall(quantifier_pattern, pattern))


def get_group_nesting_depth(pattern: str) -> int:
    """Calculate the maximum nesting depth of groups in a pattern.

    Args:
        pattern: The regex pattern to analyze

    Returns:
        Maximum nesting depth of groups
    """
    max_depth = 0
    current_depth = 0
    escaped = False

    for char in pattern:
        if escaped:
            escaped = False
            continue
        if char == '\\':
            escaped = True
            continue
        if char == '(':
            current_depth += 1
            max_depth = max(max_depth, current_depth)
        elif char == ')':
            current_depth = max(0, current_depth - 1)

    return max_depth


# =============================================================================
# Main Validation Functions
# =============================================================================

def is_dangerous_regex(pattern: str) -> tuple[bool, str]:
    """Check if a regex pattern contains potentially dangerous constructs.

    Args:
        pattern: The regex pattern to validate

    Returns:
        Tuple of (is_dangerous, reason). If is_dangerous is True, reason explains why.
    """
    # Check for known dangerous patterns
    for dangerous in DANGEROUS_REGEX_PATTERNS:
        try:
            if re.search(dangerous, pattern):
                return True, "Pattern contains known dangerous construct"
        except re.error as e:
            # Log the error for debugging but continue checking other patterns
            logger.debug(f"Regex error while checking dangerous pattern '{dangerous}': {e}")

    # Check group nesting depth
    nesting_depth = get_group_nesting_depth(pattern)
    if nesting_depth > MAX_GROUP_NESTING_DEPTH:
        return True, f"Group nesting depth ({nesting_depth}) exceeds limit ({MAX_GROUP_NESTING_DEPTH})"

    # Check quantifier count
    quantifier_count = count_quantifiers(pattern)
    if quantifier_count > MAX_QUANTIFIER_COUNT:
        return True, f"Too many quantifiers ({quantifier_count}) exceeds limit ({MAX_QUANTIFIER_COUNT})"

    return False, ""


def validate_regex_safety(pattern: str) -> tuple[bool, str]:
    """Return the validation outcome and a diagnostic for rejected expressions."""
    try:
        _validated_matcher(pattern, flags=0, timeout_ms=MAX_REGEX_COMPILE_TIME_MS, check_stdlib=False)
    except re.error as exc:
        return False, str(exc)
    return True, ""


def _validated_matcher(
    pattern: str,
    *,
    flags: int,
    timeout_ms: int,
    check_stdlib: bool,
) -> regex.Pattern:
    """Check the structure once and probe the exact matcher used at runtime."""
    if len(pattern) > MAX_REGEX_LENGTH:
        raise re.error(f"Pattern too long ({len(pattern)} > {MAX_REGEX_LENGTH} chars)")

    is_dangerous, reason = is_dangerous_regex(pattern)
    if is_dangerous:
        raise re.error(reason)

    # Compilation promises stdlib syntax compatibility. Standalone validation
    # historically accepts the regex engine's own syntax.
    if check_stdlib:
        start = _time_module.perf_counter()
        try:
            re.compile(pattern, flags)
        except (TypeError, ValueError, OverflowError) as exc:
            raise re.error(f"Invalid regex: {exc}") from exc
        elapsed_ms = (_time_module.perf_counter() - start) * 1000
        if elapsed_ms > timeout_ms:
            logger.warning("Regex compilation took {:.2f}ms (threshold: {}ms)", elapsed_ms, timeout_ms)

    start = _time_module.perf_counter()
    try:
        matcher = regex.compile(pattern, flags)
        match_start = _time_module.perf_counter()
        matcher.search("a" * SAFE_TEST_INPUT_SIZE, timeout=MAX_REGEX_VALIDATE_TIME_MS / 1000.0)
    except _REGEX_TIMEOUT_ERRORS:
        raise re.error(f"Pattern too slow (timeout): test match exceeded {MAX_REGEX_VALIDATE_TIME_MS}ms") from None
    except regex.error as exc:
        raise re.error(f"Invalid regex: {exc}") from exc
    except (TypeError, AttributeError, ValueError, OverflowError) as exc:
        raise re.error(f"Regex validation error: {exc}") from exc

    end = _time_module.perf_counter()
    match_ms = (end - match_start) * 1000
    if match_ms > MAX_REGEX_COMPILE_TIME_MS:
        raise re.error(f"Pattern too slow: test match took {match_ms:.2f}ms")
    elapsed_ms = (end - start) * 1000
    if check_stdlib and elapsed_ms > timeout_ms:
        raise re.error(f"Pattern too slow: compile and match took {elapsed_ms:.2f}ms (threshold: {timeout_ms}ms)")
    return matcher


def safe_compile_regex(
    pattern: str,
    flags: int = 0,
    timeout_ms: int = MAX_REGEX_COMPILE_TIME_MS,
) -> regex.Pattern:
    """Return the validated, timeout-capable matcher or raise re.error."""
    try:
        return _validated_matcher(pattern, flags=flags, timeout_ms=timeout_ms, check_stdlib=True)
    except re.error as exc:
        raise re.error(f"Regex pattern rejected: {exc}") from exc
