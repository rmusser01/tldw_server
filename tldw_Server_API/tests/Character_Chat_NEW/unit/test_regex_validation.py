"""Compatibility and work performed by Character Chat dictionary compilation."""

import re
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import regex

from tldw_Server_API.app.core.Character_Chat import regex_safety as checks
from tldw_Server_API.app.core.Character_Chat.chat_dictionary import ChatDictionaryEntry

pytestmark = pytest.mark.unit


def test_builtin_timeout_preserves_both_public_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    matcher = Mock()
    matcher.search.side_effect = TimeoutError
    engine = SimpleNamespace(compile=Mock(return_value=matcher), error=regex.error)
    monkeypatch.setattr(checks, "regex", engine)
    valid, reason = checks.validate_regex_safety("hello")
    assert not valid and "too slow (timeout)" in reason.lower()
    with pytest.raises(re.error, match="timeout"):
        checks.safe_compile_regex("hello", re.IGNORECASE)
    engine.compile.assert_called_with("hello", re.IGNORECASE)


def test_dictionary_uses_one_bounded_probe_with_final_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    structure = Mock(wraps=checks.is_dangerous_regex)
    monkeypatch.setattr(checks, "is_dangerous_regex", structure)
    matcher = Mock(spec=regex.Pattern)
    compiled = Mock(return_value=matcher)
    monkeypatch.setattr(checks, "regex", SimpleNamespace(compile=compiled, error=regex.error))
    entry = ChatDictionaryEntry("/hello/im", "greeting")
    structure.assert_called_once_with("hello")
    compiled.assert_called_once_with("hello", re.IGNORECASE | re.MULTILINE)
    matcher.search.assert_called_once_with(
        "a" * checks.SAFE_TEST_INPUT_SIZE, timeout=checks.MAX_REGEX_VALIDATE_TIME_MS / 1000
    )
    assert entry.key is matcher


def test_dictionary_retains_timeout_capable_matcher() -> None:
    entry = ChatDictionaryEntry("/hello/i", "greeting")
    assert entry.key.search("HELLO", timeout=0.1)
    assert entry.matches("Hello")
    assert checks.validate_regex_safety("hello") == (True, "")


@pytest.mark.parametrize("pattern", ["[", "a" * (checks.MAX_REGEX_LENGTH + 1)])
def test_rejected_patterns_keep_validation_and_compile_contracts(pattern: str) -> None:
    valid, reason = checks.validate_regex_safety(pattern)
    assert not valid and reason
    with pytest.raises(re.error):
        checks.safe_compile_regex(pattern)


def test_compilation_still_requires_stdlib_syntax() -> None:
    with pytest.raises(re.error):
        checks.safe_compile_regex(r"\p{Letter}")
