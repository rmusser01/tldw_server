from __future__ import annotations

import configparser
from typing import Any

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import config_admin

pytestmark = pytest.mark.unit


class _LoggerStub:
    def __init__(self) -> None:
        self.debug_records: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.error_records: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.exception_records: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def debug(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.debug_records.append((message, args, kwargs))

    def error(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.error_records.append((message, args, kwargs))

    def exception(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.exception_records.append((message, args, kwargs))


_SENSITIVE_LOG_MARKERS = (
    "config backend leaked",
    "/private/config.txt",
    "secret-section",
)


def _assert_sanitized_error_log(logger_stub: _LoggerStub, expected_message: str) -> None:
    assert logger_stub.exception_records == []
    assert logger_stub.error_records == [(expected_message, (), {})]
    rendered_records = repr(logger_stub.error_records)
    for marker in _SENSITIVE_LOG_MARKERS:
        assert marker not in rendered_records


def _capture_endpoint_log(monkeypatch: pytest.MonkeyPatch) -> _LoggerStub:
    """Collect endpoint log calls in an isolated recorder for this test."""
    captured = _LoggerStub()
    monkeypatch.setattr(config_admin, "logger", captured)
    return captured


@pytest.mark.asyncio
async def test_get_effective_config_sanitizes_resolution_failure_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    def _raise_config_root() -> None:
        raise FileNotFoundError("config root leaked /private/config.txt")

    logger_stub = _capture_endpoint_log(monkeypatch)
    monkeypatch.setattr(config_admin, "resolve_config_root", _raise_config_root)

    with pytest.raises(HTTPException) as exc_info:
        await config_admin.get_effective_config(sections=None, include_defaults=True)

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Failed to resolve effective configuration"
    assert logger_stub.debug_records == [("Effective config resolution failed", (), {})]


def test_build_config_txt_values_sanitizes_section_read_log(monkeypatch: pytest.MonkeyPatch) -> None:

    class _Parser:
        def sections(self) -> list[str]:
            raise configparser.Error("config backend leaked /private/config.txt")

    logger_stub = _capture_endpoint_log(monkeypatch)
    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", lambda: _Parser())

    assert config_admin._build_config_txt_values() == {}

    _assert_sanitized_error_log(logger_stub, "Error reading config sections")


def test_build_config_txt_values_sanitizes_item_read_log(monkeypatch: pytest.MonkeyPatch) -> None:

    class _Parser:
        def sections(self) -> list[str]:
            return ["secret-section"]

        def items(self, section: str) -> list[tuple[str, str]]:
            assert section == "secret-section"
            raise configparser.Error("config backend leaked /private/config.txt")

    logger_stub = _capture_endpoint_log(monkeypatch)
    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", lambda: _Parser())

    assert config_admin._build_config_txt_values() == {}

    _assert_sanitized_error_log(logger_stub, "Error reading config items")


@pytest.mark.parametrize(
    "value",
    [
        "postgresql+asyncpg://user:fixture-secret@db.example/store",
        "redis://:fixture-secret@localhost:6379/0",
        "postgresql://user:fixture-secret%2Fpart@db.example/store",
        "redis://host/0?user=guest%26password%3Dfixture-secret",
        "postgresql://host/db?sslmode=require&pass%77ord=fixture-secret",
        "redis://host/0?AUTH=fixture-secret",
        "https://models.invalid/api?X-Amz-Signature=fixture-secret",
        "host=db.example port=5432 password='fixture-secret'",
        "postgresql://fixture-secret@[malformed/db",
        "https://host.invalid/#access_token=fixture-secret",
    ],
)
def test_structured_connection_credentials_are_redacted_without_logging(monkeypatch, value):
    logger = _LoggerStub()
    monkeypatch.setattr(config_admin, "logger", logger)
    values = {}
    config_admin._flatten_values({"items": [{"target": value}]}, {"items": "yaml"}, "", values)
    assert values["items[0].target"].model_dump() == {
        "value": "<redacted>",
        "source": "yaml",
        "redacted": True,
    }
    assert "fixture-secret" not in repr(vars(logger))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_tokens", 1400),
        ("anthropic_max_tokens", "200"),
        ("endpoint", "https://example.org/feed?mode=compact&limit=10"),
        ("database_url", "postgresql://localhost/db?sslmode=verify-full"),
        ("contact", "mail@example.org"),
    ],
)
def test_ordinary_diagnostics_remain_visible(key, value):
    values = {}
    config_admin._flatten_values({key: value}, "env", "section", values)
    assert values[f"section.{key}"].model_dump() == {
        "value": value,
        "source": "env",
        "redacted": False,
    }


def test_structured_secret_ancestor_and_per_item_sources_are_preserved():
    values = {}
    config_admin._flatten_values(
        [{"endpoint": "https://user@host.invalid"}, {"endpoint": "https://public.invalid"}],
        [{"endpoint": "env"}, {"endpoint": "yaml"}],
        "providers",
        values,
    )
    assert values["providers[0].endpoint"].source == "env"
    assert values["providers[1].endpoint"].source == "yaml"
    config_admin._flatten_values({"max_tokens": 20}, "config", "private_key", values)
    assert values["private_key.max_tokens"].redacted
