"""Persistence and export contracts for untrusted audit metadata and fields."""

import csv
import json
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Audit import unified_audit_service as audit

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("enabled", [True, False])
async def test_matching_keys_survive_normalization_without_losing_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    """Match the actual key, even with anchors that cannot match serialized JSON."""
    monkeypatch.setitem(audit._app_settings, "AUDIT_PII_PATTERNS", {"badge": r"^badge-\d+$"})
    service = audit.UnifiedAuditService(
        db_path=str(tmp_path / "audit.db"),
        enable_pii_detection=enabled,
        enable_risk_scoring=False,
    )
    literal = "[BADGE_REDACTED]"
    original = {"badge-1": "first", "badge-2": "second", literal: "literal", literal + "__2": "reserved"}
    expected = (
        {
            literal + "__3": "first",
            literal + "__4": "second",
            literal: "literal",
            literal + "__2": "reserved",
        }
        if enabled
        else original
    )
    await service.initialize(start_background_tasks=False)
    try:
        await service.log_event(
            audit.AuditEventType.DATA_EXPORT,
            context=audit.AuditContext(user_id="owner"),
            metadata={"nested": ([original],), "untouched": "badge-3 in ordinary text"},
        )
        await service.flush(raise_on_failure=True)
        (row,) = await service.query_events(user_id="owner")
        assert bool(row["pii_detected"]) is enabled
        metadata = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else row["metadata"]
        assert list(metadata["nested"][0][0].items()) == list(expected.items())
        assert metadata["untouched"] == "badge-3 in ordinary text"
        assert original["badge-1"] == "first"
    finally:
        await service.stop()


def test_normalized_key_collisions_reserve_existing_strings() -> None:
    """JSON conversion must not overwrite non-string keys before redaction."""
    data = {1: "number", "1": "text", "1__2": "reserved"}
    assert audit.PIIDetector().redact_obj(data) == data
    assert audit._normalize_json_value(data) == {"1__3": "number", "1": "text", "1__2": "reserved"}


async def _export(service: audit.UnifiedAuditService, path: Path, fmt: str, mode: str) -> dict[str, Any]:
    """Parse one exported row independently of the writer, preserving embedded CR/LF."""
    result = await service.export_events(
        format=fmt,
        user_id="owner",
        file_path=path if mode == "file" else None,
        stream=mode == "stream",
        max_rows=1,
    )
    if mode == "file":
        assert result == 1
        text = path.read_bytes().decode("utf-8")
    elif mode == "stream":
        text = "".join([part async for part in result])
    else:
        text = result
    assert "badge-77" not in text
    if fmt == "csv":
        (row,) = csv.DictReader(StringIO(text, newline=""), strict=True)
        row["metadata"] = json.loads(row["metadata"])
        return row
    return json.loads(text)[0] if fmt == "json" else json.loads(text)


@pytest.mark.parametrize("fmt", ["csv", "json", "jsonl"])
@pytest.mark.parametrize("mode", ["file", "stream", "memory"])
async def test_exports_redact_keys_and_only_protect_spreadsheet_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str, mode: str
) -> None:
    monkeypatch.setitem(audit._app_settings, "AUDIT_PII_PATTERNS", {"badge": r"^badge-\d+$"})
    service = audit.UnifiedAuditService(
        db_path=str(tmp_path / "audit.db"),
        enable_pii_detection=True,
        enable_risk_scoring=False,
    )
    action = ' \t=SUM(1,2)\r"diagnostic"\n'
    diagnostic = "~~~\r\n+ordinary\n~~~"
    await service.initialize(start_background_tasks=False)
    try:
        await service.log_event(
            audit.AuditEventType.DATA_EXPORT,
            context=audit.AuditContext(user_id="owner"),
            metadata={"nested": [{"badge-77": "retained"}]},
            action=action,
            resource_id=diagnostic,
            duration_ms=-1.5,
        )
        await service.flush(raise_on_failure=True)
        row = await _export(service, tmp_path / f"audit.{fmt}", fmt, mode)
        assert row["metadata"] == {"nested": [{"[BADGE_REDACTED]": "retained"}]}
        assert row["action"] == ("'" + action if fmt == "csv" else action)
        assert row["resource_id"] == diagnostic
        assert float(row["duration_ms"]) == -1.5
    finally:
        await service.stop()


@given(st.permutations(("first@example.test", "second@example.test", "[EMAIL_REDACTED]", "[EMAIL_REDACTED]__2")))
def test_collisions_preserve_original_names_and_item_order(keys: list[str]) -> None:
    """No insertion order can displace a literal placeholder or lose a value."""
    original = {key: index for index, key in enumerate(keys)}
    redacted = audit.PIIDetector().redact_obj(original)
    assert list(redacted.values()) == list(original.values())
    for key in ("[EMAIL_REDACTED]", "[EMAIL_REDACTED]__2"):
        assert redacted[key] == original[key]
    assert all("@" not in key for key in redacted)
