"""Exercise retention and actual Loguru delivery for chunking security events."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from loguru import logger

from tldw_Server_API.app.core.Chunking import security_logger as security

Event = security.SecurityEventType


def test_history_filters_snapshots_and_export(tmp_path: Path) -> None:
    audit = security.SecurityLogger(enable_console=False, max_events=3)
    details = {"source": "x" * 5000, "nested": [{"sample": "y" * 5000}]}
    audit.log_event(Event.INVALID_INPUT, "discard")
    audit.log_event(Event.INVALID_INPUT, "first", details)
    audit.log_oversized_input(123, 99)
    audit.log_event(Event.INVALID_INPUT, "last", severity="ERROR")
    details["nested"].clear()
    rows = audit.get_events()
    assert [r["message"] for r in rows] == ["first", "Oversized input rejected: 123 bytes (limit: 99)", "last"]
    assert len(rows[0]["details"]["source"]) <= 500
    assert len(rows[0]["details"]["nested"][0]["sample"]) <= 500
    assert audit.get_events(Event.INVALID_INPUT, severity="WARNING", limit=1) == rows[:1]
    assert audit.get_events(Event.INVALID_INPUT, limit=1) == rows[-1:]
    audit.get_events()[0]["details"].clear()
    audit.export_events(tmp_path / "records.json")
    assert json.loads((tmp_path / "records.json").read_text()) == rows
    audit.clear_events()
    assert audit.get_events() == []


def test_reconfigure_routes_cached_references_and_honors_console(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(security, "_security_logger", None)
    cached = security.get_security_logger()
    seen = []
    console = logger.add(seen.append, filter=lambda r: r["extra"].get("security") is True)
    first, second = tmp_path / "first.log", tmp_path / "second.log"
    try:
        security.configure_security_logging(first, enable_console=False)
        cached.log_suspicious_content("control_characters", "private sample")
        assert len(first.read_text().splitlines()) == 1
        assert "WARNING | suspicious_content | SECURITY EVENT:" in first.read_text()
        assert "private sample" not in first.read_text()
        assert not seen
        security.configure_security_logging(second, enable_console=True)
        security.configure_security_logging(second, enable_console=True)
        cached.log_oversized_input(12, 10, source="private source")
        assert len(first.read_text().splitlines()) == 1
        assert len(second.read_text().splitlines()) == 1
        assert "WARNING | oversized_input | SECURITY EVENT:" in second.read_text()
        assert "private source" not in second.read_text()
        assert len(seen) == 1
        assert seen[0].record["extra"]["event_type"] == "oversized_input"
        cached.close()
        cached.close()
        cached.log_oversized_input(55, 5)
        assert len(second.read_text().splitlines()) == 1
    finally:
        security.configure_security_logging()
        logger.remove(console)


def test_independent_instances_and_bounded_concurrent_writes(tmp_path: Path) -> None:
    paths = [tmp_path / f"{name}.log" for name in ("one", "two")]
    a, b = [security.SecurityLogger(path, enable_console=False, max_events=7) for path in paths]
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda i: a.log_oversized_input(i, 20), range(120)))
        b.log_event(Event.INVALID_INPUT, "test")
        assert len(a.get_events()) == 7
        assert len(paths[0].read_text().splitlines()) == 120
        assert len(paths[1].read_text().splitlines()) == 1
    finally:
        a.close()
        b.close()


def test_default_bound_and_recursive_values_are_finite() -> None:
    audit = security.SecurityLogger(enable_console=False)
    nested = {}
    nested["recursive"] = nested
    for i in range(1001):
        audit.log_event(Event.INVALID_INPUT, f"Item {i}", {"number": i})
    rows = audit.get_events(limit=2000)
    assert len(rows) == 1000
    assert rows[0]["details"]["number"] == 1
    audit.log_event(Event.INVALID_INPUT, "line" * 1024, nested)
    last = audit.get_events(limit=1)[0]
    assert len(last["message"]) == 500
    assert len(json.dumps(last["details"])) < 1000


def test_none_cannot_remove_the_retention_limit() -> None:
    with pytest.raises(ValueError, match="max_events"):
        security.SecurityLogger(max_events=None)
