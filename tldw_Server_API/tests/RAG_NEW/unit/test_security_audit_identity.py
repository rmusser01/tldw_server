"""Real SQLite audit identities must not depend on wall-clock resolution."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Barrier
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.RAG.rag_service import security_filters
from tldw_Server_API.app.core.RAG.rag_service.security_filters import (
    PIIType,
    SecurityAuditor,
    SecurityFilters,
    SensitivityLevel,
)

pytestmark = pytest.mark.unit


def _freeze_allocation_clock(monkeypatch, *, coarse=False):
    observations = 0

    def now():
        nonlocal observations
        tick = observations // 8 if coarse else 0
        observations += 1
        return 1_800_000_000.0 + tick / 100

    # Replace only this module's reference, preserving process/pytest/logger clocks.
    monkeypatch.setattr(security_filters, "time", SimpleNamespace(time=now))


def _write_event(auditor, index):
    auditor.log_access(
        user_id=f"owner-{index % 2}",
        action="view",
        resource=f"document-{index}",
        sensitivity=SensitivityLevel.INTERNAL,
        pii_detected=[PIIType.EMAIL] if index % 2 else [],
        access_granted=bool(index % 2),
        metadata={"event_index": index, "version": "original"},
    )


def _assert_events(auditor, indices):
    rows = auditor.get_audit_trail(limit=100)
    assert len(rows) == len(indices)
    assert len({row["id"] for row in rows}) == len(indices)
    assert all(isinstance(row["id"], str) and row["id"] for row in rows)
    by_resource = {row["resource"]: row for row in rows}
    assert set(by_resource) == {f"document-{index}" for index in indices}
    for index in indices:
        row = by_resource[f"document-{index}"]
        assert row["user_id"] == f"owner-{index % 2}"
        assert row["action"] == "view"
        assert row["sensitivity"] == SensitivityLevel.INTERNAL.value
        assert json.loads(row["pii_detected"]) == ([PIIType.EMAIL.value] if index % 2 else [])
        assert row["access_granted"] == int(bool(index % 2))
        assert json.loads(row["metadata"]) == {"event_index": index, "version": "original"}
        assert isinstance(datetime.fromisoformat(row["timestamp"]), datetime)


@pytest.mark.parametrize("coarse", [False, True], ids=["fixed-clock", "coarse-clock"])
def test_every_sequential_audit_event_survives_repeated_clock_observations(tmp_path, monkeypatch, coarse):
    _freeze_allocation_clock(monkeypatch, coarse=coarse)
    auditor = SecurityAuditor(db_path=str(tmp_path / "audit.db"))

    for index in range(24):
        _write_event(auditor, index)

    _assert_events(auditor, range(24))
    assert {row["resource"] for row in auditor.get_audit_trail(user_id="owner-1")} == {
        f"document-{index}" for index in range(1, 24, 2)
    }


def test_concurrent_auditor_instances_retain_every_owned_event_at_one_tick(tmp_path, monkeypatch):
    _freeze_allocation_clock(monkeypatch)
    path = str(tmp_path / "audit.db")
    auditors = [SecurityAuditor(db_path=path), SecurityAuditor(db_path=path)]
    ready = Barrier(4, timeout=5)

    def write(index):
        ready.wait()
        _write_event(auditors[index % 2], index)

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(write, index) for index in range(4)]
        for future in futures:
            future.result()

    _assert_events(auditors[0], range(4))


def test_forced_duplicate_still_raises_and_never_replaces_the_original_event(tmp_path, monkeypatch):
    auditor = SecurityAuditor(db_path=str(tmp_path / "audit.db"))
    monkeypatch.setattr(auditor, "_generate_id", lambda: "already-owned")
    _write_event(auditor, 0)

    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE constraint failed: audit_log.id"):
        _write_event(auditor, 1)

    _assert_events(auditor, [0])
    assert auditor.get_audit_trail(user_id="owner-1") == []


def test_real_security_filter_caller_preserves_verdicts_and_all_view_audits_at_one_tick(tmp_path, monkeypatch):
    _freeze_allocation_clock(monkeypatch)
    filters = SecurityFilters(audit_db_path=str(tmp_path / "audit.db"))
    documents = [
        {"id": "public-one", "content": "A public overview."},
        {"id": "public-two", "content": "Contact jane.doe@example.com."},
        {"id": "restricted", "content": "Top secret restricted material."},
    ]

    filtered = filters.filter_documents(
        documents, user_id="owner", max_sensitivity=SensitivityLevel.PUBLIC, mask_pii=True
    )

    assert [doc["id"] for doc in filtered] == ["public-one", "public-two"]
    assert "jane.doe@example.com" not in filtered[1]["content"]
    assert filtered[1]["pii_masked"] is True
    rows = filters.auditor.get_audit_trail(user_id="owner")
    assert len(rows) == 2
    assert {row["resource"] for row in rows} == {"public-one", "public-two"}
    assert all(row["action"] == "view" and row["access_granted"] == 1 for row in rows)
    assert {json.loads(row["metadata"])["document_id"] for row in rows} == {"public-one", "public-two"}
