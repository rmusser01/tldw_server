"""Verify ACP audit durability across SQLite faults and the production ASGI lifespan."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor, wait
from functools import partial
from threading import Event

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management import ACP_Audit_DB as audit


def record(store, action):
    return store.record_event(action=action, session_id="audit-session", user_id=7)


def actions(store):
    return [row["action"] for row in reversed(store.query_events(session_id="audit-session"))]


def test_unserializable_event_cannot_block_valid_audit_writes(tmp_path):
    store = audit.ACPAuditDB(str(tmp_path / "audit.db"))
    record(store, "before")
    with pytest.raises(TypeError):
        store.record_event(action="invalid", session_id="audit-session", user_id=7, metadata={"value": object()})
    record(store, "after")
    assert store.flush() == 2
    assert actions(store) == ["before", "after"]
    store.close()


@pytest.mark.parametrize(
    "invalid",
    [{"user_id": 2**63}, {"user_id": -(2**63) - 1}, {"action": chr(0xD800)}, {"session_id": chr(0xDC00)}],
    ids=["overflow", "underflow", "action-text", "session-text"],
)
def test_invalid_sqlite_values_never_enter_audit_queue(tmp_path, invalid):
    store = audit.ACPAuditDB(str(tmp_path / "audit.db"))
    values = {"action": "invalid", "session_id": "audit-session", "user_id": 7}
    store.record_event(action="first", session_id="audit-session", user_id=-(2**63))
    with pytest.raises(ValueError):
        store.record_event(**(values | invalid))
    store.record_event(action="second", session_id="audit-session", user_id=2**63 - 1)
    store.close()
    assert actions(store) == ["first", "second"]
    store.close()


def test_retained_store_handle_cannot_accept_after_final_shutdown_drain(tmp_path, monkeypatch):
    path = tmp_path / "audit.db"
    monkeypatch.setattr(audit, "_audit_db", None)
    old_store = audit.get_acp_audit_db(str(path))
    record(old_store, "accepted-before-shutdown")
    audit.shutdown_acp_audit_db()
    with pytest.raises(RuntimeError, match="closed"):
        record(old_store, "after-shutdown")
    assert [item["action"] for item in old_store.get_hot_cache()] == ["accepted-before-shutdown"]
    new_store = audit.get_acp_audit_db(str(path))
    record(new_store, "after-restart")
    audit.shutdown_acp_audit_db()
    reopened = audit.ACPAuditDB(str(path))
    try:
        assert actions(reopened) == ["accepted-before-shutdown", "after-restart"]
    finally:
        reopened.close()


def test_shutdown_failure_keeps_pending_events_for_retry(tmp_path, monkeypatch):
    path = tmp_path / "audit.db"
    monkeypatch.setattr(audit, "_audit_db", None)
    store = audit.get_acp_audit_db(str(path))
    record(store, "pending")
    with monkeypatch.context() as failure:

        def unavailable():
            raise sqlite3.OperationalError("temporary failure before shutdown commit")

        failure.setattr(store, "_ensure_schema", unavailable)
        with pytest.raises(sqlite3.OperationalError):
            audit.shutdown_acp_audit_db()
    assert audit.get_acp_audit_db() is store
    audit.shutdown_acp_audit_db()
    assert audit._audit_db is None
    reopened = audit.ACPAuditDB(str(path))
    try:
        assert actions(reopened) == ["pending"]
    finally:
        reopened.close()


@pytest.mark.parametrize("fault", ["connect", "schema"])
def test_initial_failure_retains_the_ordered_batch(tmp_path, monkeypatch, fault):
    store = audit.ACPAuditDB(str(tmp_path / "audit.db"))
    method = "_get_conn" if fault == "connect" else "_ensure_schema"
    original = getattr(store, method)
    record(store, "first")
    record(store, "second")

    def temporarily_unavailable():
        raise sqlite3.OperationalError("temporary storage failure")

    monkeypatch.setattr(store, method, temporarily_unavailable)
    assert store.flush() == 0
    monkeypatch.setattr(store, method, original)
    record(store, "third")
    assert store.flush() == 3
    assert actions(store) == ["first", "second", "third"]
    store.close()


def test_partial_write_rollback_and_retry_with_a_new_event(tmp_path):
    store = audit.ACPAuditDB(str(tmp_path / "audit.db"))
    store.query_events()
    conn = store._get_conn()
    failures = iter([True, False])
    conn.create_function("interrupt_audit_write", 0, lambda: next(failures, False))
    conn.execute(
        "CREATE TEMP TRIGGER fail_second BEFORE INSERT ON acp_audit_events "
        "WHEN NEW.event_type = 'second' AND interrupt_audit_write() "
        "BEGIN SELECT RAISE(ABORT, 'injected'); END"
    )
    record(store, "first")
    record(store, "second")
    assert store.flush() == 0
    partial_transaction = conn.in_transaction
    record(store, "third")
    assert store.flush() == 3
    assert actions(store) == ["first", "second", "third"]
    assert not partial_transaction
    store.close()


def test_flushing_threads_preserve_acceptance_order(tmp_path, monkeypatch):
    store = audit.ACPAuditDB(str(tmp_path / "audit.db"))
    original = store._ensure_schema
    first_in_flush, release = Event(), Event()

    def pause_first_flush():
        if not first_in_flush.is_set():
            first_in_flush.set()
            if not release.wait(5):
                raise TimeoutError("first flush was never released")
        original()

    monkeypatch.setattr(store, "_ensure_schema", pause_first_flush)
    record(store, "first")
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(store.flush)
        try:
            assert first_in_flush.wait(3)
            record(store, "second")
            second_started = Event()

            def flush_second():
                second_started.set()
                return store.flush()

            second = workers.submit(flush_second)
            assert second_started.wait(3)
            # Let an independently running flush overtake the first on an unprotected store.
            wait([second], timeout=0.15)
        finally:
            release.set()
        assert first.result() + second.result() == 2
    assert actions(store) == ["first", "second"]
    store.close()


def test_close_drains_events_accepted_during_the_last_write(tmp_path, monkeypatch):
    store = audit.ACPAuditDB(str(tmp_path / "audit.db"))
    original = store._ensure_schema
    started, release = Event(), Event()

    def hold_first_write():
        started.set()
        if not release.wait(5):
            raise TimeoutError("closing audit writer was never released")
        original()

    monkeypatch.setattr(store, "_ensure_schema", hold_first_write)
    record(store, "before-close")
    with ThreadPoolExecutor(max_workers=1) as workers:
        closing = workers.submit(store.close)
        try:
            assert started.wait(3)
            record(store, "during-close")
        finally:
            release.set()
        closing.result()
    assert actions(store) == ["before-close", "during-close"]
    store.close()


@pytest.mark.parametrize("count", [0, 1, 9, 10, 11])
def test_orderly_lifespan_drains_buffered_endpoint_events(tmp_path, monkeypatch, count, fresh_services):
    from tldw_Server_API.app.api.v1.endpoints.agent_client_protocol import _acp_record_audit_event
    from tldw_Server_API.app.main import app

    path = tmp_path / "acp-audit.db"
    monkeypatch.setenv("ACP_AUDIT_DB_PATH", str(path))
    monkeypatch.setattr(audit, "_audit_db", None)
    expected = [f"event-{number}" for number in range(count)]
    with TestClient(app) as client:
        assert client.portal is not None
        for action in expected:
            client.portal.call(partial(_acp_record_audit_event, action=action, user_id=7, session_id="audit-session"))

    if not count:
        assert not path.exists()
    reopened = audit.ACPAuditDB(str(path))
    try:
        assert actions(reopened) == expected
    finally:
        reopened.close()
