"""Queue state must follow the business ID even when its job is many pages old."""

from __future__ import annotations

import base64
import json
import os
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Chatbooks import jobs_adapter, leased_execution
from tldw_Server_API.app.core.Chatbooks.chatbook_models import ExportStatus, ImportStatus
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management import jobs_chatbook_lookup
from tldw_Server_API.app.core.Jobs.manager import JobManager

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True
pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def manager(request, tmp_path, monkeypatch):
    if request.param == "postgres":
        jm = JobManager(backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    else:
        jm = JobManager(backend="sqlite", db_path=tmp_path / "jobs.db")
    monkeypatch.setattr(jobs_adapter, "_jobs_manager", lambda: jm)
    return jm


def _create(jm, action, business_id, owner="7"):
    return jm.create_job(
        domain="chatbooks",
        queue="default",
        job_type=action,
        owner_user_id=owner,
        payload={"chatbooks_job_id": business_id},
    )


def _legacy_rows(jm, action, count):
    """Install rows from before business-ID indexing, including more than a recovery page."""
    pg = jm.backend == "postgres"
    insert = (
        "INSERT INTO jobs (uuid, domain, queue, job_type, owner_user_id, payload, status) "
        "VALUES (%s, 'chatbooks', 'default', %s, '7', %s::jsonb, %s)"
        if pg
        else "INSERT INTO jobs (uuid, domain, queue, job_type, owner_user_id, payload, status) "
        "VALUES (?, 'chatbooks', 'default', ?, '7', ?, ?)"
    )
    rows = [
        (str(uuid4()), action, json.dumps({"chatbooks_job_id": f"old-{i}"}), status)
        for i, status in enumerate(["quarantined", "processing"] + ["queued"] * count)
    ]
    with closing(jm._connect()) as conn, conn.cursor() if pg else closing(conn.cursor()) as cur:
        cur.executemany(insert, rows)
        conn.commit()
    return rows


@pytest.mark.parametrize("action", ["export", "import"])
def test_deep_page_and_cancellation_use_business_identity(manager, action, monkeypatch):
    target = _create(manager, action, "earlier")
    assert target["uuid"] != "earlier"
    rows = _legacy_rows(manager, action, 205)
    foreign = _create(manager, action, "earlier", owner="8")
    other = _create(manager, "import" if action == "export" else "export", "earlier")
    adapter = jobs_adapter.ChatbooksJobsAdapter(owner_user_id="7")
    wanted = ["earlier", "old-0", "old-1", "missing"]
    batch = adapter.map_jobs(job_ids=wanted, job_type=action, limit=1)
    assert {k: v["status"] for k, v in batch.items()} == {
        "earlier": "queued",
        "old-0": "quarantined",
        "old-1": "processing",
    }
    assert batch["old-0"]["uuid"] == rows[0][0]
    assert adapter._get_job("earlier", action)["id"] == target["id"]
    assert adapter._get_job("old-1", action)["uuid"] == rows[1][0]
    assert adapter._get_job(target["uuid"], action) is None

    statuses = ExportStatus if action == "export" else ImportStatus
    business = SimpleNamespace(job_id="earlier", status=statuses.PENDING)
    service = ChatbookService.__new__(ChatbookService)
    service.user_id = "7"
    service._core_jobs = manager
    service._jobs_adapter = adapter
    service._tasks = {}
    setattr(service, f"_get_{action}_job", lambda _: business)
    setattr(service, f"_save_{action}_job", lambda *args, **kwargs: True)
    monkeypatch.setattr(leased_execution, "retire_cancelled_import", lambda *_: None)
    monkeypatch.setattr(manager, "list_jobs", lambda **kw: pytest.fail("unexpected status scan"))
    assert getattr(service, f"cancel_{action}_job")("earlier")
    assert manager.get_job(target["id"])["status"] == "cancelled"
    assert manager.get_job(foreign["id"])["status"] == "queued"
    assert manager.get_job(other["id"])["status"] == "queued"


def test_job_lookup_skips_unrelated_modern_payloads(manager, monkeypatch):
    target = _create(manager, "export", "business")
    for i in range(8):
        _create(manager, "export", str(i))
    adapter = jobs_adapter.ChatbooksJobsAdapter(owner_user_id="7")
    monkeypatch.setattr(manager, "_maybe_decrypt_json", lambda *args, **kw: pytest.fail("decoded unrelated job data"))
    monkeypatch.setattr(
        jobs_chatbook_lookup, "stored_chatbook_key", lambda *args: pytest.fail("rescanned indexed data")
    )
    mapped = adapter.map_jobs(job_ids=["business", "missing"], job_type="export", limit=10)
    assert mapped["business"]["uuid"] == target["uuid"]
    assert set(mapped) == {"business"}


def test_encrypted_admission_replacement_and_warm_lookup(manager, monkeypatch):
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", base64.b64encode(os.urandom(32)).decode())
    monkeypatch.setenv("JOBS_ENCRYPT_CHATBOOKS", "true")
    target = _create(manager, "import", "original")
    adapter = jobs_adapter.ChatbooksJobsAdapter(owner_user_id="7")
    with closing(manager._connect()) as conn:
        raw = conn.execute("SELECT payload, chatbook_job_key FROM jobs WHERE domain='chatbooks'").fetchone()
        assert "_encrypted" in str(raw[0])
        assert raw[1]
    assert adapter._get_job("original", "import")["id"] == target["id"]
    assert manager.replace_job_payload(
        target["id"],
        expected_uuid=target["uuid"],
        expected_domain="chatbooks",
        payload={"chatbooks_job_id": "replacement"},
    )
    before = manager.get_job(target["id"])["updated_at"]
    assert adapter._get_job("original", "import") is None
    assert manager.get_job(target["id"])["updated_at"] == before
    monkeypatch.setattr(
        jobs_chatbook_lookup, "stored_chatbook_key", lambda *args: pytest.fail("rescanned repaired data")
    )
    assert adapter._get_job("replacement", "import")["id"] == target["id"]


def test_newest_row_wins_and_missing_owner_never_matches(manager):
    _create(manager, "import", "duplicate")
    latest = _create(manager, "import", "duplicate")
    adapter = jobs_adapter.ChatbooksJobsAdapter(owner_user_id="7")
    assert adapter._get_job("duplicate", "import")["id"] == latest["id"]
    unscoped = jobs_adapter.ChatbooksJobsAdapter(owner_user_id=None)
    assert unscoped._get_job("duplicate", "import") is None
    fallback = manager.create_job(domain="chatbooks", queue="default", job_type="import", payload={}, owner_user_id="7")
    assert adapter._get_job(str(fallback["uuid"]), "import")["id"] == fallback["id"]


def test_status_survives_queue_database_error(manager, monkeypatch):
    def unavailable():
        raise sqlite3.OperationalError("offline")

    monkeypatch.setattr(manager, "_connect", unavailable)
    adapter = jobs_adapter.ChatbooksJobsAdapter(owner_user_id="7")
    job = SimpleNamespace(job_id="waiting", status=ExportStatus.PENDING)
    adapter.apply_export_status(job)
    assert job.status == ExportStatus.PENDING


@pytest.mark.parametrize("action", ["export", "import"])
@pytest.mark.parametrize("business_id", ["original", "replacement"])
def test_cancellation_checks_business_id_after_lookup(manager, action, business_id, monkeypatch):
    """A payload replacement can retain the same queue UUID and change the business ID."""
    target = _create(manager, action, "original")
    service = ChatbookService.__new__(ChatbookService)
    service.user_id = "7"
    service._core_jobs = manager
    lookup = manager.chatbook_jobs

    def replace_after_lookup(**kwargs):
        matches = lookup(**kwargs)
        assert [row["id"] for row in matches] == [target["id"]]
        assert manager.replace_job_payload(
            target["id"],
            expected_uuid=target["uuid"],
            expected_domain="chatbooks",
            payload={"chatbooks_job_id": business_id, "updated": True},
        )
        return matches

    with monkeypatch.context() as patch:
        patch.setattr(manager, "chatbook_jobs", replace_after_lookup)
        service._cancel_core_jobs("original", action)
    if business_id == "original":
        assert manager.get_job(target["id"])["status"] == "cancelled"
        return
    assert manager.get_job(target["id"])["status"] == "queued"
    service._cancel_core_jobs("replacement", action)
    assert manager.get_job(target["id"])["status"] == "cancelled"


def test_status_page_only_materializes_one_job_per_business_id(manager):
    """Repeated submissions must not expand a status page or hide active cancellations."""
    previous = _create(manager, "export", "retry")
    other = _create(manager, "export", "other")
    latest = _create(manager, "export", "retry")
    rows = manager.chatbook_jobs(owner="7", job_type="export", business_ids={"retry", "other", "missing"})
    assert sorted(row["id"] for row in rows) == sorted([other["id"], latest["id"]])
    active = manager.chatbook_jobs(owner="7", job_type="export", business_ids={"retry"}, active_only=True)
    assert [row["id"] for row in active] == [latest["id"], previous["id"]]


@pytest.mark.parametrize("action", ["import", "export"])
def test_concurrent_removal_during_cancellation_returns_false(manager, action):
    """A lost active-only update must recheck that a cancelled record still exists."""
    statuses = ImportStatus if action == "import" else ExportStatus
    reads = iter([SimpleNamespace(job_id="removed", status=statuses.PENDING), None])
    service = ChatbookService.__new__(ChatbookService)
    service.user_id = "7"
    service._core_jobs = manager
    setattr(service, f"_get_{action}_job", lambda _: next(reads))
    setattr(service, f"_save_{action}_job", lambda *args, **kwargs: False)
    assert getattr(service, f"cancel_{action}_job")("removed") is False


def test_unreadable_legacy_encrypted_row_marks_key_hash_and_recovers(manager, monkeypatch):
    """Unreadable legacy encrypted rows must not re-trigger repair until keys change."""
    key_a = base64.b64encode(os.urandom(32)).decode()
    key_b = base64.b64encode(os.urandom(32)).decode()
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", key_a)
    monkeypatch.setenv("JOBS_ENCRYPT_CHATBOOKS", "true")
    target = _create(manager, "import", "secret-import")

    # Simulate a legacy row whose chatbook_job_key was NULL before the key changed.
    pg = manager.backend == "postgres"
    mark = "%s" if pg else "?"
    with closing(manager._connect()) as conn, conn.cursor() if pg else closing(conn.cursor()) as cur:
        cur.execute(f"UPDATE jobs SET chatbook_job_key = NULL WHERE id = {mark}", (target["id"],))
        conn.commit()

    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", key_b)
    assert jobs_chatbook_lookup.chatbook_import_in_use(manager, owner="7", business_id="other-import") is True
    assert jobs_chatbook_lookup.chatbook_import_in_use(manager, owner="", business_id="other-import") is False

    # Subsequent lookup under the same unreadable key must not re-run decrypt/repair.
    calls = 0
    orig_key = jobs_chatbook_lookup.stored_chatbook_key

    def spy_key(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_key(*args, **kwargs)

    monkeypatch.setattr(jobs_chatbook_lookup, "stored_chatbook_key", spy_key)
    assert jobs_chatbook_lookup.chatbook_import_in_use(manager, owner="7", business_id="other-import") is True
    assert calls == 0

    # Restoring the original key changes unreadable_marker() and repairs the row.
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", key_a)
    adapter = jobs_adapter.ChatbooksJobsAdapter(owner_user_id="7")
    assert adapter._get_job("secret-import", "import")["id"] == target["id"]
    assert calls == 1
    assert jobs_chatbook_lookup.chatbook_import_in_use(manager, owner="7", business_id="other-import") is False
