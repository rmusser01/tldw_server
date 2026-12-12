"""Configured Jobs copy-store erasure on SQLite and PostgreSQL."""

from __future__ import annotations

import asyncio
import gzip
from contextlib import closing
from datetime import datetime, timedelta, timezone
from threading import Event

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import NativeAdmission
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.tests._plugins.authnz_isolated_fixtures import isolated_test_environment  # noqa: F401

USE_SHARED_JOBS_POSTGRES = True
pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

OWNER = FrozenChatSubject(71, "user-pool-71", "71", "a" * 32)
OTHER_OWNER = FrozenChatSubject(72, "user-pool-72", "72", "b" * 32)


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=pytest.mark.pg_jobs),
    ]
)
def manager(request, tmp_path):
    if request.param == "postgres":
        return JobManager(backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    return JobManager(db_path=tmp_path / "jobs.sqlite", backend="sqlite")


def _create(
    manager,
    *,
    subject=OWNER,
    epoch=0,
    key="chat_macro_run:original",
    qualified=True,
    domain="chat_macros",
    job_type="chat_macro_run",
):
    extra = {}
    if qualified:
        from tldw_Server_API.app.core.DB_Management.chacha.chat_copy_authority import ChatCopyAuthority

        extra["chat_copy_admission"] = ChatCopyAuthority(
            subject, NativeAdmission(subject.client_id, epoch, subject.owner_namespace_id)
        )
    return manager.create_job(
        domain=domain,
        queue="default",
        job_type=job_type,
        payload={"conversation_title": "test title", "macro_run_id": "original-run"},
        owner_user_id=subject.client_id,
        idempotency_key=key,
        **extra,
    )


async def test_empty_copy_store_requires_exact_close_and_reopen(manager):
    with pytest.raises(ValueError, match="native_jobs_chat_copy_epoch_conflict"):
        await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=2)

    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1)
    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1)
    await manager.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)
    await manager.reopen_owner_chat_copy_fence(OWNER, closed_epoch=1)
    await manager.reopen_owner_chat_copy_fence(OWNER, closed_epoch=1)
    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1)
    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=2)
    with pytest.raises(ValueError, match="native_jobs_chat_copy_epoch_conflict"):
        await manager.reopen_owner_chat_copy_fence(OWNER, closed_epoch=1)


async def test_delivery_attestation_checks_original_linkage_and_fence(manager, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.chat_copy_authority import ChatCopyAuthority

    authority = ChatCopyAuthority(OWNER, NativeAdmission(OWNER.client_id, 0, OWNER.owner_namespace_id))
    delivery = _create(manager, domain="chatbooks", job_type="import", key="chatbooks:import:accepted")

    manager.verify_chat_copy_delivery(delivery, authority)
    with pytest.raises(ValueError, match="native_jobs_chat_copy_lease_unavailable"):
        manager.verify_chat_copy_delivery(delivery, authority, require_live_lease=True)
    with pytest.raises(ValueError, match="native_jobs_chat_copy_unqualified"):
        manager.verify_chat_copy_delivery({**delivery, "payload": {"chatbooks_job_id": "another-import"}}, authority)

    acquired = manager.acquire_next_job(domain="chatbooks", queue="default", worker_id="attester", lease_seconds=60)
    assert acquired is not None and acquired["id"] == delivery["id"]
    manager.verify_chat_copy_delivery(acquired, authority, require_live_lease=True)
    with pytest.raises(ValueError, match="native_jobs_chat_copy_lease_unavailable"):
        manager.verify_chat_copy_delivery({**acquired, "lease_id": "other-lease"}, authority, require_live_lease=True)
    with monkeypatch.context() as expired:
        deadline_passed = datetime.now(timezone.utc) + timedelta(days=1)
        expired.setattr(manager._clock, "now_utc", lambda: deadline_passed)
        with pytest.raises(ValueError, match="native_jobs_chat_copy_lease_unavailable"):
            manager.verify_chat_copy_delivery(acquired, authority, require_live_lease=True)

    legacy = _create(manager, domain="chatbooks", job_type="import", key="chatbooks:import:legacy", qualified=False)
    with pytest.raises(ValueError, match="native_jobs_chat_copy_unqualified"):
        manager.verify_chat_copy_delivery(legacy, authority)

    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1)
    with pytest.raises(ValueError, match="native_jobs_chat_copy_fenced"):
        manager.verify_chat_copy_delivery(delivery, authority)


async def test_missing_configured_sqlite_copy_store_is_a_blocker(tmp_path, monkeypatch):
    missing = tmp_path / "missing-jobs.sqlite"
    monkeypatch.setenv("JOBS_DB_PATH", str(missing))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)

    with pytest.raises(ValueError, match="native_jobs_chat_copy_store_unavailable"):
        JobManager.for_chat_copy_erasure()
    assert not missing.exists()


async def test_missing_write_guard_blocks_verification(manager):
    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1)
    with closing(manager._connect()) as conn, conn:
        suffix = " ON jobs_archive" if manager.backend == "postgres" else ""
        conn.execute(f"DROP TRIGGER guard_jobs_archive_chat_copy_insert{suffix}")
    with pytest.raises(ValueError, match="native_jobs_chat_copy_store_unavailable"):
        await manager.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)


async def test_erasure_redacts_active_and_compressed_archive_with_stable_key(manager, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.chat_copy_authority import ChatCopyAuthority

    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "true")
    monkeypatch.setenv("JOBS_ARCHIVE_COMPRESS", "true")
    monkeypatch.setenv("JOBS_ARCHIVE_COMPRESS_DROP_JSON", "true")
    archived = _create(manager, key="chat_macro_run:archive")
    acquired = manager.acquire_next_job(
        domain="chat_macros",
        queue="default",
        worker_id="worker",
        lease_seconds=60,
    )
    assert acquired["id"] == archived["id"]
    assert manager.complete_job(
        archived["id"],
        result={"copied_text": "archive text"},
        worker_id="worker",
        lease_id=acquired["lease_id"],
        enforce=True,
    )
    assert manager.prune_jobs(older_than_days=0, domain="chat_macros") == 1
    replay = manager.get_job_or_archived_by_idempotency_key(
        idempotency_key="chat_macro_run:archive", domain="chat_macros", queue="default",
        job_type="chat_macro_run", owner_user_id=OWNER.client_id,
    )
    assert replay is not None and replay["archived"]
    manager.verify_chat_copy_delivery(
        replay, ChatCopyAuthority(OWNER, NativeAdmission(OWNER.client_id, 0, OWNER.owner_namespace_id)),
    )
    active = _create(manager)
    foreign = _create(manager, subject=OTHER_OWNER)
    unrelated = _create(manager, qualified=False, domain="chatbooks", job_type="export")
    assert manager.update_job_result(active["id"], result={"copied_text": "worker text"})

    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1)
    with pytest.raises(ValueError, match="native_jobs_chat_copy_remaining"):
        await manager.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)
    for _ in range(4):
        assert await manager.redact_owner_chat_payloads(OWNER, closed_epoch=1, limit=1) == 1
    assert await manager.redact_owner_chat_payloads(OWNER, closed_epoch=1, limit=1) == 0
    await manager.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)
    await manager.reopen_owner_chat_copy_fence(OWNER, closed_epoch=1)

    for job in (active, archived):
        row = manager.get_job_or_archived_by_uuid(
            job["uuid"],
            domain="chat_macros",
            owner_user_id=OWNER.client_id,
        )
        assert row["payload"] is None
        assert row["result"] is None
        assert row["idempotency_key"] == job["idempotency_key"]
    assert manager.get_job(foreign["id"])["payload"] == {
        "conversation_title": "test title",
        "macro_run_id": "original-run",
    }
    assert manager.get_job(unrelated["id"])["payload"] == {
        "conversation_title": "test title",
        "macro_run_id": "original-run",
    }
    with pytest.raises(ValueError, match="native_jobs_chat_copy_fenced"):
        _create(manager, key="chat_macro_run:stale")
    with pytest.raises(ValueError, match="native_jobs_chat_copy_fenced"):
        _create(manager, epoch=1, key="chat_macro_run:archive")
    assert _create(manager, epoch=1, key="chat_macro_run:fresh")["status"] == "queued"


async def test_legacy_numeric_owner_alone_blocks_verified_redaction(manager):
    legacy = _create(manager, qualified=False)
    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1)
    with pytest.raises(ValueError, match="native_jobs_chat_copy_unqualified"):
        await manager.redact_owner_chat_payloads(OWNER, closed_epoch=1, limit=10)
    with pytest.raises(ValueError, match="native_jobs_chat_copy_unqualified"):
        await manager.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)
    assert manager.get_job(legacy["id"])["payload"]["conversation_title"] == "test title"


async def test_cached_completion_cannot_publish_across_fence(manager):
    created = _create(manager)
    acquired = manager.acquire_next_job(
        domain="chat_macros",
        queue="default",
        worker_id="worker",
        lease_seconds=60,
    )
    assert acquired["id"] == created["id"]
    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1)
    assert (
        manager.complete_job(
            created["id"],
            result={"copied_text": "cache"},
            worker_id="worker",
            lease_id=acquired["lease_id"],
            expected_uuid=created["uuid"],
            enforce=True,
        )
        is False
    )
    assert await manager.redact_owner_chat_payloads(OWNER, closed_epoch=1, limit=10) == 2
    await manager.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)


async def test_unqualified_closed_job_does_not_starve_another_owner(manager):
    _create(manager, qualified=False)
    foreign = _create(manager, subject=OTHER_OWNER)
    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1)

    acquired = manager.acquire_next_job(
        domain="chat_macros",
        queue="default",
        worker_id="worker",
        lease_seconds=60,
    )
    assert acquired["uuid"] == foreign["uuid"]


async def test_inflight_archive_is_swept_after_the_fence_waits(manager, monkeypatch):
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "true")
    monkeypatch.setenv("JOBS_ARCHIVE_COMPRESS", "true")
    job = _create(manager)
    running = manager.acquire_next_job(
        domain="chat_macros",
        queue="default",
        worker_id="worker",
        lease_seconds=60,
    )
    assert manager.complete_job(
        job["id"],
        result={"copied_text": "archiving"},
        worker_id="worker",
        lease_id=running["lease_id"],
        enforce=True,
    )
    compress = gzip.compress
    archived = Event()
    release = Event()

    def held_compression(data, *args, **kwargs):
        archived.set()
        assert release.wait(timeout=10)
        return compress(data, *args, **kwargs)

    monkeypatch.setattr(gzip, "compress", held_compression)
    moving = asyncio.create_task(asyncio.to_thread(manager.prune_jobs, older_than_days=0, domain="chat_macros"))
    try:
        assert await asyncio.to_thread(archived.wait, 5)
        closing_fence = asyncio.create_task(manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1))
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(closing_fence), 0.1)
    finally:
        release.set()
        assert await moving == 1
    await closing_fence
    assert await manager.redact_owner_chat_payloads(OWNER, closed_epoch=1, limit=10) == 2
    await manager.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)


async def test_owned_job_attachments_are_redacted_and_refuse_late_publication(manager):
    owner_job = _create(manager)
    other_job = _create(manager, subject=OTHER_OWNER)
    for job in (owner_job, other_job):
        attachment = manager.add_job_attachment(
            job["id"], kind="log", content_text="saved chat text", job_uuid=job["uuid"]
        )
        assert attachment > 0
    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1)

    with pytest.raises(ValueError, match="native_jobs_chat_copy_fenced"):
        manager.add_job_attachment(
            owner_job["id"],
            kind="log",
            content_text="late text",
            job_uuid=owner_job["uuid"],
        )
    assert await manager.redact_owner_chat_payloads(OWNER, closed_epoch=1, limit=10) == 3
    await manager.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)
    assert manager.list_job_attachments(owner_job["id"], job_uuid=owner_job["uuid"]) == []
    assert (
        manager.list_job_attachments(
            other_job["id"],
            job_uuid=other_job["uuid"],
        )[0]["content_text"]
        == "saved chat text"
    )


async def test_historical_attachment_without_parent_blocks_verification(manager):
    with closing(manager._connect()) as conn, conn:
        marker = "%s" if manager.backend == "postgres" else "?"
        conn.execute(
            "INSERT INTO job_attachments(job_id,job_uuid,kind,content_text) "  # nosec B608
            f"VALUES ({marker},{marker},'log',{marker})",
            (1200, "a-detached-legacy-job", "saved history"),
        )

    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1)
    with pytest.raises(ValueError, match="native_jobs_chat_copy_unqualified"):
        await manager.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)
    assert manager.list_job_attachments(1200, job_uuid="a-detached-legacy-job")[0]["content_text"] == "saved history"


@pytest.mark.parametrize(
    ("domain", "job_type"),
    [("chat_macros", "chat_macro_run"), ("chatbooks", "export")],
    ids=["managed", "unrelated"],
)
async def test_prune_preserves_scope_for_legacy_attachment(manager, monkeypatch, domain, job_type):
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "false")
    job = _create(manager, qualified=False, domain=domain, job_type=job_type)
    assert manager.add_job_attachment(job["id"], kind="log", content_text="retained attachment", job_uuid=job["uuid"])
    assert manager.cancel_job(job["id"], reason="finished")
    assert manager.prune_jobs(older_than_days=0, domain=domain) == 1
    assert manager.get_job_or_archived_by_uuid(job["uuid"]) is None
    with closing(manager._connect()) as conn, conn:
        marker = "%s" if manager.backend == "postgres" else "?"
        conn.execute(f"DELETE FROM job_events WHERE job_id={marker}", (job["id"],))

    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1)
    if domain == "chat_macros":
        with pytest.raises(ValueError, match="native_jobs_chat_copy_unqualified"):
            await manager.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)
    else:
        await manager.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)
    assert manager.list_job_attachments(job["id"], job_uuid=job["uuid"])[0]["content_text"] == "retained attachment"


async def test_delayed_sla_breach_cannot_publish_after_owner_copy_sweep(manager, monkeypatch):
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "true")
    created = _create(manager)
    acquired = manager.acquire_next_job(
        domain="chat_macros",
        queue="default",
        worker_id="worker",
        lease_seconds=60,
    )
    assert acquired["id"] == created["id"]
    await manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1)
    await manager.redact_owner_chat_payloads(OWNER, closed_epoch=1, limit=10)

    manager._record_sla_breach(
        acquired["id"],
        acquired["domain"],
        acquired["queue"],
        acquired["job_type"],
        "queue_latency",
        40,
        10,
        job_uuid=acquired["uuid"],
    )

    assert manager.list_job_attachments(acquired["id"], job_uuid=acquired["uuid"]) == []
    assert manager.list_job_events_after(job_id=acquired["id"], event_types=["job.sla_breached"]) == []
    await manager.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)


async def test_open_managed_sla_breach_keeps_its_owned_outbox_event(manager, monkeypatch):
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "true")
    if manager.backend == "sqlite":
        monkeypatch.setenv("JOBS_DB_PATH", str(manager.db_path))
    created = _create(manager)

    manager._record_sla_breach(
        created["id"],
        created["domain"],
        created["queue"],
        created["job_type"],
        "queue_latency",
        40,
        10,
        job_uuid=created["uuid"],
    )

    events = manager.list_job_events_after(job_id=created["id"], event_types=["job.sla_breached"])
    assert [event["owner_user_id"] for event in events] == [OWNER.client_id]


@pytest.mark.pg_jobs
async def test_copy_authority_uses_the_configured_restricted_jobs_role(jobs_pg_dsn, monkeypatch):
    from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_rls_policies_pg
    from tldw_Server_API.tests.Jobs.test_jobs_rls_postgres import _dsn_or_skip

    admin_dsn, rls_dsn = _dsn_or_skip(monkeypatch)
    assert admin_dsn == jobs_pg_dsn
    ensure_jobs_rls_policies_pg(admin_dsn)
    jobs = JobManager(backend="postgres", db_url=rls_dsn)
    for subject in (OWNER, OTHER_OWNER):
        with jobs.scoped_rls_context(is_admin=False, domain_allowlist="chat_macros", owner_user_id=subject.client_id):
            _create(jobs, subject=subject)
            with closing(jobs._connect()) as conn, conn, jobs._pg_cursor(conn) as cur:
                rows = cur.execute("SELECT owner_user_id FROM job_chat_copy_identities").fetchall()
                assert rows == [{"owner_user_id": subject.client_id}]

    await jobs.close_owner_chat_copy_fence(OWNER, closed_epoch=1)
    assert await jobs.redact_owner_chat_payloads(OWNER, closed_epoch=1, limit=10) == 2
    await jobs.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)
    with jobs.scoped_rls_context(is_admin=False, domain_allowlist="chat_macros", owner_user_id=OTHER_OWNER.client_id):
        assert jobs.list_jobs(domain="chat_macros")[0]["payload"]["conversation_title"] == "test title"


async def test_fence_waits_for_already_running_copy_transaction(manager):
    job = _create(manager)
    wrote = Event()
    release = Event()

    def write_before_closure():
        with closing(manager._connect()) as conn, conn:
            marker = "%s" if manager.backend == "postgres" else "?"
            conn.execute(
                f"UPDATE jobs SET progress_message={marker} WHERE id={marker}",  # nosec B608
                ("held worker text", job["id"]),
            )
            wrote.set()
            assert release.wait(timeout=10)

    writing = asyncio.create_task(asyncio.to_thread(write_before_closure))
    try:
        assert await asyncio.to_thread(wrote.wait, 5)
        closing_fence = asyncio.create_task(manager.close_owner_chat_copy_fence(OWNER, closed_epoch=1))
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(closing_fence), 0.1)
    finally:
        release.set()
        await writing
    await closing_fence
    assert await manager.redact_owner_chat_payloads(OWNER, closed_epoch=1, limit=10) == 2
    await manager.verify_owner_chat_copy_fence(OWNER, closed_epoch=1)
