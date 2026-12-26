import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote, urlparse, urlunparse

import pytest

psycopg = pytest.importorskip("psycopg")

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.operations.contracts import (
    NoTransitionReason,
    OperationOutcome,
    ReleaseJobCommand,
    RenewLeaseCommand,
)
from tldw_Server_API.app.core.Jobs.operations.postgres.lifecycle import (
    release_job,
    renew_lease,
)
from tldw_Server_API.app.core.Jobs.pg_migrations import (
    ensure_jobs_rls_policies_pg,
    ensure_jobs_tables_pg,
)

pytestmark = [pytest.mark.integration, pytest.mark.pg_jobs]
RLS_NOW = datetime(2026, 1, 2, 12, 0, 0, tzinfo=timezone.utc)


def test_flashcard_completion_binds_receipt_and_job_to_request_owner(jobs_pg_dsn, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from tldw_Server_API.app.api.v1.endpoints import flashcards
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.tests.Flashcards.test_flashcard_mutation_concurrency import _client, _session

    admin_dsn, restricted_dsn = _dsn_or_skip(monkeypatch)
    ensure_jobs_rls_policies_pg(admin_dsn)
    monkeypatch.setenv("PGTZ", "Pacific/Auckland")
    manager = JobManager(backend="postgres", db_url=restricted_dsn)
    admit = manager.admit_idempotent_operation
    dispositions = []

    def observe(command):
        result = admit(command)
        dispositions.append(result.disposition.value)
        return result

    monkeypatch.setattr(manager, "admit_idempotent_operation", observe)
    db = CharactersRAGDB(tmp_path / "cards.db", client_id="1")
    try:
        session = _session(db.flashcard_store, db.flashcard_store.add_deck("Study"))
        with _client(db) as client:
            client.app.dependency_overrides[flashcards.get_request_user] = lambda: SimpleNamespace(id=1)
            client.app.dependency_overrides[flashcards.get_job_manager] = lambda: manager
            with manager.scoped_rls_context(is_admin=False, domain_allowlist="unrelated", owner_user_id="77"):
                for _ in range(2):
                    response = client.post("/api/v1/flashcards/review-sessions/end", json={"review_session_id": session})
                    assert response.status_code == 200
                assert manager.list_jobs(domain="study_suggestions") == []
                assert dispositions == ["created", "replayed"]
        with manager.scoped_rls_context(is_admin=False, domain_allowlist="study_suggestions", owner_user_id="1"):
            (job,) = manager.list_jobs(domain="study_suggestions")
            assert job["payload"]["anchor_id"] == session
            with manager._connect() as conn, manager._pg_cursor(conn) as cur:
                cur.execute("SELECT expires_at FROM job_idempotency_receipts WHERE job_uuid = %s", (job["uuid"],))
                assert cur.fetchone()["expires_at"].year == 9999
    finally:
        db.close_all_connections()


def test_calendar_admission_and_recovery_bind_real_postgres_owner_scope(monkeypatch, tmp_path):
    """Calendar Jobs work under forced RLS without inheriting another caller's owner."""
    from tldw_Server_API.app.core.Calendar.calendar_sync_worker import (
        queue_calendar_binding_sync,
        recover_calendar_sync_admission,
    )
    from tldw_Server_API.app.core.DB_Management.Calendar_DB import CalendarDatabase

    admin_dsn, rls_dsn = _dsn_or_skip(monkeypatch)
    ensure_jobs_tables_pg(admin_dsn)
    ensure_jobs_rls_policies_pg(admin_dsn)
    manager = JobManager(backend="postgres", db_url=rls_dsn)
    calendar = CalendarDatabase(db_path=tmp_path / "calendar.db")
    calendar.ensure_schema()
    queued = []
    with manager.scoped_rls_context(is_admin=False, domain_allowlist="unrelated", owner_user_id="77"):
        for owner in (1, 2):
            row = calendar.create_calendar(
                tenant_id="default", owner_user_id=owner, org_id=None,
                name="RLS Calendar", timezone="UTC", color=None,
            )
            account = calendar.create_external_account(
                tenant_id="default", user_id=owner, provider="caldav", display_name="Fixture",
                secret_ref=None, account_metadata_json={"server_url": "https://calendar.example.test/"},
            )
            binding = calendar.create_external_binding(
                account_id=account.id, calendar_id=row.id, remote_calendar_id="https://calendar.example.test/events/",
                remote_display_name="Fixture", lookback_days=14, lookahead_days=30,
            )
            result = queue_calendar_binding_sync(
                db=calendar, job_manager=manager, actor_user_id=owner, tenant_id="default",
                binding_id=binding.id, reason="manual",
                window_start="2026-06-01T00:00:00+00:00", window_end="2026-07-01T00:00:00+00:00",
            )
            assert result.queued
            queued.append(result)
        assert manager.list_jobs(domain="calendar") == []
    with manager.scoped_rls_context(is_admin=False, domain_allowlist="calendar", owner_user_id="1"):
        assert manager.get_job(queued[0].job_id) is not None
        assert manager.get_job(queued[1].job_id) is None
        restored = recover_calendar_sync_admission(
            db=calendar, job_manager=manager, admission=calendar.get_sync_admission(queued[1].binding_id),
        )
        assert restored is not None and restored.job_id == queued[1].job_id
        assert manager.get_job(queued[1].job_id) is None


def _dsn_or_skip(monkeypatch):


    base_dsn = os.getenv("JOBS_DB_URL")
    if not base_dsn:
        pytest.skip("JOBS_DB_URL not configured for Postgres RLS tests")
    # Enable single-update acquire path for consistency (not strictly needed here)
    monkeypatch.setenv("JOBS_PG_SINGLE_UPDATE_ACQUIRE", "true")
    monkeypatch.setenv("JOBS_PG_RLS_ENABLE", "true")
    role = "jobs_rls"
    monkeypatch.setenv("JOBS_PG_RLS_ROLE", role)
    password = os.getenv("JOBS_PG_RLS_PASSWORD", "jobs_rls_pw")
    monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "true")
    # Ensure role exists with login and grants for RLS enforcement
    import psycopg
    from psycopg import sql as _sql
    with psycopg.connect(base_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,))
            role_ident = _sql.Identifier(role)
            pwd_literal = _sql.Literal(password)
            if not cur.fetchone():
                cur.execute(_sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(role_ident, pwd_literal))
            else:
                try:
                    cur.execute(_sql.SQL("ALTER ROLE {} LOGIN PASSWORD {}").format(role_ident, pwd_literal))
                except Exception:
                    _ = None
            cur.execute("SELECT current_schema()")
            schema_row = cur.fetchone()
            schema_name = (schema_row[0] if schema_row else None) or "public"
            cur.execute(
                _sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(
                    _sql.Identifier(schema_name),
                    role_ident,
                )
            )
            cur.execute(
                _sql.SQL("GRANT SELECT, UPDATE, DELETE ON ALL TABLES IN SCHEMA {} TO {}").format(
                    _sql.Identifier(schema_name),
                    role_ident,
                )
            )

    def _with_role(dsn: str, user: str, pwd: str) -> str:
        parsed = urlparse(dsn)
        host = parsed.hostname or ""
        port = f":{parsed.port}" if parsed.port else ""
        auth = quote(user)
        if pwd:
            auth = f"{auth}:{quote(pwd)}"
        netloc = f"{auth}@{host}{port}"
        return urlunparse(
            (parsed.scheme, netloc, parsed.path, parsed.params, parsed.query, parsed.fragment)
        )

    rls_dsn = _with_role(base_dsn, role, password)
    monkeypatch.setenv("JOBS_DB_URL", rls_dsn)
    return base_dsn, rls_dsn


def _row_val(row, key, idx):
    if isinstance(row, dict):
        return row.get(key)
    return row[idx] if row is not None else None


def _seed(dsn):


    import psycopg
    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            # Minimal cleanup to keep test deterministic
            cur.execute("DELETE FROM job_idempotency_receipts")
            cur.execute("DELETE FROM job_events")
            cur.execute("DELETE FROM jobs")
            cur.execute("DELETE FROM job_counters")
            cur.execute("DELETE FROM job_queue_controls")
            cur.execute("DELETE FROM job_sla_policies")
            # Seed jobs across domains/owners
            cur.execute(
                "INSERT INTO jobs(domain,queue,job_type,owner_user_id,status,priority,created_at) VALUES"
                "('chatbooks','default','export','u1','queued',5,NOW()),"
                "('chatbooks','default','export','u2','queued',5,NOW()),"
                "('web','crawler','fetch','u1','queued',5,NOW()),"
                "('web','crawler','fetch','u2','queued',5,NOW())"
            )
            cur.execute(
                "INSERT INTO job_queue_controls(domain,queue,paused,drain) VALUES"
                "('chatbooks','default',false,false) ON CONFLICT (domain,queue) DO NOTHING"
            )
            cur.execute(
                "INSERT INTO job_counters(domain,queue,job_type,ready_count,scheduled_count,processing_count,quarantined_count) VALUES"
                "('chatbooks','default','export',2,0,0,0) ON CONFLICT (domain,queue,job_type) DO NOTHING"
            )
            cur.execute(
                "INSERT INTO job_sla_policies(domain,queue,job_type,max_queue_latency_seconds,max_duration_seconds,enabled) VALUES"
                "('chatbooks','default','export', 60, 300, true) ON CONFLICT (domain,queue,job_type) DO NOTHING"
            )
            cur.execute(
                "INSERT INTO job_events(job_id,domain,queue,job_type,event_type,attrs_json,owner_user_id,created_at) VALUES"
                "(NULL,'chatbooks','default','export','jobs.seed','{}'::jsonb,'u1',NOW()),"
                "(NULL,'web','crawler','fetch','jobs.seed','{}'::jsonb,'u2',NOW())"
            )


def test_rls_scopes_idempotency_receipt_reads_and_inserts(monkeypatch):
    admin_dsn, rls_dsn = _dsn_or_skip(monkeypatch)
    ensure_jobs_tables_pg(admin_dsn)
    ensure_jobs_rls_policies_pg(admin_dsn)
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM job_idempotency_receipts")
            cur.execute(
                "INSERT INTO job_idempotency_receipts "
                "(domain, queue, job_type, owner_user_id, key_digest, "
                "request_fingerprint, operation_scope, job_uuid, job_id, "
                "created_at, expires_at) VALUES "
                "('chatbooks', 'default', 'export', 'u1', %s, %s, "
                "'share:1', 'job-1', 1, NOW(), NOW() + INTERVAL '30 days'), "
                "('chatbooks', 'default', 'export', 'u2', %s, %s, "
                "'share:2', 'job-2', 2, NOW(), NOW() + INTERVAL '30 days')",
                ("a" * 64, "b" * 64, "c" * 64, "d" * 64),
            )

    manager = JobManager(backend="postgres", db_url=rls_dsn)
    JobManager.set_rls_context(
        is_admin=False,
        domain_allowlist="chatbooks",
        owner_user_id="u1",
    )
    connection = manager._connect()
    try:
        with manager._pg_cursor(connection) as cur:
            cur.execute(
                "SELECT owner_user_id FROM job_idempotency_receipts "
                "ORDER BY owner_user_id"
            )
            assert [row["owner_user_id"] for row in cur.fetchall()] == ["u1"]
            cur.execute(
                "INSERT INTO job_idempotency_receipts "
                "(domain, queue, job_type, owner_user_id, key_digest, "
                "request_fingerprint, operation_scope, job_uuid, job_id, "
                "created_at, expires_at) VALUES "
                "('chatbooks', 'default', 'export', 'u1', %s, %s, "
                "'share:3', 'job-3', 3, NOW(), NOW() + INTERVAL '30 days')",
                ("e" * 64, "f" * 64),
            )
        connection.commit()
    finally:
        connection.close()
        JobManager.clear_rls_context()

    with psycopg.connect(admin_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM job_idempotency_receipts "
                "WHERE owner_user_id = 'u1'"
            )
            assert cur.fetchone()[0] == 2


def _seed_processing_job(dsn: str, *, owner_user_id: str) -> int:
    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                (
                    "INSERT INTO jobs(domain, queue, job_type, owner_user_id, status, priority, "
                    "leased_until, worker_id, lease_id, acquired_at, started_at, "
                    "progress_percent, progress_message, created_at) "
                    "VALUES('chatbooks', 'default', 'export', %s, 'processing', 5, %s, "
                    "'worker-1', 'lease-1', %s, %s, 10.0, 'old progress', %s) RETURNING id"
                ),
                (
                    owner_user_id,
                    RLS_NOW - timedelta(minutes=15),
                    RLS_NOW - timedelta(hours=1),
                    RLS_NOW - timedelta(hours=1),
                    RLS_NOW - timedelta(days=1),
                ),
            )
            row = cur.fetchone()
    assert row is not None
    return int(row[0])


def _read_lifecycle_facts(dsn: str, job_id: int) -> tuple[Any, ...]:
    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                (
                    "SELECT status, leased_until, worker_id, lease_id, acquired_at, started_at, "
                    "progress_percent, progress_message, result, completion_token, "
                    "completed_at, uuid FROM jobs WHERE id = %s"
                ),
                (job_id,),
            )
            row = cur.fetchone()
    assert row is not None
    return tuple(row)


@pytest.mark.parametrize("owner_user_id", ["u1", "u2"])
def test_rls_completion_respects_visible_legacy_null_identity(
    monkeypatch: pytest.MonkeyPatch,
    owner_user_id: str,
) -> None:
    """Lock and complete only the RLS-visible row, preserving its null UUID."""
    admin_dsn, rls_dsn = _dsn_or_skip(monkeypatch)
    ensure_jobs_tables_pg(admin_dsn)
    ensure_jobs_rls_policies_pg(admin_dsn)
    monkeypatch.setenv("JOBS_COUNTERS_ENABLED", "true")
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "true")
    job_id = _seed_processing_job(admin_dsn, owner_user_id=owner_user_id)
    before = _read_lifecycle_facts(admin_dsn, job_id)
    manager = JobManager(backend="postgres", db_url=rls_dsn)
    original_cursor = manager._pg_cursor
    lock_attempted: list[bool] = []

    def prove_row_locked() -> None:
        """Prove the visible completion read already holds its row lock."""
        with psycopg.connect(admin_dsn) as conn, conn.cursor() as cur:
            with pytest.raises(psycopg.errors.LockNotAvailable):
                cur.execute(
                    "SELECT id FROM jobs WHERE id=%s FOR UPDATE NOWAIT", (job_id,)
                )
            conn.rollback()
        lock_attempted.append(True)

    @contextmanager
    def cursor_with_lock_proof(conn: Any) -> Iterator[_CompletionReadCursor]:
        """Yield an RLS-aware cursor that checks locking after the state read."""
        with original_cursor(conn) as cur:
            yield _CompletionReadCursor(cur, prove_row_locked, expect_missing=False)

    if owner_user_id == "u1":
        monkeypatch.setattr(manager, "_pg_cursor", cursor_with_lock_proof)
    JobManager.set_rls_context(
        is_admin=False, domain_allowlist="chatbooks", owner_user_id="u1"
    )
    try:
        completed = manager.complete_job(
            job_id,
            worker_id="worker-1",
            lease_id="lease-1",
            completion_token=str(before[3]),
            expected_uuid="",
            enforce=True,
        )
    finally:
        JobManager.clear_rls_context()

    assert completed is (owner_user_id == "u1")
    assert lock_attempted == ([True] if owner_user_id == "u1" else [])
    if owner_user_id == "u2":
        assert _read_lifecycle_facts(admin_dsn, job_id) == before
    with psycopg.connect(admin_dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT status, uuid FROM jobs WHERE id=%s", (job_id,))
        assert cur.fetchone() == (
            "completed" if owner_user_id == "u1" else "processing", None
        )
        cur.execute(
            "SELECT COUNT(*) FROM job_events WHERE job_id=%s "
            "AND event_type='job.completed'",
            (job_id,),
        )
        assert cur.fetchone()[0] == int(owner_user_id == "u1")
        cur.execute(
            "SELECT ready_count, scheduled_count, processing_count "
            "FROM job_counters WHERE domain='chatbooks' AND queue='default' "
            "AND job_type='export'"
        )
        assert cur.fetchone() == ((0, 0, 0) if owner_user_id == "u1" else None)


class _CompletionReadCursor:
    """Hook the authoritative completion read while delegating real SQL."""

    def __init__(
        self,
        inner: Any,
        after_read: Callable[[], None],
        *,
        expect_missing: bool = True,
    ) -> None:
        """Configure the callback and expected visibility of the fetched row."""
        self._inner = inner
        self._after_read = after_read
        self._expect_missing = expect_missing
        self._armed = False
        self.fired = False

    def execute(self, sql: Any, params: Any = None) -> Any:
        """Arm the callback only for the first authoritative completion read."""
        normalized = " ".join(str(sql).upper().split())
        if (
            not self.fired
            and normalized.startswith("SELECT ")
            and "COMPLETION_TOKEN" in normalized
            and "FROM JOBS WHERE ID" in normalized
        ):
            self._armed = True
        return self._inner.execute(sql, params)

    def fetchone(self) -> Any:
        """Check visibility and invoke the callback after fetching real facts."""
        row = self._inner.fetchone()
        if self._armed:
            self._armed = False
            self.fired = True
            assert (row is None) is self._expect_missing
            self._after_read()
        return row

    def __getattr__(self, name: str) -> Any:
        """Delegate cursor operations unrelated to completion read hooks."""
        return getattr(self._inner, name)


def test_rls_completion_miss_cannot_complete_concurrent_visible_insert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An RLS-visible concurrent insert cannot turn a locked miss into success."""
    admin_dsn, rls_dsn = _dsn_or_skip(monkeypatch)
    ensure_jobs_tables_pg(admin_dsn)
    ensure_jobs_rls_policies_pg(admin_dsn)
    manager = JobManager(backend="postgres", db_url=rls_dsn)
    inserted: dict[str, int] = {}

    def insert_visible_job() -> None:
        """Commit a visible same-ID job after the completion lookup misses."""
        with psycopg.connect(admin_dsn) as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO jobs(id, uuid, domain, queue, job_type, owner_user_id, "
                "payload, status, priority, max_retries, created_at) "
                "VALUES(1, 'concurrent-uuid', 'chatbooks', 'default', 'export', "
                "'u1', '{}'::jsonb, 'queued', 5, 3, NOW()) RETURNING id"
            )
            inserted["id"] = cur.fetchone()[0]

    original_cursor = manager._pg_cursor
    hooks: list[_CompletionReadCursor] = []

    @contextmanager
    def cursor_with_hook(conn: Any) -> Iterator[_CompletionReadCursor]:
        """Yield the existing RLS cursor with the concurrent insertion hook."""
        with original_cursor(conn) as cur:
            hook = _CompletionReadCursor(cur, insert_visible_job)
            hooks.append(hook)
            yield hook

    monkeypatch.setattr(manager, "_pg_cursor", cursor_with_hook)
    JobManager.set_rls_context(
        is_admin=False, domain_allowlist="chatbooks", owner_user_id="u1"
    )
    try:
        completed = manager.complete_job(1, result={"ok": True}, enforce=False)
    finally:
        JobManager.clear_rls_context()
    assert completed is False
    assert hooks[0].fired is True
    assert inserted == {"id": 1}
    with psycopg.connect(admin_dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT status, result FROM jobs WHERE id=1")
        assert cur.fetchone() == ("queued", None)


def test_rls_context_filters_results(monkeypatch):


    admin_dsn, rls_dsn = _dsn_or_skip(monkeypatch)
    ensure_jobs_tables_pg(admin_dsn)
    ensure_jobs_rls_policies_pg(admin_dsn)
    _seed(admin_dsn)

    jm = JobManager(backend="postgres", db_url=rls_dsn)

    # Admin: see all rows (bypass)
    JobManager.set_rls_context(is_admin=True, domain_allowlist=None, owner_user_id=None)
    all_rows = jm.list_jobs()
    assert len(all_rows) >= 4

    # chatbooks:u1: see exactly one job (domain + owner)
    JobManager.set_rls_context(is_admin=False, domain_allowlist="chatbooks", owner_user_id="u1")
    cb_u1 = jm.list_jobs()
    assert len(cb_u1) == 1
    assert cb_u1[0]["domain"] == "chatbooks" and cb_u1[0]["owner_user_id"] == "u1"

    # web:u2: see exactly one
    JobManager.set_rls_context(is_admin=False, domain_allowlist="web", owner_user_id="u2")
    web_u2 = jm.list_jobs()
    assert len(web_u2) == 1
    assert web_u2[0]["domain"] == "web" and web_u2[0]["owner_user_id"] == "u2"


def test_rls_applies_to_events_and_controls(monkeypatch):


    admin_dsn, rls_dsn = _dsn_or_skip(monkeypatch)
    ensure_jobs_tables_pg(admin_dsn)
    ensure_jobs_rls_policies_pg(admin_dsn)
    _seed(admin_dsn)
    jm = JobManager(backend="postgres", db_url=rls_dsn)

    # chatbooks:u1 context
    JobManager.set_rls_context(is_admin=False, domain_allowlist="chatbooks", owner_user_id="u1")
    conn = jm._connect()
    try:
        with jm._pg_cursor(conn) as cur:
            # job_events should only show chatbooks/u1 rows
            cur.execute("SELECT COUNT(*) FROM job_events")
            ev_count = int(_row_val(cur.fetchone(), "count", 0) or 0)
            assert ev_count == 1
            # job_queue_controls should only show chatbooks rows
            cur.execute("SELECT COUNT(*) FROM job_queue_controls")
            qc_count = int(_row_val(cur.fetchone(), "count", 0) or 0)
            assert qc_count == 1
            # job_sla_policies should only show chatbooks rows
            cur.execute("SELECT COUNT(*) FROM job_sla_policies")
            sla_count = int(_row_val(cur.fetchone(), "count", 0) or 0)
            assert sla_count >= 1
    finally:
        conn.close()


@pytest.mark.parametrize("operation", ["renew", "release"])
def test_rls_visible_lifecycle_operation_applies(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    admin_dsn, rls_dsn = _dsn_or_skip(monkeypatch)
    ensure_jobs_tables_pg(admin_dsn)
    ensure_jobs_rls_policies_pg(admin_dsn)
    job_id = _seed_processing_job(admin_dsn, owner_user_id="u1")
    manager = JobManager(backend="postgres", db_url=rls_dsn)
    JobManager.set_rls_context(
        is_admin=False,
        domain_allowlist="chatbooks",
        owner_user_id="u1",
    )
    connection = manager._connect()
    try:
        if operation == "renew":
            result = renew_lease(
                connection,
                manager._pg_cursor,
                command=RenewLeaseCommand(
                    job_id=job_id,
                    seconds=30,
                    enforce=True,
                    worker_id="worker-1",
                    lease_id="lease-1",
                    progress_percent=75.0,
                    progress_message="visible renewal",
                ),
                now=RLS_NOW,
            )
        else:
            result = release_job(
                connection,
                manager._pg_cursor,
                command=ReleaseJobCommand(
                    job_id=job_id,
                    enforce=True,
                    worker_id="worker-1",
                    lease_id="lease-1",
                ),
                counters_enabled=False,
            )
    finally:
        connection.close()
        JobManager.clear_rls_context()

    assert result.outcome is OperationOutcome.APPLIED
    assert result.row is not None
    if operation == "renew":
        assert result.row["leased_until"] == RLS_NOW + timedelta(seconds=30)
        assert result.row["progress_percent"] == 75.0
        assert result.row["progress_message"] == "visible renewal"
    else:
        assert result.row["status"] == "queued"
        assert result.row["worker_id"] is None
        assert result.row["lease_id"] is None


def test_rls_visible_release_can_insert_missing_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin_dsn, rls_dsn = _dsn_or_skip(monkeypatch)
    ensure_jobs_tables_pg(admin_dsn)
    ensure_jobs_rls_policies_pg(admin_dsn)
    job_id = _seed_processing_job(admin_dsn, owner_user_id="u1")
    manager = JobManager(backend="postgres", db_url=rls_dsn)
    JobManager.set_rls_context(
        is_admin=False,
        domain_allowlist="chatbooks",
        owner_user_id="u1",
    )
    connection = manager._connect()
    try:
        result = release_job(
            connection,
            manager._pg_cursor,
            command=ReleaseJobCommand(
                job_id=job_id,
                enforce=True,
                worker_id="worker-1",
                lease_id="lease-1",
            ),
            counters_enabled=True,
        )
    finally:
        connection.close()
        JobManager.clear_rls_context()

    assert result.outcome is OperationOutcome.APPLIED
    with psycopg.connect(admin_dsn, autocommit=True) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT ready_count, processing_count FROM job_counters "
                "WHERE domain = 'chatbooks' AND queue = 'default' AND job_type = 'export'"
            )
            counter = cursor.fetchone()
    assert counter == (1, 0)


@pytest.mark.parametrize("operation", ["renew", "release"])
def test_rls_hidden_lifecycle_operation_reports_missing_and_preserves_row(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    admin_dsn, rls_dsn = _dsn_or_skip(monkeypatch)
    ensure_jobs_tables_pg(admin_dsn)
    ensure_jobs_rls_policies_pg(admin_dsn)
    job_id = _seed_processing_job(admin_dsn, owner_user_id="u2")
    before = _read_lifecycle_facts(admin_dsn, job_id)
    manager = JobManager(backend="postgres", db_url=rls_dsn)
    JobManager.set_rls_context(
        is_admin=False,
        domain_allowlist="chatbooks",
        owner_user_id="u1",
    )
    connection = manager._connect()
    try:
        if operation == "renew":
            result = renew_lease(
                connection,
                manager._pg_cursor,
                command=RenewLeaseCommand(
                    job_id=job_id,
                    seconds=30,
                    enforce=False,
                    progress_percent=75.0,
                    progress_message="must remain hidden",
                ),
                now=RLS_NOW,
            )
        else:
            result = release_job(
                connection,
                manager._pg_cursor,
                command=ReleaseJobCommand(job_id=job_id, enforce=False),
                counters_enabled=False,
            )
    finally:
        connection.close()
        JobManager.clear_rls_context()

    assert result.outcome is OperationOutcome.NO_TRANSITION
    assert result.no_transition_reason is NoTransitionReason.MISSING
    assert result.row is None
    assert _read_lifecycle_facts(admin_dsn, job_id) == before


def test_rls_denies_everything_when_no_context_was_established(monkeypatch):
    """Missing tenant context must mean no rows, not every row.

    The owner predicate used to read

        (NULLIF(current_setting('app.owner_user_id', true), '') IS NULL
         OR owner_user_id = ...)

    so an unset GUC matched every row of every account. clear_rls_context and
    the ContextVar defaults both produce exactly that state, which is what any
    Jobs query issued without a prior set_rls_context runs under -- and that is
    most of them, since only a handful of call sites set it.

    This asserts the inverted behaviour against a real PostgreSQL server with
    the policies installed and a non-bypassing role connected.
    """
    admin_dsn, rls_dsn = _dsn_or_skip(monkeypatch)
    ensure_jobs_tables_pg(admin_dsn)
    ensure_jobs_rls_policies_pg(admin_dsn)
    _seed(admin_dsn)

    jm = JobManager(backend="postgres", db_url=rls_dsn)

    # Sanity: the seeded rows really are there for someone who may see them.
    JobManager.set_rls_context(is_admin=True, domain_allowlist=None, owner_user_id=None)
    assert len(jm.list_jobs()) >= 4

    # The regression: no context at all.
    JobManager.clear_rls_context()
    assert jm.list_jobs() == []

    # A blank owner must not widen either; empty NULLIFs to NULL like unset.
    JobManager.set_rls_context(is_admin=False, domain_allowlist=None, owner_user_id="")
    assert jm.list_jobs() == []


@pytest.mark.parametrize("setting", ["app.is_admin", "app.domain_allowlist", "app.owner_user_id"])
def test_rls_setup_error_stops_list_before_jobs_select(
    jobs_pg_dsn: str, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    """Each request setting must be applied before a Jobs read can execute."""
    manager = JobManager(backend="postgres", db_url=jobs_pg_dsn)
    execute = psycopg.Cursor.execute
    denied = psycopg.errors.InsufficientPrivilege("setting denied")

    def reject_setting(cursor: Any, query: Any, *args: Any, **kwargs: Any) -> Any:
        statement = query if isinstance(query, str) else query.as_string(cursor)
        if setting in statement:
            raise denied
        if "FROM jobs" in statement:
            pytest.fail("Jobs read ran after request scope setup failed")
        return execute(cursor, query, *args, **kwargs)

    monkeypatch.setattr(psycopg.Cursor, "execute", reject_setting)
    with (
        manager.scoped_rls_context(is_admin=False, domain_allowlist="web", owner_user_id="u1"),
        pytest.raises(psycopg.errors.InsufficientPrivilege) as error,
    ):
        manager.list_jobs()
    assert error.value is denied


@pytest.mark.parametrize("role", ["missing_jobs_role", "missing-jobs-role"])
def test_rls_missing_role_preserves_existing_transaction(
    jobs_pg_dsn: str, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    """A caller catching setup failure still owns the preceding write."""
    manager = JobManager(backend="postgres", db_url=jobs_pg_dsn)
    monkeypatch.setenv("JOBS_PG_RLS_ROLE", role)
    with (
        manager.scoped_rls_context(is_admin=False, domain_allowlist="web", owner_user_id="u1"),
        manager._connect() as conn,
    ):
        conn.execute("CREATE TEMP TABLE setup_history (id int)")
        conn.execute("INSERT INTO setup_history VALUES (1)")
        with pytest.raises(psycopg.Error):
            manager._pg_cursor(conn)
        assert conn.execute("SELECT id FROM setup_history").fetchall() == [(1,)]


def test_rls_repeated_cursors_scope_jobs_and_release_role_at_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A privileged fixture connection assumes the restricted role only locally."""
    admin_dsn, _ = _dsn_or_skip(monkeypatch)
    ensure_jobs_rls_policies_pg(admin_dsn)
    _seed(admin_dsn)
    manager = JobManager(backend="postgres", db_url=admin_dsn)
    with manager._connect() as conn:
        original_user = conn.execute("SELECT current_user").fetchone()
        for admin, domain, owner, expected in (
            (False, "chatbooks", "u1", [("chatbooks", "u1")]),
            (True, None, None, [("chatbooks", "u1"), ("chatbooks", "u2"), ("web", "u1"), ("web", "u2")]),
            (False, "web", "u2", [("web", "u2")]),
        ):
            with (
                manager.scoped_rls_context(is_admin=admin, domain_allowlist=domain, owner_user_id=owner),
                manager._pg_cursor(conn) as cur,
            ):
                cur.execute("SELECT domain, owner_user_id FROM jobs ORDER BY domain, owner_user_id")
                assert [(row["domain"], row["owner_user_id"]) for row in cur.fetchall()] == expected
        conn.commit()
        assert conn.execute("SELECT current_user").fetchone() == original_user


def test_rls_setup_needs_transaction_when_autocommit_enabled(jobs_pg_dsn: str) -> None:
    """SET LOCAL cannot protect a subsequent standalone autocommit statement."""
    manager = JobManager(backend="postgres", db_url=jobs_pg_dsn)
    with (
        manager.scoped_rls_context(is_admin=False, domain_allowlist="web", owner_user_id="u1"),
        psycopg.connect(jobs_pg_dsn, autocommit=True) as conn,
    ):
        with pytest.raises(psycopg.ProgrammingError):
            manager._pg_cursor(conn)
        with conn.transaction(), manager._pg_cursor(conn) as cur:
            cur.execute("SELECT current_setting('app.is_admin') AS admin")
            assert cur.fetchone()["admin"] == "false"
