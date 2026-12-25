"""Direct SQLite single-job acquisition operation tests."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.AuthNZ.blocked_owners import PAUSE_EXEMPT_JOB_DOMAINS
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables
from tldw_Server_API.app.core.Jobs.operations.contracts import (
    ADMIN_WEBHOOK_DELIVERY_DOMAIN,
    ADMIN_WEBHOOK_DELIVERY_JOB_TYPE,
    ADMIN_WEBHOOK_DELIVERY_MAX_RETRIES,
    ADMIN_WEBHOOK_DELIVERY_PRIORITY,
    ADMIN_WEBHOOK_DELIVERY_QUARANTINE_THRESHOLD,
    ADMIN_WEBHOOK_DELIVERY_QUEUE,
    AcquireJobCommand,
    ExpiredLeasePolicy,
    NoTransitionReason,
    OperationOutcome,
    canonical_admin_webhook_idempotency_key,
)
from tldw_Server_API.app.core.Jobs.operations.sqlite.lifecycle import acquire_job

NOW = datetime(2026, 1, 2, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture()
def conn(tmp_path: Path) -> sqlite3.Connection:
    db_path = ensure_jobs_tables(tmp_path / "jobs.db")
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
    finally:
        connection.close()


def _insert_job(
    conn: sqlite3.Connection,
    *,
    uuid: str,
    domain: str = "acquire",
    job_type: str = "work",
    owner_user_id: str = "owner",
    status: str = "queued",
    priority: int = 5,
    available_at: str | None = None,
    created_at: str = "2026-01-01 00:00:00",
    leased_until: str | None = None,
) -> int:
    cursor = conn.execute(
        (
            "INSERT INTO jobs(uuid, domain, queue, job_type, owner_user_id, payload, status, priority, "
            "available_at, leased_until, created_at, updated_at) "
            "VALUES(?, ?, 'default', ?, ?, '{}', ?, ?, ?, ?, ?, ?)"
        ),
        (
            uuid,
            domain,
            job_type,
            owner_user_id,
            status,
            priority,
            available_at,
            leased_until,
            created_at,
            created_at,
        ),
    )
    conn.commit()
    return int(cursor.lastrowid)


def _command(
    *,
    domain: str = "acquire",
    lease_id: str = "lease-exact",
    owner_user_id: str | None = None,
    max_inflight_quota: int = 0,
    priority_direction: str = "ASC",
    tie_break: str | None = None,
    single_update: bool = False,
    excluded_owner_ids: tuple[str, ...] = (),
) -> AcquireJobCommand:
    return AcquireJobCommand(
        domain=domain,
        queue="default",
        lease_seconds=30,
        worker_id="worker-1",
        lease_id=lease_id,
        owner_user_id=owner_user_id,
        job_type="work",
        max_inflight_quota=max_inflight_quota,
        priority_direction=priority_direction,
        tie_break=tie_break,
        single_update=single_update,
        excluded_owner_ids=excluded_owner_ids,
    )


@pytest.mark.parametrize("single_update", [False, True], ids=["two-step", "single-update"])
def test_sqlite_acquire_applies_exact_command_lease_identity(
    conn: sqlite3.Connection,
    single_update: bool,
) -> None:
    job_id = _insert_job(conn, uuid=f"job-{single_update}")

    result = acquire_job(
        conn,
        command=_command(single_update=single_update),
        counters_enabled=False,
        now=NOW,
    )

    assert result.outcome is OperationOutcome.APPLIED
    assert result.row is not None
    assert int(result.row["id"]) == job_id
    assert result.row["status"] == "processing"
    assert result.row["worker_id"] == "worker-1"
    assert result.row["lease_id"] == "lease-exact"


def test_sqlite_acquire_returns_no_transition_without_eligible_row(conn: sqlite3.Connection) -> None:
    _insert_job(conn, uuid="future", available_at="2026-01-03 00:00:00")

    result = acquire_job(
        conn,
        command=_command(),
        counters_enabled=False,
        now=NOW,
    )

    assert result.outcome is OperationOutcome.NO_TRANSITION
    assert result.no_transition_reason is NoTransitionReason.NO_ELIGIBLE_JOB


@pytest.mark.parametrize(
    ("tie_break", "expected_uuid"),
    [("fifo", "older"), ("lifo", "newer"), (None, "older")],
    ids=["fifo", "lifo", "default-fifo"],
)
def test_sqlite_acquire_honors_resolved_ordering(
    conn: sqlite3.Connection,
    tie_break: str | None,
    expected_uuid: str,
) -> None:
    _insert_job(conn, uuid="older", created_at="2026-01-01 00:00:00")
    _insert_job(conn, uuid="newer", created_at="2026-01-01 01:00:00")

    result = acquire_job(
        conn,
        command=_command(tie_break=tie_break),
        counters_enabled=False,
        now=NOW,
    )

    assert result.row is not None
    assert result.row["uuid"] == expected_uuid


def test_sqlite_two_step_chatbooks_default_uses_lifo_without_scheduled_work(
    conn: sqlite3.Connection,
) -> None:
    _insert_job(conn, uuid="older", domain="chatbooks", created_at="2026-01-01 00:00:00")
    _insert_job(conn, uuid="newer", domain="chatbooks", created_at="2026-01-01 01:00:00")

    result = acquire_job(
        conn,
        command=_command(domain="chatbooks"),
        counters_enabled=False,
        now=NOW,
    )

    assert result.row is not None
    assert result.row["uuid"] == "newer"


def test_sqlite_two_step_chatbooks_default_uses_fifo_with_scheduled_work(
    conn: sqlite3.Connection,
) -> None:
    _insert_job(conn, uuid="older", domain="chatbooks", created_at="2026-01-01 00:00:00")
    _insert_job(conn, uuid="newer", domain="chatbooks", created_at="2026-01-01 01:00:00")
    _insert_job(
        conn,
        uuid="scheduled",
        domain="chatbooks",
        available_at="2026-01-03 00:00:00",
        created_at="2026-01-01 02:00:00",
    )

    result = acquire_job(
        conn,
        command=_command(domain="chatbooks"),
        counters_enabled=False,
        now=NOW,
    )

    assert result.row is not None
    assert result.row["uuid"] == "older"


def test_sqlite_acquire_skips_dependency_blocked_job(conn: sqlite3.Connection) -> None:
    _insert_job(conn, uuid="parent", job_type="parent", priority=1)
    _insert_job(conn, uuid="blocked", priority=1)
    eligible_id = _insert_job(conn, uuid="eligible", priority=2)
    conn.execute(
        "INSERT INTO job_dependencies(job_uuid, depends_on_job_uuid) VALUES(?, ?)",
        ("blocked", "parent"),
    )
    conn.commit()

    result = acquire_job(
        conn,
        command=_command(),
        counters_enabled=False,
        now=NOW,
    )

    assert result.row is not None
    assert int(result.row["id"]) == eligible_id


def test_sqlite_acquire_enforces_max_inflight_quota(conn: sqlite3.Connection) -> None:
    _insert_job(
        conn,
        uuid="active",
        status="processing",
        leased_until="2026-01-02 13:00:00",
    )
    queued_id = _insert_job(conn, uuid="queued")

    result = acquire_job(
        conn,
        command=_command(owner_user_id="owner", max_inflight_quota=1),
        counters_enabled=False,
        now=NOW,
    )

    assert result.no_transition_reason is NoTransitionReason.NO_ELIGIBLE_JOB
    assert conn.execute("SELECT status FROM jobs WHERE id = ?", (queued_id,)).fetchone()[0] == "queued"


def test_sqlite_acquire_ignores_expired_processing_lease_for_quota(conn: sqlite3.Connection) -> None:
    _insert_job(
        conn,
        uuid="expired",
        status="processing",
        leased_until="2026-01-02 11:00:00",
    )
    queued_id = _insert_job(conn, uuid="queued")

    result = acquire_job(
        conn,
        command=_command(owner_user_id="owner", max_inflight_quota=1),
        counters_enabled=False,
        now=NOW,
    )

    assert result.row is not None
    assert int(result.row["id"]) == queued_id


@pytest.mark.parametrize("single_update", [False, True], ids=["two-step", "single-update"])
def test_sqlite_acquire_moves_ready_counter_to_processing(
    conn: sqlite3.Connection,
    single_update: bool,
) -> None:
    _insert_job(conn, uuid=f"counter-{single_update}")
    conn.execute(
        "INSERT INTO job_counters(domain, queue, job_type, ready_count, scheduled_count, "
        "processing_count, quarantined_count) VALUES('acquire', 'default', 'work', 1, 0, 0, 0)"
    )
    conn.commit()

    acquire_job(
        conn,
        command=_command(single_update=single_update),
        counters_enabled=True,
        now=NOW,
    )

    counter = conn.execute(
        "SELECT ready_count, scheduled_count, processing_count FROM job_counters "
        "WHERE domain='acquire' AND queue='default' AND job_type='work'"
    ).fetchone()
    assert tuple(counter) == (0, 0, 1)


@pytest.mark.parametrize("scheduled_owner, expected_index", [("other", 1), ("owner", 0)])
def test_chatbooks_implicit_ordering_scopes_future_jobs_to_owner(conn, scheduled_owner, expected_index):
    ready = [_insert_job(conn, uuid=f"ready-{index}", domain="chatbooks") for index in range(2)]
    _insert_job(
        conn, uuid="future", domain="chatbooks", owner_user_id=scheduled_owner, available_at="2026-01-03 00:00:00"
    )
    result = acquire_job(
        conn, command=_command(domain="chatbooks", owner_user_id="owner"), now=NOW, counters_enabled=False
    )
    assert result.row["id"] == ready[expected_index]


def _assert_blocked_owner_skipped(conn, single_update) -> None:
    blocked = _insert_job(conn, uuid="blocked", owner_user_id="7", created_at="2026-01-01 00:00:00")
    nobody = _insert_job(conn, uuid="nobody", owner_user_id=None, created_at="2026-01-01 00:00:01")
    system = _insert_job(conn, uuid="system", owner_user_id="system", created_at="2026-01-01 00:00:02")
    results = [
        acquire_job(
            conn,
            command=_command(lease_id=f"l{i}", excluded_owner_ids=("7",), single_update=single_update),
            counters_enabled=False,
            now=NOW,
        )
        for i in range(3)
    ]
    assert [r.row["id"] for r in results[:2]] == [nobody, system]
    assert results[2].no_transition_reason is NoTransitionReason.NO_ELIGIBLE_JOB
    assert tuple(conn.execute("SELECT status, retry_count FROM jobs WHERE id = ?", (blocked,)).fetchone()) == ("queued", 0)


def test_acquire_skips_a_blocked_owner_and_keeps_ownerless_jobs(conn) -> None:
    _assert_blocked_owner_skipped(conn, single_update=False)


def test_acquire_skip_holds_in_single_update_mode(conn) -> None:
    _assert_blocked_owner_skipped(conn, single_update=True)


@pytest.fixture()
def manager(tmp_path) -> JobManager:
    return JobManager(tmp_path / "jobs.db")  # the first positional argument is the SQLite path


def _work(manager, owner, domain="acquire"):
    if domain == ADMIN_WEBHOOK_DELIVERY_DOMAIN:
        delivery_id = str(uuid.uuid4())
        return manager.create_job(
            domain=ADMIN_WEBHOOK_DELIVERY_DOMAIN,
            queue=ADMIN_WEBHOOK_DELIVERY_QUEUE,
            job_type=ADMIN_WEBHOOK_DELIVERY_JOB_TYPE,
            payload={"delivery_id": delivery_id},
            owner_user_id=None,
            priority=ADMIN_WEBHOOK_DELIVERY_PRIORITY,
            max_retries=ADMIN_WEBHOOK_DELIVERY_MAX_RETRIES,
            expired_lease_policy=ExpiredLeasePolicy.REQUEUE_NO_ATTEMPT,
            quarantine_threshold=ADMIN_WEBHOOK_DELIVERY_QUARANTINE_THRESHOLD,
            idempotency_key=canonical_admin_webhook_idempotency_key(delivery_id),
        )
    return manager.create_job(domain=domain, queue="default", job_type="work", payload={}, owner_user_id=owner)


def _claim(manager, domain="acquire"):
    queue = manager.DOMAIN_ALLOWED_QUEUES.get(domain, ("default",))[0]
    return manager.acquire_next_job(domain=domain, queue=queue, lease_seconds=30, worker_id="w")


def test_blocked_owners_older_job_does_not_hold_back_a_newer_one(manager, monkeypatch) -> None:
    _work(manager, "7")
    new = _work(manager, "8")
    monkeypatch.setattr(blocked_owners, "blocked_owner_keys", lambda: ("7",))
    assert _claim(manager)["id"] == new["id"]
    assert _claim(manager) is None


def test_job_of_an_unblocked_owner_is_claimed_with_its_retry_count_kept(manager, monkeypatch) -> None:
    job = _work(manager, 7)  # an int, as reminders pass it
    monkeypatch.setattr(blocked_owners, "blocked_owner_keys", lambda: ("7",))
    assert _claim(manager) is None
    monkeypatch.setattr(blocked_owners, "blocked_owner_keys", lambda: ())
    claimed = _claim(manager)
    assert (claimed["id"], claimed["retry_count"]) == (job["id"], 0)


@pytest.mark.parametrize("domain", sorted(PAUSE_EXEMPT_JOB_DOMAINS))
def test_administrator_domains_of_a_blocked_owner_still_run(manager, monkeypatch, domain) -> None:
    job = _work(manager, "7", domain)
    monkeypatch.setattr(blocked_owners, "blocked_owner_keys", lambda: ("7",))
    assert _claim(manager, domain)["id"] == job["id"]


def test_admin_webhooks_domain_claims_while_first_read_is_pending(manager, monkeypatch) -> None:
    assert "admin_webhooks" in PAUSE_EXEMPT_JOB_DOMAINS
    job = _work(manager, None, "admin_webhooks")
    monkeypatch.setattr(blocked_owners, "blocked_owner_keys", lambda: None)
    assert _claim(manager, "admin_webhooks")["id"] == job["id"]


def test_claim_claims_nothing_while_the_first_read_is_pending(manager, monkeypatch) -> None:
    job = _work(manager, "8")
    monkeypatch.setattr(blocked_owners, "blocked_owner_keys", lambda: None)
    assert _claim(manager) is None
    assert manager.get_job(job["id"])["status"] == "queued"
