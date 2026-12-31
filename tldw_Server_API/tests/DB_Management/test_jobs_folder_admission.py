"""Capture both PostgreSQL admission paths without connecting to a database server."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager

pytestmark = pytest.mark.unit


@pytest.fixture
def admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[JobManager, MagicMock]:
    """Replace connection creation before switching the private manager to PostgreSQL queries."""
    manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    cursor = MagicMock()
    cursor.__enter__.return_value = cursor
    cursor.fetchone.return_value = {"id": 41, "domain": "smart_folders", "status": "processing"}
    cursor.rowcount = 1
    monkeypatch.setattr(manager, "_connect", MagicMock())
    monkeypatch.setattr(manager, "_pg_cursor", lambda connection: cursor)
    monkeypatch.setattr(manager, "_get_queue_flags", lambda domain, queue, **kwargs: {})
    monkeypatch.setattr(manager, "_recover_expired_processing_jobs", lambda **kwargs: 0)
    monkeypatch.setattr(manager, "_reconcile_terminal_dependents", lambda **kwargs: None)
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.blocked_owners.blocked_owner_keys", lambda: ("paused",))
    monkeypatch.setattr(manager, "_quota_get", lambda *args: None)
    monkeypatch.setattr(manager, "_get_sla_policy", lambda *args: None)
    monkeypatch.setattr(manager, "_update_gauges", lambda **kwargs: None)
    monkeypatch.setattr(manager, "backend", "postgres")
    return manager, cursor


@pytest.mark.parametrize("single", ["0", "1"])
def test_capped_acquire_skips_locked_rows_and_starts_a_fresh_lease(
    admission: tuple[JobManager, MagicMock], monkeypatch: pytest.MonkeyPatch, single: str
) -> None:
    """No prior locking scan may disable SKIP LOCKED, even after waiting for admission."""
    manager, cursor = admission
    monkeypatch.setenv("JOBS_PG_SINGLE_UPDATE_ACQUIRE", single)
    job = manager.acquire_next_job(
        domain="smart_folders",
        queue="default",
        worker_id="waiting",
        lease_seconds=60,
        owner_limit=2,
        owner_after="124",
        job_types=("scan", "semantic"),
    )
    assert job and job["id"] == 41
    queries = [call.args[0] for call in cursor.execute.call_args_list]
    assert "pg_advisory_xact_lock" in queries[0]
    assert cursor.execute.call_args_list[0].args[1] == ("smart_folders",)
    assert all("SKIP LOCKED" in query for query in queries if "FOR UPDATE" in query)
    pick = next(query for query in queries if "FOR UPDATE SKIP LOCKED" in query)
    assert "available_at <= statement_timestamp()" in pick
    assert "owner_user_id = ANY(%s)" in pick and "job_type = ANY(%s)" in pick
    assert "HAVING COUNT(*)>=%s" in pick and "CASE WHEN owner_user_id>%s" in pick
    assert any("leased_until = clock_timestamp() +" in query for query in queries)


@pytest.mark.parametrize("enforce", [False, True])
def test_renewal_locks_one_row_before_admission_and_rechecks_expiry(
    admission: tuple[JobManager, MagicMock], enforce: bool
) -> None:
    """A blocked row must never consume the shared admission lock while waiting."""
    manager, cursor = admission
    assert manager.renew_job_lease(41, seconds=60, worker_id="first", lease_id="old", enforce=enforce)
    row = cursor.execute.call_args_list[0].args
    assert "FOR UPDATE" in row[0] and "pg_advisory_xact_lock" not in row[0]
    assert "WHERE id=%s AND domain=%s" in row[0] and row[1] == (41, "smart_folders")
    lock = cursor.execute.call_args_list[1].args
    assert "pg_advisory_xact_lock" in lock[0] and lock[1] == ("smart_folders",)
    update = cursor.execute.call_args_list[-1].args[0]
    assert "leased_until>clock_timestamp()" in update.replace(" ", "")
    assert "clock_timestamp()" in update.partition("WHERE")[0]


def test_unrelated_renewal_skips_admission(admission: tuple[JobManager, MagicMock]) -> None:
    """A job outside the capped domain takes no advisory lock."""
    manager, cursor = admission
    cursor.fetchone.side_effect = [None, {"id": 77, "domain": "other"}]
    assert manager.renew_job_lease(77, seconds=60, enforce=False)
    queries = [call.args[0] for call in cursor.execute.call_args_list]
    assert all("pg_advisory_xact_lock" not in query for query in queries)
    assert queries[-1].startswith("UPDATE jobs SET")


def test_live_renewal_serializes_with_capacity_check(admission: tuple[JobManager, MagicMock]) -> None:
    """A live-lease extension cannot commit behind an admission that reclaimed its slot."""
    manager, cursor = admission
    assert manager.renew_live_lease(41, "old", seconds=60)
    row, lock, update = [call.args[0] for call in cursor.execute.call_args_list]
    assert "FOR UPDATE" in row and "pg_advisory_xact_lock" in lock
    assert "leased_until > clock_timestamp()" in update and "cancel_requested_at IS NULL" in update


def test_batch_renewal_admission_preserves_uncapped_semantics(admission: tuple[JobManager, MagicMock]) -> None:
    """Only the capped row in a mixed batch needs strict expiry and admission."""
    manager, cursor = admission
    cursor.fetchall.return_value = [{"id": 41}]
    assert (
        manager.batch_renew_leases([{"job_id": 41, "seconds": 60}, {"job_id": 45, "seconds": 60}], enforce=False) == 2
    )
    queries = [call.args[0] for call in cursor.execute.call_args_list]
    assert "ORDER BY id FOR UPDATE" in queries[0]
    assert "pg_advisory_xact_lock" in queries[1]
    capped, other = [query for query in queries if query.startswith("UPDATE jobs SET")]
    assert "leased_until > clock_timestamp()" in capped and "leased_until > clock_timestamp()" not in other
