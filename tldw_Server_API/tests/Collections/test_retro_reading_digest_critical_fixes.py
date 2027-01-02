"""Regression tests for retroactive Reading digest critical fixes (#5194 / TASK-17869)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Collections import output_files, reading_digest_jobs
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.exceptions import ReadingDigestJobError


def _make_collections_db(tmp_path: Path) -> CollectionsDatabase:
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "collections.db"))
    )
    return CollectionsDatabase.from_backend(1, backend)


@pytest.mark.unit
def test_start_reading_digest_run_preserves_active_token_across_concurrent_redelivery(tmp_path: Path) -> None:
    """Second concurrent delivery must not overwrite last_run_at and deadlock the schedule (#5194 C1)."""
    db = _make_collections_db(tmp_path)
    sched = db.create_reading_digest_schedule(
        id="sched-concurrent-1",
        tenant_id="default",
        name="Morning Digest",
        cron="0 8 * * *",
        timezone="UTC",
        enabled=True,
        require_online=False,
        filters={},
        template_id=None,
        template_name=None,
        format="markdown",
        retention_days=None,
    )
    # Scheduler queued state also preserves the canonical active token when workers start.
    sched_q = db.create_reading_digest_schedule(
        id="sched-queued-1",
        tenant_id="default",
        name="Queued Digest",
        cron="0 8 * * *",
        timezone="UTC",
        enabled=True,
        require_online=False,
        filters={},
        template_id=None,
        template_name=None,
        format="markdown",
        retention_days=None,
    )
    db.set_reading_digest_history(sched_q.id, last_run_at="2026-01-01T07:59:00+00:00", last_status="queued")
    tq = db.start_reading_digest_run(sched_q.id, "2026-01-01T08:00:00+00:00")
    assert tq == "2026-01-01T07:59:00+00:00"

    t1 = db.start_reading_digest_run(sched.id, "2026-01-01T08:00:00+00:00")
    assert t1 == "2026-01-01T08:00:00+00:00"

    # Concurrent second worker starts at T2 > T1: canonical active token remains T1.
    t2 = db.start_reading_digest_run(sched.id, "2026-01-01T08:00:05+00:00")
    assert t2 == t1

    # Worker A finishes using T1 -> schedule transitions cleanly to succeeded (not deadlocked in running).
    db.finish_reading_digest_run(sched.id, t1, "succeeded")
    updated = db.get_reading_digest_schedule(sched.id)
    assert updated.last_status == "succeeded"
    assert updated.last_run_at == t1


@pytest.mark.unit
def test_reserved_output_file_keeps_disk_file_on_ambiguous_registration(tmp_path: Path) -> None:
    """When post-insert reread fails with DatabaseError, reserved file must NOT be unlinked (#5194 I1)."""
    proposed = tmp_path / "digest.md"
    created_paths: list[Path] = []

    def _ambiguous_register(*, storage_path: str) -> Any:
        created_paths.append(tmp_path / storage_path)
        raise output_files.AmbiguousOutputRegistrationError("ambiguous")

    with pytest.raises(output_files.AmbiguousOutputRegistrationError):
        output_files.publish_output_text(proposed, "hello digest", _ambiguous_register, idempotent=True)

    assert len(created_paths) == 1
    assert created_paths[0].exists()
    assert created_paths[0].read_text(encoding="utf-8") == "hello digest"


@pytest.mark.unit
def test_digest_result_handles_malformed_metadata_and_database_error_in_finish(tmp_path: Path) -> None:
    """_digest_result tolerates corrupt/minimal metadata_json and catches DatabaseError (#5194 I2/I3)."""
    db = _make_collections_db(tmp_path)
    row = db.create_output_artifact(
        storage_path="digest.md",
        type_="reading_digest",
        title="Digest",
        format_="markdown",
        metadata_json="{not-json",
        job_id=77,
    )

    class _FailingFinishDB:
        def finish_reading_digest_run(self, *_args: Any, **_kwargs: Any) -> None:
            raise DatabaseError("transient pool drop")

    res = reading_digest_jobs._digest_result(
        _FailingFinishDB(),
        row,
        started_at="2026-01-01T08:00:00+00:00",
        schedule_id="sched-1",
    )
    assert res == {"status": "succeeded", "output_id": row.id, "item_count": 0}

    # Also verifies fallback to len(item_ids) when item_count is omitted.
    row2 = db.create_output_artifact(
        storage_path="digest2.md",
        type_="reading_digest",
        title="Digest 2",
        format_="markdown",
        metadata_json=json.dumps({"item_ids": [1, 2, 3]}),
        job_id=78,
    )
    res2 = reading_digest_jobs._digest_result(_FailingFinishDB(), row2, schedule_id="sched-1")
    assert res2["item_count"] == 3


@pytest.mark.unit
@pytest.mark.asyncio
async def test_concurrent_worker_error_after_commit_does_not_overwrite_schedule_to_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If Worker A commits output and Worker B raises, schedule must not be overwritten to error (#5194 C1)."""
    db = _make_collections_db(tmp_path)
    sched = db.create_reading_digest_schedule(
        id="sched-error-race-1",
        tenant_id="default",
        name="Daily",
        cron="0 9 * * *",
        timezone="UTC",
        enabled=True,
        require_online=False,
        filters={},
        template_id=None,
        template_name=None,
        format="markdown",
        retention_days=None,
    )
    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, _uid, **_kw: db))
    monkeypatch.setattr(reading_digest_jobs, "_outputs_dir_for_user", lambda _uid: tmp_path)
    monkeypatch.setattr(
        reading_digest_jobs,
        "_resolve_output_path_for_user",
        lambda _uid, fname: tmp_path / fname,
    )

    def _boom_publish(*_args: Any, **_kwargs: Any) -> Any:
        # Simulate Worker A committing the job output while Worker B fails.
        db.create_output_artifact(
            storage_path="winner.md",
            type_="reading_digest",
            title="Winner",
            format_="markdown",
            metadata_json=json.dumps({"schedule_id": sched.id, "item_count": 1}),
            job_id=9001,
            idempotency_key="reading_digest:job:9001",
        )
        raise DatabaseError("worker B transient failure")

    monkeypatch.setattr(reading_digest_jobs, "publish_output_text", _boom_publish)
    with pytest.raises(ReadingDigestJobError):
        await reading_digest_jobs.handle_reading_digest_job(
            {"id": 9001, "owner_user_id": "1", "payload": {"schedule_id": sched.id, "user_id": 1}}
        )

    after = db.get_reading_digest_schedule(sched.id)
    assert after.last_status == "succeeded"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ambiguous_insert_and_reread_keeps_file_and_running_status_for_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When create_output_artifact and find_reading_digest_output both fail, file and running status stay intact (#5194 I1/I2)."""
    db = _make_collections_db(tmp_path)
    sched = db.create_reading_digest_schedule(
        id="sched-ambig-1",
        tenant_id="default",
        name="Ambiguous",
        cron="0 9 * * *",
        timezone="UTC",
        enabled=True,
        require_online=False,
        filters={},
        template_id=None,
        template_name=None,
        format="markdown",
        retention_days=None,
    )
    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, _uid, **_kw: db))
    monkeypatch.setattr(reading_digest_jobs, "_outputs_dir_for_user", lambda _uid: tmp_path)
    monkeypatch.setattr(
        reading_digest_jobs,
        "_resolve_output_path_for_user",
        lambda _uid, fname: tmp_path / fname,
    )

    orig_find = db.find_reading_digest_output
    calls = 0

    def _find_after_start(job_id: int) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            return orig_find(job_id)
        raise DatabaseError("reread unavailable")

    def _fail_create(*_args: Any, **_kwargs: Any) -> Any:
        raise DatabaseError("commit response lost")

    monkeypatch.setattr(db, "find_reading_digest_output", _find_after_start)
    monkeypatch.setattr(db, "create_output_artifact", _fail_create)

    with pytest.raises(ReadingDigestJobError) as exc_info:
        await reading_digest_jobs.handle_reading_digest_job(
            {"id": 9002, "owner_user_id": "1", "payload": {"schedule_id": sched.id, "user_id": 1}}
        )
    assert exc_info.value.retryable is True
    assert str(exc_info.value) == "reading_digest_db_insert_ambiguous"
    # Reserved file must remain on disk and schedule must remain running (not flipped to error).
    md_files = list(tmp_path.glob("*.md"))
    assert len(md_files) == 1
    after = db.get_reading_digest_schedule(sched.id)
    assert after.last_status == "running"


@pytest.mark.unit
def test_publish_output_text_tolerates_losing_candidate_unlink_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Losing idempotent registration candidate ignores OSError during cleanup unlink (#5194 I1)."""
    proposed = tmp_path / "winner_candidate.md"
    winner_row = type("_Row", (), {"storage_path": "different_winner.md"})()
    orig_unlink = Path.unlink

    def _boom_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        if self.parent == tmp_path:
            raise OSError("eperm")
        orig_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _boom_unlink)
    row = output_files.publish_output_text(
        proposed,
        "body",
        lambda **_kw: winner_row,
        idempotent=True,
    )
    assert row is winner_row
