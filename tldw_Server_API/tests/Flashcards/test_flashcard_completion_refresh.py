"""Review completion replay through independent route and Jobs connections."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier, Event
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.api.v1.endpoints import flashcards as endpoint
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Utils.jobs_operation_contracts import IdempotentOperationUnavailableError
from tldw_Server_API.tests.Flashcards.test_flashcard_mutation_concurrency import _client, _session
from tldw_Server_API.tests.Flashcards.test_flashcard_mutation_concurrency import databases as databases
from tldw_Server_API.tests.Jobs.test_jobs_idempotency_receipts_sqlite import _operation_command

DOMAIN = "study_suggestions"
JOB_TYPE = "study_suggestions_refresh"
PATH = "/api/v1/flashcards/review-sessions/end"


@pytest.fixture
def completion(databases, request, tmp_path):
    left, right = databases
    if left.backend_type == BackendType.POSTGRESQL:
        from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_tables_pg

        dsn = str(request.getfixturevalue("pg_temp_db")["dsn"])
        ensure_jobs_tables_pg(dsn)
        managers = [JobManager(None, backend="postgres", db_url=dsn) for _ in range(2)]
    else:
        managers = [JobManager(tmp_path / "jobs.db") for _ in range(2)]
    session = _session(left.flashcard_store, left.flashcard_store.add_deck("Completion"))
    with _client(left) as first, _client(right) as second:
        for client in (first, second):
            client.app.dependency_overrides[endpoint.get_request_user] = lambda: SimpleNamespace(id=1)
        first.app.dependency_overrides[endpoint.get_job_manager] = lambda: managers[0]
        second.app.dependency_overrides[endpoint.get_job_manager] = lambda: managers[1]
        yield first, second, managers, session


def _finish(client, session):
    response = client.post(PATH, json={"review_session_id": session})
    assert response.status_code == 200, response.text
    return response.json()


def _rows(manager):
    return manager.list_jobs(domain=DOMAIN, job_type=JOB_TYPE, owner_user_id="1")


def test_upgrade_pins_original_queue_for_previously_completed_session(completion, databases):
    first, second, managers, session = completion
    db = databases[0]
    with db.transaction() as conn:
        conn.execute("ALTER TABLE flashcard_review_sessions DROP COLUMN suggestions_refresh_queue")
        conn.execute("ALTER TABLE flashcard_review_sessions DROP COLUMN legacy_refresh_observed")
    original = db.flashcard_store.mark_flashcard_review_session_completed(session)
    if db.backend_type == BackendType.POSTGRESQL:
        from uuid import uuid4

        from psycopg import sql

        from tldw_Server_API.app.core.DB_Management.chacha.migrations.flashcard_sessions import (
            postgres_review_session_scope_ready,
        )
        from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

        role = sql.Identifier("flashcard_reader_" + uuid4().hex)
        with db.backend.transaction() as conn:
            conn.execute(sql.SQL("CREATE ROLE {} NOLOGIN").format(role))
            conn.execute(sql.SQL("SET LOCAL ROLE {}").format(role))
            with pytest.raises(SchemaError, match="as the flashcard_review_sessions owner"):
                postgres_review_session_scope_ready(db.ctx, conn, repair=True)
            conn.execute("RESET ROLE")
            conn.execute(sql.SQL("DROP ROLE {}").format(role))
    db._initialize_schema()
    initial = _finish(first, session)
    db._initialize_schema()
    assert _finish(second, session) == initial
    assert db.flashcard_store.get_flashcard_review_session(session) == original
    (job,) = _rows(managers[0])
    assert job["queue"] == "default"


def test_racing_completion_preserves_timestamps_and_one_refresh(completion):
    first, second, managers, session = completion
    gate = Barrier(2)

    def race(client):
        gate.wait(timeout=10)
        return _finish(client, session)

    with ThreadPoolExecutor(max_workers=2) as executor:
        one, other = executor.map(race, (first, second))
    assert one == other == _finish(first, session)
    rows = _rows(managers[0])
    assert len(rows) == 1
    assert rows[0]["payload"]["anchor_id"] == session


def test_delayed_first_submission_observes_already_archived_retry(completion, monkeypatch):
    first, second, managers, session = completion
    real_create = managers[0].admit_idempotent_operation
    waiting, release = Event(), Event()

    def delayed(command):
        waiting.set()
        assert release.wait(timeout=10)
        return real_create(command)

    monkeypatch.setattr(managers[0], "admit_idempotent_operation", delayed)
    with ThreadPoolExecutor(max_workers=1) as executor:
        slow = executor.submit(_finish, first, session)
        try:
            assert waiting.wait(timeout=10)
            monkeypatch.setenv("JOBS_ALLOWED_QUEUES", "new-study-queue")
            monkeypatch.setenv("STUDY_SUGGESTIONS_JOBS_QUEUE", "new-study-queue")
            replay = _finish(second, session)
            (job,) = _rows(managers[1])
            assert job["queue"] == "default"
            _archive(managers[1], job["id"], monkeypatch)
        finally:
            release.set()
        assert slow.result() == replay
    assert _rows(managers[0]) == []


@pytest.mark.parametrize("committed", [False, True])
def test_unconfirmed_enqueue_recovers_without_extending_session(completion, monkeypatch, committed):
    first, second, managers, session = completion
    real_create = managers[0].admit_idempotent_operation

    def fail(command):
        if committed:
            real_create(command)
        if managers[0].backend == "postgres":
            from psycopg import OperationalError

            raise OperationalError("temporarily unavailable")
        raise sqlite3.OperationalError("temporarily unavailable")

    monkeypatch.setattr(managers[0], "admit_idempotent_operation", fail)
    initial = _finish(first, session)
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES", "new-study-queue")
    monkeypatch.setenv("STUDY_SUGGESTIONS_JOBS_QUEUE", "new-study-queue")
    assert len(_rows(managers[1])) == int(committed)
    assert initial == _finish(second, session) == _finish(second, session)
    (recovered,) = _rows(managers[1])
    assert recovered["queue"] == "default"


@pytest.mark.parametrize("archived", [False, True])
def test_completed_legacy_session_reuses_unkeyed_refresh(completion, databases, archived, monkeypatch):
    first, _, managers, session = completion
    databases[0].flashcard_store.mark_flashcard_review_session_completed(session)
    job = managers[0].create_job(
        domain=DOMAIN,
        queue="default",
        job_type=JOB_TYPE,
        owner_user_id="1",
        payload={"job_type": JOB_TYPE, "anchor_type": "flashcard_review_session", "anchor_id": session},
    )
    if archived:
        _archive(managers[0], job["id"], monkeypatch)
    _finish(first, session)
    assert [row["id"] for row in _rows(managers[0])] == ([] if archived else [job["id"]])


def _archive(manager, job_id, monkeypatch, *, archive_enabled=True):
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", str(int(archive_enabled)))
    monkeypatch.setenv("JOBS_ARCHIVE_COMPRESS", "1")
    monkeypatch.setenv("JOBS_ARCHIVE_COMPRESS_DROP_JSON", "1")
    manager.cancel_job(job_id)
    assert manager.prune_jobs(domain=DOMAIN, statuses=["cancelled"], older_than_days=0) == 1


def test_receipt_default_remains_scoped_to_queue(completion, monkeypatch):
    _, _, managers, _ = completion
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES", "workspace-clone,rerouted")
    command = _operation_command()
    other_queue = replace(command, job=replace(command.job, queue="rerouted"))
    first = managers[0].admit_idempotent_operation(command)
    second = managers[1].admit_idempotent_operation(other_queue)
    assert first.job["uuid"] != second.job["uuid"]


@pytest.mark.parametrize("archive_enabled", [False, True])
def test_queue_change_reuses_archived_keyed_job(completion, monkeypatch, archive_enabled):
    first, second, managers, session = completion
    initial = _finish(first, session)
    (job,) = _rows(managers[0])
    _archive(managers[0], job["id"], monkeypatch, archive_enabled=archive_enabled)
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES", "reconfigured")
    monkeypatch.setenv("STUDY_SUGGESTIONS_JOBS_QUEUE", "reconfigured")
    assert _finish(second, session) == initial
    assert _rows(managers[0]) == []


def test_purged_job_with_retained_receipt_fails_closed_across_queues(completion, monkeypatch):
    first, second, managers, session = completion
    submitted = []
    admit = managers[0].admit_idempotent_operation

    def remember(command):
        submitted.append(command)
        return admit(command)

    monkeypatch.setattr(managers[0], "admit_idempotent_operation", remember)
    initial = _finish(first, session)
    manager = managers[1]
    (job,) = _rows(manager)
    _archive(manager, job["id"], monkeypatch)
    assert manager.replay_idempotent_operation(submitted[0]).job["uuid"] == job["uuid"]

    # Normal pruning retains receipt targets. Model an operator physically removing the archive.
    with closing(manager._connect()) as conn, conn:
        stmt = (
            "DELETE FROM jobs_archive WHERE uuid = %s"
            if manager.backend == "postgres"
            else "DELETE FROM jobs_archive WHERE uuid = ?"
        )
        conn.execute(stmt, (job["uuid"],))
    assert manager.get_job_or_archived_by_uuid(job["uuid"]) is None
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES", "reconfigured")
    monkeypatch.setenv("STUDY_SUGGESTIONS_JOBS_QUEUE", "reconfigured")
    assert _finish(second, session) == initial
    assert _rows(manager) == []
    with pytest.raises(IdempotentOperationUnavailableError, match="does not resolve"):
        manager.replay_idempotent_operation(submitted[0])


def test_positive_legacy_observation_survives_later_pruning(completion, databases, monkeypatch):
    first, second, managers, session = completion
    databases[0].flashcard_store.mark_flashcard_review_session_completed(session)
    manager = managers[0]
    job = manager.create_job(
        domain=DOMAIN,
        queue="default",
        job_type=JOB_TYPE,
        owner_user_id="1",
        payload={"job_type": JOB_TYPE, "anchor_type": "flashcard_review_session", "anchor_id": session},
    )
    initial = _finish(first, session)
    _archive(manager, job["id"], monkeypatch, archive_enabled=False)
    assert manager.get_job_or_archived_by_uuid(job["uuid"]) is None
    assert _finish(second, session) == initial
    assert _rows(manager) == []


def test_purged_pre_receipt_job_with_no_snapshot_recovers_once(completion, databases, monkeypatch):
    first, second, managers, session = completion
    databases[0].flashcard_store.mark_flashcard_review_session_completed(session)
    manager = managers[0]
    job = manager.create_job(
        domain=DOMAIN,
        queue="default",
        job_type=JOB_TYPE,
        owner_user_id="1",
        payload={"job_type": JOB_TYPE, "anchor_type": "flashcard_review_session", "anchor_id": session},
    )
    _archive(manager, job["id"], monkeypatch, archive_enabled=False)
    assert manager.get_job_or_archived_by_uuid(job["uuid"]) is None
    assert _finish(first, session) == _finish(second, session)
    (recovered,) = _rows(manager)
    assert recovered["uuid"] != job["uuid"]


def test_only_same_owner_and_initial_session_refresh_match(completion, databases):
    first, _, managers, session = completion
    databases[0].flashcard_store.mark_flashcard_review_session_completed(session)
    original = {"job_type": JOB_TYPE, "anchor_type": "flashcard_review_session", "anchor_id": session}
    for owner, payload in (
        ("2", original),
        ("1", {**original, "snapshot_id": 42}),
        ("1", {**original, "anchor_type": "quiz_attempt"}),
    ):
        managers[0].create_job(domain=DOMAIN, queue="default", job_type=JOB_TYPE, owner_user_id=owner, payload=payload)
    _finish(first, session)
    assert len([job for job in _rows(managers[0]) if job["payload"] == original]) == 1
    assert len(managers[0].list_jobs(domain=DOMAIN, owner_user_id="2")) == 1


def test_existing_initial_snapshot_survives_job_history_cleanup(completion, databases):
    first, _, managers, session = completion
    store = databases[0].flashcard_store
    store.mark_flashcard_review_session_completed(session)
    snapshot = store.create_suggestion_snapshot(
        service="flashcards",
        activity_type="flashcard_review_session",
        anchor_type="flashcard_review_session",
        anchor_id=session,
        suggestion_type="study_suggestions",
        payload_json={"topics": []},
        status="superseded",
    )
    initial = _finish(first, session)
    with databases[0].transaction() as conn:
        conn.execute("DELETE FROM suggestion_snapshots WHERE id = ?", (snapshot,))
    assert _finish(first, session) == initial
    assert _rows(managers[0]) == []
