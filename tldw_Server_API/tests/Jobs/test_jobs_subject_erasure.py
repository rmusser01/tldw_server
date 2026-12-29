"""Data-subject erasure must remove the subject's personal rows from the Jobs database (ADR-374)."""

import json
from contextlib import nullcontext
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest

from tldw_Server_API.app.core.DB_Management import jobs_subject_erasure as erasure
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Ingestion_Media_Processing.staged_upload import (
    hold_staged_upload,
    upload_staging_directory,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import admin_data_subject_requests_service as service
from tldw_Server_API.app.services.media_ingest_jobs_worker import _should_cancel
from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import make_command, make_request, sql
from tldw_Server_API.tests.Jobs.workflow_test_support import WorkflowCase

pytestmark = pytest.mark.integration

MARKER = "private-literature-marker"
OWNER_COLUMN_TABLES = {"jobs", "jobs_archive", "job_events", "job_resource_heads", *erasure.OWNER_TABLES}
COVERED_BY_JOB = {"job_attachments", "job_dependencies"}
# Totals, settings, cursors and capabilities. None of them describes a person.
NOT_PERSONAL = {
    "job_counters", "job_queue_controls", "job_sla_policies", "job_workflow_schema", "notes_semantic_health_sweep",
    "slides_standalone_reconciliation", "slides_standalone_key_registry",
}
# Named ahead of PR 5993, which creates them.
NOT_CREATED_YET = {"workspace_vector_attempts", "workspace_vector_epochs"}
NOW = {"sqlite": "DATETIME('now')", "postgres": "NOW()"}


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def jobs(request, tmp_path, monkeypatch):
    monkeypatch.setenv("JOBS_COUNTERS_ENABLED", "true")
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "true")
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "true")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    if request.param == "postgres":
        return JobManager(backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    return JobManager()


def _create(jobs, owner, text="queued", **changes):
    values = {
        "domain": "media_ingest", "queue": "default", "job_type": "media_ingest_item", "owner_user_id": owner,
        "payload": {"url": f"https://example.test/{MARKER}-{owner}/{text}"}, **changes,
    }
    return jobs.create_job(**values)


def _start(jobs, owner, **changes):
    job = _create(jobs, owner, "running", queue="high", **changes)
    started = jobs.acquire_next_job(
        domain=job["domain"], queue="high", worker_id="worker", lease_seconds=300, owner_user_id=owner,
    )
    assert started["uuid"] == job["uuid"]
    return started


def _rows(jobs, table, where="1=1", params=()):
    return sql(jobs, f"SELECT * FROM {table} WHERE {where}", params, rows=True)


def _tables(jobs):
    if jobs.backend == "postgres":
        query = "SELECT tablename AS name FROM pg_tables WHERE schemaname=current_schema()"
    else:
        query = "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    return sorted(row["name"] for row in sql(jobs, query, rows=True))


def _snapshot(jobs, text):
    """Every row, in any table, that mentions the text."""
    return {
        table: sorted(found)
        for table in _tables(jobs)
        if (found := [repr(sorted(row.items())) for row in _rows(jobs, table) if text in repr(row)])
    }


def _fill(jobs, workflow, owner):
    """Put one row for this owner in every table that can hold their data, through public APIs where they exist."""
    archived = _create(jobs, owner, "archived", queue="low")
    sql(jobs, "UPDATE jobs SET status='completed', completed_at='2000-01-01', created_at='2000-01-01' WHERE id=?",
        (archived["id"],))
    # The archive trigger refreshes updated_at on SQLite, so pruning selects by completion time.
    assert jobs.prune_jobs(statuses=["completed"], older_than_days=1, domain="media_ingest", queue="low") == 1

    first, second = _create(jobs, owner), _create(jobs, owner, "dependent")
    jobs.add_job_dependency(second["uuid"], first["uuid"])
    jobs.add_job_attachment(first["id"], kind="log", content_text=f"{MARKER}-{owner}", job_uuid=first["uuid"])
    failed = _create(jobs, owner, "failed", domain="chatbooks", job_type="export")
    sql(
        jobs,
        "UPDATE jobs SET status='failed', error_message=?, last_error=?, progress_message=?, batch_group=?, "
        "idempotency_key=?, request_id=?, trace_id=? WHERE id=?",
        (*[f"{MARKER}-{owner}-{n}" for n in range(7)], failed["id"]),
    )
    command = make_command(owner_user_id=owner, payload={**make_command().payload, "owner_user_id": owner})
    jobs.admit_resource_job(command, request=make_request(command, key=f"key-{owner}"))
    sql(
        jobs,
        "INSERT INTO job_idempotency_receipts(domain,queue,job_type,owner_user_id,key_digest,request_fingerprint,"
        "operation_scope,job_uuid,job_id,created_at,expires_at) VALUES('d','q','t',?,?,?,?,?,1,?,?)",
        (owner, owner * 64, "b" * 64, f"{MARKER}-{owner}", str(uuid4()), "2026-01-01", "9999-01-01"),
    )
    jobs.record_media_upload_cancellation(owner_user_id=owner, batch_group=f"{MARKER}-{owner}")
    root = str(uuid4())
    with workflow.connection() as conn:
        workflow.insert_root(conn, owner_user_id=owner, job_uuid=root, idempotency_key=f"{MARKER}-{owner}")
        workflow.insert(
            conn, "job_workflow_effect_receipts",
            workflow.receipt_values(owner_user_id=owner, job_uuid=root, facts=json.dumps({"note": f"{MARKER}-{owner}"})),
        )
        conn.commit()


def test_every_jobs_table_has_a_decision(jobs):
    """A new table in the Jobs database must be erased or named here before it ships."""
    WorkflowCase.from_manager(jobs).install()
    assert set(_tables(jobs)) == (OWNER_COLUMN_TABLES | COVERED_BY_JOB | NOT_PERSONAL) - NOT_CREATED_YET


def test_erasure_clears_the_subject_from_every_table_and_nobody_else(jobs):
    workflow = WorkflowCase.from_manager(jobs)
    workflow.install()
    running = {}
    for owner in ("7", "8"):
        _fill(jobs, workflow, owner)
        running[owner] = _start(jobs, owner)
    for table in OWNER_COLUMN_TABLES - NOT_CREATED_YET:
        assert _rows(jobs, table, "owner_user_id='7'"), f"{table} is not exercised"
    # "'8'" matches the owner column, the marker matches text; ids alone are not subject data.
    untouched = {text: _snapshot(jobs, text) for text in (f"{MARKER}-8", "'owner_user_id', '8'")}
    expected = erasure.count_subject_jobs(jobs, "7")

    assert erasure.erase_subject_jobs(jobs, "7") == expected

    assert _snapshot(jobs, f"{MARKER}-7") == {}
    left = {table: rows for table in OWNER_COLUMN_TABLES - NOT_CREATED_YET
            if (rows := _rows(jobs, table, "owner_user_id='7'"))}
    assert set(left) == {"jobs"}
    assert [row["uuid"] for row in left["jobs"]] == [running["7"]["uuid"]]
    assert len(_rows(jobs, "job_attachments")) == len(_rows(jobs, "job_dependencies")) == 1
    assert {text: _snapshot(jobs, text) for text in untouched} == untouched
    assert erasure.count_subject_jobs(jobs, "7") == 0


def test_running_job_keeps_an_empty_cancelled_row_its_worker_can_see(jobs):
    job = _start(jobs, "7", idempotency_key=f"{MARKER}-7")
    assert jobs.update_job_progress(job["id"], progress_percent=5, progress_message=MARKER, lease_id=job["lease_id"])

    assert erasure.erase_subject_jobs(jobs, "7") == 1

    (row,) = _rows(jobs, "jobs")
    kept = {name for name, value in row.items() if value is not None}
    assert kept <= erasure.KEPT_COLUMNS | {"payload"}
    assert jobs.get_job(job["id"])["payload"] == {}
    assert (row["status"], row["cancellation_reason"]) == ("cancelled", erasure.ERASED_REASON)
    assert _should_cancel(jobs, job["id"])
    lease = {"worker_id": "worker", "lease_id": job["lease_id"]}
    assert not jobs.renew_job_lease(job["id"], seconds=60, **lease, enforce=True)
    assert not jobs.update_job_progress(job["id"], progress_message=MARKER, lease_id=job["lease_id"])
    jobs.complete_job(job["id"], result={"title": MARKER}, expected_uuid=job["uuid"], enforce=True, **lease)
    assert _snapshot(jobs, MARKER) == {}


def test_repeated_erasure_drops_empty_rows_only_after_a_day(jobs):
    _start(jobs, "7")
    assert erasure.erase_subject_jobs(jobs, "7") == 1
    assert erasure.erase_subject_jobs(jobs, "7") == 0
    assert len(_rows(jobs, "jobs")) == 1
    sql(jobs, "UPDATE jobs SET cancelled_at='2000-01-01 00:00:00'")
    assert erasure.erase_subject_jobs(jobs, "7") == 0
    assert _rows(jobs, "jobs") == []


def test_repeated_erasure_blanks_what_a_worker_wrote_late(jobs):
    job = _start(jobs, "7")
    erasure.erase_subject_jobs(jobs, "7")
    jobs.update_job_progress(job["id"], progress_message=MARKER)
    jobs.add_job_attachment(job["id"], kind="log", content_text=MARKER, job_uuid=job["uuid"])
    erasure.erase_subject_jobs(jobs, "7")
    assert _snapshot(jobs, MARKER) == {}


def test_jobs_whose_work_waits_elsewhere_keep_an_empty_row(jobs):
    """Redis workers and the upload reconciler need proof that the job was cancelled."""
    for owner in ("7", "8"):
        _create(jobs, owner, domain="embeddings", job_type="embeddings_pipeline", idempotency_key=f"{MARKER}-{owner}")
        for number, status in enumerate(("failed", "completed")):
            job = _create(jobs, owner, domain="ingestion_sources", job_type="sync",
                          idempotency_key=f"archive-upload:{owner}:{number}")
            sql(jobs, "UPDATE jobs SET status=?, completed_at='2000-01-01' WHERE id=?", (status, job["id"]))
    untouched = _snapshot(jobs, f"{MARKER}-8")
    for expected in (3, 0):
        assert erasure.erase_subject_jobs(jobs, "7") == expected
        rows = _rows(jobs, "jobs", "owner_user_id='7'")
        assert sorted((row["domain"], row["status"], row["idempotency_key"]) for row in rows) == [
            ("embeddings", "cancelled", None), ("ingestion_sources", "cancelled", "archive-upload:7:0"),
        ]
    assert _snapshot(jobs, f"{MARKER}-7") == {}
    assert _snapshot(jobs, f"{MARKER}-8") == untouched


def test_emptied_rows_do_not_stop_pruning(jobs):
    """Pruning reads the payload of an archived optimization job and expects an object."""
    _start(jobs, "7", domain="prompt_studio", job_type="optimization")
    erasure.erase_subject_jobs(jobs, "7")
    sql(jobs, "UPDATE jobs SET created_at='2000-01-01', cancelled_at='2000-01-01', completed_at='2000-01-01'")
    assert jobs.prune_jobs(statuses=["cancelled"], older_than_days=1, domain="prompt_studio") == 1


def test_counting_does_not_wait_for_a_writer(tmp_path):
    jobs = JobManager(tmp_path / "busy.db")
    _create(jobs, "7")
    writer = jobs._connect()
    try:
        writer.execute("BEGIN IMMEDIATE")
        assert erasure.count_subject_jobs(jobs, "7") == 1
    finally:
        writer.close()


def test_job_the_user_just_cancelled_still_signals_its_worker(jobs):
    job = _start(jobs, "7")
    assert jobs.cancel_job(job["id"], reason=MARKER)
    assert erasure.erase_subject_jobs(jobs, "7") == 1
    assert _should_cancel(jobs, job["id"])
    assert _snapshot(jobs, MARKER) == {}


def test_counters_drop_only_the_erased_jobs(jobs):
    for owner in ("7", "7", "8"):
        _create(jobs, owner)
    _start(jobs, "7")
    erasure.erase_subject_jobs(jobs, "7")
    counts = {row["queue"]: (row["ready_count"], row["processing_count"]) for row in _rows(jobs, "job_counters")}
    assert counts == {"default": (1, 0), "high": (0, 0)}


def test_failure_rolls_everything_back_and_a_retry_finishes(jobs):
    workflow = WorkflowCase.from_manager(jobs)
    workflow.install()
    _fill(jobs, workflow, "7")
    before = {table: _rows(jobs, table) for table in _tables(jobs)}
    if jobs.backend == "postgres":
        sql(jobs, "CREATE FUNCTION refuse() RETURNS trigger LANGUAGE plpgsql AS "
                  "$$ BEGIN RAISE EXCEPTION 'interrupted'; END $$")
        sql(jobs, "CREATE TRIGGER refuse BEFORE DELETE ON jobs_archive FOR EACH ROW EXECUTE FUNCTION refuse()")
    else:
        sql(jobs, "CREATE TRIGGER refuse BEFORE DELETE ON jobs_archive BEGIN SELECT RAISE(ABORT, 'interrupted'); END")

    with pytest.raises(Exception, match="interrupted"):
        erasure.erase_subject_jobs(jobs, "7")

    assert {table: _rows(jobs, table) for table in _tables(jobs)} == before
    sql(jobs, "DROP TRIGGER refuse" + (" ON jobs_archive" if jobs.backend == "postgres" else ""))
    erasure.erase_subject_jobs(jobs, "7")
    assert _snapshot(jobs, f"{MARKER}-7") == {}


def test_resource_work_can_start_again_after_erasure(jobs):
    jobs.admit_resource_job(make_command(), request=make_request())
    started = jobs.acquire_next_job(domain="claims", queue="default", worker_id="worker", lease_seconds=300)
    assert erasure.erase_subject_jobs(jobs, "1") == 1
    again = jobs.admit_resource_job(make_command(), request=make_request())
    assert again.kind == "created" and again.job["uuid"] != started["uuid"]


def test_events_and_attachments_without_an_owner_follow_the_job(jobs):
    mine, other = _create(jobs, "7"), _create(jobs, "8")
    for job in (mine, other):
        jobs.add_job_attachment(job["id"], kind="log", content_text=f"{MARKER}-{job['owner_user_id']}")
        sql(jobs, "INSERT INTO job_events(job_id,event_type,request_id) VALUES(?,'legacy',?)",
            (job["id"], f"{MARKER}-{job['owner_user_id']}"))
    sql(jobs, "UPDATE job_attachments SET job_uuid=NULL")
    # An old archived job of the subject had the number that the other account's job has now.
    sql(jobs, "INSERT INTO jobs_archive(id,uuid,domain,queue,job_type,owner_user_id,status) "
              "VALUES(?,?,'d','q','t','7','completed')", (other["id"], str(uuid4())))
    erasure.erase_subject_jobs(jobs, "7")
    assert _snapshot(jobs, f"{MARKER}-7") == {}
    assert set(_snapshot(jobs, f"{MARKER}-8")) == {"jobs", "job_attachments", "job_events"}


def test_single_account_also_owns_jobs_recorded_without_an_owner(jobs):
    _create(jobs, None)
    _create(jobs, None, domain="admin_webhooks")
    # Pruning removed this event's job earlier.
    sql(jobs, "INSERT INTO job_events(job_id,domain,event_type,request_id) VALUES(999,'media','legacy',?)", (MARKER,))
    assert erasure.erase_subject_jobs(jobs, "7") == 0
    assert erasure.count_subject_jobs(jobs, "7", include_unowned=True) == 1
    assert erasure.erase_subject_jobs(jobs, "7", include_unowned=True) == 1
    assert [row["domain"] for row in _rows(jobs, "jobs")] == ["admin_webhooks"]
    assert not _rows(jobs, "job_events", "request_id=?", (MARKER,))
    assert _rows(jobs, "job_events", "domain='admin_webhooks'")


def test_empty_slides_row_still_answers_its_worker(jobs):
    """The slides worker stops its loop when the lookup by key finds nothing."""
    uuid = str(uuid4())
    sql(jobs, "INSERT INTO jobs(uuid,domain,queue,job_type,owner_user_id,idempotency_key,payload,status,acquired_at) "
              "VALUES(?,'slides','default','presentation.generate','7','opaque-digest',?,'processing',"
              f"{NOW[jobs.backend]})", (uuid, json.dumps({"title": MARKER})))
    erasure.erase_subject_jobs(jobs, "7")
    found = jobs.resolve_slides_generation_job(job_uuid=uuid, owner_user_id="7", idempotency_key="opaque-digest")
    assert (found["status"], found["payload"]) == ("cancelled", {})


@pytest.mark.parametrize("reading", [False, True])
def test_staged_upload_goes_with_its_job(jobs, tmp_path, monkeypatch, reading):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    uuid = UUID(str(uuid4()))
    folder = upload_staging_directory(uuid)
    folder.mkdir()
    source = folder / "paper.pdf"
    source.write_text(MARKER)
    payload = {"source": str(source), "source_kind": "file", "temp_dir": str(folder), "cleanup_temp_dir": True}
    job = _create(jobs, "7", payload=payload)
    sql(jobs, "UPDATE jobs SET uuid=? WHERE id=?", (str(uuid), job["id"]))
    # A worker that is still reading the file removes it when it stops.
    with hold_staged_upload({**job, "uuid": str(uuid)}, payload) if reading else nullcontext():
        erasure.erase_subject_jobs(jobs, "7")
        assert folder.exists() == reading


def test_working_files_of_jobs_go_with_them(jobs, tmp_path, monkeypatch):
    """Without their jobs nothing else would ever remove these files."""
    files = {}
    for owner in ("7", "8"):
        job = _create(jobs, owner, domain="audiobooks", job_type="audiobook")
        base = DatabasePaths.get_user_base_directory(owner)
        files[owner] = [
            DatabasePaths.get_user_reading_imports_dir(owner) / f"reading_job_{uuid4().hex}",
            DatabasePaths.get_user_vector_store_dir(owner) / "embeddings_jobs" / str(uuid4()) / "chunks.json",
            DatabasePaths.get_user_temp_outputs_dir(owner) / f".audiobook-{job['uuid']}" / "chapter.wav",
            base / DatabasePaths.VECTOR_STORE_SUBDIR / "keep",
            DatabasePaths.get_user_temp_outputs_dir(owner) / "keep",
        ]
        for file in files[owner]:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(MARKER)
    erasure.erase_subject_jobs(jobs, "7")
    assert [file.exists() for file in files["7"]] == [False, False, False, True, True]
    assert all(file.exists() for file in files["8"])


@pytest.mark.pg_jobs
def test_erasure_works_under_row_security_and_refuses_without_scope(jobs_pg_dsn, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_rls_policies_pg
    from tldw_Server_API.tests.Jobs.test_jobs_rls_postgres import _dsn_or_skip

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    admin_dsn, restricted_dsn = _dsn_or_skip(monkeypatch)
    ensure_jobs_rls_policies_pg(admin_dsn)
    # Set up and inspect as the superuser. The restricted manager signs in as the limited role itself.
    monkeypatch.delenv("JOBS_PG_RLS_ROLE")
    admin = JobManager(backend="postgres", db_url=admin_dsn)
    for owner in ("7", "8"):
        _create(admin, owner)
        admin.record_media_upload_cancellation(owner_user_id=owner, batch_group=f"{MARKER}-{owner}")
    restricted = JobManager(backend="postgres", db_url=restricted_dsn)

    with monkeypatch.context() as broken:
        broken.setattr(restricted, "_pg_cursor", _cursor_without_scope)
        with pytest.raises(RuntimeError, match="scope"):
            erasure.erase_subject_jobs(restricted, "7")

    assert erasure.erase_subject_jobs(restricted, "7") == 1
    assert _snapshot(admin, f"{MARKER}-7") == {}
    assert set(_snapshot(admin, f"{MARKER}-8")) == {"jobs", "media_ingest_upload_cancellations"}


def _cursor_without_scope(conn):
    from psycopg.rows import dict_row

    return conn.cursor(row_factory=dict_row)


# --- The request service -------------------------------------------------------------------------


@pytest.fixture
def request_service(tmp_path, monkeypatch):
    """The real service and Jobs database. Every other store is a recorder."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    calls = []

    def recorder(name):
        async def erase(user_id, **_):
            calls.append(name)
            return 0

        return erase

    for name in list(service._ERASURE_HANDLERS):
        if name != "background_jobs":
            monkeypatch.setitem(service._ERASURE_HANDLERS, name, recorder(name))
    repo = MagicMock()
    repo.erasure_guard.return_value = nullcontext()
    repo.update_request_status = AsyncMock(return_value={})

    async def execute(categories):
        return await service.execute_dsr_erasure(
            request_id=1, user_id=7, selected_categories=categories, dsr_repo=repo,
        )

    return execute, calls, repo


@pytest.mark.asyncio
async def test_full_request_leaves_no_subject_text_in_jobs(request_service):
    execute, calls, _ = request_service
    jobs = JobManager()
    for owner in ("7", "8"):
        _create(jobs, owner)

    result = await execute([entry["key"] for entry in service._CATEGORY_DEFS])

    assert result["status"] == "completed"
    assert result["categories"]["background_jobs"] == {"deleted_count": 1, "status": "ok"}
    assert _snapshot(jobs, f"{MARKER}-7") == {}
    assert set(_snapshot(jobs, f"{MARKER}-8")) == {"jobs"}


@pytest.mark.parametrize("category", ["media_records", "chat_messages", "notes", "embeddings"])
def test_erasing_content_selects_jobs_first(category):
    selected = service._normalize_requested_categories(request_type="erasure", categories=["audit_events", category])
    assert selected[0] == "background_jobs"
    assert selected.count("background_jobs") == 1
    assert not service.lacks_job_erasure(selected)
    assert service.lacks_job_erasure([category])


def test_jobs_are_not_added_where_no_content_is_erased():
    normalize = service._normalize_requested_categories
    assert normalize(request_type="erasure", categories=["audit_events"]) == ["audit_events"]
    assert normalize(request_type="access", categories=["notes"]) == ["notes"]
    assert not service.lacks_job_erasure(["audit_events"])


@pytest.mark.asyncio
async def test_content_is_kept_when_jobs_cannot_be_erased(request_service, monkeypatch):
    execute, calls, _ = request_service
    monkeypatch.setattr(erasure, "erase_subject_jobs", MagicMock(side_effect=RuntimeError("locked")))
    result = await execute(["background_jobs", "notes"])
    assert result["status"] == "failed"
    assert set(result["errors"]) == {"background_jobs"}
    assert calls == []


@pytest.mark.asyncio
async def test_resumed_request_repeats_jobs_and_content_but_keeps_first_counts(request_service):
    execute, calls, repo = request_service
    _create(JobManager(), "7")
    repo.update_request_status = AsyncMock(return_value={"background_jobs": 5, "notes": 3, "audit_events": 2})
    result = await execute(["background_jobs", "notes", "audit_events", "media_records"])
    assert calls == ["notes", "media_records"]
    assert _rows(JobManager(), "jobs") == []
    assert {key: value["deleted_count"] for key, value in result["categories"].items()} == {
        "background_jobs": 5, "notes": 3, "audit_events": 2, "media_records": 0,
    }


@pytest.mark.asyncio
async def test_preview_counts_background_jobs(request_service):
    _create(JobManager(), "7")
    summary = await service._build_summary_for_user(user_id=7, selected_categories=["background_jobs"])
    assert summary == [{"key": "background_jobs", "label": "Background jobs", "count": 1}]
