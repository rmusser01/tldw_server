"""Exercise study status through real Jobs and owner-selected ChaCha storage."""

import json
from contextlib import closing

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.StudySuggestions import snapshot_service
from tldw_Server_API.app.core.StudySuggestions.jobs import (
    STUDY_SUGGESTIONS_DOMAIN as DOMAIN,
)
from tldw_Server_API.app.core.StudySuggestions.jobs import (
    STUDY_SUGGESTIONS_REFRESH_JOB_TYPE as REFRESH,
)

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def stores(request, tmp_path, monkeypatch):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        jobs = JobManager(backend="postgres", db_url=request.getfixturevalue("pg_temp_db")["dsn"])
    else:
        monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
        jobs = JobManager(backend="sqlite", db_path=tmp_path / "jobs.db")
    db = CharactersRAGDB(str(tmp_path / "study.db"), client_id="1", backend=backend)
    try:
        assert db.backend_type.value == ("postgresql" if request.param == "postgres" else "sqlite")
        yield db, jobs
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


def enqueue(jobs, anchor_id, *, kind="quiz_attempt", owner="1", **kwargs):
    payload = {"anchor_type": kind, "anchor_id": anchor_id, **kwargs.pop("payload_fields", {})}
    return jobs.create_job(
        domain=DOMAIN, queue="default", job_type=REFRESH, owner_user_id=owner, payload=payload, **kwargs
    )


def status(db, jobs, anchor_id=101):
    return snapshot_service.get_anchor_status(
        note_db=db,
        job_manager=jobs,
        anchor_type="quiz_attempt",
        anchor_id=anchor_id,
        owner_user_id="1",
    )


def snapshot(db, state="active"):
    return db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        status=state,
        payload_json={"topics": ["test"]},
    )


def test_bounded_job_and_snapshot_materialization(stores, monkeypatch):
    db, jobs = stores
    active = snapshot(db)
    for _ in range(20):
        snapshot(db, "superseded")
    target = enqueue(jobs, 101, payload_fields={"snapshot_id": active})
    enqueue(jobs, 101, owner="2")
    enqueue(jobs, 101, kind="flashcard_review_session")
    marker = "%s" if jobs.backend == "postgres" else "?"
    with closing(jobs._connect()) as conn, closing(conn.cursor()) as cur:
        cur.executemany(
            f"INSERT INTO jobs (domain,queue,job_type,owner_user_id,status,payload) "  # nosec B608
            f"VALUES ({marker},'default',{marker},'1','queued',{marker})",
            (
                (DOMAIN, REFRESH, json.dumps({"anchor_type": "quiz_attempt", "anchor_id": i}))
                for i in range(1000, 11000)
            ),
        )
        conn.commit()
    # Existing jobs lacking the new key must be migrated. Measure steady state separately.
    assert status(db, jobs)["job_id"] == target["id"]
    # Native planners can seek the target within its queue/owner/status and
    # the newest active snapshot even when superseded revisions follow it.
    from tldw_Server_API.app.core.Jobs.study_anchors import anchor_key

    explain = "EXPLAIN" if jobs.backend == "postgres" else "EXPLAIN QUERY PLAN"
    with closing(jobs._connect()) as conn, closing(conn.cursor()) as cur:
        cur.execute("ANALYZE jobs")
        cur.execute(
            f"{explain} SELECT id, payload FROM jobs WHERE domain='study_suggestions' AND "  # nosec B608
            "job_type='study_suggestions_refresh' AND queue='default' AND owner_user_id='1' "
            f"AND study_anchor_key={marker} AND status='queued' ORDER BY created_at DESC,id DESC LIMIT 1",
            (anchor_key("quiz_attempt", 101),),
        )
        plan = " ".join(str(tuple(row)) for row in cur.fetchall())
        assert "idx_jobs_study_anchor" in plan, plan

    with db.transaction() as conn:
        owner = " AND client_id='1'" if jobs.backend == "postgres" else ""
        if jobs.backend == "postgres":
            # The fixture has only 21 snapshot rows. Check ordered-index eligibility.
            conn.execute("SET LOCAL enable_seqscan = off")
        plan = conn.execute(
            f"{explain} SELECT id, created_at FROM suggestion_snapshots WHERE anchor_type='quiz_attempt' "  # nosec B608
            f"AND anchor_id=101 AND status='active' AND deleted=FALSE{owner} ORDER BY id DESC LIMIT 1"
            if jobs.backend == "postgres"
            else "EXPLAIN QUERY PLAN SELECT id,created_at FROM suggestion_snapshots WHERE anchor_type='quiz_attempt' "
            "AND anchor_id=101 AND status='active' AND deleted=0 ORDER BY id DESC LIMIT 1"
        ).fetchall()
        assert "idx_suggestion_latest_active" in " ".join(str(dict(row)) for row in plan), plan

    observed_payloads = []
    original = jobs._maybe_decrypt_json

    def count_decodes(value, **kwargs):
        decoded = original(value, **kwargs)
        if isinstance(decoded, dict):
            observed_payloads.append(decoded)
        return decoded

    monkeypatch.setattr(jobs, "_maybe_decrypt_json", count_decodes)
    assert status(db, jobs)["job_id"] == target["id"]
    assert len(observed_payloads) <= 1
    assert all(row.get("anchor_id") == 101 for row in observed_payloads)
    assert status(db, jobs, 99999)["status"] == "none"
    monkeypatch.setattr(
        db.flashcard_store,
        "list_suggestion_snapshots_for_anchor",
        lambda *args: pytest.fail("loaded complete snapshot history"),
    )
    assert status(db, jobs)["job_id"] == target["id"]


def write_job(jobs, sql, params=()):
    with closing(jobs._connect()) as conn, closing(conn.cursor()) as cur:
        cur.execute(sql.replace("?", "%s") if jobs.backend == "postgres" else sql, params)
        conn.commit()


def raw_job(jobs, job_id):
    query = (
        "SELECT study_anchor_key, batch_group, idempotency_key, updated_at FROM jobs WHERE id=%s"
        if jobs.backend == "postgres"
        else "SELECT study_anchor_key, batch_group, idempotency_key, updated_at FROM jobs WHERE id=?"
    )
    with closing(jobs._connect()) as conn, closing(conn.cursor()) as cur:
        cur.execute(query, (job_id,))
        return tuple(cur.fetchone())


def test_pre_key_ledger_upgrade_and_rolling_writer_preserve_activity_and_group(stores):
    db, jobs = stores
    # Reopen the actual pre-key catalog while a failed legacy refresh and snapshot already exist.
    write_job(jobs, "DROP INDEX idx_jobs_study_unindexed")
    write_job(jobs, "DROP INDEX idx_jobs_study_anchor")
    if jobs.backend == "postgres":
        write_job(jobs, "DROP TRIGGER zzz_jobs_study_anchor_activity ON jobs")
        # The historical schema predates the derived-key trigger.
        write_job(
            jobs,
            """CREATE OR REPLACE FUNCTION set_jobs_updated_at() RETURNS TRIGGER AS $$
            BEGIN NEW.updated_at := NOW(); RETURN NEW; END; $$ LANGUAGE plpgsql""",
        )
    write_job(jobs, "ALTER TABLE jobs DROP COLUMN study_anchor_key")
    sql = (
        "INSERT INTO jobs (id,domain,queue,job_type,owner_user_id,status,payload,created_at,updated_at) "
        "VALUES (?,?,'default',?,'1',?,?,?,?)"
    )
    before = "2000-01-01 12:00:00"
    payload = json.dumps({"anchor_type": " QUIZ_ATTEMPT ", "anchor_id": "101"})
    write_job(jobs, sql, (101, DOMAIN, REFRESH, "failed", payload, before, before))
    ready = snapshot(db)
    reopened = JobManager(backend=jobs.backend, db_path=jobs.db_path, db_url=jobs.db_url)
    original = raw_job(reopened, 101)
    assert original[:3] == (None, None, None)
    assert status(db, reopened)["snapshot_id"] == ready
    classified = raw_job(reopened, 101)
    assert classified[0] and classified[1:] == original[1:]
    # An older producer inserts a processing row after installation.
    write_job(
        reopened,
        sql,
        (
            102,
            DOMAIN,
            REFRESH,
            "processing",
            json.dumps({"anchor_type": "quiz_attempt", "anchor_id": 101, "snapshot_id": ready}),
            before,
            before,
        ),
    )
    assert status(db, reopened)["job_id"] == 102
    assert raw_job(reopened, 102)[1:3] == (None, None)


def test_legacy_encryption_key_recovery_and_normal_payload_replacement(stores, monkeypatch):
    import base64
    import os

    from tldw_Server_API.app.core.Security.crypto import encrypt_json_blob_with_key

    db, jobs = stores
    key = base64.b64encode(os.urandom(32)).decode()
    envelope = encrypt_json_blob_with_key({"anchor_type": "quiz_attempt", "anchor_id": 101}, key)
    assert envelope
    for job_id, value in ((1001, envelope), (1002, {"_encrypted": envelope})):
        write_job(
            jobs,
            "INSERT INTO jobs(id,domain,queue,job_type,owner_user_id,status,payload) "
            "VALUES(?,?,'default',?,'1','queued',?)",
            (job_id, DOMAIN, REFRESH, json.dumps(value)),
        )
    monkeypatch.delenv("WORKFLOWS_ARTIFACT_ENC_KEY", raising=False)
    monkeypatch.delenv("JOBS_CRYPTO_SECONDARY_KEY", raising=False)
    assert status(db, jobs)["status"] == "none"
    unavailable = raw_job(jobs, 1001)[0]
    assert unavailable and raw_job(jobs, 1002)[0] == unavailable
    monkeypatch.setenv("JOBS_CRYPTO_SECONDARY_KEY", key)
    assert status(db, jobs)["job_id"] == 1002
    assert raw_job(jobs, 1001)[0] == raw_job(jobs, 1002)[0] != unavailable
    assert jobs.replace_job_payload(1002, payload={"anchor_type": "quiz_attempt", "anchor_id": 202})
    assert status(db, jobs)["job_id"] == 1001
    assert status(db, jobs, 202)["job_id"] == 1002


def test_encrypted_job_preserves_producer_group_and_anchor(stores, monkeypatch):
    import base64
    import os

    db, jobs = stores
    key = base64.b64encode(os.urandom(32)).decode()
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", key)
    monkeypatch.setenv("JOBS_CRYPTO_SECONDARY_KEY", key)
    monkeypatch.setenv("JOBS_ENCRYPT_STUDY_SUGGESTIONS", "1")
    new = enqueue(jobs, 303, batch_group="producer-owned")
    anchor, group, *_ = raw_job(jobs, new["id"])
    assert anchor.startswith("anchor:") and group == "producer-owned"
    query = "SELECT payload FROM jobs WHERE id=" + ("%s" if jobs.backend == "postgres" else "?")
    with closing(jobs._connect()) as conn, closing(conn.cursor()) as cur:
        cur.execute(query, (new["id"],))
        stored = cur.fetchone()[0]
    envelope = json.loads(stored) if isinstance(stored, str) else stored
    assert set(envelope) == {"_encrypted"}
    assert envelope["_encrypted"]["_enc"] == "aesgcm:v1"
    assert jobs.get_job(new["id"], owner_user_id="1")["payload"]["anchor_id"] == 303
    assert status(db, jobs, 303)["job_id"] == new["id"]


def test_status_filters_and_precedence_use_latest_active_identity(stores):
    db, jobs = stores
    first = snapshot(db)
    second = snapshot(db)
    snapshot(db, "superseded")
    assert second > first
    assert status(db, jobs)["snapshot_id"] == second
    enqueue(jobs, 101, owner="2")
    enqueue(jobs, 101, kind="flashcard_review_session")
    for domain, job_type, queue in (
        (DOMAIN, "other", "default"),
        ("other", REFRESH, "default"),
        (DOMAIN, REFRESH, "high"),
    ):
        jobs.create_job(
            domain=domain,
            job_type=job_type,
            queue=queue,
            owner_user_id="1",
            payload={"anchor_type": "quiz_attempt", "anchor_id": 101, "snapshot_id": second},
        )
    assert status(db, jobs)["snapshot_id"] == second
    processing = enqueue(jobs, 101, payload_fields={"snapshot_id": second})
    write_job(jobs, "UPDATE jobs SET status='processing' WHERE id=?", (processing["id"],))
    queued = enqueue(jobs, 101, payload_fields={"snapshot_id": second})
    failed = enqueue(jobs, 101, payload_fields={"snapshot_id": second})
    write_job(jobs, "UPDATE jobs SET status='failed' WHERE id=?", (failed["id"],))
    assert status(db, jobs)["job_id"] == processing["id"]
    write_job(jobs, "UPDATE jobs SET status='completed' WHERE id=?", (processing["id"],))
    assert status(db, jobs)["job_id"] == queued["id"]
    write_job(jobs, "UPDATE jobs SET status='completed' WHERE id=?", (queued["id"],))
    assert status(db, jobs)["job_id"] == failed["id"]


def test_mounted_postgres_status_repairs_only_authenticated_owner(
    pg_database_config, pg_temp_db, tmp_path, monkeypatch
):
    import psycopg
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from psycopg import sql

    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
    from tldw_Server_API.app.api.v1.endpoints import study_suggestions as api
    from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_rls_policies_pg

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(str(tmp_path / "status.db"), client_id="1", backend=backend)
    dsn = pg_temp_db["dsn"]
    jobs = JobManager(backend="postgres", db_url=dsn)
    first = enqueue(jobs, 101)
    other = enqueue(jobs, 101, owner="2")
    write_job(jobs, "UPDATE jobs SET study_anchor_key=NULL")
    role = "study_lookup_" + pg_temp_db["database"]
    monkeypatch.setenv("JOBS_PG_RLS_ROLE", role)
    monkeypatch.setenv("JOBS_PG_RLS_ENABLE", "1")
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(api.router)
    app.dependency_overrides[api.get_request_user] = lambda: User(id=1, username="student", roles=["user"])
    app.dependency_overrides[api.get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[api.get_job_manager] = lambda: jobs
    try:
        ensure_jobs_rls_policies_pg(dsn)
        with TestClient(app) as client:
            result = client.get("/study-suggestions/anchors/quiz_attempt/101/status")
            assert result.status_code == 200
            assert result.json()["job_id"] == first["id"]
        assert raw_job(jobs, first["id"])[0] is not None
        assert raw_job(jobs, other["id"])[0] is None
    finally:
        db.close_connection()
        backend.get_pool().close_all()
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(sql.SQL("DROP OWNED BY {}").format(sql.Identifier(role)))
            conn.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(role)))


def test_interrupted_compatibility_page_resumes_and_older_writer_can_arrive(stores, monkeypatch):
    from tldw_Server_API.app.core.Jobs import study_anchors

    db, jobs = stores
    marker = "%s" if jobs.backend == "postgres" else "?"
    sql = (
        f"INSERT INTO jobs (id, domain, queue, job_type, owner_user_id, status, payload) "  # nosec B608
        f"VALUES ({marker},'study_suggestions','default','study_suggestions_refresh','1','processing',{marker})"
    )
    payload = json.dumps({"anchor_type": "quiz_attempt", "anchor_id": 202})
    with closing(jobs._connect()) as conn, closing(conn.cursor()) as cursor:
        cursor.executemany(sql, [(i, payload) for i in range(1, 131)])
        conn.commit()

    original = study_anchors.legacy_page

    def interrupt_after_commit(cursor, **kwargs):
        if kwargs.get("after_id", 0):
            raise RuntimeError("interrupted compatibility pass")
        result = original(cursor, **kwargs)
        if kwargs.get("through_id") is not None:
            cursor.execute(sql, (131, json.dumps({"anchor_type": "quiz_attempt", "anchor_id": 101})))
        return result

    monkeypatch.setattr(study_anchors, "legacy_page", interrupt_after_commit)
    with pytest.raises(RuntimeError, match="interrupted compatibility pass"):
        status(db, jobs)
    assert raw_job(jobs, 128)[0]
    assert raw_job(jobs, 129)[0] is None and raw_job(jobs, 131)[0] is None

    def arrive_during_next_pass(cursor, **kwargs):
        result = original(cursor, **kwargs)
        if kwargs.get("through_id") is not None:
            cursor.execute(sql, (132, json.dumps({"anchor_type": "quiz_attempt", "anchor_id": 101})))
        return result

    monkeypatch.setattr(study_anchors, "legacy_page", arrive_during_next_pass)
    assert status(db, jobs)["job_id"] == 131
    assert raw_job(jobs, 132)[0] is None
    monkeypatch.setattr(study_anchors, "legacy_page", original)
    assert status(db, jobs)["job_id"] == 132


def test_old_installer_reopening_during_rollout_preserves_repaired_job_age(pg_temp_db):

    jobs = JobManager(backend="postgres", db_url=pg_temp_db["dsn"])
    # This is the table-independent activity hook the earlier installer reapplies on every open.
    write_job(
        jobs,
        """CREATE OR REPLACE FUNCTION set_jobs_updated_at() RETURNS TRIGGER AS $$
              BEGIN NEW.updated_at := NOW(); RETURN NEW; END; $$ LANGUAGE plpgsql""",
    )
    write_job(
        jobs,
        """INSERT INTO jobs(id,domain,queue,job_type,owner_user_id,status,payload,updated_at)
              VALUES(101,'study_suggestions','default','study_suggestions_refresh','1','processing',?,
                     '2000-01-01 12:00:00+00')""",
        (json.dumps({"anchor_type": "quiz_attempt", "anchor_id": 101}),),
    )
    before = raw_job(jobs, 101)
    pending, _ = jobs.study_anchor_status_jobs(owner="1", queue="default", anchor_type="quiz_attempt", anchor_id=101)
    assert pending["id"] == 101
    assert raw_job(jobs, 101)[3] == before[3]
