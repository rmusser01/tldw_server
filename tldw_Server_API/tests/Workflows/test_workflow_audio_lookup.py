"""Watchlist audio correlation must not depend on the size of Workflow history."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import find_matching_workflow_run

pytestmark = pytest.mark.integration


def test_scoped_audio_history_and_queued_misses(workflows_dual_backend_db, monkeypatch):
    _, db = workflows_dual_backend_db
    owner = {"tenant_id": "tenant", "user_id": "1"}
    key = "watchlist-audio-briefing:1:2:7:live"

    def find(request=None):
        return find_matching_workflow_run(db, **owner, job_id=2, run_id=7, audio_request_id=request)

    def create(name, **kwargs):
        db.create_run(run_id=name, **{"inputs": {}, **owner, **kwargs})

    create("historical", inputs={"watchlist_run_id": "7"})
    create("snapshot", definition_snapshot={"metadata": {"watchlist_run_id": 7, "audio_request_id": "legacy"}})
    create("live", idempotency_key=key, metadata={"watchlist_run_id": 7, "audio_request_id": "live"})
    create(
        "contradiction",
        idempotency_key=key.replace(":live", ":queued"),
        metadata={"watchlist_run_id": 7, "audio_request_id": "retired"},
    )
    create("oversize", inputs={"watchlist_run_id": 7, "audio_request_id": "x" * 10000})
    create("older", inputs={"watchlist_run_id": 7, "audio_request_id": "old"})
    for name, extra in (("foreign", {"tenant_id": "other"}), ("wrong-owner", {"user_id": "2"})):
        create(name, metadata={"watchlist_run_id": 7, "audio_request_id": "queued"}, **extra)
    create("unrelated", metadata={"source": "other", "watchlist_run_id": 7, "audio_request_id": "queued"})
    create("wrong-job", metadata={"watchlist_job_id": 99, "watchlist_run_id": 7, "audio_request_id": "queued"})
    create("changed", metadata={"watchlist_run_id": 8}, inputs={"watchlist_run_id": 7, "audio_request_id": "queued"})
    listing = Mock(wraps=db.list_runs)
    monkeypatch.setattr(db, "list_runs", listing)
    for _ in range(3):
        assert find("pending") is None
    listing.assert_not_called()
    assert find("queued") is None
    assert find("live").run_id == "live"
    assert find("x" * 128) is None
    assert find("legacy").run_id == "snapshot"
    assert find("old").run_id == "older"
    db.update_run_metadata("older", {"watchlist_run_id": 7, "audio_request_id": "updated"})
    assert find("old") is None
    assert find("updated").run_id == "older"
    assert find().run_id == "older"
    listing.assert_not_called()


def test_legacy_audio_lookup_after_upgrade_has_bounded_work(tmp_path):
    from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase

    path = str(tmp_path / "audio.db")
    db = WorkflowsDatabase(db_path=path)
    owner = {"tenant_id": "tenant", "user_id": "1"}
    db.create_run(run_id="first", **owner, inputs={"watchlist_run_id": 7})
    conn = db._conn
    with conn:
        conn.execute("DROP INDEX IF EXISTS idx_runs_audio_request_scoped")
        conn.execute("DROP INDEX IF EXISTS idx_runs_audio_history_scoped")
        conn.execute("UPDATE workflow_runs SET metadata_json = 'bad json'")
        conn.executemany(
            "INSERT INTO workflow_runs (run_id, tenant_id, user_id, status, inputs_json, created_at) "
            """VALUES (?, 'tenant', '1', 'queued', '{"watchlist_run_id":9}', '2099-01-01')""",
            [(str(i),) for i in range(1100)],
        )
    conn.close()
    db = WorkflowsDatabase(db_path=path)
    try:
        # Abort any accidental scan even if it stays entirely inside SQLite.
        db._conn.set_progress_handler(lambda: 1, 1500)
        for request in ("missing", None):
            found = find_matching_workflow_run(db, **owner, job_id=2, run_id=7, audio_request_id=request)
            assert (found.run_id if found else None) == (None if request else "first")
    finally:
        db._conn.close()


@pytest.mark.parametrize("request_id", [None, "queued"])
def test_audio_lookup_skips_other_sources_with_matching_ids(tmp_path, request_id):
    """Matching request and run IDs from unrelated sources must not force a history scan."""
    from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase

    db = WorkflowsDatabase(db_path=str(tmp_path / "sources.db"))
    owner = {"tenant_id": "tenant", "user_id": "1"}
    try:
        db.create_run(run_id="legacy", **owner, inputs={"watchlist_run_id": 7})
        with db._conn as conn:
            conn.executemany(
                "INSERT INTO workflow_runs (run_id, tenant_id, user_id, status, inputs_json, created_at) "
                "VALUES (?, 'tenant', '1', 'queued', ?, '2099-01-01')",
                [(str(i), '{"source":"other","watchlist_run_id":7,"audio_request_id":"queued"}') for i in range(1100)],
            )
        db._conn.set_progress_handler(lambda: 1, 1500)
        found = find_matching_workflow_run(db, **owner, job_id=2, run_id=7, audio_request_id=request_id)
        assert (found.run_id if found else None) == (None if request_id else "legacy")
    finally:
        db._conn.close()


def test_postgres_upgrade_indexes_prior_runs_and_queued_misses(pg_database_config):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.workflow_audio_lookup import audio_lookup
    from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    scope = {"tenant_id": "tenant", "user_id": "1", "job_id": 2, "run_id": 7}
    try:
        WorkflowsDatabase(backend=backend)
        with backend.transaction() as conn:
            conn.execute("DROP INDEX idx_runs_audio_history_scoped, idx_runs_audio_request_scoped")
            conn.execute("DROP FUNCTION public.workflow_audio_json(text)")
            conn.execute("""
                INSERT INTO workflow_runs (run_id, tenant_id, user_id, status, inputs_json, metadata_json, created_at)
                SELECT i::text, 'tenant', '1', 'queued',
                       json_build_object('watchlist_run_id', i, 'audio_request_id', 'old')::text,
                       'malformed', now()
                FROM generate_series(1, 1500) AS i
            """)
            conn.execute("""
                INSERT INTO workflow_runs (run_id, tenant_id, user_id, status, inputs_json, created_at)
                SELECT 'other-' || i, 'tenant', '1', 'queued',
                       json_build_object('watchlist_run_id', 7, 'source', 'other', 'audio_request_id', 'pending')::text,
                       now()
                FROM generate_series(1, 1500) AS i
            """)
        db = WorkflowsDatabase(backend=backend)
        backend.execute("ANALYZE workflow_runs")
        assert db.get_watchlist_audio_run(**scope, audio_request_id="old").run_id == "7"
        assert db.get_watchlist_audio_run(**scope, audio_request_id="pending") is None
        for request in ("pending", None):
            query, params = audio_lookup(postgres=True, **scope, audio_request_id=request)
            result = db._execute_backend("EXPLAIN (ANALYZE, FORMAT JSON) " + query, params)
            plan = result.rows[0]["QUERY PLAN"][0]["Plan"]
            # At most the single legacy hit for this run can require a request check.
            nodes = [plan]
            for node in nodes:
                nodes.extend(node.get("Plans", []))
            assert any(node.get("Index Name", "").startswith("idx_runs_audio_") for node in nodes), plan
            assert sum(node.get("Rows Removed by Filter", 0) for node in nodes) <= 1, plan
    finally:
        backend.get_pool().close_all()
