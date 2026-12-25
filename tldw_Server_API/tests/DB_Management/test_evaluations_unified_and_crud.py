import os

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase


def test_evaluations_unified_sqlite_migration_and_crud(tmp_path):
    """
    Ensure unified evaluations table exists after SQLite migrations and basic
    CRUD works. This covers environments without Postgres.
    """
    db_file = tmp_path / "evals.db"
    db = EvaluationsDatabase(str(db_file))  # SQLite path

    # unified table present
    assert db._use_unified_table() is True

    # Basic CRUD
    eid = db.create_evaluation(
        name="t1",
        eval_type="geval",
        eval_spec={"k": 1},
        description="d",
        dataset_id=None,
        created_by="tester",
        metadata={"x": "y"},
    )
    obj = db.get_evaluation(eid)
    assert obj is not None
    assert obj["name"] == "t1"


@pytest.mark.skipif(
    os.getenv("TLDW_CONTENT_DB_BACKEND", "").strip().lower() not in {"postgres", "postgresql"},
    reason="PostgreSQL content backend not configured in this environment",
)
def test_evaluations_unified_postgres_presence():
    """
    Smoke test: when running against Postgres content backend, an EvaluationsDatabase
    should initialize without error and report unified table presence. Requires
    a configured Postgres instance and psycopg.
    """
    # The DB path is unused for Postgres-backed EvaluationsDatabase, but we pass a dummy path.
    db = EvaluationsDatabase(db_path="unused", backend=None)  # backend is auto-resolved in module
    assert db.backend_type in (BackendType.SQLITE, BackendType.POSTGRESQL)
    if db.backend_type == BackendType.POSTGRESQL:
        assert db._use_unified_table() is True


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def catalog_db(request, tmp_path):
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    try:
        yield EvaluationsDatabase(str(tmp_path / "tied_catalogs.db"), backend=backend)
    finally:
        if backend is not None:
            backend.get_pool().close_all()


def test_catalog_pages_keep_tied_rows_and_resolve_definition_cursor_in_scope(catalog_db):
    db = catalog_db
    definitions = [
        db.create_evaluation(
            name=f"Definition {index}",
            eval_type="geval",
            eval_spec={},
            created_by="owner",
            eval_id=f"eval_{index:02d}",
        )
        for index in range(21)
    ]
    foreign = db.create_evaluation(
        name="Other owner", eval_type="geval", eval_spec={}, created_by="other", eval_id="eval_zz_foreign"
    )
    other_type = db.create_evaluation(
        name="Other type", eval_type="rag", eval_spec={}, created_by="owner", eval_id="eval_zz_other_type"
    )
    datasets = [db.create_dataset(name=f"Dataset {index}", samples=[], created_by="owner") for index in range(51)]
    foreign_dataset = db.create_dataset(name="Other owner's dataset", samples=[], created_by="other")
    # SQLite CURRENT_TIMESTAMP has second precision. Pin the fixture so this
    # boundary is deterministic even if setup spans a wall-clock second.
    with db.get_connection() as conn:
        conn.execute("UPDATE evaluations SET created_at = ?", ("2026-02-01 10:00:00",))
        conn.execute("UPDATE datasets SET created_at = ?", ("2026-02-01 10:00:00",))
        conn.execute("UPDATE datasets SET created_at = ? WHERE id = ?", ("2026-02-02 10:00:00", foreign_dataset))
        conn.commit()

    first, more = db.list_evaluations(limit=20, eval_type="geval", created_by="owner")
    assert more and len(first) == 20
    later, more = db.list_evaluations(limit=20, after=first[-1]["id"], eval_type="geval", created_by="owner")
    assert not more
    assert [row["id"] for row in first + later] == sorted(definitions, reverse=True)
    for unavailable_cursor in (foreign, other_type, "missing"):
        assert db.list_evaluations(after=unavailable_cursor, eval_type="geval", created_by="owner") == ([], False)

    first, more = db.list_datasets(limit=50, offset=0, created_by="owner")
    assert more and len(first) == 50
    later, more = db.list_datasets(limit=50, offset=50, created_by="owner")
    assert not more
    assert [row["id"] for row in first + later] == sorted(datasets, reverse=True)
    assert db.list_datasets(limit=50, after=first[-1]["id"], created_by="owner") == (later, False)
    assert db.count_datasets(after=first[-1]["id"], created_by="owner") == 1
    assert db.list_datasets(after=foreign_dataset, created_by="owner") == ([], False)
    assert db.count_datasets(after=foreign_dataset, created_by="owner") == 0


@pytest.fixture
def listing_pages(catalog_db, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as api
    from tldw_Server_API.app.core.AuthNZ.permissions import EVALS_READ
    from tldw_Server_API.app.core.Evaluations import eval_runner
    from tldw_Server_API.app.core.Evaluations import unified_evaluation_service as services

    db = catalog_db

    def definition(suffix, *, owner="1", kind="geval"):
        return db.create_evaluation(
            name=suffix, eval_type=kind, eval_spec={}, created_by=owner, eval_id=f"eval_{suffix}"
        )

    for suffix in ("2", "4", "1", "3", "9", "0"):
        definition(suffix, owner="user_1" if suffix == "3" else "1")
        db.create_run("eval_2", run_id=f"run_{suffix}")
    definition("foreign", owner="2")
    definition("other_type", kind="rag")
    definition("deleted")
    db.create_run("eval_foreign", run_id="run_foreign")
    db.create_run("eval_3", run_id="run_other_eval")
    db.create_run("eval_2", run_id="run_other_status")
    db.update_run_status("run_other_status", "failed")
    db.create_run("eval_deleted", run_id="run_deleted_parent")
    db.delete_evaluation("eval_deleted")
    # ID order deliberately differs from time order on both sides of the tie.
    with db.get_connection() as conn:
        conn.execute("UPDATE evaluations SET created_at = ?", ("2026-02-02 12:00:00",))
        conn.execute("UPDATE evaluation_runs SET created_at = ?", ("2026-02-02 12:00:00",))
        for suffix, stamp in (("9", "2026-02-01 12:00:00"), ("0", "2026-02-03 12:00:00")):
            conn.execute("UPDATE evaluations SET created_at = ? WHERE id = ?", (stamp, f"eval_{suffix}"))
            conn.execute("UPDATE evaluation_runs SET created_at = ? WHERE id = ?", (stamp, f"run_{suffix}"))
        conn.commit()

    monkeypatch.setattr(services, "_create_evals_db", lambda **kwargs: db)
    monkeypatch.setattr(eval_runner, "_create_evals_db", lambda **kwargs: db)
    service = services.UnifiedEvaluationService(enable_webhooks=False)
    monkeypatch.setattr(services, "get_unified_evaluation_service_for_user", lambda _user: service)
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1")
    user = api.User(id=1, username="reader", is_active=True, permissions=[EVALS_READ])
    app.dependency_overrides[api.get_eval_request_user] = lambda: user
    app.dependency_overrides[api.verify_api_key] = lambda: "1"
    app.dependency_overrides[api.get_auth_principal] = lambda: None
    with TestClient(app) as client:
        yield client, db


@pytest.mark.parametrize(
    ("resource", "params", "prefix"),
    [
        ("/", {"eval_type": "geval"}, "eval"),
        ("/", {"eval_type": "geval", "order": "asc"}, "eval"),
        ("/eval_2/runs", {"status": "pending"}, "run"),
    ],
)
def test_listing_pages_walk_public_ids(listing_pages, resource, params, prefix):
    client, _ = listing_pages
    ids = [f"{prefix}_{suffix}" for suffix in ("0", "4", "3", "2", "1", "9")]
    if params.get("order") == "asc":
        ids.reverse()
    after = None
    for offset in (0, 2, 4, 6):
        query = {"limit": 2, **params}
        if after:
            query["after"] = after
        response = client.get(f"/api/v1/evaluations{resource}", params=query)
        assert response.status_code == 200, response.text
        page = response.json()
        expected = ids[offset:offset + 2]
        assert [row["id"] for row in page["data"]] == expected
        assert page["first_id"] == (expected[0] if expected else None)
        assert page["last_id"] == (expected[-1] if expected else None)
        more = offset + 2 < len(ids)
        next_id = expected[-1] if more else None
        assert page["cursor"] == after and page["next_cursor"] == next_id and page["has_more"] is more
        assert page["pagination"] == {
            "mode": "cursor", "limit": 2, "cursor": after, "next_cursor": next_id, "has_more": more,
        }
        after = page["last_id"]


def test_listing_pages_unavailable_anchors(listing_pages):
    client, db = listing_pages
    db.delete_evaluation("eval_3")
    db.update_run_status("run_3", "completed")
    with db.get_connection() as conn:
        conn.execute("DELETE FROM evaluation_runs WHERE id = ?", ("run_1",))
        conn.commit()
    for path, filters, cursors in (
        ("/", {"eval_type": "geval"}, ("eval_foreign", "eval_other_type", "eval_3", "eval_missing")),
        ("/", {"eval_type": "geval", "order": "asc"}, ("eval_foreign", "eval_other_type", "eval_3", "eval_missing")),
        ("/eval_2/runs", {"status": "pending"},
         ("run_1", "run_foreign", "run_other_eval", "run_other_status", "run_deleted_parent", "run_3", "run_missing")),
    ):
        for after in cursors:
            response = client.get(f"/api/v1/evaluations{path}", params={**filters, "after": after})
            assert response.status_code == 200, response.text
            page = response.json()
            assert (page["data"], page["has_more"], page["next_cursor"]) == ([], False, None), after
    # Callers that intentionally span owners must still bind the anchor to their active filters.
    assert db.list_runs(eval_id="eval_2", status="pending", after="run_other_status") == []
    assert db.list_runs(status="pending", after="run_2", limit=10)[-1]["id"] == "run_9"


def test_listing_pages_filtered_history(listing_pages):
    client, _ = listing_pages
    for offset, suffixes in ((0, ["4", "3"]), (2, ["2", "1"]), (4, [])):
        response = client.post("/api/v1/evaluations/history", json={
            "evaluation_type": "geval", "start_date": "2026-02-02T00:00:00Z",
            "end_date": "2026-02-02T23:59:59Z", "limit": 2, "offset": offset,
        })
        assert response.status_code == 200, response.text
        page = response.json()
        assert [row["id"] for row in page["items"]] == [f"eval_{suffix}" for suffix in suffixes]
        assert page["total_count"] == 4 and page["has_more"] is (offset == 0)


def test_listing_pages_resume_from_existing_run_id_within_tie(listing_pages):
    client, db = listing_pages
    response = client.get("/api/v1/evaluations/eval_2/runs", params={"after": "run_4", "status": "pending"})
    assert response.status_code == 200, response.text
    assert [row["id"] for row in response.json()["data"]] == ["run_3", "run_2", "run_1", "run_9"]
    assert db.list_runs(after="run_foreign", created_by="1") == []
    assert db.list_runs(after="run_deleted_parent", created_by="1") == []


def test_listing_pages_filter_boundaries(listing_pages):
    client, db = listing_pages
    page = client.get("/api/v1/evaluations/eval_2/runs", params={"status": "failed"}).json()
    assert [row["id"] for row in page["data"]] == ["run_other_status"]
    assert page["has_more"] is False
    all_statuses = client.get("/api/v1/evaluations/eval_2/runs", params={"after": "run_other_status"}).json()
    assert [row["id"] for row in all_statuses["data"]] == ["run_4", "run_3", "run_2", "run_1", "run_9"]
    assert client.get("/api/v1/evaluations/", params={"order": "sideways"}).status_code == 422
    for path, params in (("/", {"eval_type": "no-match"}), ("/eval_2/runs", {"status": "completed"})):
        empty = client.get(f"/api/v1/evaluations{path}", params=params)
        assert empty.status_code == 200, empty.text
        assert empty.json()["data"] == [] and empty.json()["next_cursor"] is None
    filtered, more = db.list_evaluations_filtered(limit=2, offset=2, eval_type="geval", created_by="1", return_has_more=True)
    assert [row["id"] for row in filtered] == ["eval_3", "eval_2"] and more
