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
