"""Source health filters, paused counts and the overview agree on SQLite and PostgreSQL.

Their LIKE patterns were once written as SQL literals; psycopg reads a literal %
in parameterized SQL as a placeholder, so every PostgreSQL read failed.
"""

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.integration

# name -> (active, status, consec_errors)
SOURCES = {
    "Paused": (0, "paused: by user", 0),
    "Inactive": (0, None, 0),
    "Errored": (1, "error: timeout", 0),
    "Partial": (1, "partial: 2 of 3", 0),
    "Failing": (1, None, 3),
    "Healthy": (1, "ok", 0),
}


@pytest.fixture(params=["sqlite", "postgres"])
def health_db(request, tmp_path):
    if request.param == "sqlite":
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "watchlists.db"))
    else:
        config = request.getfixturevalue("pg_database_config")
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        db = WatchlistsDatabase(user_id=7, backend=backend)
        for name, (active, status, errors) in SOURCES.items():
            source = db.create_source(name=name, url=f"https://example.test/{name.lower()}", source_type="rss")
            db.backend.execute(
                "UPDATE sources SET active = ?, status = ?, consec_errors = ? WHERE id = ?",
                (active, status, errors, source.id),
            )
        yield db
    finally:
        backend.get_pool().close_all()


@pytest.mark.parametrize(
    ("health", "expected"),
    [
        ("paused", {"Paused"}),
        ("inactive", {"Inactive"}),
        ("error", {"Errored", "Partial", "Failing"}),
        ("healthy", {"Healthy"}),
    ],
)
def test_health_filter_selects_the_same_sources_on_both_backends(health_db, health, expected):
    rows, total = health_db.list_sources(None, None, 50, 0, health_status=health)
    assert {row.name for row in rows} == expected
    assert total == len(expected)


def test_paused_count_and_overview_read_on_both_backends(health_db):
    job = health_db.create_job(
        name="Nightly", description=None, scope_json=None, schedule_expr=None, schedule_timezone=None,
        active=True, max_concurrency=None, per_host_delay_ms=None, retry_policy_json=None, output_prefs_json=None,
    )
    for stats in (
        '{"source_errors": 2}',
        '{"source_statuses": [{"status": "partial: 1 of 2"}]}',
        '{"source_errors": 0, "note": "no error"}',
    ):
        run = health_db.create_run(job.id, status="completed")
        health_db.update_run(run.id, stats_json=stats)

    assert health_db.count_paused_sources() == 1
    overview = health_db.get_overview_summary()
    assert [source["name"] for source in overview["paused_sources"]] == ["Paused"]
    assert overview["runs"]["source_error_runs"] == 2
