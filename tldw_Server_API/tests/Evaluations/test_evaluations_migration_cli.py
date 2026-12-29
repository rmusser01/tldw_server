"""Exercise the evaluations migration CLI against the repository PostgreSQL fixture."""

import sqlite3
from contextlib import closing
from datetime import datetime
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management import migration_tools
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.DB_Management.migration_tools import main as migration_main

pytestmark = pytest.mark.integration


@pytest.fixture
def target(pg_database_config):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        yield backend
    finally:
        backend.get_pool().close_all()


@pytest.fixture
def cli_args(tmp_path, pg_eval_params):
    return [
        "--evaluations-sqlite",
        str(tmp_path / "evaluations.db"),
        "--pg-host",
        pg_eval_params["host"],
        "--pg-port",
        str(pg_eval_params["port"]),
        "--pg-database",
        pg_eval_params["database"],
        "--pg-user",
        pg_eval_params["user"],
        "--pg-password",
        pg_eval_params.get("password") or "",
        "--batch-size",
        "1",
    ]


@pytest.fixture
def source(cli_args):
    db = EvaluationsDatabase(cli_args[1])
    with db.get_connection() as conn:
        conn.executescript("""
            INSERT INTO datasets (id, name, samples, sample_count) VALUES ('ds', 'sample', '[]', 0);
            INSERT INTO evaluations (id, name, eval_type, eval_spec, dataset_id)
                VALUES ('definition', 'definition', 'geval', '{}', 'ds');
            INSERT INTO evaluation_runs (id, eval_id, status) VALUES ('run', 'definition', 'queued');
            INSERT INTO evaluations_unified
                (id, evaluation_id, name, evaluation_type, eval_spec, dataset_id, run_id,
                 user_id, metadata, results, progress, tags, token_count, deleted_at)
                VALUES ('child', 'external-child', 'Child', 'geval', '{}', 'ds', 'run',
                        'owner', '{"grade": 2}', '{"score": 0}', 0.75, '["blue"]', 17,
                        '2025-08-18 08:12:00');
            INSERT INTO evaluations_unified (id, evaluation_id, name, evaluation_type, eval_spec)
                VALUES ('parent', 'external-parent', 'Parent', 'geval', '{}');
            UPDATE evaluations_unified SET parent_evaluation_id = 'parent' WHERE id = 'child';
            -- The v5 SQLite backfill for internal evaluations omitted the nullable storage id.
            INSERT INTO evaluations_unified (evaluation_id, name, evaluation_type, eval_spec)
                VALUES ('legacy', 'Legacy', 'geval', '{}');
            INSERT INTO user_rate_limits (user_id, tier, custom_limits)
                VALUES ('owner', 'premium', '{"daily": 3}');
            INSERT INTO webhook_registrations (id, user_id, url, secret, events)
                VALUES (9, 'owner', 'https://example.invalid/events', 'fixture', '[]');
            INSERT INTO webhook_deliveries
                (id, webhook_id, evaluation_id, event_type, payload, signature, delivered)
                VALUES (41, 9, 'external-child', 'completed', '{"score": 0}', 'fixture', 1);
        """)
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []  # nosec B101
    return cli_args[1]


def test_evaluations_migration_cli_preserves_current_and_legacy_rows(source, cli_args, target):
    # An older PostgreSQL install has only the original unified columns.
    target.execute("""
        CREATE TABLE evaluations_unified (
            id TEXT PRIMARY KEY, evaluation_id TEXT UNIQUE, name TEXT NOT NULL,
            evaluation_type TEXT NOT NULL, input_data JSONB NOT NULL, results JSONB,
            status TEXT NOT NULL DEFAULT 'completed', user_id TEXT, metadata JSONB,
            embedding_provider TEXT, embedding_model TEXT, created_at TIMESTAMPTZ DEFAULT NOW(),
            completed_at TIMESTAMPTZ, eval_spec JSONB
        )
    """)
    for _ in range(2):
        assert migration_main(cli_args) == 0  # nosec B101
        chain = target.execute("""
            SELECT c.evaluation_id, c.parent_evaluation_id, p.evaluation_id AS parent_external,
                   c.user_id, c.metadata, c.results, c.progress, c.tags, c.token_count,
                   c.input_data, c.deleted_at AT TIME ZONE 'UTC' AS deleted_at
            FROM evaluations_unified c JOIN evaluations_unified p ON c.parent_evaluation_id = p.id
        """)
        (child,) = chain.rows
        assert child.pop("token_count") == 17  # nosec B101
        assert child == {  # nosec B101
            "evaluation_id": "external-child",
            "parent_evaluation_id": "parent",
            "parent_external": "external-parent",
            "user_id": "owner",
            "metadata": {"grade": 2},
            "results": {"score": 0},
            "progress": 0.75,
            "tags": ["blue"],
            "input_data": None,
            "deleted_at": datetime(2025, 8, 18, 8, 12),
        }
        legacy = target.execute("SELECT id FROM evaluations_unified WHERE evaluation_id = 'legacy'")
        assert legacy.scalar == "legacy"  # nosec B101
        run = target.execute("""
            SELECT e.id FROM datasets d JOIN evaluations e ON d.id = e.dataset_id
            JOIN evaluation_runs r ON r.eval_id = e.id WHERE r.id = 'run'
        """)
        assert run.scalar == "definition"  # nosec B101
        limits = target.execute("SELECT custom_limits FROM user_rate_limits WHERE tier = 'premium'")
        assert limits.scalar == {"daily": 3}  # nosec B101
        delivery = target.execute("""
            SELECT d.id FROM webhook_deliveries d JOIN webhook_registrations w ON d.webhook_id = w.id
            WHERE d.evaluation_id = 'external-child' AND w.user_id = 'owner' AND d.delivered
        """)
        assert delivery.scalar == 41  # nosec B101
    next_delivery = target.execute("""
        INSERT INTO webhook_deliveries (webhook_id, evaluation_id, event_type, payload, signature)
        VALUES (9, 'external-child', 'completed', '{}', 'fixture') RETURNING id
    """)
    assert next_delivery.scalar == 42  # nosec B101


@pytest.mark.parametrize(
    ("schema_change", "diagnostic"),
    [
        ("CREATE TABLE unrelated_owned_elsewhere(id TEXT)", "unrelated_owned_elsewhere"),
        ("ALTER TABLE evaluations_unified ADD COLUMN future_state TEXT", "future_state"),
        ("ALTER TABLE evaluations_unified ADD COLUMN derived_state AS (name)", "derived_state"),
        ("ALTER TABLE schema_version ADD COLUMN future_state TEXT", "future_state"),
        ("INSERT INTO schema_version(version) VALUES (999)", "999"),
    ],
)
def test_unrecognized_source_keeps_target_intact(source, cli_args, target, schema_change, diagnostic):
    # A table shared with another module must never be treated as evaluation-owned.
    target.execute("CREATE TABLE unrelated_owned_elsewhere(id TEXT)")
    target.execute("INSERT INTO unrelated_owned_elsewhere VALUES ('existing')")
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute(schema_change)
    with pytest.raises(ValueError, match=diagnostic):
        migration_main(cli_args)
    assert target.execute("SELECT id FROM unrelated_owned_elsewhere").scalar == "existing"  # nosec B101
    assert not target.table_exists("evaluations_unified")  # nosec B101


def test_copy_error_rolls_back_existing_target_state(source, cli_args, target):
    assert migration_main(cli_args) == 0  # nosec B101
    target.execute("UPDATE evaluations_unified SET name = 'preserve me' WHERE id = 'parent'")
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("UPDATE evaluations_unified SET metadata = 'invalid json' WHERE id = 'parent'")
    with pytest.raises(DatabaseError):
        migration_main(cli_args)
    assert target.execute("SELECT name FROM evaluations_unified WHERE id = 'parent'").scalar == "preserve me"  # nosec B101
    assert target.execute("SELECT COUNT(*) FROM webhook_deliveries").scalar == 1  # nosec B101


def test_late_sequence_error_restores_existing_sequence_position(source, cli_args, target):
    assert migration_main(cli_args) == 0  # nosec B101
    target.execute("ALTER SEQUENCE webhook_registrations_id_seq RESTART WITH 200")
    target.execute("ALTER SEQUENCE webhook_deliveries_id_seq MAXVALUE 2 RESTART WITH 1")
    with pytest.raises(DatabaseError):
        migration_main(cli_args)
    assert target.execute("SELECT nextval('webhook_registrations_id_seq')").scalar == 200  # nosec B101


def test_webhook_manager_can_record_events_for_an_external_evaluation(source, cli_args, target):
    assert migration_main(cli_args) == 0  # nosec B101
    row = target.execute("""
        INSERT INTO webhook_deliveries (webhook_id, evaluation_id, event_type, payload, signature)
        VALUES (9, 'external-run-only', 'run.completed', '{}', 'fixture') RETURNING evaluation_id
    """)
    assert row.scalar == "external-run-only"  # nosec B101


def test_per_user_evaluation_migration_refuses_unscoped_tables(source, cli_args, target):
    with pytest.raises(ValueError, match="user-id"):
        migration_main([*cli_args, "--user-id", "owner"])
    assert not target.table_exists("evaluations_unified")  # nosec B101


def test_evaluations_cli_uses_one_sqlite_snapshot(source, cli_args, target, monkeypatch):
    with closing(sqlite3.connect(source)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        create_backend = DatabaseBackendFactory.create_backend

        def change_source_after_introspection(config):
            with writer:
                writer.execute("UPDATE datasets SET name = 'new dataset'")
                writer.execute("UPDATE evaluations_unified SET name = 'new parent' WHERE id = 'parent'")
            return create_backend(config)

        monkeypatch.setattr(migration_tools.DatabaseBackendFactory, "create_backend", change_source_after_introspection)
        assert migration_main(cli_args) == 0  # nosec B101
        assert writer.execute("SELECT name FROM datasets").fetchone() == ("new dataset",)  # nosec B101
    assert target.execute("SELECT name FROM datasets").scalar == "sample"  # nosec B101
    assert target.execute("SELECT name FROM evaluations_unified WHERE id = 'parent'").scalar == "Parent"  # nosec B101


def test_skipped_table_keeps_its_destination_rows(source, cli_args, target):
    assert migration_main(cli_args) == 0  # nosec B101
    target.execute("UPDATE user_rate_limits SET tier = 'destination tier'")
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("CREATE TABLE rate_limit_tracking(id INTEGER PRIMARY KEY)")
    assert migration_main([*cli_args, "--skip-table", "rate_limit_tracking", "--skip-table", "user_rate_limits"]) == 0  # nosec B101
    assert target.execute("SELECT tier FROM user_rate_limits").scalar == "destination tier"  # nosec B101


def test_recovery_state_migrates_with_its_run(source, cli_args, target):
    """Preserve the lease, delivery marks and saved samples on repeated imports."""
    lease = str(uuid4())
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute(
            """INSERT INTO evaluation_run_dispatch
               (run_id, owner, request, token, provenance, available_at, started, delivered, notified)
               VALUES ('run', '17', ?, ?, 'snapshot', 123.25, 1, 1, 0)""",
            ('{"dataset_id":"ds"}', lease),
        )
        conn.execute("INSERT INTO evaluation_run_items VALUES ('run', 2, ?)", ('{"score":0.75}',))
    for _ in range(2):
        assert migration_main(cli_args) == 0
        assert target.execute("SELECT * FROM evaluation_run_dispatch").rows == [
            {
                "run_id": "run",
                "owner": "17",
                "request": {"dataset_id": "ds"},
                "token": lease,
                "provenance": "snapshot",
                "available_at": 123.25,
                "started": True,
                "delivered": True,
                "notified": False,
            }
        ]
        assert target.execute("SELECT * FROM evaluation_run_items").rows == [
            {"run_id": "run", "position": 2, "result": {"score": 0.75}}
        ]
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("DELETE FROM evaluation_run_items")
    assert migration_main([*cli_args, "--skip-table", "evaluation_runs", "--skip-table", "evaluations"]) == 0
    assert target.execute("SELECT position FROM evaluation_run_items").scalar == 2


@pytest.mark.parametrize("table", ["evaluation_run_dispatch", "evaluation_run_items"])
def test_cannot_replace_runs_without_their_recovery_state(source, cli_args, table):
    """A parent delete would cascade to the supposedly skipped table."""
    with pytest.raises(ValueError, match="skip evaluation_runs"):
        migration_main([*cli_args, "--skip-table", table])


def test_incomplete_recovery_source_preserves_target(source, cli_args, target):
    """A missing checkpoint table must not turn a partial restore into an empty result."""
    assert migration_main(cli_args) == 0
    target.execute("UPDATE evaluation_runs SET status = 'running'")
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("DROP TABLE evaluation_run_items")
    with pytest.raises(ValueError, match="Incomplete evaluations recovery"):
        migration_main(cli_args)
    assert target.execute("SELECT status FROM evaluation_runs").scalar == "running"


def test_legacy_evaluation_source_without_recovery_tables(source, cli_args, target):
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("DROP TABLE evaluation_run_items")
        conn.execute("DROP TABLE evaluation_run_dispatch")
    assert migration_main(cli_args) == 0
    assert target.execute("SELECT id FROM evaluation_runs").scalar == "run"


def test_core_create_receipts_migrate_with_parent_key(source, cli_args, target):
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("INSERT INTO embedding_abtests (test_id, name, config_json) VALUES ('test','fixture','{}')")
        conn.execute("INSERT INTO embedding_abtest_score_runs VALUES ('test', 'score', 1, 1)")
        scope = ("owner", "run", "request")
        conn.execute(
            "INSERT INTO idempotency_keys (user_id, entity_type, idempotency_key, entity_id) VALUES (?,?,?,?)",
            (*scope, "run_fixture"),
        )
        conn.execute("INSERT INTO evaluation_create_receipts VALUES (?,?,?,?,?)", (*scope, "fingerprint", 1))
    assert migration_main(cli_args) == 0
    assert target.execute("SELECT request_digest, dispatch_pending FROM evaluation_create_receipts").rows == [
        {"request_digest": "fingerprint", "dispatch_pending": True}
    ]
    assert target.execute("SELECT completed FROM embedding_abtest_score_runs WHERE run_key='score'").scalar is True
    target.execute("DELETE FROM idempotency_keys WHERE idempotency_key = 'request'")
    assert target.execute("SELECT COUNT(*) FROM evaluation_create_receipts").scalar == 0


def test_restricted_import_preserves_all_owners_without_weakening_rls(source, cli_args, pg_restricted_backend):
    backend = pg_restricted_backend
    args = list(cli_args)
    for flag, value in (("--pg-user", backend.config.pg_user), ("--pg-password", backend.config.pg_password)):
        args[args.index(flag) + 1] = value
    with closing(sqlite3.connect(source)) as conn, conn:
        for owner in ("17", "23"):
            scope = (owner, "run", "same")
            conn.execute(
                "INSERT INTO idempotency_keys (user_id, entity_type, idempotency_key, entity_id) VALUES (?,?,?,?)",
                (*scope, "run_" + owner),
            )
            conn.execute("INSERT INTO evaluation_create_receipts VALUES (?,?,?,?,?)", (*scope, "request-" + owner, 1))
    for _ in range(2):
        assert migration_main(args) == 0
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("UPDATE evaluation_create_receipts SET request_digest='changed in source'")
    for table in ("idempotency_keys", "evaluation_create_receipts"):
        assert migration_main([*args, "--skip-table", table]) == 0
    with backend.transaction() as native:
        assert backend.execute("SELECT COUNT(*) FROM evaluation_create_receipts", connection=native).scalar == 0
        for owner in ("17", "23"):
            backend.execute("SELECT set_config('app.current_user_id', %s, true)", (owner,), connection=native)
            assert backend.execute("SELECT request_digest FROM evaluation_create_receipts", connection=native).rows == [
                {"request_digest": "request-" + owner}
            ]


def test_score_input_identity_migrates_and_survives_skipped_imports(source, cli_args, target):
    """A scoring receipt belongs to one run and must survive an explicit skip."""
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("INSERT INTO embedding_abtests (test_id, name, config_json) VALUES ('test', 'fixture', '{}')")
        conn.execute("INSERT INTO embedding_abtest_score_runs VALUES ('test', 'score', 1, 0)")
        conn.execute(
            "INSERT INTO embedding_abtest_score_inputs VALUES ('test', 'score', ?)",
            ('{"width": 128}',),
        )
    read = "SELECT identity_json FROM embedding_abtest_score_inputs WHERE test_id='test' AND run_key='score'"
    for _ in range(2):
        assert migration_main(cli_args) == 0
        assert target.execute(read).scalar == '{"width": 128}'

    target.execute("UPDATE embedding_abtest_score_inputs SET identity_json = 'destination'")
    for table in ("embedding_abtest_score_inputs", "embedding_abtest_score_runs", "embedding_abtests"):
        target.execute("UPDATE datasets SET name = 'old'")
        assert migration_main([*cli_args, "--skip-table", table]) == 0
        assert target.execute(read).scalar == "destination"
        assert target.execute("SELECT name FROM datasets WHERE id='ds'").scalar == "sample"
