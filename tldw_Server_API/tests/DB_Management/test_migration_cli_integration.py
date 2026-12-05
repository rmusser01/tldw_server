from __future__ import annotations

import json
import socket
import sqlite3
import subprocess  # nosec B404
import sys
import uuid
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management import migrate_db as migrate_db_cli
from tldw_Server_API.app.core.DB_Management import migration_tools
from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
    DatabaseBackend,
    DatabaseConfig,
    DatabaseError,
)
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase

try:
    import psycopg as _psycopg_v3

    _PG_DRIVER = "psycopg"
except Exception:  # pragma: no cover - may be missing locally
    try:
        import psycopg2 as _psycopg2

        _PG_DRIVER = "psycopg2"
    except Exception:
        _PG_DRIVER = None

_required_env = [
    "POSTGRES_TEST_HOST",
    "POSTGRES_TEST_PORT",
    "POSTGRES_TEST_DB",
    "POSTGRES_TEST_USER",
    "POSTGRES_TEST_PASSWORD",
]

requires_postgres_driver = pytest.mark.skipif(
    _PG_DRIVER is None,
    reason="Postgres driver not installed",
)


def _require_postgres_driver() -> str:
    if _PG_DRIVER is None:
        pytest.skip("Postgres driver not installed")
    return _PG_DRIVER


def _postgres_server_reachable() -> bool:
    from tldw_Server_API.tests.helpers.pg_env import get_pg_env

    env = get_pg_env()
    try:
        with socket.create_connection((env.host, int(env.port)), timeout=1.0):
            return True
    except OSError:
        return False


def test_migrate_threads_create_backup_flag(monkeypatch):
    calls = {}
    placeholder_db_path = "task2_cli_placeholder.db"

    class _FakeMigrator:
        def __init__(self, db_path: str, migrations_dir=None):
            calls["db_path"] = db_path

        def get_current_version(self):
            return 0

        def load_migrations(self):
            return [SimpleNamespace(version=5)]

        def migrate_to_version(self, target_version, create_backup=True, *, complete_media_schema=False):
            calls["target_version"] = target_version
            calls["create_backup"] = create_backup
            return {
                "status": "success",
                "previous_version": 0,
                "current_version": target_version,
                "target_version": target_version,
                "migrations_applied": [],
                "total_execution_time": 0.0,
                "backup_path": None,
            }

    monkeypatch.setattr(migrate_db_cli, "DatabaseMigrator", _FakeMigrator)
    monkeypatch.setattr(migrate_db_cli, "get_default_db_path", lambda: placeholder_db_path)
    monkeypatch.setattr(
        migrate_db_cli.sys,
        "argv",
        [
            "migrate_db.py",
            "--db-path",
            placeholder_db_path,
            "migrate",
            "--version",
            "5",
            "--no-backup",
        ],
    )

    migrate_db_cli.main()

    expected = {
        "db_path": placeholder_db_path,
        "target_version": 5,
        "create_backup": False,
    }
    if calls != expected:
        pytest.fail(f"Expected migrate() to thread create_backup; got {calls!r}")


def _base_postgres_config() -> DatabaseConfig:

    from tldw_Server_API.tests.helpers.pg_env import get_pg_env

    _pg = get_pg_env()
    return DatabaseConfig(
        backend_type=BackendType.POSTGRESQL,
        pg_host=_pg.host,
        pg_port=int(_pg.port),
        pg_database=_pg.database,
        pg_user=_pg.user,
        pg_password=_pg.password,
    )


def _run_migrate_cli(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(migrate_db_cli.sys, "argv", ["migrate_db", *args])
    migrate_db_cli.main()


def test_default_cli_bootstraps_only_media(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "fresh.db"
    monkeypatch.setenv("TLDW_DB_PATH", str(db_path))
    monkeypatch.setenv("CONTENT_DB_MODE", "postgresql")
    _run_migrate_cli(monkeypatch, "migrate")

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (
            MediaDatabase._CURRENT_SCHEMA_VERSION,
        )
        assert conn.execute("SELECT count(*) FROM Media").fetchone() == (0,)
        assert conn.execute("SELECT count(*) FROM Transcripts").fetchone() == (0,)
        assert not conn.execute(
            "SELECT name FROM sqlite_master WHERE name LIKE 'prompt_studio_%'"
        ).fetchall()
    for command in ("status", "verify", "migrate"):
        _run_migrate_cli(monkeypatch, command)
    output = capsys.readouterr().out
    assert "All migrations verified" in output
    assert "No pending migrations" in output
    assert "already at version" in output


def test_cli_upgrades_historical_media_without_catalog_gaps(tmp_path, monkeypatch, capsys):
    from tldw_Server_API.tests.DB_Management.test_media_db_schema_bootstrap import (
        _create_media_v23_claims_exports_database,
    )

    db_path = tmp_path / "upgraded.db"
    _create_media_v23_claims_exports_database(db_path)
    # This index was introduced after v23 by the native Media schema owner.
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP INDEX idx_claims_monitoring_events_user_created_id")
    for command in ("status", "migrate", "verify"):
        monkeypatch.setattr(migrate_db_cli.sys, "argv", ["migrate_db", "--db-path", str(db_path), command])
        migrate_db_cli.main()
    output = capsys.readouterr().out
    assert "integrity issues" not in output
    assert "All migrations verified" in output
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT export_id, job_id FROM claims_analytics_exports").fetchall() == [
            ("export-existing", None)
        ]
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (MediaDatabase._CURRENT_SCHEMA_VERSION,)
        assert [row[2] for row in conn.execute("PRAGMA index_info(idx_claims_monitoring_events_user_created_id)")] == [
            "user_id", "created_at", "id",
        ]
        assert not conn.execute("SELECT name FROM sqlite_master WHERE name LIKE 'prompt_studio_%'").fetchall()


@pytest.mark.parametrize("version", [0, 21, 26])
def test_cli_rejects_unrecognized_database_before_applying_media_sql(tmp_path, monkeypatch, capsys, version):
    db_path = tmp_path / "other.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE prompt_studio_projects (name TEXT)")
        conn.execute("INSERT INTO prompt_studio_projects VALUES ('keep')")
        conn.execute("CREATE TABLE schema_version (version INTEGER)")
        conn.execute("INSERT INTO schema_version VALUES (?)", (version,))
    monkeypatch.setattr(migrate_db_cli.sys, "argv", ["migrate_db", "--db-path", str(db_path), "migrate"])
    with pytest.raises(SystemExit) as error:
        migrate_db_cli.main()
    assert error.value.code == 1
    assert "Media" in capsys.readouterr().out
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT name FROM prompt_studio_projects").fetchall() == [("keep",)]
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (version,)
        assert conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall() == [
            ("prompt_studio_projects",), ("schema_version",),
        ]


def test_cli_rejects_unsupported_media_version(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "old.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript("CREATE TABLE Media (id INTEGER); CREATE TABLE schema_version (version INTEGER);"
                           "INSERT INTO schema_version VALUES (21);")
    monkeypatch.setattr(migrate_db_cli.sys, "argv", ["migrate_db", "--db-path", str(db_path), "migrate"])
    with pytest.raises(SystemExit):
        migrate_db_cli.main()
    assert "Docs/Database_Migrations.md" in capsys.readouterr().out
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (21,)


def test_cli_explicit_custom_catalog_upgrades_and_rolls_back(tmp_path, monkeypatch, capsys):
    catalog = tmp_path / "custom"
    catalog.mkdir()
    (catalog / "001_owned.json").write_text(json.dumps({
        "version": 1, "name": "owned",
        "up_sql": "CREATE TABLE customer_items (id INTEGER)",
        "down_sql": "DROP TABLE customer_items",
    }))
    db_path = tmp_path / "custom.db"
    args = ["migrate_db", "--db-path", str(db_path), "--migrations-dir", str(catalog)]
    monkeypatch.setattr(migrate_db_cli.sys, "argv", [*args, "migrate", "--no-backup"])
    migrate_db_cli.main()
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall() == [
            ("customer_items",), ("schema_migrations",),
        ]
    for command in ("status", "verify"):
        monkeypatch.setattr(migrate_db_cli.sys, "argv", [*args, command])
        migrate_db_cli.main()
    assert "All migrations verified" in capsys.readouterr().out
    monkeypatch.setattr(migrate_db_cli.sys, "argv", [*args, "rollback", "0"])
    migrate_db_cli.main()
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT version FROM schema_migrations").fetchall() == []
        assert not conn.execute("SELECT name FROM sqlite_master WHERE name='customer_items'").fetchall()


@pytest.mark.parametrize("command", ["status", "verify"])
@pytest.mark.parametrize("family", ["Media", "prompt_studio_projects"])
def test_cli_diagnostics_check_family_without_writing(tmp_path, monkeypatch, capsys, command, family):
    db_path = tmp_path / "diagnostics.db"
    with sqlite3.connect(db_path) as conn:
        if family == "Media":
            conn.execute("CREATE TABLE Media (id INTEGER)")
        else:
            conn.execute("CREATE TABLE prompt_studio_projects (id INTEGER)")
        conn.executescript("CREATE TABLE schema_version (version INTEGER); INSERT INTO schema_version VALUES (26);")
    before = db_path.read_bytes()
    monkeypatch.setenv("TLDW_DB_PATH", str(db_path))
    monkeypatch.setattr(migrate_db_cli.sys, "argv", ["migrate_db", command])
    if family == "Media":
        migrate_db_cli.main()
    else:
        with pytest.raises(SystemExit) as error:
            migrate_db_cli.main()
        assert error.value.code == 1
        output = capsys.readouterr()
        assert "Media" in output.err
        assert "Pending migrations" not in output.out
        assert "All migrations verified" not in output.out
    assert db_path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [db_path]


@pytest.mark.parametrize("older_ledger", [False, True])
def test_cli_refuses_future_media_without_attempting_an_implicit_downgrade(tmp_path, monkeypatch, capsys, older_ledger):
    db_path = tmp_path / "future.db"
    if older_ledger:
        migrate_db_cli.DatabaseMigrator(str(db_path)).initialize_migration_table()
    with sqlite3.connect(db_path) as conn:
        conn.executescript("CREATE TABLE Media (id INTEGER); CREATE TABLE schema_version (version INTEGER);")
        conn.execute("INSERT INTO schema_version VALUES (?)", (MediaDatabase._CURRENT_SCHEMA_VERSION + 1,))
        if older_ledger:
            conn.execute("INSERT INTO schema_migrations (version, name, checksum, applied_at, execution_time, success) "
                         "VALUES (26, 'earlier', 'checksum', CURRENT_TIMESTAMP, 0, 1)")
    before = db_path.read_bytes()
    monkeypatch.setenv("TLDW_DB_PATH", str(db_path))
    monkeypatch.setattr(migrate_db_cli.sys, "argv", ["migrate_db", "migrate"])
    with pytest.raises(SystemExit) as error:
        migrate_db_cli.main()
    assert error.value.code == 1
    assert "newer" in capsys.readouterr().out
    assert db_path.read_bytes() == before
    assert not list(tmp_path.rglob("*.db.json"))


@pytest.mark.parametrize(
    ("ledger_version", "native_version", "cli_args"),
    [
        pytest.param(25, 27, ("migrate",), id="lagging-ledger-migrate-latest"),
        pytest.param(25, 27, ("migrate", "--version", "26"), id="lagging-ledger-migrate-v26"),
        pytest.param(27, 25, ("migrate",), id="ahead-ledger-migrate-latest"),
    ],
)
def test_cli_refuses_schema_migrations_and_schema_version_mismatch(
    tmp_path, monkeypatch, capsys, ledger_version, native_version, cli_args
):
    db_path = tmp_path / "skewed.db"
    migrate_db_cli.DatabaseMigrator(str(db_path)).initialize_migration_table()
    with sqlite3.connect(db_path) as conn:
        conn.executescript("CREATE TABLE Media (id INTEGER); CREATE TABLE schema_version (version INTEGER);")
        conn.execute("INSERT INTO schema_version VALUES (?)", (native_version,))
        conn.execute(
            "INSERT INTO schema_migrations (version, name, checksum, applied_at, execution_time, success) "
            "VALUES (?, 'skewed', 'checksum', CURRENT_TIMESTAMP, 0, 1)",
            (ledger_version,),
        )
    before = db_path.read_bytes()
    with pytest.raises(SystemExit) as error:
        _run_migrate_cli(monkeypatch, "--db-path", str(db_path), *cli_args)
    assert error.value.code == 1
    output = capsys.readouterr().out
    assert "version mismatch" in output
    assert str(ledger_version) in output
    assert str(native_version) in output
    assert db_path.read_bytes() == before
    assert not list(tmp_path.rglob("*.db.json"))


def _create_temp_postgres_database(config: DatabaseConfig) -> DatabaseConfig:
    driver = _require_postgres_driver()
    db_name = f"tldw_test_{uuid.uuid4().hex[:8]}"
    if driver == "psycopg":
        admin = _psycopg_v3.connect(
            host=config.pg_host,
            port=config.pg_port,
            dbname="postgres",
            user=config.pg_user,
            password=config.pg_password,
        )
    else:
        admin = _psycopg2.connect(
            host=config.pg_host,
            port=config.pg_port,
            database="postgres",
            user=config.pg_user,
            password=config.pg_password,
        )
    admin.autocommit = True
    try:
        with admin.cursor() as cur:
            cur.execute(f"CREATE DATABASE {db_name} OWNER {config.pg_user};")
    finally:
        admin.close()

    return DatabaseConfig(
        backend_type=BackendType.POSTGRESQL,
        pg_host=config.pg_host,
        pg_port=config.pg_port,
        pg_database=db_name,
        pg_user=config.pg_user,
        pg_password=config.pg_password,
    )


def _drop_postgres_database(config: DatabaseConfig) -> None:
    driver = _require_postgres_driver()
    if driver == "psycopg":
        admin = _psycopg_v3.connect(
            host=config.pg_host,
            port=config.pg_port,
            dbname="postgres",
            user=config.pg_user,
            password=config.pg_password,
        )
    else:
        admin = _psycopg2.connect(
            host=config.pg_host,
            port=config.pg_port,
            database="postgres",
            user=config.pg_user,
            password=config.pg_password,
        )
    admin.autocommit = True
    try:
        with admin.cursor() as cur:
            cur.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s;",
                (config.pg_database,),
            )
            cur.execute(f"DROP DATABASE IF EXISTS {config.pg_database};")
    finally:
        admin.close()


@pytest.fixture()
def temp_postgres_config() -> DatabaseConfig:
    if not _postgres_server_reachable():
        pytest.skip("Postgres not reachable; skipping Postgres-backed tests")

    base = _base_postgres_config()
    cfg = _create_temp_postgres_database(base)
    try:
        return cfg
    finally:
        # pytest won't run this finally here; actual cleanup is done in tests' teardown where used
        ...


@pytest.fixture()
def sqlite_media_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "media_source.db"
    media_db = MediaDatabase(str(db_path), client_id="migration-test")
    now = media_db._get_current_utc_timestamp_str()
    media_uuid = str(uuid.uuid4())
    claim_uuid = str(uuid.uuid4())
    with media_db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO Media (
                title, type, content, url, ingestion_date, transcription_model,
                chunking_status, vector_processing, content_hash, uuid,
                last_modified, version, client_id, deleted, is_trash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0)
            """,
            (
                "Migration Source Document",
                "text",
                "Original content from SQLite",
                None,
                now,
                None,
                "complete",
                0,
                "hash-123",
                media_uuid,
                now,
                1,
                "migration-test",
            ),
        )
        media_id = conn.execute(
            "SELECT id FROM Media WHERE uuid = ?",
            (media_uuid,),
        ).fetchone()[0]
        conn.execute(
            """
            INSERT INTO Claims (
                media_id, chunk_index, claim_text, chunk_hash, extractor,
                extractor_version, created_at, uuid, last_modified, version,
                client_id, deleted
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                media_id,
                0,
                "Claim copied via migration",
                "chunk-hash-1",
                "migration",
                "v1",
                now,
                claim_uuid,
                now,
                1,
                "migration-test",
            ),
        )
    media_db.close_connection()
    return db_path


@pytest.fixture()
def sqlite_workflows_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "workflows_source.db"
    wf_db = WorkflowsDatabase(str(db_path))

    definition_id = wf_db.create_definition(
        tenant_id="tenant-wf",
        name="Workflow Migration",
        version=1,
        owner_id="owner-wf",
        visibility="private",
        description="Migrated definition",
        tags=["wf"],
        definition={"name": "Workflow Migration", "version": 1, "steps": []},
    )

    run_id = "wf-run-source"
    wf_db.create_run(
        run_id=run_id,
        tenant_id="tenant-wf",
        user_id="runner",
        inputs={},
        workflow_id=definition_id,
        definition_version=1,
        definition_snapshot={"name": "Workflow Migration", "version": 1, "steps": []},
        idempotency_key="wf-idem",
        session_id="wf-session",
    )

    wf_db.append_event(
        tenant_id="tenant-wf",
        run_id=run_id,
        event_type="run_created",
        payload={"source": "sqlite"},
    )
    wf_db.create_step_run(
        step_run_id="wf-step",
        tenant_id="tenant-wf",
        run_id=run_id,
        step_id="step-1",
        name="Step",
        step_type="prompt",
        inputs={"config": {"prompt": "Hi"}},
    )
    wf_db.complete_step_run(
        step_run_id="wf-step",
        status="succeeded",
        outputs={"response": "Hi"},
    )
    wf_db.add_artifact(
        artifact_id="wf-artifact",
        tenant_id="tenant-wf",
        run_id=run_id,
        step_run_id="wf-step",
        type="text",
        uri="s3://bucket/wf.txt",
        metadata={"origin": "sqlite"},
    )
    wf_db.close_connection()
    return db_path


def _reset_postgres_database(config: DatabaseConfig) -> None:
    # No-op retained for backward compatibility (per-test DB is created instead)
    return None


def _postgres_counts(config: DatabaseConfig) -> tuple[int, int]:
    driver = _require_postgres_driver()
    if driver == "psycopg":
        conn = _psycopg_v3.connect(
            host=config.pg_host,
            port=config.pg_port,
            dbname=config.pg_database,
            user=config.pg_user,
            password=config.pg_password,
        )
    else:
        conn = _psycopg2.connect(
            host=config.pg_host,
            port=config.pg_port,
            database=config.pg_database,
            user=config.pg_user,
            password=config.pg_password,
        )
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM media")
            media_count = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM claims")
            claims_count = cur.fetchone()[0]
    finally:
        conn.close()
    return media_count, claims_count


@requires_postgres_driver
@pytest.mark.integration
def test_migration_cli_transfers_content_rows(sqlite_media_db: Path, temp_postgres_config: DatabaseConfig) -> None:
    backend = DatabaseBackendFactory.create_backend(temp_postgres_config)
    pg_media_db = MediaDatabase(db_path=":memory:", client_id="migration-target", backend=backend)
    pg_media_db.close_connection()

    migration_tools.migrate_sqlite_to_postgres(sqlite_media_db, temp_postgres_config, label="content", batch_size=16)

    with sqlite3.connect(sqlite_media_db) as conn:
        sqlite_media = conn.execute("SELECT COUNT(*) FROM Media").fetchone()[0]
        sqlite_claims = conn.execute("SELECT COUNT(*) FROM Claims").fetchone()[0]

    pg_media, pg_claims = _postgres_counts(temp_postgres_config)

    if pg_media != sqlite_media:
        pytest.fail(f"Expected migrated media count {sqlite_media}, got {pg_media}")
    if pg_claims != sqlite_claims:
        pytest.fail(f"Expected migrated claim count {sqlite_claims}, got {pg_claims}")

    if pg_media <= 0:
        pytest.fail(f"Expected migrated media rows to be > 0, got {pg_media}")
    if pg_claims <= 0:
        pytest.fail(f"Expected migrated claim rows to be > 0, got {pg_claims}")

    if _PG_DRIVER == "psycopg":
        conn = _psycopg_v3.connect(
            host=temp_postgres_config.pg_host,
            port=temp_postgres_config.pg_port,
            dbname=temp_postgres_config.pg_database,
            user=temp_postgres_config.pg_user,
            password=temp_postgres_config.pg_password,
        )
    else:
        conn = _psycopg2.connect(
            host=temp_postgres_config.pg_host,
            port=temp_postgres_config.pg_port,
            database=temp_postgres_config.pg_database,
            user=temp_postgres_config.pg_user,
            password=temp_postgres_config.pg_password,
        )
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT claim_text FROM claims ORDER BY id LIMIT 1")
            migrated_claim = cur.fetchone()[0]
    finally:
        conn.close()

    if migrated_claim != "Claim copied via migration":
        pytest.fail(
            f"Expected migrated claim text to round-trip, got {migrated_claim!r}"
        )
    # Cleanup temporary DB
    _drop_postgres_database(temp_postgres_config)


def _postgres_workflow_counts(config: DatabaseConfig) -> tuple[int, int, int, int]:
    driver = _require_postgres_driver()
    if driver == "psycopg":
        conn = _psycopg_v3.connect(
            host=config.pg_host,
            port=config.pg_port,
            dbname=config.pg_database,
            user=config.pg_user,
            password=config.pg_password,
        )
    else:
        conn = _psycopg2.connect(
            host=config.pg_host,
            port=config.pg_port,
            database=config.pg_database,
            user=config.pg_user,
            password=config.pg_password,
        )
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM workflows")
            defs = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM workflow_runs")
            runs = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM workflow_events")
            events = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM workflow_artifacts")
            artifacts = cur.fetchone()[0]
    finally:
        conn.close()
    return defs, runs, events, artifacts


def _sqlite_workflow_counts(path: Path) -> tuple[int, int, int, int]:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        defs = conn.execute("SELECT COUNT(*) FROM workflows").fetchone()[0]
        runs = conn.execute("SELECT COUNT(*) FROM workflow_runs").fetchone()[0]
        events = conn.execute("SELECT COUNT(*) FROM workflow_events").fetchone()[0]
        artifacts = conn.execute("SELECT COUNT(*) FROM workflow_artifacts").fetchone()[0]
    finally:
        conn.close()
    return defs, runs, events, artifacts


@requires_postgres_driver
@pytest.mark.integration
def test_migration_cli_transfers_workflow_rows(sqlite_workflows_db: Path, workflow_target: WorkflowTarget) -> None:
    config, backend = workflow_target
    with closing(sqlite3.connect(sqlite_workflows_db)) as source, source:
        source.execute("ALTER TABLE workflow_runs DROP COLUMN status_reason")
        source.execute("UPDATE workflow_runs SET cancel_requested = 'FALSE'")

    # The CLI configures the process-wide logger. Use a fresh interpreter and
    # supply its parsed arguments on stdin to keep the fixture password off argv.
    cli = subprocess.run(  # nosec B603
        [
            sys.executable, "-c",
            "import json, sys; from tldw_Server_API.app.core.DB_Management.migration_tools import main; "
            "sys.exit(main(json.load(sys.stdin)))",
        ],
        input=json.dumps([
            "--workflows-sqlite", str(sqlite_workflows_db), "--batch-size", "32",
            "--pg-host", config.pg_host, "--pg-port", str(config.pg_port),
            "--pg-database", config.pg_database, "--pg-user", config.pg_user,
            "--pg-password", config.pg_password,
        ]),
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert cli.returncode == 0, cli.stderr  # nosec B101
    assert "Completed migration of workflows database (1 definitions, 1 runs)" in cli.stderr  # nosec B101
    migrated = backend.execute("SELECT cancel_requested, status_reason FROM workflow_runs").one
    assert migrated == {"cancel_requested": False, "status_reason": None}  # nosec B101

    sqlite_counts = _sqlite_workflow_counts(sqlite_workflows_db)
    pg_counts = _postgres_workflow_counts(config)

    assert sqlite_counts == pg_counts  # nosec B101
    assert all(pg_counts)  # nosec B101


WorkflowTarget = tuple[DatabaseConfig, DatabaseBackend]


@pytest.fixture()
def workflow_target(temp_postgres_config: DatabaseConfig) -> Iterator[WorkflowTarget]:
    backend = DatabaseBackendFactory.create_backend(temp_postgres_config)
    try:
        yield temp_postgres_config, backend
    finally:
        backend.get_pool().close_all()
        _drop_postgres_database(temp_postgres_config)


@pytest.mark.integration
@pytest.mark.parametrize("populated", [False, True], ids=["fresh", "populated"])
@pytest.mark.parametrize(
    ("bad_schema", "table"),
    [
        ("DROP TABLE workflow_artifacts", "workflow_artifacts"),
        ("ALTER TABLE workflow_runs RENAME COLUMN run_id TO old_id", "workflow_runs"),
    ],
)
def test_workflow_import_preflights_schema(
    sqlite_workflows_db: Path,
    workflow_target: WorkflowTarget,
    bad_schema: str,
    table: str,
    populated: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, backend = workflow_target
    if populated:
        migration_tools.migrate_workflows_sqlite_to_postgres(sqlite_workflows_db, config)
        before = _workflow_target_rows(backend)
    with closing(sqlite3.connect(sqlite_workflows_db)) as source, source:
        source.execute("UPDATE workflows SET description = 'must not replace the destination'")
        source.execute(bad_schema)

    def unexpected_bootstrap(*args, **kwargs):
        pytest.fail("An invalid SQLite source reached PostgreSQL schema initialization")

    monkeypatch.setattr(migration_tools, "WorkflowsDatabase", unexpected_bootstrap)
    with pytest.raises(ValueError, match=table):
        migration_tools.migrate_workflows_sqlite_to_postgres(sqlite_workflows_db, config)
    if populated:
        assert _workflow_target_rows(backend) == before  # nosec B101
    else:
        assert backend.execute("SELECT to_regclass('public.workflows')").scalar is None  # nosec B101


def _workflow_target_rows(backend: DatabaseBackend) -> dict[str, list[dict]]:
    tables = (
        "workflows", "workflow_runs", "workflow_step_runs", "workflow_events", "workflow_artifacts",
        "workflow_step_attempts", "workflow_research_waits",
    )
    return {
        table: backend.execute(f'SELECT * FROM "{table}" ORDER BY 1').rows  # nosec B608
        for table in tables
    }


@pytest.mark.integration
def test_workflow_import_reads_step_tenants_from_legacy_parent_runs(
    sqlite_workflows_db: Path, workflow_target: WorkflowTarget
) -> None:
    config, backend = workflow_target
    with closing(sqlite3.connect(sqlite_workflows_db)) as source, source:
        source.execute("ALTER TABLE workflow_step_runs DROP COLUMN tenant_id")

    migration_tools.migrate_workflows_sqlite_to_postgres(sqlite_workflows_db, config)

    step = backend.execute("SELECT step_run_id, tenant_id FROM workflow_step_runs").one
    assert step == {"step_run_id": "wf-step", "tenant_id": "tenant-wf"}  # nosec B101
    with closing(sqlite3.connect(sqlite_workflows_db)) as source:
        original_columns = {row[1] for row in source.execute("PRAGMA table_info(workflow_step_runs)")}
    assert "tenant_id" not in original_columns  # nosec B101


@pytest.mark.integration
def test_workflow_import_preserves_all_target_rows_on_failure(
    sqlite_workflows_db: Path, workflow_target: WorkflowTarget
) -> None:
    config, backend = workflow_target
    migration_tools.migrate_workflows_sqlite_to_postgres(sqlite_workflows_db, config)
    with backend.transaction() as conn:
        backend.execute(
            "INSERT INTO workflow_step_attempts "
            "(attempt_id,tenant_id,run_id,step_run_id,step_id,attempt_number,status,started_at) "
            "VALUES ('attempt','tenant-wf','wf-run-source','wf-step','step-1',1,'succeeded',now())",
            connection=conn,
        )
        backend.execute(
            "INSERT INTO workflow_research_waits "
            "(wait_id,tenant_id,workflow_run_id,step_id,research_run_id,checkpoint_id,checkpoint_type,"
            "wait_status,wait_payload_json,created_at,updated_at) "
            "VALUES ('wait','tenant-wf','wf-run-source','step-1','research','check','review','waiting','{}',now(),now())",
            connection=conn,
        )
        # Schema bootstrap would recreate this index. Its DDL must also roll back.
        backend.execute("DROP INDEX idx_runs_status", connection=conn)
        # An ordinary destination constraint injects a failure on the final table.
        backend.execute(
            "ALTER TABLE workflow_artifacts ADD CONSTRAINT reject_uri CHECK (uri <> 'rejected')",
            connection=conn,
        )
    before = _workflow_target_rows(backend)
    assert all(before.values()), "Every copied and cascading table must be populated"  # nosec B101
    with closing(sqlite3.connect(sqlite_workflows_db)) as source, source:
        source.execute("UPDATE workflows SET description = 'replacement'")
        source.execute("UPDATE workflow_runs SET status = 'replacement'")
        source.execute("UPDATE workflow_step_runs SET name = 'replacement'")
        source.execute("UPDATE workflow_events SET event_type = 'replacement'")
        source.execute("UPDATE workflow_artifacts SET uri = 'rejected'")

    with pytest.raises(DatabaseError):
        migration_tools.migrate_workflows_sqlite_to_postgres(sqlite_workflows_db, config, batch_size=1)
    assert _workflow_target_rows(backend) == before  # nosec B101
    assert backend.execute("SELECT to_regclass('public.idx_runs_status')").scalar is None  # nosec B101


@pytest.mark.integration
def test_workflow_import_uses_one_source_snapshot(
    sqlite_workflows_db: Path, workflow_target: WorkflowTarget, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, backend = workflow_target
    from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend

    execute_many = PostgreSQLBackend.execute_many
    batches = []

    def copy_batch(self, query, params_list, connection=None):
        if not batches:
            # Commit a WAL writer between the first and last source table reads.
            with closing(sqlite3.connect(sqlite_workflows_db)) as writer, writer:
                assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "wal"  # nosec B101
                writer.execute("UPDATE workflow_artifacts SET uri = 'after-snapshot'")
        batches.append(len(params_list))
        return execute_many(self, query, params_list, connection=connection)

    monkeypatch.setattr(PostgreSQLBackend, "execute_many", copy_batch)
    with closing(sqlite3.connect(sqlite_workflows_db)) as source, source:
        source.execute("UPDATE workflows SET is_active = 0")
        source.execute("UPDATE workflow_runs SET cancel_requested = 1")
        source.execute(
            "INSERT INTO workflow_artifacts (artifact_id,tenant_id,run_id,uri,created_at) "
            "SELECT 'second',tenant_id,run_id,'second-uri',created_at FROM workflow_artifacts"
        )
    migration_tools.migrate_workflows_sqlite_to_postgres(sqlite_workflows_db, config, batch_size=1)
    assert max(batches) == 1  # nosec B101
    artifacts = backend.execute("SELECT artifact_id, uri FROM workflow_artifacts ORDER BY artifact_id").rows
    assert artifacts == [  # nosec B101
        {"artifact_id": "second", "uri": "second-uri"},
        {"artifact_id": "wf-artifact", "uri": "s3://bucket/wf.txt"},
    ]
    assert backend.execute("SELECT is_active FROM workflows").scalar is False  # nosec B101
    assert backend.execute("SELECT cancel_requested FROM workflow_runs").scalar is True  # nosec B101
    assert backend.execute("SELECT step_run_id FROM workflow_step_runs").scalar == "wf-step"  # nosec B101
    assert backend.execute("SELECT payload_json FROM workflow_events").scalar == {"source": "sqlite"}  # nosec B101


@pytest.mark.integration
def test_workflow_import_excludes_concurrent_destination_writers(
    sqlite_workflows_db: Path, workflow_target: WorkflowTarget, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, observer = workflow_target
    from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend

    # The observer must see existing tables even if bootstrap runs transactionally.
    WorkflowsDatabase(db_path=":memory:", backend=observer)
    execute_many = PostgreSQLBackend.execute_many
    checked = []
    driver = _psycopg_v3 if _PG_DRIVER == "psycopg" else _psycopg2

    def check_writer_locks(self, query, params_list, connection=None):
        if not checked:
            for table in ("workflows", "workflow_runs", "workflow_step_runs", "workflow_events", "workflow_artifacts"):
                # Ordinary inserts, deletes and updates first acquire this lock.
                with pytest.raises(driver.errors.LockNotAvailable):
                    with observer.transaction() as other, other.cursor() as cur:
                        cur.execute(f'LOCK TABLE "{table}" IN ROW EXCLUSIVE MODE NOWAIT')  # nosec B608
                checked.append(table)
        return execute_many(self, query, params_list, connection=connection)

    monkeypatch.setattr(PostgreSQLBackend, "execute_many", check_writer_locks)
    migration_tools.migrate_workflows_sqlite_to_postgres(sqlite_workflows_db, config)
    assert len(checked) == 5  # nosec B101
