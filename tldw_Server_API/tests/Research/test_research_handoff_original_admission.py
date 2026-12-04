"""Research handoff schema qualification and preservation across upgrades."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB

pytestmark = pytest.mark.integration


# Frozen deployed predecessor DDL, before Task 8 authority columns or marker.
LEGACY_SCHEMA = """
CREATE TABLE IF NOT EXISTS research_sessions (
    id TEXT PRIMARY KEY,
    owner_user_id TEXT NOT NULL,
    status TEXT NOT NULL,
    phase TEXT NOT NULL,
    query TEXT NOT NULL,
    source_policy TEXT NOT NULL,
    autonomy_mode TEXT NOT NULL,
    limits_json TEXT NOT NULL DEFAULT '{}',
    provider_overrides_json TEXT NOT NULL DEFAULT '{}',
    follow_up_json TEXT NOT NULL DEFAULT '{}',
    control_state TEXT NOT NULL DEFAULT 'running',
    progress_percent REAL,
    progress_message TEXT,
    active_job_id TEXT,
    latest_checkpoint_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS research_checkpoints (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    checkpoint_type TEXT NOT NULL,
    status TEXT NOT NULL,
    resolution TEXT,
    proposed_payload TEXT NOT NULL DEFAULT '{}',
    user_patch_payload TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    FOREIGN KEY(session_id) REFERENCES research_sessions(id)
);

CREATE TABLE IF NOT EXISTS research_artifacts (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    artifact_name TEXT NOT NULL,
    artifact_version INTEGER NOT NULL,
    storage_path TEXT NOT NULL,
    content_type TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    checksum TEXT NOT NULL,
    phase TEXT NOT NULL,
    job_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES research_sessions(id)
);

CREATE TABLE IF NOT EXISTS research_run_events (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    owner_user_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    event_payload_json TEXT NOT NULL,
    phase TEXT,
    job_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES research_sessions(id)
);

CREATE TABLE IF NOT EXISTS research_discovery_snapshots (
    id TEXT PRIMARY KEY,
    owner_user_id TEXT NOT NULL,
    query TEXT NOT NULL,
    request_json TEXT NOT NULL DEFAULT '{}',
    response_json TEXT NOT NULL DEFAULT '{}',
    effective_config_json TEXT NOT NULL DEFAULT '{}',
    catalog_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_chat_handoffs (
    session_id TEXT PRIMARY KEY,
    owner_user_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    launch_message_id TEXT,
    handoff_status TEXT NOT NULL,
    delivered_chat_message_id TEXT,
    delivered_notification_id INTEGER,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    delivered_at TEXT,
    FOREIGN KEY(session_id) REFERENCES research_sessions(id)
);

CREATE INDEX IF NOT EXISTS idx_research_sessions_owner
    ON research_sessions(owner_user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_research_checkpoints_session
    ON research_checkpoints(session_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_research_artifacts_session
    ON research_artifacts(session_id, artifact_name, artifact_version DESC);
CREATE INDEX IF NOT EXISTS idx_research_run_events_owner_session
    ON research_run_events(owner_user_id, session_id, id ASC);
CREATE INDEX IF NOT EXISTS idx_research_discovery_snapshots_owner_created
    ON research_discovery_snapshots(owner_user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_research_discovery_snapshots_owner_expires
    ON research_discovery_snapshots(owner_user_id, expires_at);
CREATE INDEX IF NOT EXISTS idx_research_chat_handoffs_owner_chat
    ON research_chat_handoffs(owner_user_id, chat_id, handoff_status);
"""


def _research_snapshot(path):
    with closing(sqlite3.connect(path)) as conn:
        return (
            conn.execute("SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name").fetchall(),
            conn.execute("SELECT * FROM research_sessions ORDER BY id").fetchall(),
        )


def test_current_handoff_table_loss_refuses_without_repair(tmp_path):
    path = tmp_path / "research-current.db"
    db = ResearchSessionsDB(path)
    db.create_session(
        owner_user_id="3",
        query="Keep this unrelated research",
        source_policy="balanced",
        autonomy_mode="checkpointed",
        limits_json={},
    )
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DROP TABLE research_chat_handoffs")
    before = _research_snapshot(path)

    with pytest.raises(ValueError, match="research_handoff_catalog_invalid"):
        ResearchSessionsDB(path)
    assert _research_snapshot(path) == before


@pytest.mark.parametrize(
    "damage",
    [
        "DELETE FROM research_chat_handoff_schema",
        "DROP TABLE research_chat_handoff_schema",
        "DROP TRIGGER research_handoff_update_identity",
        "DROP TRIGGER research_session_handoff_identity",
        "DROP TRIGGER research_session_handoff_replace_identity",
        "DROP INDEX idx_research_chat_handoffs_owner_chat",
        "DROP TABLE research_run_events",
        "ALTER TABLE research_sessions DROP COLUMN phase_dispatch_json",
    ],
)
def test_current_research_catalog_damage_never_repairs(tmp_path, damage):
    path = tmp_path / "current-damage.db"
    ResearchSessionsDB(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(damage)
    before = _research_snapshot(path)

    with pytest.raises(ValueError, match="research_handoff_catalog_invalid"):
        ResearchSessionsDB(path)
    assert _research_snapshot(path) == before


def _insert_legacy_session(conn):
    conn.execute("""
        INSERT INTO research_sessions (
            id, owner_user_id, status, phase, query, source_policy, autonomy_mode, created_at, updated_at
        ) VALUES ('s', '3', 'queued', 'drafting_plan', 'retained', 'balanced', 'checkpointed', 'now', 'now')
        """)


@pytest.mark.parametrize("optional_count", range(6))
def test_session_only_upgrade_retains_data_and_adds_supported_columns(tmp_path, optional_count):
    path = tmp_path / "legacy-session-only.db"
    session_sql = LEGACY_SCHEMA.split(";", 1)[0]
    optional = [
        "provider_overrides_json TEXT NOT NULL DEFAULT '{}',",
        "follow_up_json TEXT NOT NULL DEFAULT '{}',",
        "control_state TEXT NOT NULL DEFAULT 'running',",
        "progress_percent REAL,",
        "progress_message TEXT,",
    ]
    for column in optional[optional_count:]:
        session_sql = session_sql.replace(column, "")

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.row_factory = sqlite3.Row
        conn.execute(session_sql)
        _insert_legacy_session(conn)
        conn.execute("CREATE TABLE authored_notes (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        conn.execute("INSERT INTO authored_notes VALUES ('one', 'preserve independently authored content')")
        session_before = dict(conn.execute("SELECT * FROM research_sessions").fetchone())
        notes_before = conn.execute("SELECT sql FROM sqlite_master WHERE name='authored_notes'").fetchone()[0]

    ResearchSessionsDB(path)
    db = ResearchSessionsDB(path)
    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        session_after = dict(conn.execute("SELECT * FROM research_sessions").fetchone())
        assert {key: session_after[key] for key in session_before} == session_before
        assert set(session_after) - set(session_before) == {entry.split()[0] for entry in optional[optional_count:]} | {
            "phase_dispatch_json"
        }
        assert conn.execute("SELECT sql FROM sqlite_master WHERE name='authored_notes'").fetchone()[0] == notes_before
        assert [tuple(row) for row in conn.execute("SELECT * FROM authored_notes")] == [
            ("one", "preserve independently authored content")
        ]

    session = db.get_session("s")
    assert session is not None
    assert session.phase_dispatch_json == {}
    assert (
        db.compare_and_set_phase(
            session,
            phase="collecting",
            status="queued",
            control_state="running",
            active_job_id=None,
            phase_dispatch_json={"generation": "first"},
        )
        is not None
    )


def test_december_predecessor_preserves_phase_dispatch_ddl_and_data(tmp_path):
    path = tmp_path / "december-research.db"
    dispatch = {"schema_version": 1, "generation": "stored"}
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(LEGACY_SCHEMA)
        conn.execute("ALTER TABLE research_sessions ADD COLUMN phase_dispatch_json TEXT NOT NULL DEFAULT '{}'")
        _insert_legacy_session(conn)
        conn.execute(
            "UPDATE research_sessions SET phase_dispatch_json = ? WHERE id = 's'",
            (json.dumps(dispatch, sort_keys=True),),
        )
        conn.execute("""
            INSERT INTO research_run_events (session_id, owner_user_id, event_type, event_payload_json, created_at)
            VALUES ('s', '3', 'status', '{}', 'now')
            """)
        events_before = conn.execute("SELECT * FROM research_run_events").fetchall()
    before_catalog, before_sessions = _research_snapshot(path)

    db = ResearchSessionsDB(path)
    after_catalog, after_sessions = _research_snapshot(path)
    unrelated_objects = {item[1]: item for item in before_catalog if item[2] != "research_chat_handoffs"}
    assert {item[1]: item for item in after_catalog if item[1] in unrelated_objects} == unrelated_objects
    assert after_sessions == before_sessions
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT * FROM research_run_events").fetchall() == events_before
    session = db.get_session("s")
    assert session is not None
    assert session.phase_dispatch_json == dispatch


def test_legacy_handoff_null_original_is_preserved_and_identity_cannot_change(tmp_path):
    path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(LEGACY_SCHEMA)
        _insert_legacy_session(conn)
        conn.execute("""
            INSERT INTO research_chat_handoffs (
                session_id, owner_user_id, chat_id, handoff_status, created_at, updated_at
            ) VALUES ('s', '3', 'chat', 'pending', 'now', 'now')
            """)

    db = ResearchSessionsDB(path)
    handoff = db.get_chat_handoff("s")
    assert handoff is not None
    assert (handoff.chat_admission_json, handoff.chat_subject_json) == (None, None)
    with closing(sqlite3.connect(path)) as conn, conn:
        with pytest.raises(sqlite3.IntegrityError, match="identity_immutable"):
            conn.execute("UPDATE research_sessions SET owner_user_id = '4' WHERE id = 's'")
        with pytest.raises(sqlite3.IntegrityError, match="identity_immutable"):
            conn.execute("UPDATE research_chat_handoffs SET chat_admission_json = '{}' WHERE session_id = 's'")
        conn.execute("UPDATE research_sessions SET progress_message = 'ordinary progress' WHERE id = 's'")


def test_incompatible_legacy_session_constraint_refuses_without_writes(tmp_path):
    path = tmp_path / "incompatible-parent.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(
            LEGACY_SCHEMA.replace(
                "owner_user_id TEXT NOT NULL,",
                "owner_user_id TEXT NOT NULL CHECK(owner_user_id != '99'),",
                1,
            )
        )
    before = _research_snapshot(path)

    with pytest.raises(ValueError, match="research_handoff_catalog_invalid"):
        ResearchSessionsDB(path)
    assert _research_snapshot(path) == before


def test_partial_unmarked_catalog_is_not_a_session_only_predecessor(tmp_path):
    path = tmp_path / "partial-predecessor.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(LEGACY_SCHEMA)
        conn.execute("DROP TABLE research_chat_handoffs")
    before = _research_snapshot(path)

    with pytest.raises(ValueError, match="research_handoff_catalog_invalid"):
        ResearchSessionsDB(path)
    assert _research_snapshot(path) == before


def test_fresh_research_schema_and_unlinked_parent_update_remain_healthy(tmp_path):
    path = tmp_path / "fresh.db"
    db = ResearchSessionsDB(path)
    session = db.create_session(
        owner_user_id="3",
        query="healthy",
        source_policy="balanced",
        autonomy_mode="checkpointed",
        limits_json={},
    )
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE research_sessions SET owner_user_id = '4' WHERE id = ?", (session.id,))
    assert ResearchSessionsDB(path).get_session(session.id).owner_user_id == "4"


def test_handoff_round_trips_frozen_original_and_updates_delivery_status(tmp_path):
    path = tmp_path / "frozen-original.db"
    db = ResearchSessionsDB(path)
    session = db.create_session(
        owner_user_id="3",
        query="healthy",
        source_policy="balanced",
        autonomy_mode="checkpointed",
        limits_json={},
    )
    admission_json = '{"epoch": 2}'
    subject_json = '{"owner": "3"}'

    with pytest.raises(sqlite3.IntegrityError, match="research_handoff_identity_invalid"):
        db.create_chat_handoff(session_id=session.id, owner_user_id="4", chat_id="chat")
    db.create_chat_handoff(
        session_id=session.id,
        owner_user_id="3",
        chat_id="chat",
        launch_message_id="launch",
        chat_admission_json=admission_json,
        chat_subject_json=subject_json,
    )
    handoff = ResearchSessionsDB(path).mark_chat_handoff_chat_inserted(
        session.id,
        delivered_chat_message_id="completed",
    )

    assert (handoff.chat_admission_json, handoff.chat_subject_json) == (admission_json, subject_json)
    assert handoff.launch_message_id == "launch"
    assert handoff.handoff_status == "chat_inserted"
    assert handoff.delivered_chat_message_id == "completed"


@pytest.mark.parametrize(
    "replace_sql",
    [
        """
        INSERT OR REPLACE INTO research_chat_handoffs (
            session_id, owner_user_id, chat_id, handoff_status, created_at, updated_at
        ) VALUES ('s', '3', 'substitute', 'pending', 'now', 'now')
        """,
        """
        INSERT OR REPLACE INTO research_sessions (
            id, owner_user_id, status, phase, query, source_policy, autonomy_mode, created_at, updated_at
        ) VALUES ('s', '4', 'queued', 'drafting_plan', 'substitute', 'balanced', 'checkpointed', 'now', 'now')
        """,
        "UPDATE OR REPLACE research_sessions SET id = 's' WHERE id = 'other'",
    ],
    ids=["handoff-insert", "linked-session-insert", "linked-session-update"],
)
def test_replace_cannot_rebind_handoff_or_linked_session(tmp_path, replace_sql):
    path = tmp_path / "replace-identity.db"
    db = ResearchSessionsDB(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        _insert_legacy_session(conn)
        conn.execute("""
            INSERT INTO research_sessions (
                id, owner_user_id, status, phase, query, source_policy, autonomy_mode, created_at, updated_at
            ) VALUES ('other', '4', 'queued', 'drafting_plan', 'other', 'balanced', 'checkpointed', 'now', 'now')
            """)
    handoff = db.create_chat_handoff(session_id="s", owner_user_id="3", chat_id="origin")
    before = _research_snapshot(path)

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError, match="research_handoff_identity_(invalid|immutable)"):
            conn.execute(replace_sql)
    assert _research_snapshot(path) == before
    assert db.get_chat_handoff("s") == handoff
    assert db.delete_session_cascade("s")
    assert db.get_chat_handoff("s") is None


@pytest.mark.parametrize("rowid", [27, -1], ids=["positive-rowid", "sentinel-rowid"])
@pytest.mark.parametrize(
    "statement",
    [
        """
        INSERT OR REPLACE INTO research_chat_handoffs (
            rowid, session_id, owner_user_id, chat_id, handoff_status, created_at, updated_at
        ) VALUES (:rowid, 'unlinked', '4', 'new', 'pending', 'now', 'now')
        """,
        "UPDATE OR REPLACE research_chat_handoffs SET rowid = :rowid WHERE session_id = 'other'",
        "UPDATE research_chat_handoffs SET rowid = 97 WHERE session_id = 's'",
        """
        INSERT OR REPLACE INTO research_sessions (
            rowid, id, owner_user_id, status, phase, query, source_policy, autonomy_mode, created_at, updated_at
        ) VALUES (:rowid, 'new', '4', 'queued', 'drafting_plan', 'substitute', 'balanced', 'checkpointed', 'now', 'now')
        """,
        "UPDATE OR REPLACE research_sessions SET rowid = :rowid WHERE id = 'unlinked'",
        "UPDATE research_sessions SET rowid = 97 WHERE id = 's'",
    ],
    ids=[
        "handoff-insert",
        "handoff-update-conflict",
        "handoff-update-unused",
        "parent-insert",
        "parent-update-conflict",
        "parent-update-unused",
    ],
)
def test_handoff_and_parent_rowid_write_guards(tmp_path, rowid, statement):
    path = tmp_path / "rowid-identity.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(LEGACY_SCHEMA)
        _insert_legacy_session(conn)
        conn.execute("UPDATE research_sessions SET rowid = ? WHERE id = 's'", (rowid,))
        conn.executemany(
            """
            INSERT INTO research_sessions (
                id, owner_user_id, status, phase, query, source_policy, autonomy_mode, created_at, updated_at
            ) VALUES (?, '4', 'queued', 'drafting_plan', 'other', 'balanced', 'checkpointed', 'now', 'now')
            """,
            [("other",), ("unlinked",)],
        )
        conn.executemany(
            """
            INSERT INTO research_chat_handoffs (
                rowid, session_id, owner_user_id, chat_id, handoff_status, created_at, updated_at
            ) VALUES (?, ?, ?, 'origin', 'pending', 'now', 'now')
            """,
            [(rowid, "s", "3"), (41, "other", "4")],
        )
    db = ResearchSessionsDB(path)

    with closing(sqlite3.connect(path)) as conn, conn:
        # Check the identity guards independently of connection-local foreign keys.
        conn.execute("PRAGMA foreign_keys = OFF")
        with pytest.raises(sqlite3.IntegrityError, match="research_handoff_identity_(invalid|immutable)"):
            conn.execute(statement, {"rowid": rowid})
        assert conn.execute("SELECT rowid FROM research_sessions WHERE id = 's'").fetchone() == (rowid,)
        assert conn.execute("SELECT rowid FROM research_chat_handoffs WHERE session_id = 's'").fetchone() == (rowid,)
    assert db.get_chat_handoff("s").chat_id == "origin"


def test_current_catalog_opens_during_uncommitted_phase_write(tmp_path, monkeypatch):
    path = tmp_path / "held-wal-writer.db"
    db = ResearchSessionsDB(path)
    session = db.create_session(
        owner_user_id="3",
        query="healthy",
        source_policy="balanced",
        autonomy_mode="checkpointed",
        limits_json={},
    )
    connect = sqlite3.connect

    class NoWaitConnection(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            if sql == "BEGIN IMMEDIATE":
                super().execute("PRAGMA busy_timeout = 0")
            return super().execute(sql, parameters)

    def connect_without_busy_wait(database, *args, **kwargs):
        if Path(database) == path:
            return connect(database, *args, **kwargs, factory=NoWaitConnection)
        return connect(database, *args, **kwargs)

    with closing(db._connect()) as writer, writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute(
            "UPDATE research_sessions SET progress_message = 'writer pending' WHERE id = ?",
            (session.id,),
        )
        monkeypatch.setattr(sqlite3, "connect", connect_without_busy_wait)
        assert ResearchSessionsDB(path).get_session(session.id).progress_message is None

    assert ResearchSessionsDB(path).get_session(session.id).progress_message == "writer pending"


def test_failed_handoff_migration_rolls_back_ddl_and_data(tmp_path, monkeypatch):
    path = tmp_path / "migration-interrupted.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(LEGACY_SCHEMA.split(";", 1)[0])
        _insert_legacy_session(conn)
    before = _research_snapshot(path)

    def deny_final_trigger(action, object_name, *_):
        if action == sqlite3.SQLITE_CREATE_TRIGGER and object_name == "research_session_handoff_replace_identity":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    connect = sqlite3.connect
    blocked = True

    def guarded(database, *args, **kwargs):
        conn = connect(database, *args, **kwargs)
        if blocked and Path(database) == path:
            conn.set_authorizer(deny_final_trigger)
        return conn

    monkeypatch.setattr(sqlite3, "connect", guarded)
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        ResearchSessionsDB(path)

    assert _research_snapshot(path) == before
    blocked = False
    assert ResearchSessionsDB(path).get_session("s").query == "retained"


def test_concurrent_research_openers_converge_on_one_migration(tmp_path, monkeypatch):
    path = tmp_path / "migration-race.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute(LEGACY_SCHEMA.split(";", 1)[0])
        _insert_legacy_session(conn)

    begin_migration = Barrier(2, timeout=5)

    def synchronize_write_lock(statement):
        if statement == "BEGIN IMMEDIATE":
            begin_migration.wait()

    connect = sqlite3.connect

    def synchronized(database, *args, **kwargs):
        conn = connect(database, *args, **kwargs)
        if Path(database) == path:
            conn.set_trace_callback(synchronize_write_lock)
        return conn

    monkeypatch.setattr(sqlite3, "connect", synchronized)
    with ThreadPoolExecutor(max_workers=2) as workers:
        openers = [workers.submit(ResearchSessionsDB, path) for _ in range(2)]
        for opener in openers:
            assert opener.result(timeout=10).get_session("s").query == "retained"
    assert not begin_migration.broken
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT singleton, version FROM research_chat_handoff_schema").fetchall() == [(1, 1)]


# These two differences from the frozen predecessor are the stock version-1
# schema produced by the upstream storage-lifetime migration on a fresh file.
STOCK_BASE_SCHEMA = LEGACY_SCHEMA.replace(
    "    provider_overrides_json TEXT NOT NULL DEFAULT '{}',",
    "    provider_overrides_json TEXT NOT NULL DEFAULT '{}',\n"
    "    phase_dispatch_json TEXT NOT NULL DEFAULT '{}',",
)


@pytest.fixture
def stock_research_v1(tmp_path):
    path = tmp_path / "stock-research-v1.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(STOCK_BASE_SCHEMA)
        conn.execute("CREATE TABLE IF NOT EXISTS research_schema_version (id INTEGER PRIMARY KEY, version INTEGER NOT NULL)")
        conn.execute("INSERT INTO research_schema_version (id, version) VALUES (1, 1)")
        _insert_legacy_session(conn)
        conn.execute("UPDATE research_sessions SET phase_dispatch_json = '{\"pending\": true}' WHERE id = 's'")
        conn.execute("""
            INSERT INTO research_chat_handoffs (session_id, owner_user_id, chat_id, handoff_status, created_at, updated_at)
            VALUES ('s', '3', 'legacy-chat', 'pending', 'now', 'now')
            """)
    return path


def test_stock_research_v1_adds_workspace_and_handoff_authority(stock_research_v1):
    path = stock_research_v1
    before_catalog, before_rows = _research_snapshot(path)
    db = ResearchSessionsDB(path)
    after_catalog, after_rows = _research_snapshot(path)

    old_objects = {item[1]: item for item in before_catalog if item[1] != "research_chat_handoffs"}
    assert {item[1]: item for item in after_catalog if item[1] in old_objects} == old_objects
    assert after_rows == before_rows
    assert db.get_session("s").phase_dispatch_json == {"pending": True}
    handoff = db.get_chat_handoff("s")
    assert (handoff.chat_id, handoff.chat_admission_json, handoff.chat_subject_json) == ("legacy-chat", None, None)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT * FROM research_schema_version").fetchall() == [(1, 2)]
        assert conn.execute("SELECT * FROM research_chat_handoff_schema").fetchall() == [(1, 1)]


@pytest.mark.parametrize(
    "damage",
    [
        "DROP TABLE research_schema_version",
        "DELETE FROM research_schema_version",
        "UPDATE research_schema_version SET version = 2",
        "INSERT INTO research_schema_version VALUES (2, 1)",
        "ALTER TABLE research_schema_version ADD COLUMN unexpected TEXT",
        "DROP INDEX idx_research_artifacts_session",
        "DROP TABLE research_run_events",
        "ALTER TABLE research_sessions DROP COLUMN phase_dispatch_json",
    ],
)
def test_damaged_base_only_catalog_never_repairs(stock_research_v1, damage):
    path = stock_research_v1
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(damage)
    before = _research_snapshot(path)
    with pytest.raises(ValueError, match="research_handoff_catalog_invalid"):
        ResearchSessionsDB(path)
    assert _research_snapshot(path) == before


@pytest.mark.parametrize(
    "damage",
    [
        "DROP TABLE research_schema_version",
        "DELETE FROM research_schema_version",
        "UPDATE research_schema_version SET version = 1",
        "DROP TABLE research_workspace_launches",
    ],
)
def test_current_handoff_requires_intact_stock_base_marker(stock_research_v1, damage):
    path = stock_research_v1
    ResearchSessionsDB(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(damage)
    before = _research_snapshot(path)
    with pytest.raises(ValueError, match="research_handoff_catalog_invalid"):
        ResearchSessionsDB(path)
    assert _research_snapshot(path) == before


def test_session_only_partial_nullable_shape_is_not_supported(tmp_path):
    path = tmp_path / "unexpected-nullable.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(LEGACY_SCHEMA.split(";", 1)[0].replace("status TEXT NOT NULL,", "status TEXT,", 1))
    before = _research_snapshot(path)
    with pytest.raises(ValueError, match="research_handoff_catalog_invalid"):
        ResearchSessionsDB(path)
    assert _research_snapshot(path) == before
