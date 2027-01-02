import sqlite3
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Personalization.companion_user_ids import resolve_companion_storage_user_id
from tldw_Server_API.app.core.Personalization.companion_context import load_companion_context
from tldw_Server_API.app.core.config import settings


pytestmark = pytest.mark.unit


@pytest.fixture()
def companion_context_env(monkeypatch, tmp_path):
    base_dir = tmp_path / "user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    prev_base_dir = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("TEST_MODE", "1")
    try:
        yield Path(base_dir)
    finally:
        if prev_base_dir is not None:
            settings.USER_DB_BASE_DIR = prev_base_dir
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass


def test_load_companion_context_returns_compact_knowledge_and_explicit_activity(
    companion_context_env,
):
    user_id = "71"
    db = PersonalizationDB(str(DatabasePaths.get_personalization_db_path(user_id)))
    db.update_profile(user_id, enabled=1)
    db.upsert_companion_knowledge_card(
        user_id=user_id,
        card_type="project_focus",
        title="Current focus",
        summary="Recent explicit activity clusters around 'pytest'.",
        evidence=[{"source_id": "reading-1"}],
        score=0.9,
        status="active",
    )
    db.insert_companion_activity_event(
        user_id=user_id,
        event_type="reading_item_saved",
        source_type="reading_item",
        source_id="reading-1",
        surface="api.reading",
        dedupe_key="reading.save:reading-1",
        tags=["pytest"],
        provenance={"capture_mode": "explicit", "route": "/api/v1/reading/save"},
        metadata={"title": "Pytest Patterns"},
    )
    db.insert_companion_activity_event(
        user_id=user_id,
        event_type="companion_reflection_generated",
        source_type="companion_reflection",
        source_id="daily:2026-03-10",
        surface="jobs.companion",
        dedupe_key="companion.reflection:daily:2026-03-10",
        provenance={"generated_at": "2026-03-10T05:00:00Z"},
        metadata={"title": "Daily reflection"},
    )

    payload = load_companion_context(user_id=user_id)

    assert payload["card_count"] == 1
    assert payload["activity_count"] == 1
    assert payload["knowledge_lines"] == [
        "- Current focus: Recent explicit activity clusters around 'pytest'."
    ]
    assert payload["activity_lines"] == [
        "- Pytest Patterns (reading item saved)"
    ]


def test_load_companion_context_uses_resolved_storage_user_id_for_text_users(monkeypatch):
    class _FakeDB:
        def get_or_create_profile(self, user_id_value):
            assert user_id_value == "user-alpha"
            return {"enabled": 0}

    opened_user_ids: list[str] = []

    def _fake_for_user(cls, user_id_value):
        opened_user_ids.append(str(user_id_value))
        return _FakeDB()

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Personalization.companion_context.PersonalizationDB.for_user",
        classmethod(_fake_for_user),
    )

    payload = load_companion_context(user_id="user-alpha")

    assert payload == {
        "knowledge_lines": [],
        "activity_lines": [],
        "card_count": 0,
        "activity_count": 0,
    }
    assert opened_user_ids == [resolve_companion_storage_user_id("user-alpha")]


def test_load_companion_context_returns_empty_when_profile_disabled(companion_context_env):
    user_id = "72"
    db = PersonalizationDB(str(DatabasePaths.get_personalization_db_path(user_id)))
    db.update_profile(user_id, enabled=0)
    db.upsert_companion_knowledge_card(
        user_id=user_id,
        card_type="project_focus",
        title="Current focus",
        summary="Should not be returned.",
        evidence=[],
        score=0.1,
        status="active",
    )

    payload = load_companion_context(user_id=user_id)

    assert payload == {
        "knowledge_lines": [],
        "activity_lines": [],
        "card_count": 0,
        "activity_count": 0,
    }


def test_load_companion_context_returns_empty_for_recoverable_db_errors(
    companion_context_env,
    monkeypatch,
):
    user_id = "73"
    db = PersonalizationDB(str(DatabasePaths.get_personalization_db_path(user_id)))
    db.update_profile(user_id, enabled=1)

    def _raise_sqlite_error(self, user_id_value):
        raise sqlite3.OperationalError("database is busy")

    monkeypatch.setattr(PersonalizationDB, "get_or_create_profile", _raise_sqlite_error)

    payload = load_companion_context(user_id=user_id)

    assert payload == {
        "knowledge_lines": [],
        "activity_lines": [],
        "card_count": 0,
        "activity_count": 0,
    }


def test_load_companion_context_does_not_suppress_unexpected_errors(
    companion_context_env,
    monkeypatch,
):
    user_id = "74"
    db = PersonalizationDB(str(DatabasePaths.get_personalization_db_path(user_id)))
    db.update_profile(user_id, enabled=1)

    def _raise_runtime_error(self, user_id_value):
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(PersonalizationDB, "get_or_create_profile", _raise_runtime_error)

    with pytest.raises(RuntimeError, match="unexpected failure"):
        load_companion_context(user_id=user_id)


def test_companion_filters_strip_unicode_spaces_before_limiting(companion_context_env):
    """Unicode-padded reflection markers must not displace explicit captures."""
    db = PersonalizationDB.for_path(companion_context_env / "spaces.db")
    for key, source, event, mode in [
        ("saved", "note", "note_saved", "\u2003Explicit\u3000"),
        ("reflected", "companion_reflection\u00a0", "note_seen", "explicit"),
        ("generated", "note", "\u202fcompanion_reflection_generated", "explicit"),
    ]:
        db.insert_companion_activity_event(
            user_id="1",
            source_type=source,
            event_type=event,
            source_id=key,
            surface="notes",
            dedupe_key=key,
            provenance={"capture_mode": mode},
        )
    goal = db.create_companion_goal(
        user_id="1", title="Reading", description=None, goal_type="manual", status="\u2002paused"
    )
    assert [row["source_id"] for row in db.list_explicit_companion_activity("1", limit=1)] == ["saved"]
    assert [row["source_id"] for row in db.list_companion_reflections("1", limit=1)] == ["reflected"]
    assert [row["id"] for row in db.list_companion_context_goals("1", limit=1)] == [goal]


def test_context_limits_eligible_rows_before_decoding(companion_context_env, monkeypatch):
    db = PersonalizationDB.for_path(companion_context_env / "windows.db")
    db.update_profile("1", enabled=1)
    source_id = db.insert_companion_activity_event(
        user_id="1",
        source_type="note",
        event_type="note_saved",
        source_id="source",
        surface="notes",
        dedupe_key="source",
        provenance={"capture_mode": "\tExplicit "},
        metadata={"title": "Atlas"},
    )
    db.insert_companion_activity_events_bulk(
        user_id="1",
        events=[
            {
                "source_type": "companion_reflection" if i % 4 in (1, 3) else "note",
                "event_type": "companion_reflection_generated" if i % 4 in (2, 3) else "note_seen",
                "source_id": str(i),
                "surface": "background",
                "dedupe_key": str(i),
                "provenance": {"capture_mode": "explicit" if i % 4 else "implicit"},
            }
            for i in range(60)
        ],
    )
    with db.transaction(immediate=True) as conn:
        conn.execute("UPDATE companion_activity_events SET provenance_json = 'invalid' WHERE dedupe_key = '0'")
        conn.executemany(
            """
            INSERT INTO companion_goals
                (id, user_id, title, goal_type, config_json, progress_json, status, created_at, updated_at)
            VALUES (?, '1', 'Atlas', 'manual', ?, '{}', ?, '2026-01-01', ?)
            """,
            [(f"archived-{i}", "invalid", "completed", "2026-03-01") for i in range(10_000)]
            + [
                (f"goal-{i}", "{}" if i < 12 else "invalid", "paused" if i % 2 else "active", "2026-02-01")
                for i in range(16)
            ],
        )

    statements = []
    connect = db._connect

    def traced_connection():
        connection = connect()
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(db, "_connect", traced_connection)
    context = load_companion_context(db=db, user_id="1", query="Atlas", max_goals=20, include_candidates=True)
    assert context["goal_ids"] == [f"goal-{i}" for i in range(12)]
    assert context["activity_ids"] == [source_id]
    assert not any("COUNT(" in sql.upper() for sql in statements)
    for table, window in (
        ("companion_goals", 12),
        ("companion_knowledge_cards", 12),
        ("companion_activity_events", 18),
    ):
        reads = [sql for sql in statements if f"FROM {table}" in sql]
        assert len(reads) == 1
        assert f"LIMIT {window}" in reads[0]


def test_evidence_lookups_use_bounded_batches_and_skip_empty_calls(tmp_path, monkeypatch):
    db = PersonalizationDB.for_path(tmp_path / "evidence.db")
    ids = db.insert_companion_activity_events_bulk(
        user_id="owner",
        events=[
            {
                "source_type": "note",
                "event_type": "note_saved",
                "source_id": str(i),
                "surface": "notes",
                "dedupe_key": str(i),
            }
            for i in range(501)
        ],
    )
    operations = []
    connect = db._connect

    def traced_connection():
        operations.append("connect")
        connection = connect()
        connection.set_trace_callback(operations.append)
        return connection

    monkeypatch.setattr(db, "_connect", traced_connection)
    assert db.get_companion_activity_events_by_ids("owner", []) == []
    assert db.get_companion_knowledge_cards_by_ids("owner", []) == []
    assert db.get_companion_goals_by_ids("owner", []) == []
    assert operations == []
    items = db.get_companion_activity_events_by_ids("owner", [*reversed(ids), ids[0]])
    assert [row["id"] for row in items] == ids[::-1]
    assert operations.count("connect") == 1
    assert len([op for op in operations if "CROSS JOIN companion_activity_events" in op]) == 2
