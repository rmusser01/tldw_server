"""Exercise the documented Persona cutover with durable legacy and destination stores."""

import json
import sqlite3

import pytest

from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB, Personalization_DB
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB, SemanticMemory, UsageEvent
from tldw_Server_API.app.core.Persona import memory_integration as memory

OWNER = "731"
PERSONA = "sample-reader"


@pytest.fixture
def legacy(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "stores"))
    db = PersonalizationDB.for_user(OWNER)
    db.update_profile(OWNER, enabled=1)
    return db


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def destination(request, legacy, monkeypatch):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    monkeypatch.setattr(ChaChaNotes_DB, "get_content_backend", lambda _config: backend)
    db = ChaChaNotes_DB.CharactersRAGDB(DatabasePaths.get_chacha_db_path(OWNER), client_id=OWNER)
    try:
        yield db
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def backfill(**kwargs):
    return memory.backfill_persona_memory_from_legacy(user_id=OWNER, persona_id=PERSONA, **kwargs)


def read_contents(read_mode, monkeypatch):
    monkeypatch.setattr(memory, "_get_persona_memory_read_mode", lambda: read_mode)
    return [
        row.content for row in memory.retrieve_top_memories(user_id=OWNER, persona_id=PERSONA, query_text="", top_k=10)
    ]


def entries(db):
    rows = db.list_persona_memory_entries(
        user_id=OWNER, persona_id=PERSONA, include_archived=True, include_deleted=True
    )
    return {row["content"]: row for row in rows}


def test_hidden_memory_stays_out_of_ordinary_reads_after_cutover(legacy, destination, monkeypatch):
    legacy.add_semantic_memory(SemanticMemory(OWNER, "Yarrow"))
    hidden = legacy.add_semantic_memory(SemanticMemory(OWNER, "Cedar"))
    legacy.update_memory(hidden, OWNER, hidden=True)
    assert read_contents("legacy_only", monkeypatch) == ["Yarrow"]  # nosec B101

    result = backfill()
    assert result.completed and result.inserted_semantic == 2  # nosec B101
    assert read_contents("chacha_only", monkeypatch) == ["Yarrow"]  # nosec B101
    stored = entries(destination)
    assert stored["Cedar"]["archived"] and not stored["Yarrow"]["archived"]  # nosec B101
    assert backfill().skipped_semantic == 2  # nosec B101
    assert entries(destination) == stored  # nosec B101


def test_replay_repairs_old_visibility_and_preserves_destination_edits(legacy, destination, monkeypatch):
    ids = {
        text: legacy.add_semantic_memory(SemanticMemory(OWNER, text))
        for text in ("old copy", "archived", "deleted", "live")
    }
    backfill()
    before = entries(destination)
    owner_scope = {"user_id": OWNER, "persona_id": PERSONA}
    destination.update_persona_memory_entry(
        entry_id=before["old copy"]["id"], update_data={"content": "edited"}, **owner_scope
    )
    destination.set_persona_memory_archived(entry_id=before["archived"]["id"], **owner_scope)
    destination.soft_delete_persona_memory_entry(entry_id=before["deleted"]["id"], **owner_scope)
    legacy.update_memory(ids["old copy"], OWNER, hidden=True)
    legacy.update_memory(ids["deleted"], OWNER, hidden=True)
    old = entries(destination)

    assert backfill().skipped_semantic == 4  # nosec B101
    assert read_contents("chacha_only", monkeypatch) == ["live"]  # nosec B101
    repaired = entries(destination)
    assert repaired["edited"]["id"] == old["edited"]["id"] and repaired["edited"]["archived"]  # nosec B101
    assert all(repaired[key] == old[key] for key in ("archived", "deleted", "live"))  # nosec B101
    backfill()
    assert entries(destination) == repaired  # nosec B101


@pytest.mark.parametrize("phase,good_batches", [("semantic", 1), ("usage_events", 3)])
def test_partial_native_batch_retries_from_last_successful_checkpoint(legacy, phase, good_batches):
    for index in range(5):
        legacy.add_semantic_memory(SemanticMemory(OWNER, f"memory {index}"))
        legacy.insert_usage_event(UsageEvent(OWNER, "opened", f"item {index}"))

    checkpoint = None
    for _ in range(good_batches):
        result = backfill(batch_size=2, checkpoint=checkpoint)
        assert not result.completed  # nosec B101
        checkpoint = result.next_checkpoint
    path = DatabasePaths.get_chacha_db_path(OWNER)
    with sqlite3.connect(path) as conn:
        old_count = conn.execute("SELECT COUNT(*) FROM persona_memory_entries").fetchone()[0]
        conn.execute("CREATE TABLE fixture_limit (stop_at INTEGER)")
        conn.execute("INSERT INTO fixture_limit VALUES (?)", (old_count + 1,))
        conn.execute("""CREATE TRIGGER stop_during_backfill BEFORE INSERT ON persona_memory_entries
            WHEN (SELECT COUNT(*) FROM persona_memory_entries) = (SELECT stop_at FROM fixture_limit)
            BEGIN SELECT RAISE(ABORT, 'temporary fixture interruption'); END""")

    with pytest.raises(RuntimeError, match="backfill"):
        backfill(batch_size=2, checkpoint=checkpoint)
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM persona_memory_entries").fetchone()[0] == old_count + 1  # nosec B101
        conn.execute("DROP TRIGGER stop_during_backfill")

    result = backfill(batch_size=2, checkpoint=checkpoint)
    assert getattr(result, f"processed_{phase}") == 2  # nosec B101
    assert getattr(result, f"inserted_{phase}") == getattr(result, f"skipped_{phase}") == 1  # nosec B101
    while not result.completed:
        result = backfill(batch_size=2, checkpoint=result.next_checkpoint)
    assert result.next_checkpoint["semantic_offset"] == result.next_checkpoint["events_offset"] == 5  # nosec B101
    with sqlite3.connect(path) as conn:
        assert dict(conn.execute("SELECT memory_type, COUNT(*) FROM persona_memory_entries GROUP BY memory_type")) == {  # nosec B101
            "legacy_semantic": 5,
            "legacy_usage_event": 5,
        }
    replay = backfill()
    assert replay.completed and replay.skipped_semantic == replay.skipped_usage_events == 5  # nosec B101
    assert replay.inserted_semantic == replay.inserted_usage_events == 0  # nosec B101


def test_unavailable_destination_profile_cannot_finish_an_enabled_cutover(legacy, monkeypatch):
    legacy.add_semantic_memory(SemanticMemory(OWNER, "one memory"))

    def unavailable(*_args, **_kwargs):
        raise ChaChaNotes_DB.CharactersRAGDBError("temporary destination error")

    with monkeypatch.context() as fault:
        fault.setattr(ChaChaNotes_DB.CharactersRAGDB, "create_persona_profile", unavailable)
        with pytest.raises(RuntimeError, match="backfill"):
            backfill()
    assert backfill().inserted_semantic == 1  # nosec B101


@pytest.mark.parametrize("source", ["semantic", "usage"])
@pytest.mark.parametrize("old_checkpoint", [False, True], ids=["current", "offset-only"])
def test_resume_after_deleting_a_processed_source_row(legacy, monkeypatch, source, old_checkpoint):
    # Use the same historical timestamp spelling for every row, across several pages.
    monkeypatch.setattr(Personalization_DB, "_utcnow_iso", lambda: "2025-06-01T12:00:00Z")
    source_ids = {}
    for n in range(5):
        label = f"item {n}"
        if source == "semantic":
            source_ids[label] = legacy.add_semantic_memory(SemanticMemory(OWNER, label))
        else:
            source_ids[label] = legacy.insert_usage_event(UsageEvent(OWNER, "opened", label, tags=["reader"]))

    def stored_labels(conn):
        contents = conn.execute("SELECT content FROM persona_memory_entries WHERE user_id = ?", (OWNER,))
        return [row[0] if source == "semantic" else json.loads(row[0])["resource_id"] for row in contents]

    first = backfill(batch_size=2)
    assert not first.completed  # nosec B101
    checkpoint = json.loads(json.dumps(first.next_checkpoint))
    cursor = checkpoint["semantic_after" if source == "semantic" else "events_after"]
    assert cursor[0] == "2025-06-01T12:00:00Z"  # nosec B101
    if old_checkpoint:
        checkpoint = {key: value for key, value in checkpoint.items() if key.endswith("_offset")}
    destination_path = DatabasePaths.get_chacha_db_path(OWNER)
    with sqlite3.connect(destination_path) as conn:
        copied = stored_labels(conn)
        assert len(copied) == 2  # nosec B101
        conn.execute("""CREATE TRIGGER fixture_storage_outage BEFORE INSERT ON persona_memory_entries
            BEGIN SELECT RAISE(ABORT, 'fixture storage outage'); END""")

    with pytest.raises(RuntimeError, match="backfill"):
        backfill(batch_size=2, checkpoint=checkpoint)
    removed_id = source_ids[copied[0]] if old_checkpoint else cursor[1]
    if source == "semantic":
        legacy.delete_memory(removed_id, OWNER)
    else:
        with sqlite3.connect(legacy.db_path) as conn:
            conn.execute("DELETE FROM usage_events WHERE user_id = ? AND id = ?", (OWNER, removed_id))
    with sqlite3.connect(destination_path) as conn:
        conn.execute("DROP TRIGGER fixture_storage_outage")

    inserted = skipped = 0
    for _ in range(5):
        result = backfill(batch_size=2, checkpoint=checkpoint)
        inserted += result.inserted_semantic + result.inserted_usage_events
        skipped += result.skipped_semantic + result.skipped_usage_events
        if result.completed:
            break
        checkpoint = json.loads(json.dumps(result.next_checkpoint))
    assert result.completed  # nosec B101
    assert (inserted, skipped) == (3, int(old_checkpoint))  # nosec B101
    with sqlite3.connect(destination_path) as conn:
        # Even the deleted source row was already durably copied. Only new rows may be inserted.
        assert sorted(stored_labels(conn)) == sorted(source_ids)  # nosec B101


def test_hidden_empty_source_repairs_existing_copy_and_skips_an_empty_new_row(legacy, destination, monkeypatch):
    copied = legacy.add_semantic_memory(SemanticMemory(OWNER, "previous text"))
    backfill()
    legacy.update_memory(copied, OWNER, content="", hidden=True)
    new = legacy.add_semantic_memory(SemanticMemory(OWNER, ""))
    legacy.update_memory(new, OWNER, hidden=True)

    result = backfill()
    assert result.completed and result.skipped_semantic == 2  # nosec B101
    assert not read_contents("chacha_only", monkeypatch)  # nosec B101
    stored = entries(destination)
    assert list(stored) == ["previous text"] and stored["previous text"]["archived"]  # nosec B101


@pytest.mark.parametrize("entry_type", ["legacy_semantic", "legacy_usage_event"])
def test_different_persona_entry_is_not_a_completed_retry(legacy, destination, entry_type):
    if entry_type == "legacy_semantic":
        source_id = legacy.add_semantic_memory(SemanticMemory(OWNER, "record"))
    else:
        source_id = legacy.insert_usage_event(UsageEvent(OWNER, "opened", "item"))
    other = destination.create_persona_profile({"id": "other-persona", "user_id": OWNER, "name": "Other"})
    entry_id = memory._deterministic_backfill_entry_id(entry_type, OWNER, PERSONA, source_id)
    destination.add_persona_memory_entry(
        {
            "id": entry_id,
            "user_id": OWNER,
            "persona_id": other,
            "memory_type": entry_type,
            "content": "other record",
        }
    )

    with pytest.raises(RuntimeError, match="backfill"):
        backfill()
    assert not entries(destination)  # nosec B101
    assert (
        destination.get_persona_memory_entry_by_id(entry_id=entry_id, user_id=OWNER, persona_id=other)["content"]
        == "other record"
    )  # nosec B101
