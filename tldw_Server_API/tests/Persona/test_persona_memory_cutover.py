"""Exercise the documented Persona cutover with durable legacy and destination stores."""

import json
import sqlite3

import pytest

from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB, Personalization_DB
from tldw_Server_API.app.core.DB_Management.backends.base import UniqueConstraintError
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
        backend = request.getfixturevalue("pg_restricted_backend")
    monkeypatch.setattr(ChaChaNotes_DB, "get_content_backend", lambda _config: backend)
    db = ChaChaNotes_DB.CharactersRAGDB(DatabasePaths.get_chacha_db_path(OWNER), client_id=OWNER, owner_user_id=OWNER)
    try:
        yield db
    finally:
        db.close_all_connections()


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
    warnings = []
    sink_id = memory.logger.add(warnings.append, level="WARNING", filter=memory.__name__)

    def unavailable(*_args, **_kwargs):
        raise ChaChaNotes_DB.CharactersRAGDBError("temporary destination error")

    try:
        with monkeypatch.context() as fault:
            fault.setattr(ChaChaNotes_DB.CharactersRAGDB, "create_persona_profile", unavailable)
            with pytest.raises(RuntimeError, match="Destination persona profile is unavailable for backfill"):
                backfill()
    finally:
        memory.logger.remove(sink_id)

    assert len(warnings) == 1  # nosec B101
    record = warnings[0].record
    assert record["message"] == "Persona memory backfill failed"  # nosec B101
    assert record["extra"]["user_id"] == OWNER  # nosec B101
    assert record["extra"]["persona_id"] == PERSONA  # nosec B101
    assert record["extra"]["exception_type"] == "_PersonaMemoryBackfillError"  # nosec B101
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


def test_is_unique_entry_conflict_handles_redacted_backend_unique_errors():
    wrapped = ChaChaNotes_DB.CharactersRAGDBError("insert failed")
    wrapped.__cause__ = UniqueConstraintError("PostgreSQL query execution failed")

    assert memory._is_unique_entry_conflict(UniqueConstraintError("PostgreSQL query execution failed"))  # nosec B101
    assert memory._is_unique_entry_conflict(UniqueConstraintError("SQLite query execution failed"))  # nosec B101
    assert memory._is_unique_entry_conflict(wrapped)  # nosec B101
    assert memory._is_unique_entry_conflict(
        sqlite3.IntegrityError("UNIQUE constraint failed: persona_memory_entries.id")
    )  # nosec B101
    assert memory._is_unique_entry_conflict(
        RuntimeError('duplicate key value violates unique constraint "persona_memory_entries_pkey"')
    )  # nosec B101
    assert not memory._is_unique_entry_conflict(
        ChaChaNotes_DB.CharactersRAGDBError("PostgreSQL query execution failed")
    )  # nosec B101


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "wrapped-cause"])
def test_backfill_replay_accepts_redacted_postgres_unique_constraint_error(legacy, monkeypatch, wrapped):
    source_id = legacy.add_semantic_memory(SemanticMemory(OWNER, "Pine"))
    assert backfill().inserted_semantic == 1  # nosec B101
    legacy.update_memory(source_id, OWNER, hidden=True)

    def raise_redacted_conflict(*_args, **_kwargs):
        conflict = UniqueConstraintError("PostgreSQL query execution failed")
        if wrapped:
            raise ChaChaNotes_DB.CharactersRAGDBError("insert failed") from conflict
        raise conflict

    with monkeypatch.context() as fault:
        fault.setattr(ChaChaNotes_DB.CharactersRAGDB, "add_persona_memory_entry", raise_redacted_conflict)
        replay = backfill()

    assert replay.completed and replay.inserted_semantic == 0 and replay.skipped_semantic == 1  # nosec B101
    db = ChaChaNotes_DB.CharactersRAGDB(DatabasePaths.get_chacha_db_path(OWNER), client_id=OWNER)
    try:
        stored = entries(db)
        assert stored["Pine"]["archived"]  # nosec B101
    finally:
        db.close_all_connections()


def test_backfill_preserves_archive_failure_message_and_logs_warning(legacy, monkeypatch):
    source_id = legacy.add_semantic_memory(SemanticMemory(OWNER, "Hidden pine"))
    assert backfill().inserted_semantic == 1  # nosec B101
    legacy.update_memory(source_id, OWNER, hidden=True)

    warnings = []
    sink_id = memory.logger.add(warnings.append, level="WARNING", filter=memory.__name__)
    try:
        with monkeypatch.context() as fault:
            fault.setattr(ChaChaNotes_DB.CharactersRAGDB, "set_persona_memory_archived", lambda *_a, **_kw: False)
            with pytest.raises(RuntimeError, match="Could not archive the existing destination memory for backfill"):
                backfill()
    finally:
        memory.logger.remove(sink_id)

    assert len(warnings) == 1  # nosec B101
    record = warnings[0].record
    assert record["message"] == "Persona memory backfill failed"  # nosec B101
    assert record["extra"]["user_id"] == OWNER  # nosec B101
    assert record["extra"]["persona_id"] == PERSONA  # nosec B101
    assert record["extra"]["exception_type"] == "_PersonaMemoryBackfillError"  # nosec B101


def test_backfill_sanitizes_unexpected_error_and_logs_structured_warning(legacy, monkeypatch):
    legacy.add_semantic_memory(SemanticMemory(OWNER, "Sensitive fault"))
    warnings = []
    sink_id = memory.logger.add(warnings.append, level="WARNING", filter=memory.__name__)

    def explode(*_args, **_kwargs):
        raise ChaChaNotes_DB.CharactersRAGDBError("secret-token-999 at /private/chacha.db")

    try:
        with monkeypatch.context() as fault:
            fault.setattr(ChaChaNotes_DB.CharactersRAGDB, "add_persona_memory_entry", explode)
            with pytest.raises(RuntimeError) as exc_info:
                backfill()
    finally:
        memory.logger.remove(sink_id)

    assert str(exc_info.value) == (
        "Persona memory backfill failed (CharactersRAGDBError). Retry from the last successful checkpoint."
    )  # nosec B101
    assert len(warnings) == 1  # nosec B101
    record = warnings[0].record
    rendered = str(warnings[0])
    assert record["message"] == "Persona memory backfill failed"  # nosec B101
    assert record["extra"]["exception_type"] == "CharactersRAGDBError"  # nosec B101
    assert record["extra"]["user_id"] == OWNER  # nosec B101
    assert record["extra"]["persona_id"] == PERSONA  # nosec B101
    assert "secret-token-999" not in rendered  # nosec B101
    assert "/private/chacha.db" not in rendered  # nosec B101


@pytest.fixture
def dual_turn(monkeypatch):
    monkeypatch.setattr(memory, "_get_persona_memory_write_mode", lambda: "dual_write")
    monkeypatch.setattr(memory, "_get_persona_memory_read_mode", lambda: "chacha_first_fallback_legacy")
    return {
        "user_id": OWNER,
        "persona_id": PERSONA,
        "session_id": "cutover-session",
        "runtime_mode": "persistent_scoped",
        "scope_snapshot_id": "scope-a",
        "role": "assistant",
        "turn_type": "reply",
        "store_as_memory": True,
        "content": "Unique cutover marker.",
        "metadata": {"sequence": 3},
    }


def _turn_counts(legacy, destination):
    rows = destination.list_persona_memory_entries(
        user_id=OWNER, persona_id=PERSONA, include_archived=True, include_deleted=True
    )
    return (
        len(legacy.list_recent_events(OWNER)),
        legacy.memory_counts(OWNER),
        sorted(row["memory_type"] for row in rows),
    )


@pytest.mark.parametrize("failed", ["legacy", "chacha"])
def test_dual_write_cannot_report_partial_success_as_persisted(legacy, destination, dual_turn, failed, monkeypatch):
    def fail(**kwargs):
        if failed == "legacy":
            raise sqlite3.OperationalError("unavailable")
        return False

    with monkeypatch.context() as fault:
        fault.setattr(memory, f"_write_{failed}_persona_turn", fail)
        assert memory.persist_persona_turn(**dual_turn) is False  # nosec B101
        if failed == "legacy":
            assert _turn_counts(legacy, destination) == (0, 0, ["summary", "usage_event"])  # nosec B101
        else:
            assert _turn_counts(legacy, destination) == (1, 1, [])  # nosec B101


@pytest.mark.parametrize("failed", ["legacy", "chacha"])
def test_dual_replay_keeps_one_copy_per_destination(legacy, destination, dual_turn, failed, monkeypatch):
    with monkeypatch.context() as fault:
        fault.setattr(memory, f"_write_{failed}_persona_turn", lambda **kwargs: False)
        result = memory.persist_persona_turn_result(**dual_turn)
        assert result.partial and not result.persisted  # nosec B101
        assert result.legacy_ok == (failed != "legacy")  # nosec B101
        assert result.chacha_ok == (failed != "chacha")  # nosec B101

    for _ in range(2):
        assert memory.persist_persona_turn(**dual_turn, turn_id=result.turn_id) is True  # nosec B101
    assert _turn_counts(legacy, destination) == (1, 1, ["summary", "usage_event"])  # nosec B101
    assert (
        read_contents("legacy_only", monkeypatch) == read_contents("chacha_only", monkeypatch) == [dual_turn["content"]]
    )  # nosec B101
    assert backfill().completed  # nosec B101
    assert _turn_counts(legacy, destination) == (1, 1, ["summary", "usage_event"])  # nosec B101


def test_scoped_cutover_miss_never_reads_unscoped_legacy(legacy, destination, dual_turn, monkeypatch):
    assert memory.persist_persona_turn(**dual_turn)  # nosec B101
    assert memory.persist_persona_turn(**{**dual_turn, "scope_snapshot_id": "scope-b", "content": "B marker"})  # nosec B101
    options = {"user_id": OWNER, "persona_id": PERSONA, "query_text": "", "top_k": 5}
    for mode in ["persistent_scoped", "session_scoped"]:
        assert (
            memory.retrieve_top_memories(  # nosec B101
                **options, runtime_mode=mode, scope_snapshot_id="empty", session_id="unseen"
            )
            == []
        )
    assert memory.retrieve_top_memories(**options, scope_snapshot_id="empty") == []  # nosec B101
    alternate = {**options, "persona_id": "other"}
    assert (
        memory.retrieve_top_memories(**alternate, runtime_mode="persistent_scoped", scope_snapshot_id="scope-a") == []
    )  # nosec B101
    assert {m.content for m in memory.retrieve_top_memories(**alternate)} == {dual_turn["content"], "B marker"}  # nosec B101
    legacy.update_profile(OWNER, enabled=0)
    assert memory.retrieve_top_memories(**options) == []  # nosec B101
    assert memory.retrieve_top_memories(**alternate) == []  # nosec B101


def test_retrieval_selects_eligible_matches_before_limit(legacy, destination, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.persona_state_store import PersonaStateStore

    monkeypatch.setattr(memory, "_get_persona_memory_read_mode", lambda: "chacha_only")
    owner = {"user_id": OWNER, "persona_id": PERSONA}
    destination.create_persona_profile({"id": PERSONA, "user_id": OWNER, "name": "Reader"})
    options = {**owner, "scope_snapshot_id": "scope-a"}
    old = "2024-01-01T00:00:00Z"
    fresh = "2025-01-01T00:00:00Z"
    batch = [
        dict(options, id="old", memory_type="Semantic", content="ÉCHO 100%_ok", last_modified=old),
        dict(options, id="first", memory_type="legacy_semantic", content="Top A", last_modified=fresh),
        dict(options, id="second", memory_type="summary", content="Top B", last_modified=fresh),
        dict(options, memory_type="summary", content="ÉCHO 100xxok", last_modified=old),
        dict(options, memory_type="summary", content="ÉCHO 100%_ok hidden", archived=True),
        dict(options, memory_type="summary", content="ÉCHO 100%_ok deleted", deleted=True),
        dict(options, memory_type="summary", content="ÉCHO 100%_ok outside", scope_snapshot_id="scope-b"),
    ]
    batch.extend(
        dict(options, memory_type="summary", content=f"Other {index}", last_modified=old) for index in range(60)
    )
    batch.extend(dict(options, memory_type="usage_event", content=f"latest {index}") for index in range(510))
    destination.persona_state_store.add_persona_memory_entries(batch)
    # Historic imports could contain blank records before the current writer stripped them.
    destination.execute_query(
        "UPDATE persona_memory_entries SET memory_type = ?, content = ? WHERE memory_type = ? AND content = ?",
        ("summary", " \t\n\u2003", "usage_event", "latest 0"),
        commit=True,
    )
    decoded = []
    decode = PersonaStateStore._persona_memory_row_to_dict

    def count(self, row):
        item = decode(self, row)
        if item:
            decoded.append(item["id"])
        return item

    monkeypatch.setattr(PersonaStateStore, "_persona_memory_row_to_dict", count)
    for query, expected in [("écho 100%_ok", ["old"]), ("no-match", ["first", "second"]), ("", ["first", "second"])]:
        decoded.clear()
        rows = memory.retrieve_top_memories(**options, runtime_mode="persistent_scoped", query_text=query, top_k=2)
        assert [row.memory_id for row in rows] == expected  # nosec B101
        assert len(decoded) <= 2  # nosec B101


def test_summary_insert_failure_recovers_through_backfill_then_live_replay(legacy, destination, dual_turn, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.persona_state_store import PersonaStateStore

    add_entry = PersonaStateStore.add_persona_memory_entry

    def fault(self, entry, **kwargs):
        if entry["memory_type"] == "summary":
            raise RuntimeError("Interrupted after the usage event")
        return add_entry(self, entry, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(PersonaStateStore, "add_persona_memory_entry", fault)
        result = memory.persist_persona_turn_result(**dual_turn)
    assert result.partial and result.legacy_ok  # nosec B101
    assert _turn_counts(legacy, destination) == (1, 1, [])  # nosec B101
    other = memory.backfill_persona_memory_from_legacy(user_id=OWNER, persona_id="other")
    assert other.inserted_semantic == other.inserted_usage_events == 0  # nosec B101
    assert backfill(include_usage_events=False).inserted_semantic == 1  # nosec B101
    assert memory.persist_persona_turn(**dual_turn, turn_id=result.turn_id)  # nosec B101
    assert backfill().inserted_usage_events == 0  # nosec B101
    assert _turn_counts(legacy, destination) == (1, 1, ["summary", "usage_event"])  # nosec B101
    copies = entries(destination)
    assert {row["scope_snapshot_id"] for row in copies.values()} == {"scope-a"}  # nosec B101
    assert read_contents("legacy_only", monkeypatch) == read_contents("chacha_only", monkeypatch)  # nosec B101


def test_legacy_rollback_leaves_no_unpaired_usage_event(legacy):
    with pytest.raises(sqlite3.IntegrityError):
        legacy.write_persona_turn_once("test", UsageEvent(OWNER, "persona.turn"), SemanticMemory(OWNER, None))
    assert legacy.list_recent_events(OWNER) == []  # nosec B101
    with pytest.raises(ValueError, match="owners"):
        legacy.write_persona_turn_once("test", UsageEvent(OWNER, "persona.turn"), SemanticMemory("other", "mismatched"))


def test_concurrent_telemetry_replay_and_distinct_identical_turns(legacy, destination, dual_turn):
    from concurrent.futures import ThreadPoolExecutor

    destination.create_persona_profile({"id": PERSONA, "user_id": OWNER, "name": "Reader"})
    turn = {**dual_turn, "store_as_memory": False}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(memory.persist_persona_turn, **turn, turn_id="retry") for _ in range(2)]
        assert all(future.result() for future in futures)  # nosec B101
    assert memory.persist_persona_turn(**turn)  # nosec B101
    assert _turn_counts(legacy, destination) == (2, 0, ["usage_event", "usage_event"])  # nosec B101


def test_open_chacha_db_binds_owner_client_id_and_tolerates_malformed_cutover_and_fresh_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "fresh"))
    chacha_db, normalized = memory._open_chacha_db_for_user(OWNER)
    try:
        assert normalized == OWNER  # nosec B101
        assert chacha_db.client_id == OWNER  # nosec B101
        assert chacha_db.owner_user_id == OWNER  # nosec B101
    finally:
        chacha_db.close_all_connections()
        chacha_db.close_connection()

    fresh_db = PersonalizationDB.for_user("902")
    assert fresh_db.write_persona_turn_once(
        "fresh-rec",
        UsageEvent("902", "persona.turn", resource_id=PERSONA),
        SemanticMemory("902", "Fresh summary"),
    )  # nosec B101
    assert memory._cutover_payload({"turn_metadata": "{invalid"}) == {}  # nosec B101
    assert memory._cutover_payload({"turn_metadata": "null"}) == {}  # nosec B101
    assert memory._cutover_payload({"turn_metadata": json.dumps({"_persona_cutover": "bad"})}) == {}  # nosec B101
