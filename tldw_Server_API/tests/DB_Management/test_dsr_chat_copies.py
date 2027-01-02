"""Chat text that other tables keep must go with the chat, on both databases."""

import asyncio
import json
import threading
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Character_Chat.chat_dictionary import ChatDictionaryService
from tldw_Server_API.app.core.DB_Management import content_backend
from tldw_Server_API.app.core.DB_Management.chacha import chat_copies
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.chacha.persona_transcript_limits import transcript_lock_keys
from tldw_Server_API.app.core.DB_Management.chacha.persona_transcript_store import PersonaTranscriptStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.services import admin_data_subject_requests_service as service

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

KEPT = "keepsake"

# Every table that names a chat, a message or a persona session, as Docs/Design/chat-erasure-inventory.md decides.
CASCADES = {
    "buddy_result_acknowledgements", "conversation_behavior_snapshots", "conversation_history_projections",
    "conversation_keywords", "conversation_settings", "conversation_tool_preferences", "document_chat_links",
    "message_files", "message_images", "message_insertion_order", "message_metadata", "messages",
    "shared_workspace_chat_requests", "shared_workspace_chat_threads",
}
ERASED = {
    "buddy_turns", "chat_macro_runs", "conversation_feedback", "dictionary_transform_activity", "generated_documents",
    "generation_jobs", "native_chat_operations", "persona_memory_entries", "persona_session_transcripts",
    "voice_sessions",
}
ERASED_WITHOUT_A_LINK = {
    "chat_macro_run_branches", "conversation_clusters", "feedback_idempotency", "research_chat_chunks", "sync_log",
}
NO_TEXT_OR_SEPARATE = {
    "flashcards", "native_chat_asset_claims", "native_chat_asset_references", "notes", "persona_live_voice_events",
    "persona_live_voice_session_summaries", "persona_sessions", "research_chat_items", "sync_outbox",
    "voice_command_events", "workspace_chat_startup_receipts",
}
# Copies that name no chat are found by the names of columns that hold copied text or files.
COPY_COLUMNS = {
    "citation_text", "cluster_id", "data", "evidence_json", "feedback_id", "messages_json", "output_text", "payload",
    "payload_json", "source_bundle_json", "source_citations_json",
}
COPY_COLUMNS_KEPT = {
    # Study data (PR 5963).
    "flashcard_citations", "flashcard_review_sessions", "osce_stations", "quiz_questions", "quizzes",
    "source_review_plans", "study_packs", "suggestion_snapshots",
    # Workspace and note content, which other categories cover, or message ids only.
    "ingestion_sink_receipts", "note_studio_documents", "notes_knowledge_provenance", "research_quick_note_links",
    "research_studio_chunks", "research_studio_files", "workspace_claim_occurrences",
    # Writing data, which no category covers yet (TASK-18572).
    "manuscript_versions", "writing_sessions", "writing_templates",
}


@pytest.fixture(params=["sqlite", "postgresql"])
def store(request, tmp_path, monkeypatch):
    """PostgreSQL uses a role that row security applies to, as deployments must."""
    pg = request.param == "postgresql"
    backend = request.getfixturevalue("pg_restricted_backend") if pg else None
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", request.param)
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(content_backend, "get_content_backend", lambda config: backend)
    monkeypatch.setattr(service.DatabasePaths, "get_chacha_db_path", lambda uid: tmp_path / f"chat-{uid}.db")
    return backend


def _open(tmp_path, owner, backend):
    kwargs = {"backend": backend} if backend is not None else {}
    return CharactersRAGDB(tmp_path / f"chat-{owner}.db", client_id=str(owner), **kwargs)


def _insert(conn, table, **values):
    conn.execute(
        f"INSERT INTO {table}({','.join(values)}) VALUES ({','.join('?' * len(values))})",  # nosec B608
        tuple(values.values()),
    )


def _stage_file(conn, kind, owner, tag, data):
    """Leave one piece of a file that a device never finished sending. It expires only when the owner sends another."""
    device = {"owner_id": owner, "dataset_id": tag, "device_id": "d"}
    parents = {
        "chat": ("research_chat_devices", "research_chat_detail_devices"),
        "studio": ("research_studio_devices", "research_studio_file_devices"),
    }[kind]
    if not conn.execute("SELECT 1 FROM owned_workspace_devices WHERE owner_id=? AND dataset_id=?", (owner, tag)).fetchone():
        _insert(conn, "owned_workspace_devices", **device)
    for table in parents:
        _insert(conn, table, **device)
    _insert(conn, f"research_{kind}_chunks", **device, mutation_id="m", binding="b", chunk_index=0, expires_at=1,
            data=data.encode())


def _seed(db, owner, *, workspace=None):
    """Put the owner's marker in every table that copies chat text, linked and unlinked."""
    mark, me = f"secretword{owner}", str(owner)
    tag = f"{owner}-{workspace or 'global'}"
    if workspace:
        db.workspace_store.upsert_workspace(workspace, "Research")
        chat = db.add_conversation({"title": mark, "scope_type": "workspace", "workspace_id": workspace})
    else:
        chat = db.add_conversation({"title": mark})
    message = db.add_message({"conversation_id": chat, "sender": "user", "content": mark})
    if not workspace:
        # The sync log keeps the text of a chat that the user deleted for good.
        deleted = db.add_conversation({"title": mark})
        db.add_message({"conversation_id": deleted, "sender": "user", "content": mark})
        db.soft_delete_conversation(deleted, expected_version=db.get_conversation_by_id(deleted)["version"])
        assert db.hard_delete_conversation(deleted)
    persona = db.create_persona_profile({"user_id": me, "name": f"Guide {tag}"})
    session = db.persona_state_store.create_persona_session({"user_id": me, "persona_id": persona})
    dictionary = f"dictionary {tag}"
    ChatDictionaryService(db)  # SQLite creates its tables on first use.
    # A finished chat that was deleted earlier leaves its copies without a chat.
    links = [("linked", chat)] + ([] if workspace else [("orphan", f"gone-{tag}")])
    with db.transaction() as conn:
        conn.execute("UPDATE conversations SET topic_label=?, cluster_id=? WHERE id=?", (mark, f"topic-{tag}", chat))
        _insert(conn, "conversation_clusters", cluster_id=f"topic-{tag}", title=mark, size=1)
        _insert(conn, "conversation_feedback", id=f"f-{tag}", conversation_id=chat, query=mark, user_notes=mark)
        _insert(conn, "feedback_idempotency", dedupe_key=f"k-{tag}", feedback_id=f"f-{tag}", user_notes=mark)
        _insert(conn, "chat_dictionaries", name=dictionary)
        dictionary_id = conn.execute("SELECT id FROM chat_dictionaries WHERE name=?", (dictionary,)).fetchone()["id"]
        for kind, cid in links:
            key = f"{kind}-{tag}"
            _insert(conn, "generated_documents", conversation_id=cid, document_type="summary", title=mark,
                    content=mark, provider="p", model="m")
            _insert(conn, "generation_jobs", job_id=key, conversation_id=cid, document_type="summary",
                    status="completed", result_content=mark)
            _insert(conn, "chat_macro_runs", run_id=key, user_id=me, macro_name="n", macro_command="c",
                    conversation_id=cid, normalized_args=mark, context_snapshot=mark, final_output=mark)
            _insert(conn, "chat_macro_run_branches", branch_id=key, run_id=key, step_id="s", output_text=mark)
            _insert(conn, "buddy_turns", id=key, user_id=me, owner_id="o", client_slot="s", client_request_id=key,
                    request_digest="d", conversation_id=cid, conversation_title=mark, conversation_version=1,
                    attachment_version=1, status="completed", created_at="2026-01-01", updated_at="2026-01-01")
            _insert(conn, "native_chat_operations", client_id=me, operation_kind="native_fork_v1", operation_id=key,
                    owner_key="k", scope_type="global", request_digest="d", canonical_request_json=mark,
                    projection_version="v", state="committed", source_conversation_id=cid,
                    child_conversation_id=cid, result_json=mark, created_at="t", updated_at="t")
            _insert(conn, "dictionary_transform_activity", dictionary_id=dictionary_id, chat_id=cid, entries_used="[]",
                    original_text_preview=mark, processed_text_preview=mark)
        _insert(conn, "persona_memory_entries", id=f"fact-{tag}", persona_id=persona, user_id=me, memory_type="fact",
                content=mark, source_conversation_id=chat)
        _insert(conn, "persona_memory_entries", id=f"typed-{tag}", persona_id=persona, user_id=me,
                memory_type="manual", content=KEPT)
        _insert(conn, "generated_documents", document_type="briefing", title=KEPT, content=KEPT, provider="watchlists",
                model="watchlists")
        _insert(conn, "voice_sessions", session_id=f"linked-{tag}", user_id=owner, conversation_id=chat,
                conversation_history=mark)
        _stage_file(conn, "chat", me, tag, mark)
        if not workspace:
            # An imported chatbook can hold a chat's document without the chat.
            _insert(conn, "generated_documents", document_type="summary", title=mark, content=mark, provider="openai",
                    model="m")
            # A fork that is still being prepared names neither chat yet.
            _insert(conn, "native_chat_operations", client_id=me, operation_kind="native_fork_v1",
                    operation_id=f"preparing-{tag}", owner_key="k", scope_type="global", request_digest="d",
                    canonical_request_json=mark, projection_version="v", state="preparing", created_at="t",
                    updated_at="t")
            # Deleting a fork for good closes its receipt but leaves the request, which holds the fork's title.
            _insert(conn, "native_chat_operations", client_id=me, operation_kind="native_fork_v1",
                    operation_id=f"deleted-{tag}", owner_key="k", scope_type="global", request_digest="d",
                    canonical_request_json=mark, projection_version="v", state="gone",
                    terminal_reason="child_deleted", child_conversation_id=f"gone-{tag}", created_at="t",
                    updated_at="t")
            # A briefing can be delivered under any provider name. A copied memory can be one the user typed.
            _insert(conn, "generated_documents", document_type="briefing", title=KEPT, content=KEPT, provider="custom",
                    model="m", metadata='{"output_id": 5}')
            _insert(conn, "persona_memory_entries", id=f"copied-{tag}", persona_id=persona, user_id=me,
                    memory_type="legacy_semantic", content=KEPT)
            if db.backend_type.value == "postgresql":
                # PostgreSQL logs no chats itself, but a converted library brings its log along.
                _insert(conn, "sync_log", entity="messages", entity_id=f"gone-{tag}", operation="create",
                        timestamp="2026-01-01", client_id=me, version=1, payload=mark)
            if db.backend_type.value == "sqlite":
                # The chat was renamed since, so no chat uses this cluster now. PostgreSQL cannot tell whose it was.
                _insert(conn, "conversation_clusters", cluster_id=f"topic-old-{tag}", title=mark, size=0)
            # These never record a chat.
            _insert(conn, "voice_sessions", session_id=f"voice-{tag}", user_id=owner, conversation_history=mark,
                    context=mark, last_action_result=mark)
            _insert(conn, "persona_memory_entries", id=f"turn-{tag}", persona_id=persona, user_id=me,
                    memory_type="summary", content=mark, session_id=session)
            _insert(conn, "persona_session_transcripts", session_id=session, user_id=me, persona_id=persona,
                    revision=1, last_activity="2026-01-01", turn_count=1, turns_json=f'["{mark}"]')
            _insert(conn, "chat_macro_runs", run_id=f"loose-{tag}", user_id=me, macro_name="n", macro_command="c",
                    normalized_args=mark)
            _insert(conn, "dictionary_transform_activity", dictionary_id=dictionary_id, entries_used="[]",
                    original_text_preview=mark, processed_text_preview=mark)
        else:
            _insert(conn, "chat_macro_runs", run_id=f"loose-{tag}", user_id=me, macro_name="n", macro_command="c",
                    workspace_id=workspace, normalized_args=mark)
            _stage_file(conn, "studio", me, tag, mark)
            # A persona session can be bound to a chat. What it keeps names only the session.
            conn.execute("UPDATE persona_sessions SET conversation_id=? WHERE id=?", (chat, session))
            _insert(conn, "persona_memory_entries", id=f"turn-{tag}", persona_id=persona, user_id=me,
                    memory_type="summary", content=mark, session_id=session)
            _insert(conn, "persona_memory_entries", id=f"noted-{tag}", persona_id=persona, user_id=me,
                    memory_type="manual", content=KEPT, session_id=session)
            _insert(conn, "persona_session_transcripts", session_id=session, user_id=me, persona_id=persona,
                    revision=1, last_activity="2026-01-01", turn_count=1, turns_json=f'["{mark}"]')
    return chat, message


def _readable(value):
    return bytes(value) if isinstance(value, memoryview) else value


def _tables_holding(db, text):
    """Search every column of every table."""
    postgres = db.backend_type.value == "postgresql"
    names = db.execute_query(
        "SELECT table_name AS name FROM information_schema.tables WHERE table_schema=current_schema()"
        " AND table_type='BASE TABLE'" if postgres
        else "SELECT name FROM sqlite_master WHERE type='table' AND (name NOT LIKE '%\\_fts%' ESCAPE '\\'"
        # The index keeps deleted words in its own rows.
        " OR name IN ('messages_fts_data','conversations_fts_data'))"
    ).fetchall()
    found = set()
    for name in (row["name"] for row in names):
        rows = db.execute_query(f'SELECT * FROM "{name}"').fetchall()  # nosec B608
        if any(text in str([_readable(value) for value in dict(row).values()]) for row in rows):
            found.add(name)
    if not postgres:
        for index in ("messages_fts", "conversations_fts"):
            if db.execute_query(f"SELECT rowid FROM {index} WHERE {index} MATCH ?", (text,)).fetchall():  # nosec B608
                found.add(index)
    return found


async def test_chat_erasure_leaves_no_copy_of_the_text(store, tmp_path):
    seeded = {}
    for owner in (7, 8):
        with scoped_context(user_id=owner), chacha_operation(independent=True):
            db = _open(tmp_path, owner, store)
            _seed(db, owner)
            with db.transaction() as conn:
                # Pieces of workspace artifacts are not chats.
                _stage_file(conn, "studio", str(owner), "artifact", KEPT)
            seeded[owner] = _tables_holding(db, f"secretword{owner}")
            db.close_connection()
    assert len(seeded[7]) >= 15, seeded[7]

    await service._erase_chat_messages(7, require_existing=True)

    for owner, expected in ((7, set()), (8, seeded[8])):
        with scoped_context(user_id=owner), chacha_operation(independent=True):
            db = _open(tmp_path, owner, store)
            assert _tables_holding(db, f"secretword{owner}") == expected
            assert "research_studio_chunks" in _tables_holding(db, KEPT)
            for table in ("persona_memory_entries", "generated_documents"):
                rows = db.execute_query(f"SELECT content FROM {table} WHERE content=?", (KEPT,)).fetchall()  # nosec B608
                assert len(rows) == 2, table
            db.close_connection()


async def test_fork_key_stays_used_after_its_text_is_erased(store, tmp_path):
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        _seed(db, 7)
        db.close_connection()
    await service._erase_chat_messages(7, require_existing=True)
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        rows = db.execute_query(
            "SELECT state, canonical_request_json, result_json, updated_at FROM native_chat_operations"
        ).fetchall()
        assert [tuple(dict(row).values())[:3] for row in rows] == [("gone", None, None)] * 4
        assert all(row["updated_at"] != "t" for row in rows)
        owner = SimpleNamespace(client_id="7", owner_key="k", scope=SimpleNamespace(kind="global", workspace_id=None))
        with db.transaction() as conn:
            replay = db.native_forks.reserve_operation(
                owner, "native_fork_v1", "linked-7-global", "d", {"child_title": "again"}, conn=conn
            )
        assert replay.state == "gone"
        db.close_connection()


async def test_workspace_erasure_removes_only_its_own_copies(store, tmp_path):
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        _seed(db, 7)
        # An unfinished file names no workspace, but only workspace chats have them.
        outside = _tables_holding(db, "secretword7") - {"research_chat_chunks"}
        rows = {t: len(db.execute_query(f"SELECT * FROM {t}").fetchall()) for t in outside if "_fts" not in t}  # nosec B608
        chat, _ = _seed(db, 7, workspace="ws-1")
        db.add_message({"conversation_id": chat, "sender": "user", "content": "workspaceword"})
        survivor = db.add_conversation({"title": "Fork"})
        with db.transaction() as conn:
            _insert(conn, "native_chat_operations", client_id="7", operation_kind="native_fork_v1",
                    operation_id="survivor", owner_key="k", scope_type="global", request_digest="d",
                    canonical_request_json='{"kept": 1}', projection_version="v", state="committed",
                    source_conversation_id=chat, child_conversation_id=survivor, result_json='{"kept": 2}',
                    created_at="t", updated_at="t")
        assert db.workspace_store.erase_owned_workspaces() == ["ws-1"]
        assert _tables_holding(db, "secretword7") == outside
        assert _tables_holding(db, "workspaceword") == set()
        # The headers of both transcripts stay, but only the one bound to the workspace chat is emptied.
        transcripts = db.execute_query("SELECT turn_count, turns_json FROM persona_session_transcripts").fetchall()
        assert sorted(tuple(dict(row).values()) for row in transcripts) == [(0, "[]"), (1, '["secretword7"]')]
        kept = {"generated_documents": 1, "persona_memory_entries": 2, "sync_log": None, "conversations": 1,
                "native_chat_operations": 2, "persona_session_transcripts": 1}
        for table, count in rows.items():
            now = db.execute_query(f"SELECT * FROM {table}").fetchall()  # nosec B608
            if kept.get(table, 0) is not None:
                assert len(now) == count + kept.get(table, 0), table
        assert not [
            row for row in db.execute_query("SELECT * FROM native_chat_operations").fetchall()
            if "ws-1" in row["operation_id"] and row["canonical_request_json"]
        ]
        fork = db.execute_query("SELECT * FROM native_chat_operations WHERE operation_id='survivor'").fetchone()
        assert (fork["state"], fork["canonical_request_json"], fork["result_json"]) == (
            "committed", '{"kept": 1}', '{"kept": 2}'
        )
        db.close_connection()


async def test_erasure_can_be_repeated_and_a_failure_changes_nothing(store, tmp_path, monkeypatch):
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        _seed(db, 7)
        before = _tables_holding(db, "secretword7")
        db.close_connection()

    with monkeypatch.context() as broken:
        # The last step fails, after the chats and every linked copy are gone.
        broken.setattr(chat_copies, "_UNLINKED_LAST", "DELETE FROM no_such_table")
        with pytest.raises(Exception):  # noqa: B017 - each database raises its own type
            await service._erase_chat_messages(7, require_existing=True)
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        assert _tables_holding(db, "secretword7") == before
        db.close_connection()

    assert await service._erase_chat_messages(7, require_existing=True) == 2
    assert await service._erase_chat_messages(7, require_existing=True) == 0


async def test_more_chats_than_one_batch_and_a_cluster_across_batches(store, tmp_path):
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        with db.transaction() as conn:
            for _ in range(502):
                db.add_conversation({"title": "secretword7"})
            conn.execute("UPDATE conversations SET cluster_id='topic-all'")
            _insert(conn, "conversation_clusters", cluster_id="topic-all", title="secretword7", size=502)
        db.close_connection()
    assert await service._erase_chat_messages(7, require_existing=True) == 502
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        assert _tables_holding(db, "secretword7") == set()
        db.close_connection()


@pytest.mark.parametrize("store", ["sqlite"], indirect=True)
async def test_another_owners_rows_in_the_same_file_stay(store, tmp_path):
    """A startup receipt can show that a chat in this file belongs to someone else."""
    db = _open(tmp_path, 7, store)
    _seed(db, 7)
    chat, _ = _seed(db, 8)
    with db.transaction() as conn:
        conn.execute("UPDATE conversations SET client_id='8' WHERE id=?", (chat,))
        _insert(conn, "workspace_chat_startup_receipts", owner_user_id="8", key_digest="a" * 64,
                request_fingerprint="b" * 64, binding_digest="c" * 64, workspace_id="ws", conversation_id=chat)
        # The other owner also deleted a chat for good.
        conn.execute("UPDATE sync_log SET client_id='8' WHERE payload LIKE '%secretword8%'")
    before = {
        table: db.execute_query(f"SELECT * FROM {table}").fetchall()  # nosec B608
        for table in ("voice_sessions", "chat_macro_runs", "buddy_turns", "persona_memory_entries",
                      "persona_session_transcripts", "native_chat_operations", "sync_log", "research_chat_chunks")
    }
    db.close_connection()

    await service._erase_chat_messages(7, require_existing=True)

    db = _open(tmp_path, 7, store)
    assert _tables_holding(db, "secretword7") == set()
    for table, rows in before.items():
        # Rows that name a chat deleted earlier are not evidence of a living chat of the other owner.
        mine = [json.dumps(dict(row), default=str) for row in rows if "secretword8" in str(dict(row))]
        now = [json.dumps(dict(row), default=str) for row in db.execute_query(f"SELECT * FROM {table}").fetchall()]  # nosec B608
        assert set(mine) <= set(now), table
    db.close_connection()


@pytest.mark.parametrize("store", ["sqlite"], indirect=True)
async def test_every_table_that_names_a_chat_has_a_decision(store, tmp_path):
    """A new table that names a chat, or has a column known to hold copies, needs a decision in the inventory.

    It cannot notice a copy in a column with another name.
    """
    db = _open(tmp_path, 7, store)
    ChatDictionaryService(db)
    names = [row["name"] for row in db.execute_query("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    naming, copying = set(), set()
    for name in names:
        columns = {row["name"] for row in db.execute_query(f'PRAGMA table_info("{name}")').fetchall()}
        if any(c.endswith(("conversation_id", "chat_id", "message_id")) or c == "session_id" for c in columns):
            naming.add(name)
        elif columns & COPY_COLUMNS and "_fts" not in name:
            copying.add(name)
    db.close_connection()
    assert naming - {"conversations"} - CASCADES - ERASED - NO_TEXT_OR_SEPARATE == set()
    assert naming >= ERASED
    assert copying - ERASED_WITHOUT_A_LINK - COPY_COLUMNS_KEPT == set()
    assert copying >= ERASED_WITHOUT_A_LINK


@pytest.mark.parametrize("store", ["postgresql"], indirect=True)
async def test_copies_are_locked_before_their_chats(store, tmp_path, monkeypatch):
    """Forks, ratings and Buddy turns lock their own row and then the chat. The other order can deadlock."""
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        _seed(db, 7)
        db.close_connection()
    locks, execute = [], store.execute

    def record(query, *args, **kwargs):
        if "FOR UPDATE" in query or "pg_advisory_xact_lock" in query:
            locks.append(f"{query} {args}")
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(store, "execute", record)
    await service._erase_chat_messages(7, require_existing=True)
    first_chat = next(i for i, query in enumerate(locks) if "FROM conversations c" in query and "feedback" not in query)
    for table in ("native_chat_operations", "feedback_idempotency", "buddy_turns"):
        assert any(f"FROM {table}" in query for query in locks[:first_chat]), table
    # A persona turn reads its transcript under this lock, then writes all of it back.
    assert any("pg_advisory_xact_lock" in q and str(transcript_lock_keys("7")) in q for q in locks[:first_chat])
    # Focusing a live session, and deleting a chat, lock sessions in another order.
    assert not any("FROM persona_sessions" in query for query in locks)


@pytest.mark.parametrize("store", ["postgresql"], indirect=True)
async def test_a_running_persona_turn_cannot_restore_the_erased_text(store, tmp_path, monkeypatch):
    """The turn has read the old transcript when the erasure starts, and then writes all of it back."""
    read, go_on, snapshot = threading.Event(), threading.Event(), PersonaTranscriptStore._snapshot

    def append(turn_id):
        with scoped_context(user_id=7), chacha_operation(independent=True):
            writer = _open(tmp_path, 7, store)
            writer.persona_transcript_store.append_persona_transcript_turn(
                session_id=session, user_id="7", persona_id=persona,
                turn={"turn_id": turn_id, "timestamp": datetime.now(timezone.utc).isoformat(), "role": "user",
                      "type": "user_message", "content": "secretword7", "metadata": {}},
            )
            writer.close_connection()

    def pause(*args, **kwargs):
        read.set()
        assert go_on.wait(60)
        return snapshot(*args, **kwargs)

    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        persona = db.create_persona_profile({"user_id": "7", "name": "Guide"})
        session = db.persona_state_store.create_persona_session({"user_id": "7", "persona_id": persona})
        db.close_connection()
    await asyncio.to_thread(append, "first")
    monkeypatch.setattr(PersonaTranscriptStore, "_snapshot", staticmethod(pause))
    turn = asyncio.create_task(asyncio.to_thread(append, "second"))
    assert await asyncio.to_thread(read.wait, 60)
    erasure = asyncio.create_task(service._erase_chat_messages(7, require_existing=True))
    # Without the lock the erasure ends here, before the turn writes. With it the erasure waits for the turn.
    await asyncio.wait({erasure}, timeout=5)
    waited = not erasure.done()
    go_on.set()
    await asyncio.gather(turn, erasure)
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        assert _tables_holding(db, "secretword7") == set()
        db.close_connection()
    assert waited


@pytest.mark.parametrize("store", ["postgresql"], indirect=True)
async def test_workspace_copies_are_locked_before_their_workspace(store, tmp_path, monkeypatch):
    """A retried fork and a Buddy turn lock their own row and then the workspace. A persona turn has its own lock."""
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        _seed(db, 7, workspace="ws-1")
        queries, execute = [], store.execute

        def record(query, *args, **kwargs):
            queries.append(f"{query} {args}")
            return execute(query, *args, **kwargs)

        monkeypatch.setattr(store, "execute", record)
        db.workspace_store.erase_owned_workspaces()
        db.close_connection()
    last_workspace = max(i for i, q in enumerate(queries) if "FROM workspaces" in q and "FOR UPDATE" in q)
    for table in ("native_chat_operations", "buddy_turns"):
        # Deleting a chat locks its own forks, so look for the lock on the whole workspace.
        assert any(
            f"FROM {table}" in q and "workspace_id = " in q and "FOR UPDATE" in q for q in queries[:last_workspace]
        ), table
    transcript = next(i for i, q in enumerate(queries) if q.startswith("UPDATE persona_session_transcripts"))
    assert any("pg_advisory_xact_lock" in q and str(transcript_lock_keys("7")) in q for q in queries[:transcript])


@pytest.mark.parametrize("store", ["postgresql"], indirect=True)
async def test_sync_log_created_by_media_is_cleaned_too(store, tmp_path):
    """Media names the record in entity_uuid, and either product can create the shared table."""
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        _seed(db, 7)
        db.execute_query("ALTER TABLE sync_log RENAME COLUMN entity_id TO entity_uuid", commit=True)
        db.close_connection()
    with scoped_context(user_id=7):
        assert store.execute("SELECT 1 FROM sync_log WHERE payload=?", ("secretword7",)).rows
    await service._erase_chat_messages(7, require_existing=True)
    with scoped_context(user_id=7):
        assert not store.execute("SELECT 1 FROM sync_log WHERE payload=?", ("secretword7",)).rows


@pytest.mark.parametrize("count", [100, 200])
@pytest.mark.parametrize("store", ["sqlite"], indirect=True)
async def test_the_search_index_forgets_a_long_chat(store, tmp_path, count):
    """SQLite's own merge kept every word of chats this long, so a few short messages prove nothing."""
    db = _open(tmp_path, 7, store)
    # The index stores only what differs from the previous word, so look for the ends of random numbers.
    words = [str(uuid.uuid4().int)[:16] for _ in range(count + 1)]
    filler = " ".join(f"filler{n}" for n in range(60))
    chat = db.add_conversation({"title": "Long"})
    for word in words[1:]:
        db.add_message({"conversation_id": chat, "sender": "user", "content": f"{word} {filler}"})
    # Another owner's chat in the same file must still be found afterwards.
    other = db.add_conversation({"title": "Keepsake"})
    db.add_message({"conversation_id": other, "sender": "user", "content": words[0]})
    # An image can have no text. Its message still counts in the index.
    image = db.add_message({"conversation_id": other, "sender": "user", "content": "image"})
    db.execute_query("UPDATE messages SET content=NULL WHERE id=?", (image,), commit=True)
    db.execute_query("UPDATE conversations SET client_id='8' WHERE id=?", (other,), commit=True)
    db.close_connection()

    await service._erase_chat_messages(7, require_existing=True)

    db = _open(tmp_path, 7, store)
    index = str([tuple(row) for row in db.execute_query("SELECT block FROM messages_fts_data").fetchall()])
    assert [word for word in words[1:] if word[-8:] in index] == []
    for table, text in (("messages_fts", words[0]), ("conversations_fts", "keepsake")):
        assert len(db.execute_query(f"SELECT rowid FROM {table} WHERE {table} MATCH ?", (text,)).fetchall()) == 1  # nosec B608
        db.execute_query(f"INSERT INTO {table}({table}) VALUES ('integrity-check')", commit=True)  # nosec B608
    # SQLite reports a damaged file when more messages are deleted than the index counts.
    db.execute_query("DELETE FROM messages", commit=True)
    assert not db.execute_query("SELECT 1 FROM messages").fetchall()
    db.close_connection()
