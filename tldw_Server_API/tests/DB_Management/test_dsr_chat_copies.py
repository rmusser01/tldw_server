"""Chat text that other tables keep must go with the chat, on both databases."""

import pytest

from tldw_Server_API.app.core.Character_Chat.chat_dictionary import ChatDictionaryService
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.services import admin_data_subject_requests_service as service
from tldw_Server_API.tests.DB_Management.test_dsr_content import store  # noqa: F401 - fixture

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

KEPT = "keepsake"


def _open(tmp_path, owner, backend):
    kwargs = {"backend": backend} if backend is not None else {}
    return CharactersRAGDB(tmp_path / f"chat-{owner}.db", client_id=str(owner), **kwargs)


def _insert(conn, table, **values):
    conn.execute(
        f"INSERT INTO {table}({','.join(values)}) VALUES ({','.join('?' * len(values))})",  # nosec B608
        tuple(values.values()),
    )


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
        if not workspace:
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
    return chat, message


def _tables_holding(db, text):
    """Search every column of every table, so a table added later is covered too."""
    postgres = db.backend_type.value == "postgresql"
    names = db.execute_query(
        "SELECT table_name AS name FROM information_schema.tables WHERE table_schema=current_schema()"
        " AND table_type='BASE TABLE'" if postgres
        else "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE '%\\_fts%' ESCAPE '\\'"
    ).fetchall()
    found = set()
    for name in (row["name"] for row in names):
        if any(text in str(tuple(dict(row).values())) for row in db.execute_query(f'SELECT * FROM "{name}"').fetchall()):  # nosec B608
            found.add(name)
    if not postgres:
        for index in ("messages_fts", "conversations_fts"):
            if db.execute_query(f"SELECT rowid FROM {index} WHERE {index} MATCH ?", (text,)).fetchall():  # nosec B608
                found.add(index)
    return found


async def test_chat_erasure_leaves_no_copy_of_the_text(store, tmp_path):  # noqa: F811
    seeded = {}
    for owner in (7, 8):
        with scoped_context(user_id=owner), chacha_operation(independent=True):
            db = _open(tmp_path, owner, store)
            _seed(db, owner)
            seeded[owner] = _tables_holding(db, f"secretword{owner}")
            db.close_connection()
    assert len(seeded[7]) >= 15, seeded[7]

    await service._erase_chat_messages(7, require_existing=True)

    for owner, expected in ((7, set()), (8, seeded[8])):
        with scoped_context(user_id=owner), chacha_operation(independent=True):
            db = _open(tmp_path, owner, store)
            assert _tables_holding(db, f"secretword{owner}") == expected
            assert _tables_holding(db, KEPT) == {"persona_memory_entries", "generated_documents"}
            db.close_connection()


async def test_fork_key_stays_used_after_its_text_is_erased(store, tmp_path):  # noqa: F811
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        _seed(db, 7)
        db.close_connection()
    await service._erase_chat_messages(7, require_existing=True)
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        rows = db.execute_query("SELECT state, canonical_request_json, result_json FROM native_chat_operations").fetchall()
        assert [tuple(dict(row).values()) for row in rows] == [("gone", None, None)] * 2
        db.close_connection()


async def test_workspace_erasure_removes_only_its_own_copies(store, tmp_path):  # noqa: F811
    with scoped_context(user_id=7), chacha_operation(independent=True):
        db = _open(tmp_path, 7, store)
        _seed(db, 7)
        outside = _tables_holding(db, "secretword7")
        rows = {t: len(db.execute_query(f"SELECT * FROM {t}").fetchall()) for t in outside if not t.endswith("_fts")}  # nosec B608
        chat, _ = _seed(db, 7, workspace="ws-1")
        survivor = db.add_conversation({"title": "Fork"})
        with db.transaction() as conn:
            _insert(conn, "native_chat_operations", client_id="7", operation_kind="native_fork_v1",
                    operation_id="survivor", owner_key="k", scope_type="global", request_digest="d",
                    canonical_request_json="{}", projection_version="v", state="committed",
                    source_conversation_id=chat, child_conversation_id=survivor, result_json="{}",
                    created_at="t", updated_at="t")
        assert db.workspace_store.erase_owned_workspaces() == ["ws-1"]
        assert _tables_holding(db, "secretword7") == outside
        kept = {"generated_documents": 1, "persona_memory_entries": 1, "sync_log": None, "conversations": 1,
                "native_chat_operations": 2}
        for table, count in rows.items():
            now = db.execute_query(f"SELECT * FROM {table}").fetchall()  # nosec B608
            if kept.get(table, 0) is not None:
                assert len(now) == count + kept.get(table, 0), table
        assert not [
            row for row in db.execute_query("SELECT * FROM native_chat_operations").fetchall()
            if "ws-1" in row["operation_id"] and row["canonical_request_json"]
        ]
        fork = db.execute_query("SELECT state FROM native_chat_operations WHERE operation_id='survivor'").fetchone()
        assert fork["state"] == "committed"
        db.close_connection()
