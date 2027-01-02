"""Chatbook and erasure boundaries do not export or forge startup authority."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
    ChatbookContent,
    ChatbookManifest,
    ChatbookVersion,
    ConflictResolution,
    ImportJob,
    ImportStatus,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.chacha.conversation_tool_preference_schema import (
    conversation_tool_preference_schema,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.services import admin_data_subject_requests_service as dsr_service
from tldw_Server_API.tests.DB_Management.test_conversation_assistant_startup import db_factory as db_factory
from tldw_Server_API.tests.DB_Management.test_workspace_assistant_creation_atomic import creation_db as creation_db
from tldw_Server_API.tests.DB_Management.test_workspace_chat_startup_acceptance import _start
from tldw_Server_API.tests.DB_Management.test_workspace_chat_startup_lifecycle import _receipt

pytestmark = pytest.mark.integration


def _export(
    db: CharactersRAGDB, work_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[ChatbookService, ChatbookManifest, dict[str, Any]]:
    """Export an accepted chat through the real Chatbook conversation collector."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(work_dir / "users"))
    result = _start(db)
    # Collector/import privacy does not depend on background job-table initialization.
    service = ChatbookService.__new__(ChatbookService)
    service.user_id = "user-1"
    service.db = db
    manifest = ChatbookManifest(version=ChatbookVersion.V1, name="Export", description="")
    content = ChatbookContent()
    service._collect_conversations([result.conversation["id"]], work_dir, manifest, content)
    assert list(content.conversations) == [result.conversation["id"]]
    return service, manifest, content.conversations[result.conversation["id"]]


def test_chatbook_export_never_serializes_startup_receipt(
    creation_db: CharactersRAGDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Conversation payload may carry display data, never the owner retry secret."""
    _, manifest, payload = _export(creation_db, tmp_path, monkeypatch)
    cid = payload["id"]
    exported = (tmp_path / manifest.content_items[0].file_path).read_text(encoding="utf-8")
    receipt = _receipt(creation_db)
    assert set(payload) == {
        "id", "name", "created_at", "character_id", "attachments_path", "messages",
        "neutral_chat", "root_id", "parent_conversation_id", "forked_from_message_id",
        "settings", "native_bundle", "content_hash", "fidelity_manifest",
    }
    shared_fields = {"conversation_id", "created_at", "workspace_id"}
    private_fields = (receipt.keys() - shared_fields) | {"workspace_chat_startup_receipts"}

    def reject_receipt_metadata(pairs: list[tuple[str, object]]) -> dict[str, object]:
        assert not private_fields.intersection(key for key, _ in pairs)
        return dict(pairs)

    decoded = json.loads(exported, object_pairs_hook=reject_receipt_metadata)
    assert decoded == payload
    serialized = json.dumps(decoded)
    for field in ("key_digest", "binding_digest", "request_fingerprint"):
        assert receipt[field] not in serialized
    assert cid == receipt["conversation_id"]


def test_chatbook_import_ignores_forged_startup_receipt_fields(
    creation_db: CharactersRAGDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An archive cannot create a replayable receipt or transplant its binding."""
    service, manifest, payload = _export(creation_db, tmp_path, monkeypatch)
    original = _receipt(creation_db)
    character_id = creation_db.add_character_card({"name": "Imported source"})
    forged = {
        **payload,
        # Another device's chat: under the exported id it would be a conflict with the source.
        "id": "forged-chat-from-another-device",
        "name": "Forged import",
        "character_id": character_id,
        "scope_type": "workspace",
        "workspace_id": "ws",
        "assistant_kind": "persona",
        "assistant_id": "persona-a",
        "assistant_startup_json": creation_db.get_conversation_by_id(payload["id"])["assistant_startup_json"],
        "idempotency_key": "accepted-1",
        "workspace_chat_startup_receipts": [original],
    }
    (tmp_path / manifest.content_items[0].file_path).write_text(json.dumps(forged), encoding="utf-8")
    status = ImportJob(
        job_id="import-1", user_id="user-1", status=ImportStatus.IN_PROGRESS, chatbook_path=str(tmp_path),
    )
    service._import_conversations(
        tmp_path, manifest, [payload["id"]], ConflictResolution.RENAME, False, status,
    )
    assert status.successful_items == 1, status.warnings
    with creation_db.transaction() as conn:
        receipts = conn.execute("SELECT * FROM workspace_chat_startup_receipts").fetchall()
        imported = conn.execute("SELECT * FROM conversations WHERE title = ?", ("Forged import",)).fetchone()
    assert len(receipts) == 1
    assert receipts[0]["conversation_id"] == original["conversation_id"]
    assert imported is not None
    assert imported["id"] != original["conversation_id"]
    assert imported["assistant_startup_json"] is None
    assert imported["workspace_id"] is None


def _seed_tool_preferences(conn: sqlite3.Connection, *chat_ids: str) -> None:
    """Install the unregistered preference schema only in this test file's databases."""
    for statement in conversation_tool_preference_schema(postgres=False):
        conn.execute(statement)
    conn.executemany(
        "INSERT INTO conversation_tool_preferences "
        "(conversation_id, owner_id, source_incarnation_id, revision, disabled_names_json) "
        "SELECT id, client_id, source_incarnation_id, 1, ? FROM conversations WHERE id = ?",
        [('["notes.search"]', chat_id) for chat_id in chat_ids],
    )


def _preference_chat_ids(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT conversation_id FROM conversation_tool_preferences").fetchall()}


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_device", [False, True])
async def test_chat_erasure_keeps_unbound_receipt_tombstone(
    creation_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, sync_device: bool,
) -> None:
    """Erasure follows immutable receipt ownership even after Sync changes device."""
    if creation_db.backend_type.value != "sqlite":
        pytest.skip("Verifies receipt tombstones by reopening the per-user SQLite file")
    result = _start(creation_db)
    cid = result.conversation["id"]
    receipt_before = _receipt(creation_db)
    assert receipt_before["conversation_id"] == cid
    assert receipt_before["owner_user_id"] == "user-1" and receipt_before["invalidated_at"] is None
    ordinary_id = creation_db.add_conversation({
        "id": "unreceipted-subject-chat", "scope_type": "workspace", "workspace_id": "ws",
    })
    foreign_id = creation_db.add_conversation({
        "id": "foreign-writer-chat", "client_id": "other-device", "scope_type": "workspace", "workspace_id": "ws",
    })
    assert ordinary_id is not None and foreign_id is not None
    with creation_db.transaction() as conn:
        _seed_tool_preferences(conn, cid, ordinary_id, foreign_id)
    if sync_device:
        assert creation_db.upsert_conversation_from_sync(
            conversation_id=cid, title="Different device", sync_client_id="other-device",
            object_revision=2, object_hash="h", assistant_kind="persona",
            assistant_id="persona-a", persona_memory_mode="read_only",
            scope_type="workspace", workspace_id="ws",
        )
    with creation_db.transaction() as conn:
        assert _preference_chat_ids(conn) == {cid, ordinary_id, foreign_id}
        receipts = conn.execute("SELECT * FROM workspace_chat_startup_receipts").fetchall()
        assert [dict(row) for row in receipts] == [receipt_before]
        writer = conn.execute("SELECT client_id FROM conversations WHERE id = ?", (cid,)).fetchone()
        assert writer["client_id"] == ("other-device" if sync_device else "user-1")
    creation_db.add_message({"conversation_id": cid, "sender": "user", "content": "Private text"})
    creation_db.add_message({"conversation_id": ordinary_id, "sender": "user", "content": "Ordinary chat text"})
    monkeypatch.setattr(dsr_service.DatabasePaths, "get_chacha_db_path", lambda _user_id: creation_db.db_path)
    assert await dsr_service._count_chat_messages("user-1") == 2
    creation_db.close_all_connections()
    assert await dsr_service._erase_chat_messages("user-1") == 4
    with closing(sqlite3.connect(f"{creation_db.db_path.as_uri()}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        receipts = conn.execute("SELECT * FROM workspace_chat_startup_receipts").fetchall()
        conversation = conn.execute("SELECT id FROM conversations WHERE id IN (?, ?)", (cid, ordinary_id)).fetchone()
        message = conn.execute("SELECT id FROM messages WHERE conversation_id IN (?, ?)", (cid, ordinary_id)).fetchone()
        assert conn.execute("SELECT id FROM conversations WHERE id = ?", (foreign_id,)).fetchone() is not None
        assert _preference_chat_ids(conn) == {foreign_id}
    assert conversation is None
    assert message is None
    assert [dict(row) for row in receipts] == [{**receipt_before, "conversation_id": None}]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_preferences", [False, True], ids=["historical", "synthetic-preferences"])
async def test_chat_erasure_preserves_pre_receipt_database_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_preferences: bool,
) -> None:
    """Older ChaCha files without the receipt table retain their original DSR path."""
    path = tmp_path / "old-chacha.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE conversations (id TEXT PRIMARY KEY, client_id TEXT, deleted INTEGER)")
        conn.execute("CREATE TABLE messages (id TEXT PRIMARY KEY, conversation_id TEXT, deleted INTEGER)")
        conn.execute("INSERT INTO conversations VALUES ('chat-1', 'user-1', 0)")
        conn.execute("INSERT INTO messages VALUES ('message-1', 'chat-1', 0)")
        if with_preferences:
            # Current-shaped parent columns without receipts, to exercise the actual fallback probe.
            conn.execute("ALTER TABLE conversations ADD COLUMN scope_type TEXT NOT NULL DEFAULT 'workspace'")
            conn.execute("ALTER TABLE conversations ADD COLUMN source_incarnation_id TEXT NOT NULL DEFAULT 'owned'")
            conn.execute("INSERT INTO conversations VALUES ('chat-2', 'user-2', 0, 'workspace', 'foreign')")
            _seed_tool_preferences(conn, "chat-1", "chat-2")
            assert _preference_chat_ids(conn) == {"chat-1", "chat-2"}
    monkeypatch.setattr(dsr_service.DatabasePaths, "get_chacha_db_path", lambda _user_id: path)
    assert await dsr_service._count_chat_messages("user-1") == 1
    assert await dsr_service._erase_chat_messages("user-1") == 2
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
        assert {row[0] for row in conn.execute("SELECT id FROM conversations")} == (
            {"chat-2"} if with_preferences else set()
        )
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0
        if with_preferences:
            assert _preference_chat_ids(conn) == {"chat-2"}


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["_count_chat_messages", "_erase_chat_messages"])
async def test_chat_receipt_probe_preserves_coverage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    """A broken store follows the existing bounded DSR preview error contract."""
    path = tmp_path / "broken-chacha.db"
    path.write_bytes(b"not a sqlite database")
    monkeypatch.setattr(dsr_service.DatabasePaths, "get_chacha_db_path", lambda _user_id: path)
    with pytest.raises(dsr_service.DataSubjectRequestCoverageUnavailableError):
        await getattr(dsr_service, operation)("user-1")


@pytest.mark.asyncio
async def test_chat_erasure_failure_rolls_back_messages_and_receipt_reference(
    creation_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The file-based eraser cannot commit messages before a failed conversation delete."""
    if creation_db.backend_type.value != "sqlite":
        pytest.skip("Injects a SQLite-only RAISE(ABORT) trigger and reopens the file")
    cid = _start(creation_db).conversation["id"]
    creation_db.add_message({"conversation_id": cid, "sender": "user", "content": "Retained on rollback"})
    with creation_db.transaction() as conn:
        conn.execute("CREATE TRIGGER fail_chat_erasure BEFORE DELETE ON conversations "
                     "BEGIN SELECT RAISE(ABORT, 'injected deletion failure'); END")
    creation_db.close_all_connections()
    monkeypatch.setattr(dsr_service.DatabasePaths, "get_chacha_db_path", lambda _user_id: creation_db.db_path)
    with pytest.raises(sqlite3.IntegrityError, match="injected deletion failure"):
        await dsr_service._erase_chat_messages("user-1")
    with sqlite3.connect(creation_db.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (cid,)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM conversations WHERE id = ?", (cid,)).fetchone()[0] == 1
        assert conn.execute("SELECT conversation_id FROM workspace_chat_startup_receipts").fetchone()[0] == cid


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["_count_chat_messages", "_erase_chat_messages"])
async def test_receipt_erasure_missing_file_after_probe_is_not_recreated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    """A disappeared file keeps the count/error or erase/no-op contract without bootstrap."""
    path = tmp_path / "missing-chacha.db"
    monkeypatch.setattr(dsr_service.DatabasePaths, "get_chacha_db_path", lambda _user_id: path)
    monkeypatch.setattr(dsr_service, "_has_workspace_chat_startup_receipts", lambda _path: True)
    if operation == "_count_chat_messages":
        with pytest.raises(dsr_service.DataSubjectRequestCoverageUnavailableError):
            await dsr_service._count_chat_messages("user-1")
    else:
        assert await dsr_service._erase_chat_messages("user-1") == 0
    assert not path.exists()


@pytest.mark.asyncio
async def test_export_workspace_chat_startup_chats_enforces_receipt_precedence_and_ambiguity(
    creation_db: CharactersRAGDB,
) -> None:
    """DSR export excludes Sync-reassigned foreign receipts and refuses conflicting receipts."""
    if creation_db.backend_type.value != "sqlite":
        pytest.skip("SQLite receipt helper test")
    from tldw_Server_API.app.core.DB_Management.chacha.workspace_chat_startup_privacy import (
        AmbiguousChatOwnership,
        export_workspace_chat_startup_chats,
    )

    owned_cid = _start(creation_db).conversation["id"]
    creation_db.add_message({"conversation_id": owned_cid, "sender": "user", "content": "Owned secret"})
    foreign_cid = creation_db.add_conversation({
        "id": "foreign-receipt-chat", "client_id": "user-1", "scope_type": "workspace", "workspace_id": "ws",
    })
    assert foreign_cid is not None
    creation_db.add_message({"conversation_id": foreign_cid, "sender": "user", "content": "Foreign secret"})

    # Simulate Sync overwriting conversations.client_id on a chat whose immutable receipt belongs to user-2.
    with creation_db.transaction() as conn:
        conn.execute(
            "INSERT INTO workspace_chat_startup_receipts "
            "(owner_user_id, workspace_id, key_digest, binding_digest, request_fingerprint, conversation_id, created_at) "
            "VALUES ('user-2', 'ws', ?, ?, ?, ?, '2026-12-29T00:00:00Z')",
            ("a" * 64, "b" * 64, "c" * 64, foreign_cid),
        )
    creation_db.close_all_connections()

    exported = export_workspace_chat_startup_chats(Path(creation_db.db_path), "user-1")
    assert {c["id"] for c in exported["conversations"]} == {owned_cid}
    assert all(m["conversation_id"] == owned_cid for m in exported["messages"])

    # Conflicting receipts for the same conversation must fail closed with AmbiguousChatOwnership.
    with sqlite3.connect(creation_db.db_path) as conn, conn:
        conn.execute(
            "INSERT INTO workspace_chat_startup_receipts "
            "(owner_user_id, workspace_id, key_digest, binding_digest, request_fingerprint, conversation_id, created_at) "
            "VALUES ('user-2', 'ws', ?, ?, ?, ?, '2026-12-29T00:00:00Z')",
            ("d" * 64, "e" * 64, "f" * 64, owned_cid),
        )
    with pytest.raises(AmbiguousChatOwnership):
        export_workspace_chat_startup_chats(Path(creation_db.db_path), "user-1")
