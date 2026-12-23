import json
import sqlite3
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Chatbooks.import_adapters import openwebui_db as openwebui_db_adapter
from tldw_Server_API.app.core.Chatbooks.import_adapters.openwebui_db import (
    extract_openwebui_db_user,
    preview_openwebui_db,
)
from tldw_Server_API.app.core.DB_Management import OpenWebUI_DB as openwebui_db_reader


pytestmark = pytest.mark.unit


def _message_tree(*, content: str = "secret user content", branched: bool = False) -> dict:
    messages = {
        "user-root": {
            "id": "user-root",
            "role": "user",
            "content": content,
            "timestamp": 1700000000,
            "childrenIds": ["assistant-main", "assistant-alt"] if branched else ["assistant-main"],
        },
        "assistant-main": {
            "id": "assistant-main",
            "role": "assistant",
            "content": "main answer",
            "parentId": "user-root",
            "timestamp": 1700000001,
            "model": "gpt-4o",
            "files": [{"id": "file-1", "name": "notes.pdf"}],
        },
    }
    if branched:
        messages["assistant-alt"] = {
            "id": "assistant-alt",
            "role": "assistant",
            "content": "alternative answer",
            "parentId": "user-root",
            "timestamp": 1700000002,
        }
    return {
        "history": {
            "currentId": "assistant-main",
            "messages": messages,
        },
        "models": ["gpt-4o"],
    }


def _malformed_message_tree(message_count: int) -> dict:
    return {
        "history": {
            "currentId": "malformed-0",
            "messages": {
                f"malformed-{index}": "not a message object"
                for index in range(message_count)
            },
        },
    }


def _write_openwebui_db(
    path: Path,
    *,
    users: list[dict],
    chats: list[dict],
    folders: list[dict] | None = None,
) -> Path:
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            """
            CREATE TABLE user (
                id TEXT PRIMARY KEY,
                name TEXT,
                email TEXT,
                role TEXT,
                created_at INTEGER,
                updated_at INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE folder (
                id TEXT PRIMARY KEY,
                parent_id TEXT,
                user_id TEXT,
                name TEXT,
                items TEXT,
                meta TEXT,
                is_expanded INTEGER,
                created_at INTEGER,
                updated_at INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE chat (
                id TEXT PRIMARY KEY,
                user_id TEXT,
                title TEXT,
                chat TEXT,
                created_at INTEGER,
                updated_at INTEGER,
                share_id TEXT,
                archived INTEGER,
                pinned INTEGER,
                meta TEXT,
                folder_id TEXT
            )
            """
        )
        conn.executemany(
            "INSERT INTO user (id, name, email, role, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    user["id"],
                    user.get("name"),
                    user.get("email"),
                    user.get("role", "user"),
                    user.get("created_at", 1700000000),
                    user.get("updated_at", 1700000001),
                )
                for user in users
            ],
        )
        conn.executemany(
            """
            INSERT INTO folder (id, parent_id, user_id, name, items, meta, is_expanded, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    folder["id"],
                    folder.get("parent_id"),
                    folder["user_id"],
                    folder["name"],
                    json.dumps(folder.get("items", [])),
                    json.dumps(folder.get("meta", {})),
                    1,
                    folder.get("created_at", 1700000000),
                    folder.get("updated_at", 1700000001),
                )
                for folder in folders or []
            ],
        )
        conn.executemany(
            """
            INSERT INTO chat (id, user_id, title, chat, created_at, updated_at, share_id, archived, pinned, meta, folder_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    chat["id"],
                    chat["user_id"],
                    chat["title"],
                    json.dumps(chat["chat"]),
                    chat.get("created_at", 1700000100),
                    chat.get("updated_at", 1700000200),
                    chat.get("share_id"),
                    int(bool(chat.get("archived", False))),
                    int(bool(chat.get("pinned", False))),
                    json.dumps(chat.get("meta", {})),
                    chat.get("folder_id"),
                )
                for chat in chats
            ],
        )
        conn.commit()
    finally:
        conn.close()
    return path


def _standard_db(tmp_path: Path) -> Path:
    return _write_openwebui_db(
        tmp_path / "webui.db",
        users=[
            {"id": "user-a", "name": "Alice", "email": "alice@example.test"},
            {"id": "user-b", "name": "Bob", "email": "bob@example.test"},
        ],
        folders=[
            {"id": "folder-root", "user_id": "user-a", "name": "Research", "items": ["chat-other"]},
            {"id": "folder-child", "parent_id": "folder-root", "user_id": "user-a", "name": "Papers"},
        ],
        chats=[
            {
                "id": "chat-a",
                "user_id": "user-a",
                "title": "Alice research",
                "chat": _message_tree(branched=True),
                "folder_id": "folder-child",
                "archived": True,
                "pinned": True,
                "meta": {"project": "Migration"},
            },
            {
                "id": "chat-b",
                "user_id": "user-b",
                "title": "Bob notes",
                "chat": _message_tree(content="bob private content"),
            },
        ],
    )


def test_preview_openwebui_db_rejects_non_sqlite_file(tmp_path):
    db_path = tmp_path / "webui.db"
    db_path.write_bytes(b"not a sqlite database")

    with pytest.raises(ValueError, match="Invalid OpenWebUI SQLite database"):
        preview_openwebui_db(db_path)


def test_preview_openwebui_db_rejects_missing_required_schema(tmp_path):
    db_path = tmp_path / "missing-schema.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE user (id TEXT PRIMARY KEY)")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(ValueError, match="missing required OpenWebUI table"):
        preview_openwebui_db(db_path)


def test_open_validated_db_uses_path_as_uri_for_read_only_connection(tmp_path, monkeypatch):
    db_path = tmp_path / "webui with spaces.db"
    db_path.write_bytes(b"SQLite format 3\x00")
    connect_calls: list[tuple[str, bool]] = []

    class FakeConnection:
        row_factory = None

        def enable_load_extension(self, _enabled):
            return None

        def close(self):
            return None

    def fake_connect(database, *, uri=False):
        connect_calls.append((database, uri))
        return FakeConnection()

    monkeypatch.setattr(openwebui_db_reader.sqlite3, "connect", fake_connect)
    monkeypatch.setattr(openwebui_db_reader, "validate_openwebui_schema", lambda _conn: None)

    with openwebui_db_adapter._open_validated_db(db_path):
        pass

    assert connect_calls == [(f"{db_path.resolve().as_uri()}?mode=ro", True)]


def test_iter_chats_for_user_returns_lazy_rows(tmp_path):
    db_path = _standard_db(tmp_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = openwebui_db_adapter._iter_chats_for_user(conn, "user-a")

        assert not isinstance(rows, list)
        assert [row["id"] for row in rows] == ["chat-a"]
    finally:
        conn.close()


def test_preview_openwebui_db_caps_warning_details_but_preserves_count(tmp_path):
    warning_count = openwebui_db_adapter.MAX_PREVIEW_WARNINGS_PER_USER + 25
    db_path = _write_openwebui_db(
        tmp_path / "many-warnings.db",
        users=[{"id": "user-a", "name": "Alice"}],
        chats=[
            {
                "id": "chat-many-warnings",
                "user_id": "user-a",
                "title": "Many warnings",
                "chat": _malformed_message_tree(warning_count),
            }
        ],
    )

    preview = preview_openwebui_db(db_path)

    assert preview.users[0].warning_count == warning_count
    assert len(preview.users[0].warnings) <= openwebui_db_adapter.MAX_PREVIEW_WARNINGS_PER_USER + 1
    assert any("Warnings truncated" in warning for warning in preview.users[0].warnings)
    assert len(preview.warnings) <= openwebui_db_adapter.MAX_PREVIEW_WARNINGS_TOTAL + 1


def test_openwebui_db_adapter_keeps_raw_sql_in_db_management_layer():
    adapter_path = Path(openwebui_db_adapter.__file__)
    adapter_source = adapter_path.read_text(encoding="utf-8")

    assert ".execute(" not in adapter_source
    assert "sqlite_master" not in adapter_source
    assert "PRAGMA" not in adapter_source


def test_preview_openwebui_db_lists_users_counts_and_hides_content(tmp_path):
    db_path = _standard_db(tmp_path)

    preview = preview_openwebui_db(db_path, duplicate_lookup=lambda external_ref: external_ref == "chat-a")
    data = preview.to_dict()

    assert data["user_count"] == 2
    alice = next(user for user in data["users"] if user["source_user_id"] == "user-a")
    bob = next(user for user in data["users"] if user["source_user_id"] == "user-b")
    assert alice["display_label"] == "Alice"
    assert alice["chat_count"] == 1
    assert alice["folder_count"] == 2
    assert alice["message_count"] == 3
    assert alice["branched_chat_count"] == 1
    assert alice["duplicate_chat_count"] == 1
    assert alice["archived_chat_count"] == 1
    assert alice["pinned_chat_count"] == 1
    assert alice["attachment_reference_count"] == 1
    assert bob["chat_count"] == 1
    assert "secret user content" not in json.dumps(data)
    assert "bob private content" not in json.dumps(data)


def test_preview_openwebui_db_rejects_too_many_chats_per_user(tmp_path):
    db_path = _write_openwebui_db(
        tmp_path / "too-many-chats.db",
        users=[{"id": "user-a", "name": "Alice"}],
        chats=[
            {"id": "chat-a", "user_id": "user-a", "title": "A", "chat": _message_tree()},
            {"id": "chat-b", "user_id": "user-a", "title": "B", "chat": _message_tree()},
        ],
    )

    with pytest.raises(ValueError, match="too many OpenWebUI chats"):
        preview_openwebui_db(db_path, max_chats_per_user=1)


def test_extract_openwebui_db_user_imports_only_selected_user_and_folder_plan(tmp_path):
    db_path = _standard_db(tmp_path)

    result = extract_openwebui_db_user(db_path, selected_user_id="user-a")

    assert result.selected_user_id == "user-a"
    assert result.selected_user_label == "Alice"
    assert [chat.external_ref for chat in result.chats] == ["chat-a"]
    chat = result.chats[0]
    assert chat.title == "Alice research"
    assert chat.is_branched is True
    assert [message.source_id for message in chat.messages] == [
        "user-root",
        "assistant-main",
        "assistant-alt",
    ]
    assert chat.source_metadata["source_kind"] == "openwebui_db"
    assert chat.source_metadata["source_user_id"] == "user-a"
    assert chat.source_metadata["folder_id"] == "folder-child"
    assert chat.source_metadata["meta"] == {"project": "Migration"}
    folder_plan = result.folder_plans_by_external_ref["chat-a"]
    assert folder_plan.source_folder_id == "folder-child"
    assert folder_plan.source_path == ["Research", "Papers"]
    assert any("folder.items" in warning for warning in result.warnings)


def test_extract_openwebui_db_user_rejects_too_many_messages(tmp_path):
    db_path = _standard_db(tmp_path)

    with pytest.raises(ValueError, match="too many OpenWebUI messages"):
        extract_openwebui_db_user(db_path, selected_user_id="user-a", max_total_messages=2)


def test_extract_openwebui_db_user_routes_folder_cycles_to_unfiled(tmp_path):
    db_path = _write_openwebui_db(
        tmp_path / "cycle.db",
        users=[{"id": "user-a", "name": "Alice"}],
        folders=[
            {"id": "folder-a", "parent_id": "folder-b", "user_id": "user-a", "name": "A"},
            {"id": "folder-b", "parent_id": "folder-a", "user_id": "user-a", "name": "B"},
        ],
        chats=[
            {
                "id": "chat-cycle",
                "user_id": "user-a",
                "title": "Cycle",
                "chat": _message_tree(),
                "folder_id": "folder-a",
            }
        ],
    )

    result = extract_openwebui_db_user(db_path, selected_user_id="user-a")

    folder_plan = result.folder_plans_by_external_ref["chat-cycle"]
    assert folder_plan.source_path == ["Unfiled"]
    assert any("cycle" in warning.lower() for warning in result.warnings)


@pytest.mark.parametrize("operation", ["preview", "extract"])
def test_shared_folder_is_resolved_once_per_operation(tmp_path, monkeypatch, operation):
    chat_ids = [str(i) for i in range(1_000)]
    path = _write_openwebui_db(
        tmp_path / "large-folder.db",
        users=[{"id": "u"}],
        folders=[
            {"id": "root", "user_id": "u", "name": "Research"},
            {"id": "f", "parent_id": "root", "user_id": "u", "name": "Papers", "items": list(range(1_000))},
        ],
        chats=[
            {"id": chat_id, "title": "Chat", "user_id": "u", "folder_id": "f", "chat": _message_tree()}
            for chat_id in chat_ids
        ],
    )
    decode = openwebui_db_adapter._loads_json_array
    load = openwebui_db_adapter._load_folders_for_user
    decodes = visits = ancestor_reads = 0

    class CountedItems(list):
        def __iter__(self):
            nonlocal visits
            for item in super().__iter__():
                visits += 1
                yield item

    def counted_decode(value):
        nonlocal decodes
        decodes += 1
        return CountedItems(decode(value))

    class CountedRoot(dict):
        def __getitem__(self, key):
            nonlocal ancestor_reads
            if key == "parent_id":
                ancestor_reads += 1
            return super().__getitem__(key)

    def counted_load(conn, user_id):
        rows = load(conn, user_id)
        rows["root"] = CountedRoot(rows["root"])
        return rows

    monkeypatch.setattr(openwebui_db_adapter, "_loads_json_array", counted_decode)
    monkeypatch.setattr(openwebui_db_adapter, "_load_folders_for_user", counted_load)
    if operation == "preview":
        user = preview_openwebui_db(path).users[0]
        assert (user.chat_count, user.folder_count, user.warning_count) == (1_000, 2, 0)
    else:
        result = extract_openwebui_db_user(path, selected_user_id="u")
        assert not result.warnings
        plans = result.folder_plans_by_external_ref
        assert all(plans[chat_id].source_path == ["Research", "Papers"] for chat_id in chat_ids)
        assert plans["0"].source_path is not plans["1"].source_path
    assert (decodes, visits, ancestor_reads) == (1, 1_000, 1)


def test_repeated_folder_warnings_preserve_each_chat_and_error_precedence(tmp_path):
    folders = [
        {"id": "ok", "name": "Papers", "items": ["a"], "meta": {"nested": [1]}},
        {"id": "cycle-a", "name": "A", "parent_id": "cycle-b"},
        {"id": "cycle-b", "name": "B", "parent_id": "cycle-a"},
        {"id": "leaf", "name": "Leaf", "parent_id": "orphan"},
        {"id": "orphan", "name": "Orphan", "parent_id": "absent"},
    ]
    placements = ["ok", "ok", "ok", "cycle-a", "cycle-a", "cycle-b", "leaf", "leaf", "absent", None]
    path = _write_openwebui_db(
        tmp_path / "warnings.db",
        users=[{"id": "u"}],
        folders=[dict(folder, user_id="u") for folder in folders],
        chats=[
            {
                "id": chat_id,
                "title": "Chat",
                "user_id": "u",
                "folder_id": folder,
                "chat": _message_tree(),
                "archived": chat_id in "bd",
                "pinned": chat_id == "g",
            }
            for chat_id, folder in zip("abcdefghij", placements, strict=True)
        ],
    )
    expected = [
        "OpenWebUI folder.items drift for chat b: chat.folder_id ok is authoritative.",
        "OpenWebUI folder.items drift for chat c: chat.folder_id ok is authoritative.",
        "OpenWebUI folder cycle detected at folder cycle-a; routed chat d to Unfiled.",
        "OpenWebUI folder cycle detected at folder cycle-a; routed chat e to Unfiled.",
        "OpenWebUI folder cycle detected at folder cycle-b; routed chat f to Unfiled.",
        "OpenWebUI folder orphan references missing parent absent; routed chat g to Unfiled.",
        "OpenWebUI folder orphan references missing parent absent; routed chat h to Unfiled.",
        "OpenWebUI chat i references missing folder absent; routed to Unfiled.",
    ]
    preview = preview_openwebui_db(path)
    user = preview.users[0]
    assert preview.warnings == user.warnings == expected
    assert (user.warning_count, user.archived_chat_count, user.pinned_chat_count) == (len(expected), 2, 1)
    result = extract_openwebui_db_user(path, selected_user_id="u")
    assert result.warnings == expected
    plans = result.folder_plans_by_external_ref
    assert all(plans[chat_id].source_path == ["Papers"] for chat_id in "abc")
    assert all(plans[chat_id].source_path == ["Unfiled"] for chat_id in "defghij")
    assert plans["g"].source_parent_id == "orphan"
    plans["a"].source_meta["nested"].append(2)
    assert plans["b"].source_meta == {"nested": [1]}
