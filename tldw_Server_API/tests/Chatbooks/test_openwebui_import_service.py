"""OpenWebUI import preserves source data without granting local conversation authority."""

import json
import sqlite3
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Character_Chat.character_conversation_factory import (
    create_character_conversation,
)
from tldw_Server_API.app.core.Character_Chat.chat_settings_validation import (
    INTERNAL_CHAT_SETTINGS_KEYS,
    MAX_CHAT_SETTINGS_BYTES,
)
from tldw_Server_API.app.core.Chatbooks import chatbook_service as chatbook_service_module
from tldw_Server_API.app.core.Chatbooks.chatbook_models import ConflictResolution
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.Chatbooks.exceptions import DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendType,
    CharactersRAGDB,
    ConflictError,
)
from tldw_Server_API.app.core.Sync.v2 import server_origin

pytestmark = pytest.mark.unit

_IMPORT_BACKENDS = pytest.mark.parametrize(
    "openwebui_service", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True,
)


@pytest.fixture()
def openwebui_service(tmp_path, request, monkeypatch):
    backend = request.getfixturevalue("pg_restricted_backend") if getattr(request, "param", None) == "postgres" else None
    db = CharactersRAGDB(
        db_path=str(tmp_path / "openwebui-import.sqlite"),
        client_id="1" if backend is not None else "openwebui-import-user",
        backend=backend,
    )
    monkeypatch.setattr(server_origin, "get_active_server_origin_sync_service_for_user", lambda _owner: None)
    try:
        with chacha_operation(independent=True):
            db.add_character_card({"name": "OpenWebUI Import Assistant"})
            service = ChatbookService(user_id="1", db=db)
            service.temp_dir = tmp_path / "chatbooks-temp"
            service.import_dir = tmp_path / "chatbooks-imports"
            service.temp_dir.mkdir(parents=True, exist_ok=True)
            service.import_dir.mkdir(parents=True, exist_ok=True)
            yield service
    finally:
        db.close_all_connections()


def _write_export(service: ChatbookService, payload: list[dict]) -> str:
    path = service.temp_dir / "openwebui.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def _seed_roleplay_conversation(service: ChatbookService) -> str:
    character_id = service.db.add_character_card(
        {
            "name": "OpenWebUI settings boundary",
            "first_message": "Frozen hello.",
            "client_id": service.db.client_id,
        }
    )
    return create_character_conversation(
        service.db,
        conversation_data={
            "character_id": character_id,
            "title": "OpenWebUI settings boundary",
            "client_id": service.db.client_id,
        },
        provider="local-llm",
        model="local-test",
    )


def _settings_at_public_limit(
    settings: dict,
    *,
    public_updates: dict | None = None,
) -> dict:
    internal = {
        key: settings[key]
        for key in INTERNAL_CHAT_SETTINGS_KEYS
        if key in settings
    }
    public = {
        key: value
        for key, value in settings.items()
        if key not in INTERNAL_CHAT_SETTINGS_KEYS
    }
    if public_updates:
        public.update(public_updates)
    public["boundaryPadding"] = ""
    padding_size = MAX_CHAT_SETTINGS_BYTES - len(_canonical_json_bytes(public))
    assert padding_size >= 0
    public["boundaryPadding"] = "x" * padding_size
    assert len(_canonical_json_bytes(public)) == MAX_CHAT_SETTINGS_BYTES
    return {**public, **internal}


def test_openwebui_metadata_merge_uses_settings_version_cas():
    class _StubDB:
        conversation_resume_store = property(lambda self: self)
        def __init__(self) -> None:
            self.expected_settings_version = None

        def get_conversation_settings(self, conversation_id: str):
            return {
                "settings": {"roleplayBehaviorV1": {"digest": "preserved"}},
                "settings_version": 6,
            }

        def transaction(self):
            return nullcontext(self)

        def get_roleplay_resume_state(
            self,
            conversation_id: str,
            *,
            conn,
            lock_for_update: bool,
        ):
            assert conn is self
            assert lock_for_update is True
            return {
                "settings": {"preserved": True},
                "settings_version": 6,
                "behavior_snapshot": {"status": "missing"},
                "conversation": {"character_id": 1},
            }

        def upsert_conversation_settings(
            self,
            conversation_id: str,
            settings: dict,
            *,
            conn=None,
            expected_settings_version: int | None = None,
        ) -> bool:
            assert conn is self
            self.expected_settings_version = expected_settings_version
            assert settings["preserved"] is True
            return True

    service = ChatbookService.__new__(ChatbookService)
    service.db = _StubDB()
    plan = SimpleNamespace(
        source_metadata={},
        history_current_id="message-1",
        is_branched=False,
    )

    assert service._store_openwebui_conversation_settings(
        "conversation-1",
        plan,
        "external-1",
    )
    assert service.db.expected_settings_version == 6


def test_openwebui_metadata_merge_converts_cas_conflict_to_controlled_failure():
    class _ConflictingDB:
        conversation_resume_store = property(lambda self: self)
        def get_conversation_settings(self, conversation_id: str):
            return {"settings": {}, "settings_version": 6}

        def transaction(self):
            return nullcontext(self)

        def get_roleplay_resume_state(
            self,
            conversation_id: str,
            *,
            conn,
            lock_for_update: bool,
        ):
            return {
                "settings": {},
                "settings_version": 6,
                "behavior_snapshot": {"status": "missing"},
                "conversation": {"character_id": 1},
            }

        def upsert_conversation_settings(
            self,
            conversation_id: str,
            settings: dict,
            *,
            conn=None,
            expected_settings_version: int | None = None,
        ) -> bool:
            raise ConflictError("stale settings")

    service = ChatbookService.__new__(ChatbookService)
    service.db = _ConflictingDB()
    plan = SimpleNamespace(
        source_metadata={},
        history_current_id="message-1",
        is_branched=False,
    )

    assert not service._store_openwebui_conversation_settings(
        "conversation-1",
        plan,
        "external-1",
    )


def test_openwebui_metadata_merge_rejects_public_limit_overflow_atomically(
    openwebui_service,
):
    conversation_id = _seed_roleplay_conversation(openwebui_service)
    state = openwebui_service.db.conversation_resume_store.get_roleplay_resume_state(conversation_id)
    bounded = _settings_at_public_limit(dict(state["settings"]))
    assert openwebui_service.db.upsert_conversation_settings(
        conversation_id,
        bounded,
        expected_settings_version=state["settings_version"],
    )
    before = openwebui_service.db.conversation_resume_store.get_roleplay_resume_state(conversation_id)
    plan = SimpleNamespace(
        source_metadata={},
        history_current_id="message-1",
        is_branched=False,
    )

    assert not openwebui_service._store_openwebui_conversation_settings(
        conversation_id,
        plan,
        "external-1",
    )

    after = openwebui_service.db.conversation_resume_store.get_roleplay_resume_state(conversation_id)
    assert after["settings"] == before["settings"]
    assert after["settings_version"] == before["settings_version"]
    assert after["history_version"] == before["history_version"]


def test_openwebui_import_mapping_rejects_public_limit_overflow_atomically(
    openwebui_service,
):
    conversation_id = _seed_roleplay_conversation(openwebui_service)
    state = openwebui_service.db.conversation_resume_store.get_roleplay_resume_state(conversation_id)
    bounded = _settings_at_public_limit(
        dict(state["settings"]),
        public_updates={
            "openwebui_import": {
                "source": "openwebui",
                "external_ref": "external-1",
                "history_current_id": "message-1",
                "branched": False,
                "metadata": {},
            }
        },
    )
    assert openwebui_service.db.upsert_conversation_settings(
        conversation_id,
        bounded,
        expected_settings_version=state["settings_version"],
    )
    before = openwebui_service.db.conversation_resume_store.get_roleplay_resume_state(conversation_id)

    assert not openwebui_service._record_openwebui_import_mapping(
        conversation_id,
        import_scope_id="scope-1",
        source_format="openwebui_json",
    )

    after = openwebui_service.db.conversation_resume_store.get_roleplay_resume_state(conversation_id)
    assert after["settings"] == before["settings"]
    assert after["settings_version"] == before["settings_version"]
    assert after["history_version"] == before["history_version"]


def _branched_export() -> list[dict]:
    return [
        {
            "id": "chat-branched",
            "chat": {
                "title": "Branch preserving import",
                "models": ["gpt-4o"],
                "history": {
                    "currentId": "assistant-main",
                    "messages": {
                        "user-root": {
                            "id": "user-root",
                            "role": "user",
                            "content": "Compare two retrieval strategies.",
                            "timestamp": 1700000000,
                            "childrenIds": ["assistant-main", "assistant-alt"],
                        },
                        "assistant-main": {
                            "id": "assistant-main",
                            "role": "assistant",
                            "content": "Use hybrid retrieval.",
                            "parentId": "user-root",
                            "timestamp": 1700000001,
                            "model": "gpt-4o",
                        },
                        "assistant-alt": {
                            "id": "assistant-alt",
                            "role": "assistant",
                            "content": "Use keyword search first.",
                            "parentId": "user-root",
                            "timestamp": 1700000002,
                            "files": [{"id": "file-1", "name": "notes.pdf"}],
                        },
                    },
                },
            },
        }
    ]


def _write_openwebui_db(
    service: ChatbookService,
    *,
    chat_meta: dict | None = None,
    chat_payload: dict | None = None,
) -> str:
    path = service.temp_dir / "webui.db"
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
                ("user-a", "Alice", "alice@example.test", "user", 1700000000, 1700000001),
                ("user-b", "Bob", "bob@example.test", "user", 1700000000, 1700000001),
            ],
        )
        conn.execute(
            """
            INSERT INTO folder (id, parent_id, user_id, name, items, meta, is_expanded, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "folder-a",
                None,
                "user-a",
                "Research",
                json.dumps(["chat-a"]),
                json.dumps({"color": "blue"}),
                1,
                1700000000,
                1700000001,
            ),
        )
        conn.executemany(
            """
            INSERT INTO chat (id, user_id, title, chat, created_at, updated_at, share_id, archived, pinned, meta, folder_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    "chat-a",
                    "user-a",
                    "Alice DB chat",
                    json.dumps(chat_payload or _branched_export()[0]["chat"]),
                    1700000100,
                    1700000200,
                    None,
                    0,
                    1,
                    json.dumps(chat_meta or {"project": "Migration"}),
                    "folder-a",
                ),
                (
                    "chat-b",
                    "user-b",
                    "Bob DB chat",
                    json.dumps(_branched_export()[0]["chat"]),
                    1700000100,
                    1700000200,
                    None,
                    0,
                    0,
                    json.dumps({}),
                    None,
                ),
            ],
        )
        conn.commit()
    finally:
        conn.close()
    return str(path)


def test_reversed_openwebui_chain_reads_each_edge_once():
    reads = 0

    class Message:
        def __init__(self, index: int) -> None:
            self.source_id = str(index)

        @property
        def parent_source_id(self) -> str | None:
            nonlocal reads
            reads += 1
            index = int(self.source_id)
            return str(index - 1) if index else None

    chain = [Message(i) for i in reversed(range(500))]
    ordered, warnings = ChatbookService._ordered_openwebui_messages(SimpleNamespace(messages=chain))
    assert ordered == chain[::-1]
    assert not warnings
    assert reads <= 2 * len(chain)


@pytest.mark.parametrize("source_format", ["json", "db"])
def test_openwebui_import_counts_unresolved_dependencies_and_keeps_siblings(
    openwebui_service, source_format, monkeypatch
):
    service = openwebui_service
    payload = _branched_export()
    history = payload[0]["chat"]["history"]
    history["currentId"] = "second"
    edges = {
        "first": "root",
        "cycle-b": "cycle-a",
        "orphan": "missing",
        "root": None,
        "second": "root",
        "cycle-a": "cycle-b",
        "blocked": "cycle-a",
    }
    history["messages"] = {
        key: {"id": key, "parentId": parent, "role": "user", "content": key, "timestamp": 1700000000}
        for key, parent in edges.items()
    }
    inserted = []
    add = service.db.add_message

    def capture(message, *args, **kwargs):
        inserted.append(message)
        return add(message, *args, **kwargs)

    monkeypatch.setattr(service.db, "add_message", capture)
    try:
        if source_format == "json":
            success, detail, result = service.import_openwebui_json(
                _write_export(service, payload), ConflictResolution.SKIP
            )
        else:
            success, detail, result = service.import_openwebui_db(
                _write_openwebui_db(service, chat_payload=payload[0]["chat"]),
                selected_user_id="user-a",
                conflict_resolution=ConflictResolution.SKIP,
            )
        assert success, detail
        assert result["imported_messages"] == 4
        assert result["skipped_messages"] == 3
        assert sum("missing parent missing" in w for w in result["warnings"]) == 1
        assert sum("dependency skipped: blocked, cycle-a, cycle-b" in w for w in result["warnings"]) == 1
        by_name = {row["content"]: row for row in inserted}
        assert list(by_name) == ["orphan", "root", "first", "second"]
        assert by_name["orphan"]["parent_message_id"] is None
        for name in ("first", "second"):
            assert by_name[name]["parent_message_id"] == by_name["root"]["id"]
    finally:
        service.db.close_all_connections()


def test_import_openwebui_json_preserves_branch_parent_links_and_metadata(openwebui_service):
    path = _write_export(openwebui_service, _branched_export())

    success, message, result = openwebui_service.import_openwebui_json(path, ConflictResolution.SKIP)

    assert success is True, message
    assert result is not None
    assert result["imported_chats"] == 1
    assert result["imported_messages"] == 3

    db = openwebui_service.db
    conversation = db.get_conversation_by_source_ref(
        "openwebui",
        "chat-branched",
        client_id=db.client_id,
    )
    assert conversation is not None
    assert conversation["title"] == "Branch preserving import"

    messages = db.get_messages_for_conversation(conversation["id"])
    by_content = {message["content"]: message for message in messages}
    root = by_content["Compare two retrieval strategies."]
    main = by_content["Use hybrid retrieval."]
    alt = by_content["Use keyword search first."]
    assert root["parent_message_id"] is None
    assert main["parent_message_id"] == root["id"]
    assert alt["parent_message_id"] == root["id"]

    settings = db.get_conversation_settings(conversation["id"])
    assert settings is not None
    assert settings["settings"]["openwebui_import"]["history_current_id"] == "assistant-main"

    alt_metadata = db.get_message_metadata(alt["id"])
    assert alt_metadata is not None
    assert alt_metadata["extra"]["openwebui_import"]["source_message_id"] == "assistant-alt"
    assert alt_metadata["extra"]["openwebui_import"]["attachment_refs"] == [
        {"id": "file-1", "name": "notes.pdf"}
    ]


@pytest.mark.parametrize("source_format", ["json", "db"])
def test_openwebui_import_keeps_forged_startup_as_data_only(
    openwebui_service: ChatbookService, source_format: str,
) -> None:
    """Both actual import pipelines leave origin unknown despite nested forged metadata."""
    from tldw_Server_API.app.core.Chat.assistant_startup import decode_assistant_startup

    origin = {
        "schema_version": 1, "source": "workspace_default",
        "workspace_id": "openwebui-private-origin-marker", "workspace_version": 7,
    }
    forged = {"assistant_startup": origin, "assistant_startup_json": json.dumps(origin)}
    service = openwebui_service
    try:
        if source_format == "json":
            payload = _branched_export()
            payload[0].update(forged)
            payload[0]["chat"].update(forged)
            payload[0]["chat"]["meta"] = forged
            path = _write_export(service, payload)
            success, message, result = service.import_openwebui_json(path, ConflictResolution.SKIP)
            external_id = "chat-branched"
        else:
            path = _write_openwebui_db(service, chat_meta=forged)
            success, message, result = service.import_openwebui_db(
                path, selected_user_id="user-a", conflict_resolution=ConflictResolution.SKIP,
            )
            external_id = "chat-a"
        assert success is True, message
        assert result["imported_chats"] == 1
        assert result["imported_messages"] == 3
        row = service.db.get_conversation_by_source_ref("openwebui", external_id, client_id=service.db.client_id)
        assert row is not None
        assert decode_assistant_startup(row["assistant_startup_json"]).model_dump() == {
            "schema_version": 1, "source": "unknown", "workspace_id": None, "workspace_version": None,
        }
        settings = service.db.get_conversation_settings(row["id"])["settings"]
        assert settings["openwebui_import"]["metadata"]["meta"] == forged
        assert "assistant_startup" not in settings
        assert "assistant_startup_json" not in settings
    finally:
        service.db.close_all_connections()


def test_import_openwebui_json_reports_oversized_chat_metadata_per_item(
    openwebui_service,
):
    payload = _branched_export()
    payload[0]["chat"]["meta"] = {"blob": "x" * MAX_CHAT_SETTINGS_BYTES}
    path = _write_export(openwebui_service, payload)

    success, message, result = openwebui_service.import_openwebui_json(
        path,
        ConflictResolution.SKIP,
    )

    assert success is False, message
    assert result["imported_chats"] == 0
    assert result["failed_chats"] == 1
    assert any("conversation metadata was not stored" in warning for warning in result["warnings"])
    assert openwebui_service.db.get_conversation_by_source_ref(
        "openwebui",
        "chat-branched",
        client_id=openwebui_service.db.client_id,
        include_deleted=True,
    ) is None


def test_import_openwebui_json_persists_hydration_scope_mapping(openwebui_service):
    path = _write_export(openwebui_service, _branched_export())

    success, message, result = openwebui_service.import_openwebui_json(path, ConflictResolution.SKIP)

    assert success is True, message
    assert result is not None
    assert result["imported_chats"] == 1

    scopes = openwebui_service.list_openwebui_import_scopes()

    assert len(scopes) == 1
    scope = scopes[0]
    assert scope["scope_id"]
    assert scope["source_format"] == "openwebui_json"
    assert scope["source_user_id"] is None
    assert scope["source_user_label"] is None
    assert scope["conversation_count"] == 1
    assert scope["attachment_reference_count"] == 1
    assert scope["created_at"] is not None
    assert scope["conversations"] == [
        {
            "source_conversation_id": "chat-branched",
            "conversation_id": scope["conversation_ids"][0],
            "title": "Branch preserving import",
            "attachment_reference_count": 1,
        }
    ]
    assert scope["conversation_ids"] == [scope["conversations"][0]["conversation_id"]]
    assert "openwebui.json" not in json.dumps(scope)


def test_preview_openwebui_db_lists_source_users(openwebui_service):
    path = _write_openwebui_db(openwebui_service)

    preview, error = openwebui_service.preview_openwebui_db(path)

    assert error is None
    assert preview["user_count"] == 2
    alice = next(user for user in preview["users"] if user["source_user_id"] == "user-a")
    assert alice["display_label"] == "Alice"
    assert alice["chat_count"] == 1
    assert alice["pinned_chat_count"] == 1


@_IMPORT_BACKENDS
def test_import_openwebui_db_imports_only_selected_user(openwebui_service):
    path = _write_openwebui_db(openwebui_service)

    success, message, result = openwebui_service.import_openwebui_db(
        path,
        selected_user_id="user-a",
        conflict_resolution=ConflictResolution.SKIP,
    )

    assert success is True, message
    assert result["selected_user_id"] == "user-a"
    assert result["selected_user_label"] == "Alice"
    assert result["imported_chats"] == 1
    assert result["imported_messages"] == 3
    assert result["mirrored_folders"] == 1
    assert result["folder_links"] == 1

    retried, retry_message, retry_result = openwebui_service.import_openwebui_db(
        path, selected_user_id="user-a", conflict_resolution=ConflictResolution.SKIP,
    )
    assert retried is True, retry_message
    assert retry_result["imported_chats"] == retry_result["folder_links"] == 0
    assert retry_result["duplicate_chats"] == retry_result["skipped_chats"] == 1

    db = openwebui_service.db
    imported = db.get_conversation_by_source_ref("openwebui", "chat-a", client_id=db.client_id)
    assert imported is not None
    assert db.get_conversation_by_source_ref("openwebui", "chat-b", client_id=db.client_id) is None

    settings = db.get_conversation_settings(imported["id"])
    metadata = settings["settings"]["openwebui_import"]["metadata"]
    assert metadata["source_kind"] == "openwebui_db"
    assert metadata["source_user_id"] == "user-a"
    assert metadata["folder_id"] == "folder-a"

    openwebui_root = db.get_keyword_collection_by_name("OpenWebUI")
    user_folder = db.get_keyword_collection_by_name("Alice (user-a)")
    research_folder = db.get_keyword_collection_by_name("Research")
    assert openwebui_root is not None
    assert user_folder is not None
    assert research_folder is not None
    collection_keyword_ids = {
        keyword["id"] for keyword in db.get_keywords_for_collection(research_folder["id"])
    }
    conversation_keyword_ids = {
        keyword["id"] for keyword in db.get_keywords_for_conversation(imported["id"])
    }
    assert collection_keyword_ids & conversation_keyword_ids


@_IMPORT_BACKENDS
def test_import_openwebui_db_keeps_chat_when_local_folder_mirror_rolls_back(openwebui_service, monkeypatch):
    service = openwebui_service
    db = service.db
    path = _write_openwebui_db(service)
    link = db.link_conversation_to_keyword
    calls = []

    def fail_after_real_link(*args, **kwargs):
        assert link(*args, **kwargs)
        calls.append(True)
        error = BackendDatabaseError if db.backend_type == BackendType.POSTGRESQL else sqlite3.OperationalError
        raise error("injected storage detail after both folder links")

    monkeypatch.setattr(db, "link_conversation_to_keyword", fail_after_real_link)
    success, message, result = service.import_openwebui_db(path, selected_user_id="user-a")

    assert success is True, message
    assert calls == [True]
    assert result["imported_chats"] == 1 and result["imported_messages"] == 3
    assert result["failed_chats"] == result["mirrored_folders"] == result["folder_links"] == 0
    assert any("folder mirroring failed" in warning for warning in result["warnings"])
    assert all("injected storage detail" not in warning for warning in result["warnings"])
    imported = db.get_conversation_by_source_ref("openwebui", "chat-a", client_id=db.client_id)
    assert imported is not None
    assert len(db.get_messages_for_conversation(imported["id"])) == 3
    assert db.list_keyword_collections() == db.list_keywords() == []
    assert db.get_keywords_for_conversation(imported["id"]) == []


@pytest.mark.parametrize("openwebui_service", [pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
@pytest.mark.parametrize("begin_succeeded", [False, True], ids=["before-begin", "after-begin"])
def test_openwebui_native_mirror_start_failure_keeps_chat_and_releases_checkout(
    openwebui_service, monkeypatch, begin_succeeded,
):
    from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import psycopg

    service = openwebui_service
    db = service.db
    path = _write_openwebui_db(service)
    mirror = chatbook_service_module.mirror_openwebui_folder_for_conversation
    execute = psycopg.Cursor.execute
    begin_statuses = []

    def fail_native_begin(cursor, query, *args, **kwargs):
        if type(cursor) is psycopg.Cursor and str(query).startswith("BEGIN"):
            if begin_succeeded:
                execute(cursor, query, *args, **kwargs)
            begin_statuses.append(cursor.connection.info.transaction_status)
            raise psycopg.OperationalError("injected private native start detail")
        return execute(cursor, query, *args, **kwargs)

    def mirror_with_failed_begin(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(psycopg.Cursor, "execute", fail_native_begin)
            return mirror(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(chatbook_service_module, "mirror_openwebui_folder_for_conversation", mirror_with_failed_begin)
        success, message, result = service.import_openwebui_db(path, selected_user_id="user-a")

    expected = psycopg.pq.TransactionStatus.INTRANS if begin_succeeded else psycopg.pq.TransactionStatus.IDLE
    assert begin_statuses == [expected]
    assert success is True, message
    assert result["imported_chats"] == 1 and result["imported_messages"] == 3
    assert result["mirrored_folders"] == result["folder_links"] == 0
    assert any("folder mirroring failed" in warning for warning in result["warnings"])
    assert all("injected private native start detail" not in warning for warning in result["warnings"])
    assert not db.get_connection()._connection.in_transaction
    assert db._connection_state().publication_admission is None
    assert db.list_keyword_collections() == db.list_keywords() == []
    retained = db.get_conversation_by_source_ref("openwebui", "chat-a")
    assert retained is not None and len(db.get_messages_for_conversation(retained["id"])) == 3
    assert db.get_keywords_for_conversation(retained["id"]) == []

    next_success, next_message, next_result = service.import_openwebui_db(path, selected_user_id="user-b")
    assert next_success is True, next_message
    assert next_result["imported_chats"] == next_result["folder_links"] == 1


def test_import_openwebui_db_reports_oversized_chat_metadata_per_item(
    openwebui_service,
):
    path = _write_openwebui_db(
        openwebui_service,
        chat_meta={"blob": "x" * MAX_CHAT_SETTINGS_BYTES},
    )

    success, message, result = openwebui_service.import_openwebui_db(
        path,
        selected_user_id="user-a",
        conflict_resolution=ConflictResolution.SKIP,
    )

    assert success is False, message
    assert result["imported_chats"] == 0
    assert result["failed_chats"] == 1
    assert any("conversation metadata was not stored" in warning for warning in result["warnings"])
    assert openwebui_service.db.get_conversation_by_source_ref(
        "openwebui",
        "chat-a",
        client_id=openwebui_service.db.client_id,
        include_deleted=True,
    ) is None


def test_import_openwebui_db_persists_selected_user_hydration_scope_mapping(openwebui_service):
    path = _write_openwebui_db(openwebui_service)

    success, message, result = openwebui_service.import_openwebui_db(
        path,
        selected_user_id="user-a",
        conflict_resolution=ConflictResolution.SKIP,
    )

    assert success is True, message
    assert result is not None
    assert result["imported_chats"] == 1

    scopes = openwebui_service.list_openwebui_import_scopes()

    assert len(scopes) == 1
    scope = scopes[0]
    assert scope["scope_id"]
    assert scope["source_format"] == "openwebui_db"
    assert scope["source_user_id"] == "user-a"
    assert scope["source_user_label"] == "Alice"
    assert scope["conversation_count"] == 1
    assert scope["attachment_reference_count"] == 1
    assert scope["created_at"] is not None
    assert scope["conversations"][0] == {
        "source_conversation_id": "chat-a",
        "conversation_id": scope["conversation_ids"][0],
        "title": "Alice DB chat",
        "attachment_reference_count": 1,
    }


def test_resolve_openwebui_hydration_scope_uses_selected_import_mapping(openwebui_service):
    path = _write_openwebui_db(openwebui_service)
    success, message, result = openwebui_service.import_openwebui_db(
        path,
        selected_user_id="user-a",
        conflict_resolution=ConflictResolution.SKIP,
    )
    assert success is True, message
    assert result is not None
    scope_id = openwebui_service.list_openwebui_import_scopes()[0]["scope_id"]

    resolved = openwebui_service.resolve_openwebui_hydration_scope({"import_scope_id": scope_id})

    assert resolved == {
        "import_scope_id": scope_id,
        "conversation_ids": openwebui_service.list_openwebui_import_scopes()[0]["conversation_ids"],
        "source_user_id": "user-a",
    }


@pytest.mark.asyncio
async def test_import_chatbook_dispatches_openwebui_db_selected_user(openwebui_service):
    path = _write_openwebui_db(openwebui_service)

    success, message, result = await openwebui_service.import_chatbook(
        path,
        source_format="openwebui_db",
        selected_openwebui_user_id="user-a",
        conflict_resolution=ConflictResolution.SKIP,
    )

    assert success is True, message
    assert result["selected_user_id"] == "user-a"
    assert result["imported_chats"] == 1


def test_import_openwebui_json_duplicate_skip_uses_source_external_ref(openwebui_service):
    first_path = _write_export(openwebui_service, _branched_export())
    success, _, first_result = openwebui_service.import_openwebui_json(first_path, ConflictResolution.SKIP)
    assert success is True
    assert first_result["imported_chats"] == 1

    second_path = _write_export(openwebui_service, _branched_export())
    success, message, second_result = openwebui_service.import_openwebui_json(second_path, ConflictResolution.SKIP)

    assert success is True, message
    assert second_result["duplicate_chats"] == 1
    assert second_result["skipped_chats"] == 1
    assert second_result["imported_chats"] == 0


def test_preview_openwebui_json_returns_error_for_unsafe_upload_path(openwebui_service, tmp_path):
    outside_path = tmp_path / "outside-openwebui.json"
    outside_path.write_text("[]", encoding="utf-8")

    preview, error = openwebui_service.preview_openwebui_json(str(outside_path))

    assert preview is None
    assert error == "Invalid or potentially malicious import file"


@pytest.mark.asyncio
async def test_import_openwebui_db_unsafe_path_reports_import_file_error(openwebui_service, tmp_path):
    outside_path = tmp_path / "outside-webui.db"
    outside_path.write_bytes(b"SQLite format 3\x00")

    success, message, result = await openwebui_service.import_chatbook(
        str(outside_path),
        source_format="openwebui_db",
        selected_openwebui_user_id="user-a",
        conflict_resolution=ConflictResolution.SKIP,
    )

    assert success is False
    assert message == "Invalid or potentially malicious import file"
    assert result is None


def test_import_openwebui_json_rolls_back_when_message_insert_fails(openwebui_service, monkeypatch):
    payload = _branched_export()
    path = _write_export(openwebui_service, payload)

    original_add_message = openwebui_service.db.add_message

    def flaky_add_message(message_data):
        if message_data["content"] == "Use keyword search first.":
            return None
        return original_add_message(message_data)

    monkeypatch.setattr(openwebui_service.db, "add_message", flaky_add_message)

    success, message, result = openwebui_service.import_openwebui_json(path, ConflictResolution.SKIP)

    assert success is False, message
    assert result["imported_chats"] == 0
    assert result["imported_messages"] == 0
    assert result["failed_chats"] == 1

    assert openwebui_service.db.get_conversation_by_source_ref(
        "openwebui",
        "chat-branched",
        client_id=openwebui_service.db.client_id,
        include_deleted=True,
    ) is None


def test_preview_openwebui_json_returns_error_for_non_utf8_json(openwebui_service):
    path = openwebui_service.temp_dir / "bad-encoding.json"
    path.write_bytes(b"\xff\xfe")

    preview, error = openwebui_service.preview_openwebui_json(str(path))

    assert preview is None
    assert error == "Malformed OpenWebUI JSON export"


def test_import_openwebui_json_rolls_back_when_metadata_insert_fails(openwebui_service, monkeypatch):
    path = _write_export(openwebui_service, _branched_export())

    monkeypatch.setattr(openwebui_service.db, "set_message_metadata_extra", lambda *_args, **_kwargs: False)

    success, message, result = openwebui_service.import_openwebui_json(path, ConflictResolution.SKIP)

    assert success is False, message
    assert result["imported_chats"] == 0
    assert result["failed_chats"] == 1
    assert openwebui_service.db.get_conversation_by_source_ref(
        "openwebui",
        "chat-branched",
        client_id=openwebui_service.db.client_id,
        include_deleted=True,
    ) is None


def test_import_openwebui_json_rolls_back_conversation_when_chat_fails_after_create(
    openwebui_service,
    monkeypatch,
):
    path = _write_export(openwebui_service, _branched_export())

    def fail_settings(*_args, **_kwargs):
        raise DatabaseError("settings write failed")

    monkeypatch.setattr(openwebui_service, "_store_openwebui_conversation_settings", fail_settings)

    success, message, result = openwebui_service.import_openwebui_json(path, ConflictResolution.SKIP)

    assert success is False, message
    assert result["imported_chats"] == 0
    assert result["failed_chats"] == 1
    assert openwebui_service.db.get_conversation_by_source_ref(
        "openwebui",
        "chat-branched",
        client_id=openwebui_service.db.client_id,
        include_deleted=True,
    ) is None


def test_openwebui_copy_title_lookup_uses_db_title_abstraction():
    class FakeDB:
        client_id = "postgres-client"
        call = None

        def conversation_title_exists(self, title, *, client_id, include_deleted=False):
            self.call = {
                "title": title,
                "client_id": client_id,
                "include_deleted": include_deleted,
            }
            return True

    fake_db = FakeDB()
    service = object.__new__(ChatbookService)
    service.db = fake_db

    assert service._openwebui_conversation_title_exists("Existing title") is True
    assert fake_db.call == {
        "title": "Existing title",
        "client_id": "postgres-client",
        "include_deleted": False,
    }


def test_import_openwebui_json_duplicate_rename_creates_intentional_copy(openwebui_service):
    first_path = _write_export(openwebui_service, _branched_export())
    success, _, first_result = openwebui_service.import_openwebui_json(first_path, ConflictResolution.SKIP)
    assert success is True
    assert first_result["imported_chats"] == 1

    second_path = _write_export(openwebui_service, _branched_export())
    success, message, second_result = openwebui_service.import_openwebui_json(
        second_path,
        ConflictResolution.RENAME,
    )

    assert success is True, message
    assert second_result["duplicate_chats"] == 1
    assert second_result["skipped_chats"] == 0
    assert second_result["imported_chats"] == 1
    conversations = openwebui_service.db.get_conversations_for_user(openwebui_service.db.client_id)
    openwebui_conversations = [
        conversation
        for conversation in conversations
        if conversation["source"] == "openwebui"
    ]
    assert len(openwebui_conversations) == 2
    external_refs = {conversation["external_ref"] for conversation in openwebui_conversations}
    assert "chat-branched" in external_refs
    assert any(ref.startswith("chat-branched#copy:") for ref in external_refs)
