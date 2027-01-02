import hashlib
import json
import os
import sqlite3
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Chatbooks import openwebui_hydration as hydration
from tldw_Server_API.app.core.Chatbooks import chatbook_service as chatbook_service_mod
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, InputError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase


pytestmark = pytest.mark.unit

PNG_BYTES = b"\x89PNG\r\n\x1a\nfake-png"
PDF_BYTES = b"%PDF-1.4\nfake-pdf\n%%EOF"


class FakeChaChaDB:
    def __init__(
        self,
        *,
        messages_by_conversation: dict[str, list[dict[str, Any]]],
        metadata_by_message_id: dict[str, dict[str, Any]],
        settings_by_conversation: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.messages_by_conversation = messages_by_conversation
        self.metadata_by_message_id = metadata_by_message_id
        self.settings_by_conversation = settings_by_conversation or {}
        self.message_store = self

    def iter_live_message_id_pages(self, conversation_id):
        ids = [row["id"] for row in self.messages_by_conversation.get(conversation_id, [])]
        if ids:
            yield ids

    def get_message_metadata_map(self, message_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {
            message_id: self.metadata_by_message_id[message_id]
            for message_id in message_ids
            if message_id in self.metadata_by_message_id
        }

    def get_conversation_settings(self, conversation_id: str) -> dict[str, Any] | None:
        return self.settings_by_conversation.get(conversation_id)


def _metadata(*, refs: list[Any] | None = None, source_message_id: str = "source-msg-a") -> dict[str, Any]:
    return {
        "extra": {
            "openwebui_import": {
                "source_message_id": source_message_id,
                "attachment_refs": list(refs or []),
                "metadata": {},
            }
        }
    }


def _chat_file_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE chat_file (
            id TEXT PRIMARY KEY,
            chat_id TEXT,
            file_id TEXT,
            message_id TEXT,
            user_id TEXT,
            created_at INTEGER,
            updated_at INTEGER
        )
        """
    )
    return conn


def _patch_allowed_roots(monkeypatch: pytest.MonkeyPatch, allowed_root: Path) -> None:
    monkeypatch.setattr(
        hydration,
        "get_ingestion_source_allowed_roots",
        lambda *, reload=False: (allowed_root.resolve(strict=False),),
    )


def _write_openwebui_hydration_db(data_root: Path, *, files: list[dict] | None = None) -> None:
    conn = sqlite3.connect(data_root / "webui.db")
    try:
        conn.execute(
            """
            CREATE TABLE user (
                id TEXT,
                name TEXT,
                email TEXT,
                created_at INTEGER,
                updated_at INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE folder (
                id TEXT,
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
                id TEXT,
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
        conn.execute(
            """
            CREATE TABLE file (
                id TEXT,
                user_id TEXT,
                hash TEXT,
                filename TEXT,
                path TEXT,
                data TEXT,
                meta TEXT,
                created_at INTEGER,
                updated_at INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE chat_file (
                id TEXT,
                chat_id TEXT,
                file_id TEXT,
                message_id TEXT,
                user_id TEXT,
                created_at INTEGER,
                updated_at INTEGER
            )
            """
        )
        if files is None:
            files = [
                {
                    "id": "file-image",
                    "user_id": "ow-user",
                    "filename": "image.png",
                    "path": "uploads/file-image_image.png",
                    "hash": "hash-image",
                }
            ]
        conn.executemany(
            """
            INSERT INTO file (id, user_id, hash, filename, path, data, meta, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, '{}', '{}', 1, 1)
            """,
            [(row["id"], row["user_id"], row["hash"], row["filename"], row["path"]) for row in files],
        )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture()
def real_hydration_db(tmp_path):
    db = CharactersRAGDB(
        db_path=str(tmp_path / "openwebui-hydration.sqlite"),
        client_id="openwebui-hydration-test",
    )
    character_id = db.add_character_card({"name": "Hydration Assistant"})
    conversation_id = db.add_conversation({"id": "conv-a", "character_id": character_id, "title": "Hydration"})
    message_id = db.add_message(
        {
            "id": "msg-a",
            "conversation_id": conversation_id,
            "sender": "user",
            "content": "message with existing image",
            "images": [{"data": PNG_BYTES, "mime": "image/png"}],
        }
    )
    db.add_message_metadata(
        message_id,
        extra={
            "openwebui_import": {
                "source_message_id": "source-msg-a",
                "source_parent_id": None,
                "source_children_ids": [],
                "role": "user",
                "model": "model-a",
                "attachment_refs": [{"id": "file-image"}],
                "metadata": {"done": True},
            }
        },
    )
    return db


@pytest.fixture()
def media_db(tmp_path):
    db = MediaDatabase(
        db_path=str(tmp_path / "openwebui-media.sqlite"),
        client_id="101",
    )
    yield db
    db.close_connection()


def _resolved_file(path: Path, *, file_id: str = "file-image") -> hydration.OpenWebUIHydrationResolvedFile:
    file_kind, mime_type = hydration.classify_openwebui_file(path)
    return hydration.OpenWebUIHydrationResolvedFile(
        file_id=file_id,
        filename=path.name,
        path=path,
        status="resolved",
        source="file_path",
        file_kind=file_kind,
        mime_type=mime_type,
    )


def _reference(
    *,
    file_id: str = "file-image",
    message_id: str | None = "msg-a",
    source_message_id: str | None = "source-msg-a",
) -> hydration.OpenWebUIHydrationReference:
    return hydration.OpenWebUIHydrationReference(
        conversation_id="conv-a",
        message_id=message_id,
        file_id=file_id,
        raw_ref_index=0,
        raw_ref={"id": file_id},
        source="message_metadata",
        source_message_id=source_message_id,
    )


def _add_hydration_message(db: CharactersRAGDB, message_id: str) -> str | None:
    return db.add_message(
        {
            "id": message_id,
            "conversation_id": "conv-a",
            "sender": "user",
            "content": f"message {message_id}",
        }
    )


def test_imported_message_metadata_refs_are_extracted_from_openwebui_extra():
    db = FakeChaChaDB(
        messages_by_conversation={"conv-a": [{"id": "msg-a", "conversation_id": "conv-a"}]},
        metadata_by_message_id={
            "msg-a": _metadata(
                refs=[
                    {"id": "file-a", "name": "notes.pdf"},
                    "file-b",
                    {"file_id": "file-c"},
                    {"fileId": "file-d"},
                ]
            )
        },
    )

    preview = hydration.extract_openwebui_hydration_references(
        db,
        hydration.OpenWebUIHydrationScope(conversation_ids=("conv-a",)),
    )

    assert [ref.file_id for ref in preview.references] == ["file-a", "file-b", "file-c", "file-d"]
    assert [ref.raw_ref_index for ref in preview.references] == [0, 1, 2, 3]
    assert all(ref.message_id == "msg-a" for ref in preview.references)


def test_unsupported_reference_shapes_are_reported_as_preview_items():
    db = FakeChaChaDB(
        messages_by_conversation={"conv-a": [{"id": "msg-a", "conversation_id": "conv-a"}]},
        metadata_by_message_id={
            "msg-a": _metadata(refs=[{"name": "missing-id"}, [], 42, ""]),
        },
    )

    preview = hydration.extract_openwebui_hydration_references(
        db,
        hydration.OpenWebUIHydrationScope(conversation_ids=("conv-a",)),
    )

    assert preview.references == ()
    assert [item.status for item in preview.items] == [
        "unsupported_reference_shape",
        "unsupported_reference_shape",
        "unsupported_reference_shape",
        "unsupported_reference_shape",
    ]
    assert {item.warning_code for item in preview.items} == {"unsupported_reference_shape"}


def test_db_chat_file_fallback_uses_preserved_openwebui_source_chat_row_id():
    conn = _chat_file_connection()
    conn.executemany(
        """
        INSERT INTO chat_file (id, chat_id, file_id, message_id, user_id, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("link-a", "source-chat-a", "file-db", "source-msg-a", "owui-user", 1, 2),
            ("link-b", "source-chat-b", "file-other", "source-msg-a", "owui-user", 3, 4),
            ("link-c", "source-chat-a", "file-wrong-user", "source-msg-a", "other-user", 5, 6),
        ],
    )
    db = FakeChaChaDB(
        messages_by_conversation={"conv-a": [{"id": "msg-a", "conversation_id": "conv-a"}]},
        metadata_by_message_id={"msg-a": _metadata(refs=[])},
        settings_by_conversation={
            "conv-a": {
                "settings": {
                    "openwebui_import": {
                        "metadata": {"row_id": "source-chat-a"},
                    }
                }
            }
        },
    )

    preview = hydration.extract_openwebui_hydration_references(
        db,
        hydration.OpenWebUIHydrationScope(
            conversation_ids=("conv-a",),
            openwebui_user_id="owui-user",
        ),
        openwebui_conn=conn,
    )

    assert [ref.file_id for ref in preview.references] == ["file-db"]
    assert preview.references[0].message_id == "msg-a"
    assert preview.references[0].source == "chat_file"


def test_db_chat_file_fallback_batches_source_chat_rows(monkeypatch):
    conn = _chat_file_connection()
    calls: list[tuple[tuple[str, ...], str | None]] = []

    def fake_load_chat_file_rows(_conn, chat_ids, user_id=None):
        calls.append((tuple(chat_ids), user_id))
        return [
            {
                "id": "link-a",
                "chat_id": "source-chat-a",
                "file_id": "file-a",
                "message_id": "source-msg-a",
                "user_id": "owui-user",
                "created_at": 1,
                "updated_at": 1,
            },
            {
                "id": "link-b",
                "chat_id": "source-chat-b",
                "file_id": "file-b",
                "message_id": "source-msg-b",
                "user_id": "owui-user",
                "created_at": 2,
                "updated_at": 2,
            },
        ]

    monkeypatch.setattr(hydration, "load_openwebui_chat_file_rows_for_chats", fake_load_chat_file_rows)
    db = FakeChaChaDB(
        messages_by_conversation={
            "conv-a": [{"id": "msg-a", "conversation_id": "conv-a"}],
            "conv-b": [{"id": "msg-b", "conversation_id": "conv-b"}],
        },
        metadata_by_message_id={
            "msg-a": _metadata(refs=[], source_message_id="source-msg-a"),
            "msg-b": _metadata(refs=[], source_message_id="source-msg-b"),
        },
        settings_by_conversation={
            "conv-a": {"settings": {"openwebui_import": {"metadata": {"row_id": "source-chat-a"}}}},
            "conv-b": {"settings": {"openwebui_import": {"metadata": {"row_id": "source-chat-b"}}}},
        },
    )

    preview = hydration.extract_openwebui_hydration_references(
        db,
        hydration.OpenWebUIHydrationScope(
            conversation_ids=("conv-a", "conv-b"),
            openwebui_user_id="owui-user",
        ),
        openwebui_conn=conn,
    )

    assert calls == [(("source-chat-a", "source-chat-b"), "owui-user")]
    assert [(ref.conversation_id, ref.message_id, ref.file_id) for ref in preview.references] == [
        ("conv-a", "msg-a", "file-a"),
        ("conv-b", "msg-b", "file-b"),
    ]


def test_db_chat_file_fallback_skips_conversations_without_source_row_id():
    conn = _chat_file_connection()
    conn.execute(
        """
        INSERT INTO chat_file (id, chat_id, file_id, message_id, user_id, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        ("link-a", "source-chat-a", "file-db", "source-msg-a", "owui-user", 1, 2),
    )
    db = FakeChaChaDB(
        messages_by_conversation={"conv-a": [{"id": "msg-a", "conversation_id": "conv-a"}]},
        metadata_by_message_id={"msg-a": _metadata(refs=[])},
        settings_by_conversation={
            "conv-a": {
                "settings": {
                    "openwebui_import": {
                        "external_ref": "source-chat-a",
                        "metadata": {},
                    }
                }
            }
        },
    )

    preview = hydration.extract_openwebui_hydration_references(
        db,
        hydration.OpenWebUIHydrationScope(
            conversation_ids=("conv-a",),
            openwebui_user_id="owui-user",
        ),
        openwebui_conn=conn,
    )

    assert preview.references == ()
    assert preview.items == ()


def test_preview_hydration_resolves_selected_import_scope(real_hydration_db, tmp_path, monkeypatch):
    data_root = tmp_path / "openwebui-data"
    uploads = data_root / "uploads"
    uploads.mkdir(parents=True)
    (uploads / "file-image_image.png").write_bytes(PNG_BYTES)
    _write_openwebui_hydration_db(data_root)
    _patch_allowed_roots(monkeypatch, tmp_path)
    real_hydration_db.upsert_conversation_settings(
        "conv-a",
        {
            "openwebui_import": {
                "source": "openwebui",
                "external_ref": "source-chat-a",
                "history_current_id": "source-msg-a",
                "branched": False,
                "metadata": {
                    "import_scope_id": "scope-ow-user",
                    "source_kind": "openwebui_db",
                    "source_user_id": "ow-user",
                    "source_user_label": "OpenWebUI User",
                    "row_id": "source-chat-a",
                },
            }
        },
    )
    service = ChatbookService(user_id="101", db=real_hydration_db)

    preview = service.preview_openwebui_attachment_hydration(
        openwebui_data_root=str(data_root),
        scope={"import_scope_id": "scope-ow-user"},
        process_supported_files=False,
    )

    assert preview["scope"] == {
        "import_scope_id": "scope-ow-user",
        "conversation_ids": ["conv-a"],
        "source_user_id": "ow-user",
    }
    assert preview["summary"]["referenced_files"] == 1
    assert preview["items"][0]["status"] == "resolved"
    assert preview["items"][0]["conversation_id"] == "conv-a"


def test_hydrate_png_ref_appends_image_and_preserves_openwebui_metadata(real_hydration_db, tmp_path):
    image_path = tmp_path / "image.png"
    image_path.write_bytes(PNG_BYTES)

    item = hydration.hydrate_image_reference(
        real_hydration_db,
        _reference(),
        _resolved_file(image_path),
        job_id="job-a",
    )

    images = real_hydration_db.get_message_images("msg-a")
    metadata = real_hydration_db.get_message_metadata("msg-a")
    openwebui_import = metadata["extra"]["openwebui_import"]

    assert item.status == "hydrated_image"
    assert item.file_id == "file-image"
    assert item.job_id == "job-a"
    assert images[1]["position"] == 1
    assert images[1]["image_data"] == PNG_BYTES
    assert openwebui_import["source_message_id"] == "source-msg-a"
    assert openwebui_import["source_parent_id"] is None
    assert openwebui_import["source_children_ids"] == []
    assert openwebui_import["role"] == "user"
    assert openwebui_import["model"] == "model-a"
    assert openwebui_import["attachment_refs"] == [{"id": "file-image"}]
    assert openwebui_import["metadata"] == {"done": True}
    assert openwebui_import["hydration"]["last_job_id"] == "job-a"
    assert openwebui_import["hydration"]["items"][0]["status"] == "hydrated_image"
    assert openwebui_import["hydration"]["items"][0]["message_image_position"] == 1


def test_hydrate_png_ref_is_idempotent_for_existing_source_key(real_hydration_db, tmp_path):
    image_path = tmp_path / "image.png"
    image_path.write_bytes(PNG_BYTES)
    resolved = _resolved_file(image_path)
    reference = _reference()

    first = hydration.hydrate_image_reference(real_hydration_db, reference, resolved, job_id="job-a")
    second = hydration.hydrate_image_reference(real_hydration_db, reference, resolved, job_id="job-b")

    images = real_hydration_db.get_message_images("msg-a")
    metadata = real_hydration_db.get_message_metadata("msg-a")
    hydration_items = metadata["extra"]["openwebui_import"]["hydration"]["items"]

    assert first.status == "hydrated_image"
    assert second.status == "already_hydrated"
    assert len(images) == 2
    assert len(hydration_items) == 1
    assert hydration_items[0]["message_image_position"] == 1


def test_hydrate_image_ref_rolls_back_when_metadata_update_fails(real_hydration_db, tmp_path, monkeypatch):
    image_path = tmp_path / "image.png"
    image_path.write_bytes(PNG_BYTES)

    def fail_metadata_update(*_args, **_kwargs):
        return False

    monkeypatch.setattr(real_hydration_db, "add_message_metadata", fail_metadata_update)

    item = hydration.hydrate_image_reference(
        real_hydration_db,
        _reference(file_id="file-rollback"),
        _resolved_file(image_path, file_id="file-rollback"),
        job_id="job-a",
    )

    assert item.status == "metadata_update_failed"
    assert len(real_hydration_db.get_message_images("msg-a")) == 1


def test_append_message_image_enforces_existing_message_image_byte_cap(real_hydration_db):
    oversized = b"x" * ((5 * 1024 * 1024) + 1)

    with pytest.raises(InputError, match="maximum size"):
        real_hydration_db.append_message_image("msg-a", oversized, "image/png")


def test_append_message_image_retries_transient_position_conflict(real_hydration_db, monkeypatch):
    original_execute_query = real_hydration_db.execute_query
    conflicts = {"count": 0}

    def flaky_execute_query(query, *args, **kwargs):
        if "INSERT INTO message_images" in str(query) and conflicts["count"] == 0:
            conflicts["count"] += 1
            raise sqlite3.IntegrityError(
                "UNIQUE constraint failed: message_images.message_id, message_images.position"
            )
        return original_execute_query(query, *args, **kwargs)

    monkeypatch.setattr(real_hydration_db, "execute_query", flaky_execute_query)

    position = real_hydration_db.append_message_image("msg-a", PNG_BYTES, "image/png")

    assert conflicts["count"] == 1
    assert position == 1
    assert len(real_hydration_db.get_message_images("msg-a")) == 2


def test_hydrate_image_ref_reports_oversized_without_inserting(real_hydration_db, tmp_path):
    image_path = tmp_path / "large.png"
    image_path.write_bytes(PNG_BYTES + b"x" * 32)

    item = hydration.hydrate_image_reference(
        real_hydration_db,
        _reference(file_id="file-large"),
        _resolved_file(image_path, file_id="file-large"),
        job_id="job-a",
        max_image_bytes=8,
    )

    assert item.status == "oversized"
    assert len(real_hydration_db.get_message_images("msg-a")) == 1


def test_hydrate_image_ref_checks_size_with_bounded_read(real_hydration_db, tmp_path, monkeypatch):
    image_path = tmp_path / "large.png"
    image_path.write_bytes(PNG_BYTES + b"x" * 32)
    original_read_bytes = Path.read_bytes

    def fail_unbounded_read(path: Path) -> bytes:
        if path == image_path:
            raise AssertionError("image hydration must not read the full file before size checks")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", fail_unbounded_read)

    item = hydration.hydrate_image_reference(
        real_hydration_db,
        _reference(file_id="file-large"),
        _resolved_file(image_path, file_id="file-large"),
        job_id="job-a",
        max_image_bytes=8,
    )

    assert item.status == "oversized"
    assert len(real_hydration_db.get_message_images("msg-a")) == 1


def test_hydrate_image_ref_rejects_png_extension_with_non_image_bytes(real_hydration_db, tmp_path):
    image_path = tmp_path / "fake.png"
    image_path.write_bytes(b"not actually an image")

    item = hydration.hydrate_image_reference(
        real_hydration_db,
        _reference(file_id="file-fake"),
        _resolved_file(image_path, file_id="file-fake"),
        job_id="job-a",
    )

    assert item.status == "unsupported_file_type"
    assert len(real_hydration_db.get_message_images("msg-a")) == 1



@pytest.mark.parametrize("second_file", ["file-image", "different-image"])
def test_image_workers_share_one_source_decision(real_hydration_db, tmp_path, second_file):
    """Start the contender while the winning handle still has its uncommitted slot."""
    image = tmp_path / "image.png"
    image.write_bytes(PNG_BYTES)
    ready, start, attempting_write = threading.Event(), threading.Event(), threading.Event()

    def competing_worker():
        db = CharactersRAGDB(str(tmp_path / "openwebui-hydration.sqlite"), client_id="worker-b")
        try:
            conn = db.get_connection()
            conn.set_trace_callback(
                lambda sql: attempting_write.set() if sql.upper().startswith("BEGIN IMMEDIATE") else None
            )
            ready.set()
            assert start.wait(10)
            return hydration.hydrate_image_reference(
                db, _reference(file_id=second_file), _resolved_file(image, file_id=second_file), job_id="worker-b",
            )
        finally:
            db.close_all_connections()

    with ThreadPoolExecutor(max_workers=1) as pool:
        second = pool.submit(competing_worker)
        assert ready.wait(10)
        with real_hydration_db.transaction():
            first = hydration.hydrate_image_reference(real_hydration_db, _reference(), _resolved_file(image))
            start.set()
            assert attempting_write.wait(10)
            assert not second.done()
        other = second.result(timeout=10)
    items = real_hydration_db.get_message_metadata("msg-a")["extra"]["openwebui_import"]["hydration"]["items"]
    positions = {entry["message_image_position"] for entry in items}
    if second_file == "file-image":
        assert other.status == "already_hydrated"
        assert first.message_image_position == other.message_image_position == 1
        assert len(items) == 1
    else:
        assert other.status == "hydrated_image"
        assert positions == {1, 2}
        assert len(items) == 2
    assert len(real_hydration_db.get_message_images("msg-a")) == 1 + len(items)


def test_outer_transaction_keeps_sibling_after_metadata_veto(real_hydration_db, tmp_path, monkeypatch):
    image = tmp_path / "image.png"
    image.write_bytes(PNG_BYTES)
    with real_hydration_db.transaction():
        _add_hydration_message(real_hydration_db, "sibling")
        monkeypatch.setattr(real_hydration_db, "add_message_metadata", lambda *args, **kwargs: False)
        result = hydration.hydrate_image_reference(real_hydration_db, _reference(), _resolved_file(image))
    assert result.status == "metadata_update_failed"
    assert len(real_hydration_db.get_message_images("msg-a")) == 1
    assert real_hydration_db.get_message_by_id("sibling")["id"] == "sibling"


def test_outer_transaction_keeps_sibling_after_metadata_db_error(real_hydration_db, tmp_path, monkeypatch):
    image = tmp_path / "image.png"
    image.write_bytes(PNG_BYTES)

    def raise_metadata_db_error(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(
        real_hydration_db.message_store,
        "_add_message_metadata_with_conn",
        raise_metadata_db_error,
    )
    with real_hydration_db.transaction():
        _add_hydration_message(real_hydration_db, "sibling")
        result = hydration.hydrate_image_reference(real_hydration_db, _reference(), _resolved_file(image))
    assert result.status == "metadata_update_failed"
    assert len(real_hydration_db.get_message_images("msg-a")) == 1
    assert real_hydration_db.get_message_by_id("sibling")["id"] == "sibling"


def test_merge_hydration_metadata_returns_false_and_preserves_outer_transaction_on_db_error(
    real_hydration_db,
    monkeypatch,
):
    def raise_metadata_db_error(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(
        real_hydration_db.message_store,
        "_add_message_metadata_with_conn",
        raise_metadata_db_error,
    )
    with real_hydration_db.transaction():
        _add_hydration_message(real_hydration_db, "sibling")
        saved = hydration.merge_openwebui_message_hydration_metadata(
            real_hydration_db,
            "msg-a",
            {"source_key": "openwebui:file:err", "status": "registered_media"},
            job_id="job-a",
        )
    assert saved is False
    assert real_hydration_db.get_message_by_id("sibling")["id"] == "sibling"


def test_hydration_restores_missing_metadata_table(real_hydration_db, tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(PNG_BYTES)
    with real_hydration_db.transaction() as conn:
        conn.execute("DROP TABLE message_metadata")
    result = hydration.hydrate_image_reference(real_hydration_db, _reference(), _resolved_file(image))
    assert result.status == "hydrated_image"
    items = real_hydration_db.get_message_metadata("msg-a")["extra"]["openwebui_import"]["hydration"]["items"]
    assert items[0]["message_image_position"] == result.message_image_position


def test_postgres_attachment_edit_locks_owned_conversation_and_metadata_before_rollback():
    from contextlib import nullcontext
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.chacha.message_store import MessageStore

    statements = []

    def execute(query, params=()):
        statements.append((query, params))
        row = None
        if "FROM messages WHERE" in query:
            row = {"conversation_id": "conv-a"}
        elif "FROM conversations WHERE" in query:
            row = {"id": "conv-a"}
        return SimpleNamespace(fetchone=lambda: row)

    conn = SimpleNamespace(execute=execute)
    ctx = SimpleNamespace(backend_type=BackendType.POSTGRESQL, client_id="101",
                          transaction=lambda **kwargs: nullcontext(conn))
    store = MessageStore(ctx)
    with pytest.raises(RuntimeError, match="metadata veto"):
        with store.attachment_metadata_edit("msg-a") as (active, metadata):
            assert active is conn and metadata == {}
            raise RuntimeError("metadata veto")
    locks = [(sql, params) for sql, params in statements if sql.endswith("FOR UPDATE")]
    assert len(locks) == 2
    assert "FROM conversations WHERE id = ? AND client_id = ?" in locks[0][0]
    assert locks[0][1] == ("conv-a", "101")
    assert "FROM message_metadata WHERE message_id = ?" in locks[1][0]
    assert locks[1][1] == ("msg-a",)
    assert [sql.split()[0] for sql, _ in statements[-2:]] == ["ROLLBACK", "RELEASE"]


@pytest.mark.postgres
def test_postgres_image_replay_uses_single_stored_slot(pg_database_config, tmp_path):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(":memory:", client_id="101", backend=backend)
    image = tmp_path / "image.png"
    image.write_bytes(PNG_BYTES)
    try:
        character = db.add_character_card({"name": "Archive assistant"})
        conv = db.add_conversation({"id": "conv-a", "character_id": character, "title": "Imported"})
        db.add_message({"id": "msg-a", "conversation_id": conv, "sender": "user", "content": "Imported"})
        a = hydration.hydrate_image_reference(db, _reference(), _resolved_file(image))
        b = hydration.hydrate_image_reference(db, _reference(), _resolved_file(image))
        assert a.status == "hydrated_image" and b.status == "already_hydrated"
        assert a.message_image_position == b.message_image_position == 0
        assert len(db.get_message_images("msg-a")) == 1
    finally:
        db.close_all_connections()


@pytest.mark.parametrize("location_changes", [False, True])
def test_original_uses_one_source_stream_for_digest_and_length(
    real_hydration_db, media_db, tmp_path, monkeypatch, location_changes,
):
    path = tmp_path / "original.pdf"
    initial = PDF_BYTES * 65536
    path.write_bytes(initial)
    source_reads = []
    safe_open = hydration.open_safe_local_path

    class SourceReader:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.handle.close()

        def read(self, size=-1):
            assert 0 < size <= 1024 * 1024
            data = self.handle.read(size)
            source_reads.append(len(data))
            return data

    def observe_source(candidate, root, *, mode):
        handle = safe_open(candidate, root, mode=mode)
        if Path(candidate) == path and mode == "rb":
            return SourceReader(handle)
        return handle

    monkeypatch.setattr(hydration, "open_safe_local_path", observe_source)
    add_media = media_db.add_media_with_keywords

    def replace_source_before_publish(**kwargs):
        if location_changes:
            replacement = tmp_path / "new.pdf"
            replacement.write_bytes(PDF_BYTES + b"second edition")
            replacement.replace(path)
        return add_media(**kwargs)

    monkeypatch.setattr(media_db, "add_media_with_keywords", replace_source_before_publish)
    storage = tmp_path / "owned"
    item = hydration.register_non_image_reference(
        real_hydration_db, media_db, _reference(file_id=""), _resolved_file(path, file_id=""),
        owner_user_id=101, storage_root=storage, job_id="archive-a",
    )
    assert item.status == "registered_media"
    row = media_db.get_media_file(item.media_id, "original")
    payload = (storage / row["storage_path"]).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    assert row["checksum"] == item.checksum == digest
    assert row["file_size"] == len(payload)
    assert media_db.get_media_by_id(item.media_id)["source_hash"] == digest
    assert item.source_key == f"openwebui:hash:{digest}"
    assert payload == initial
    assert sum(source_reads) == len(initial)
    assert source_reads.count(0) == 1


def test_reused_original_reports_its_stored_digest_on_another_message(real_hydration_db, media_db, tmp_path):
    source = tmp_path / "source.pdf"
    source.write_bytes(PDF_BYTES)
    resolved = _resolved_file(source, file_id="reused-id")
    storage = tmp_path / "owned"
    _add_hydration_message(real_hydration_db, "msg-b")
    first = hydration.register_non_image_reference(
        real_hydration_db, media_db, _reference(file_id="reused-id"), resolved,
        owner_user_id=101, storage_root=storage,
    )
    source.write_bytes(PDF_BYTES + b"new revision")
    replay = hydration.register_non_image_reference(
        real_hydration_db, media_db, _reference(file_id="reused-id", message_id="msg-b"), resolved,
        owner_user_id=101, storage_root=storage,
    )
    row = media_db.get_media_file(first.media_id, "original")
    assert replay.status == "already_registered_media"
    assert replay.media_file_id == first.media_file_id
    assert replay.checksum == hashlib.sha256((storage / row["storage_path"]).read_bytes()).hexdigest()
    items = real_hydration_db.get_message_metadata("msg-b")["extra"]["openwebui_import"]["hydration"]["items"]
    assert items[0]["checksum"] == row["checksum"]


def test_register_pdf_ref_creates_owned_media_and_media_file(real_hydration_db, media_db, tmp_path):
    source_root = tmp_path / "openwebui-source"
    source_root.mkdir()
    pdf_path = source_root / "source.pdf"
    pdf_path.write_bytes(PDF_BYTES)
    storage_root = tmp_path / "tldw-owned-storage"
    expected_hash = hashlib.sha256(PDF_BYTES).hexdigest()

    item = hydration.register_non_image_reference(
        real_hydration_db,
        media_db,
        _reference(file_id="file-pdf"),
        _resolved_file(pdf_path, file_id="file-pdf"),
        owner_user_id=101,
        storage_root=storage_root,
        job_id="job-media",
    )

    media = media_db.get_media_by_id(item.media_id)
    media_file = media_db.get_media_file(item.media_id, "original")
    metadata = real_hydration_db.get_message_metadata("msg-a")
    hydration_item = metadata["extra"]["openwebui_import"]["hydration"]["items"][0]
    safe_metadata = json.loads(media_db.get_all_document_versions(item.media_id)[0]["safe_metadata"])

    assert item.status == "registered_media"
    assert item.media_id is not None
    assert item.media_file_id == media_file["uuid"]
    assert item.checksum == expected_hash
    assert media["url"] == "openwebui://user/101/file/file-pdf"
    assert media["source_hash"] == expected_hash
    assert media["owner_user_id"] == 101
    assert media["visibility"] == "personal"
    assert media_file["checksum"] == expected_hash
    assert media_file["mime_type"] == "application/pdf"
    assert str(source_root) not in media_file["storage_path"]
    assert (storage_root / media_file["storage_path"]).read_bytes() == PDF_BYTES
    assert hydration_item["status"] == "registered_media"
    assert hydration_item["media_id"] == item.media_id
    assert hydration_item["media_file_id"] == item.media_file_id
    assert safe_metadata["source"] == "openwebui"
    assert safe_metadata["source_file_id"] == "file-pdf"
    assert safe_metadata["sha256"] == expected_hash
    assert "source_path" not in safe_metadata


def test_overlapping_attachment_registrations_keep_independent_originals(
    real_hydration_db: CharactersRAGDB,
    media_db: MediaDatabase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second hydration finishing before the first registration cannot overwrite its bytes."""
    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(PDF_BYTES)
    storage_root = tmp_path / "storage"
    reference = _reference(file_id="overlapping-pdf")
    resolved = _resolved_file(pdf_path, file_id="overlapping-pdf")
    insert = media_db.insert_media_file
    overlapping: list[hydration.OpenWebUIHydrationPreviewItem] = []
    first_call = True
    updated_bytes = PDF_BYTES + b"\nupdated"

    def finish_other_hydration_before_registering(**kwargs: Any) -> str:
        """Model another worker finishing after this worker copied but before it registered."""
        nonlocal first_call
        if first_call:
            first_call = False
            pdf_path.write_bytes(updated_bytes)
            overlapping.append(hydration.register_non_image_reference(
                real_hydration_db, media_db, reference, resolved,
                owner_user_id=101, storage_root=storage_root, job_id="second-worker",
            ))
        return insert(**kwargs)

    monkeypatch.setattr(media_db, "insert_media_file", finish_other_hydration_before_registering)
    first = hydration.register_non_image_reference(
        real_hydration_db, media_db, reference, resolved,
        owner_user_id=101, storage_root=storage_root, job_id="first-worker",
    )
    second = overlapping[0]
    assert first.status == second.status == "registered_media"
    assert first.media_id == second.media_id
    assert first.storage_path != second.storage_path
    assert (storage_root / first.storage_path).read_bytes() == PDF_BYTES
    assert (storage_root / second.storage_path).read_bytes() == updated_bytes


def test_register_same_source_file_reuses_owned_media_link(real_hydration_db, media_db, tmp_path):
    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(PDF_BYTES)
    storage_root = tmp_path / "tldw-owned-storage"
    reference = _reference(file_id="file-reused")
    resolved = _resolved_file(pdf_path, file_id="file-reused")

    first = hydration.register_non_image_reference(
        real_hydration_db,
        media_db,
        reference,
        resolved,
        owner_user_id=101,
        storage_root=storage_root,
        job_id="job-media",
    )
    second = hydration.register_non_image_reference(
        real_hydration_db,
        media_db,
        reference,
        resolved,
        owner_user_id=101,
        storage_root=storage_root,
        job_id="job-media",
    )

    assert first.media_id == second.media_id
    assert second.status == "already_registered_media"
    assert len(media_db.get_media_files(first.media_id)) == 1


def test_register_same_source_file_does_not_cross_tldw_users(real_hydration_db, media_db, tmp_path):
    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(PDF_BYTES)
    storage_root = tmp_path / "tldw-owned-storage"
    _add_hydration_message(real_hydration_db, "msg-b")

    first = hydration.register_non_image_reference(
        real_hydration_db,
        media_db,
        _reference(file_id="file-shared", message_id="msg-a"),
        _resolved_file(pdf_path, file_id="file-shared"),
        owner_user_id=101,
        storage_root=storage_root,
        job_id="job-media",
    )
    second = hydration.register_non_image_reference(
        real_hydration_db,
        media_db,
        _reference(file_id="file-shared", message_id="msg-b", source_message_id="source-msg-b"),
        _resolved_file(pdf_path, file_id="file-shared"),
        owner_user_id=202,
        storage_root=storage_root,
        job_id="job-media",
    )

    assert first.media_id != second.media_id
    assert media_db.get_media_by_id(first.media_id)["url"] != media_db.get_media_by_id(second.media_id)["url"]
    assert media_db.get_media_by_id(first.media_id)["owner_user_id"] == 101
    assert media_db.get_media_by_id(second.media_id)["owner_user_id"] == 202


def test_register_source_id_less_files_do_not_share_placeholder_content_hash(real_hydration_db, media_db, tmp_path):
    first_path = tmp_path / "alpha.txt"
    second_path = tmp_path / "beta.txt"
    first_path.write_bytes(b"alpha")
    second_path.write_bytes(b"beta")
    storage_root = tmp_path / "tldw-owned-storage"
    _add_hydration_message(real_hydration_db, "msg-b")

    first = hydration.register_non_image_reference(
        real_hydration_db,
        media_db,
        _reference(file_id="", message_id="msg-a"),
        _resolved_file(first_path, file_id=""),
        owner_user_id=101,
        storage_root=storage_root,
        job_id="job-media",
    )
    second = hydration.register_non_image_reference(
        real_hydration_db,
        media_db,
        _reference(file_id="", message_id="msg-b", source_message_id="source-msg-b"),
        _resolved_file(second_path, file_id=""),
        owner_user_id=101,
        storage_root=storage_root,
        job_id="job-media",
    )

    assert first.media_id != second.media_id
    assert media_db.get_media_by_id(first.media_id)["content_hash"] != media_db.get_media_by_id(
        second.media_id
    )["content_hash"]


@pytest.mark.parametrize("start_enabled", [False, True])
@pytest.mark.asyncio
async def test_worker_processes_registered_original_once_after_opt_in(
    real_hydration_db, media_db, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start_enabled: bool,
) -> None:
    """Run the actual worker and service with a controlled PDF extractor."""
    from tldw_Server_API.app.core.Chatbooks.services import jobs_worker
    from tldw_Server_API.app.core.Ingestion_Sources import local_directory

    data_root = tmp_path / "allowed" / "openwebui"
    source = data_root / "uploads" / "notes.pdf"
    source.parent.mkdir(parents=True)
    source.write_bytes(PDF_BYTES)
    storage = tmp_path / "owned"
    _write_openwebui_hydration_db(data_root, files=[{
        "id": "paper", "user_id": "ow-user", "filename": "notes.pdf",
        "path": "uploads/notes.pdf", "hash": "source-metadata-hash",
    }])
    _patch_allowed_roots(monkeypatch, data_root.parent)
    real_hydration_db.add_message_metadata("msg-a", extra=_metadata(refs=[{"id": "paper"}])["extra"])
    service = ChatbookService("101", real_hydration_db, user_id_int=101)
    monkeypatch.setattr(jobs_worker, "_get_service", lambda user_id: service)
    monkeypatch.setattr(service, "_get_media_db", lambda: media_db)
    monkeypatch.setenv("OPENWEBUI_HYDRATION_MEDIA_STORAGE_PATH", str(storage))
    calls = []

    def extract(path: Path, **kwargs: Any) -> dict[str, str]:
        calls.append((path, path.read_bytes()))
        if not start_enabled and len(calls) == 1:
            return {"status": "Error", "error": "parser unavailable"}
        return {"status": "Success", "content": "Extracted paper"}

    monkeypatch.setattr(local_directory, "process_pdf", extract)

    services = jobs_worker._WorkerServices(1)

    async def run(job_id: int, enabled: bool) -> dict[str, Any]:
        return await jobs_worker._handle_job({
            "id": job_id,
            "job_type": jobs_worker.OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE,
            "owner_user_id": "101",
            "payload": {
                "openwebui_data_root": str(data_root),
                "scope": {"conversation_ids": ["conv-a"], "source_user_id": "ow-user"},
                "process_supported_files": enabled,
            },
        }, services=services)

    def item() -> dict[str, Any]:
        metadata = real_hydration_db.get_message_metadata("msg-a")
        registered, = metadata["extra"]["openwebui_import"]["hydration"]["items"]
        return registered

    try:
        first = await run(1, start_enabled)
        assert first["registered_media_files"] == 1
        original = item()
        media_id = original["media_id"]
        owned = storage / original["storage_path"]
        source.write_bytes(PDF_BYTES + b"source changed")
        if not start_enabled:
            assert original["processing_status"] == "skipped"
            assert first["processed_files"] == 0
            assert calls == []
            failed = await run(2, True)
            assert failed["warnings"] == ["paper:processing_failed"]
            assert failed["processed_files"] == 0
            assert item()["processing_status"] == "failed"
            assert media_db.get_media_file(media_id)["uuid"] == original["media_file_id"]
            assert owned.read_bytes() == PDF_BYTES
            success = await run(3, True)
            assert success["already_hydrated"] == 1
        else:
            success = first
        assert success["processed_files"] == 1
        assert success["warnings"] == []
        assert item()["processing_status"] == "completed"
        assert not item().get("warning_code")
        assert media_db.get_media_by_id(media_id)["content"] == "Extracted paper"
        _add_hydration_message(real_hydration_db, "msg-b")
        real_hydration_db.add_message_metadata("msg-b", extra=_metadata(refs=[{"id": "paper"}])["extra"])
        replay = await run(4, True)
        assert replay["processed_files"] == 0
        assert replay["already_hydrated"] == 2
        linked = real_hydration_db.get_message_metadata("msg-b")["extra"]["openwebui_import"]["hydration"]
        assert linked["items"][0]["processing_status"] == "completed"
        assert item()["media_id"] == media_id
        assert item()["processing_status"] == "completed"
        row, = media_db.get_media_files(media_id)
        assert row["uuid"] == original["media_file_id"] == item()["media_file_id"]
        assert calls == [(owned, PDF_BYTES)] * (1 if start_enabled else 2)
    finally:
        await services.aclose()


def test_hydration_extracts_text_but_preserves_user_edits_and_unsupported_files(
    real_hydration_db, media_db, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a supported, unchanged placeholder is eligible for text extraction."""
    root = tmp_path / "allowed" / "openwebui"
    (root / "uploads").mkdir(parents=True)
    files = []
    for name in ("paper.txt", "edited.txt", "unknown.bin"):
        (root / "uploads" / name).write_text("Original text", encoding="utf-8")
        files.append({
            "id": name, "user_id": "ow-user", "filename": name, "path": f"uploads/{name}", "hash": name,
        })
    _write_openwebui_hydration_db(root, files=files)
    _patch_allowed_roots(monkeypatch, root.parent)
    real_hydration_db.add_message_metadata("msg-a", extra=_metadata(refs=files)["extra"])
    service = ChatbookService("101", real_hydration_db, user_id_int=101)
    monkeypatch.setattr(service, "_get_media_db", lambda: media_db)
    monkeypatch.setenv("OPENWEBUI_HYDRATION_MEDIA_STORAGE_PATH", str(tmp_path / "owned"))
    request = {"openwebui_data_root": str(root), "scope": {"conversation_ids": ["conv-a"]}}
    initial = service.run_openwebui_attachment_hydration(**request)
    ids = {row["file_id"]: row["media_id"] for row in initial["items"]}
    media_db.apply_synced_document_content_update(media_id=ids["edited.txt"], content="My edits")
    unsupported = media_db.get_media_by_id(ids["unknown.bin"])
    retry = service.run_openwebui_attachment_hydration(**request, process_supported_files=True)
    assert retry["summary"]["processed_files"] == 1
    assert {row["file_id"]: row["processing_status"] for row in retry["items"]} == {
        "paper.txt": "completed", "edited.txt": "skipped", "unknown.bin": "skipped",
    }
    assert media_db.get_media_by_id(ids["paper.txt"])["content"] == "Original text"
    assert media_db.get_media_by_id(ids["edited.txt"])["content"] == "My edits"
    assert media_db.get_media_by_id(ids["unknown.bin"]) == unsupported


@pytest.mark.parametrize("failure", ["partial-copy", "insert"])
@pytest.mark.parametrize("existing", [False, True])
def test_registration_rolls_back_only_new_state_and_retries_cleanly(
    real_hydration_db, media_db, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, existing: bool,
) -> None:
    """Rollback protects existing files and rows, even when the insert already ran."""
    source = tmp_path / "paper.pdf"
    source.write_bytes(PDF_BYTES)
    storage = tmp_path / "owned"
    storage.mkdir()
    url = "openwebui://user/101/file/paper"
    prior = None
    prior_files = []
    prior_paths = []
    if existing:
        media_id, _, _ = media_db.add_media_with_keywords(
            url=url, title="Existing paper", media_type="pdf", content="Existing notes", owner_user_id=101,
        )
        thumbnail = storage / "thumbnail.png"
        thumbnail.write_bytes(PNG_BYTES)
        media_db.insert_media_file(media_id, "thumbnail", thumbnail.name)
        prior = media_db.get_media_by_id(media_id)
        prior_files = media_db.get_media_files(media_id)
        prior_paths.append(thumbnail)

    def register() -> hydration.OpenWebUIHydrationPreviewItem:
        return hydration.register_non_image_reference(
            real_hydration_db, media_db, _reference(file_id="paper"), _resolved_file(source, file_id="paper"),
            owner_user_id=101, storage_root=storage,
        )

    published_during_copy = []
    insert = media_db.insert_media_file

    def fail_copy(source: Any, target: Any, **kwargs: Any) -> None:
        target.write(source.read(4))
        target.flush()
        published_during_copy.extend(storage.rglob("original-*.pdf"))
        raise OSError("disk full")

    def fail_insert(**kwargs: Any) -> None:
        insert(**kwargs)
        raise RuntimeError("registration interrupted")

    with monkeypatch.context() as patch:
        if failure == "partial-copy":
            patch.setattr(hydration.shutil, "copyfileobj", fail_copy)
        else:
            patch.setattr(media_db, "insert_media_file", fail_insert)
        failed = register()

    assert failed.status == "media_registration_failed"
    assert media_db.get_media_by_id(failed.media_id) == prior
    assert media_db.get_media_files(failed.media_id) == prior_files
    assert [path for path in storage.rglob("*") if path.is_file()] == prior_paths
    assert published_during_copy == []
    success = register()
    assert success.status == "registered_media"
    if existing:
        assert success.media_id == prior["id"]
        assert thumbnail.read_bytes() == PNG_BYTES
        assert media_db.get_media_by_id(success.media_id)["content"] == "Existing notes"
    replay = register()
    assert replay.media_file_id == success.media_file_id
    originals = [row for row in media_db.get_media_files(success.media_id) if row["file_type"] == "original"]
    assert [row["uuid"] for row in originals] == [success.media_file_id]
    assert (storage / success.storage_path).read_bytes() == PDF_BYTES


def test_register_non_image_processing_hook_is_optional_and_failure_keeps_media_file(
    real_hydration_db,
    media_db,
    tmp_path,
):
    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(PDF_BYTES)
    storage_root = tmp_path / "tldw-owned-storage"
    calls: list[int] = []

    def failing_processor(**kwargs):
        calls.append(kwargs["media_id"])
        raise RuntimeError("processor failed")

    skipped = hydration.register_non_image_reference(
        real_hydration_db,
        media_db,
        _reference(file_id="file-no-process"),
        _resolved_file(pdf_path, file_id="file-no-process"),
        owner_user_id=101,
        storage_root=storage_root,
        job_id="job-media",
        process_supported_files=False,
        processing_hook=failing_processor,
    )
    _add_hydration_message(real_hydration_db, "msg-b")
    processed = hydration.register_non_image_reference(
        real_hydration_db,
        media_db,
        _reference(file_id="file-process", message_id="msg-b", source_message_id="source-msg-b"),
        _resolved_file(pdf_path, file_id="file-process"),
        owner_user_id=101,
        storage_root=storage_root,
        job_id="job-media",
        process_supported_files=True,
        processing_hook=failing_processor,
    )

    assert calls == [processed.media_id]
    assert skipped.processing_status == "skipped"
    assert processed.status == "registered_media"
    assert processed.warning_code == "processing_failed"
    assert media_db.get_media_file(processed.media_id, "original") is not None


def test_register_non_image_reports_copy_failure_without_terminating(
    real_hydration_db,
    media_db,
    tmp_path,
    monkeypatch,
):
    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(PDF_BYTES)
    storage_root = tmp_path / "tldw-owned-storage"

    def fail_copy(**_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(hydration, "_copy_openwebui_attachment_to_storage", fail_copy)

    item = hydration.register_non_image_reference(
        real_hydration_db,
        media_db,
        _reference(file_id="file-copy-fails"),
        _resolved_file(pdf_path, file_id="file-copy-fails"),
        owner_user_id=101,
        storage_root=storage_root,
        job_id="job-media",
    )

    assert item.status == "media_registration_failed"
    assert item.warning_code == "media_registration_failed"
    assert item.media_id is not None


def test_register_non_image_reports_media_file_insert_failure_without_terminating(
    real_hydration_db,
    media_db,
    tmp_path,
    monkeypatch,
):
    pdf_path = tmp_path / "source.pdf"
    pdf_path.write_bytes(PDF_BYTES)
    storage_root = tmp_path / "tldw-owned-storage"

    def fail_insert_media_file(**_kwargs):
        raise RuntimeError("insert failed")

    monkeypatch.setattr(media_db, "insert_media_file", fail_insert_media_file)

    item = hydration.register_non_image_reference(
        real_hydration_db,
        media_db,
        _reference(file_id="file-insert-fails"),
        _resolved_file(pdf_path, file_id="file-insert-fails"),
        owner_user_id=101,
        storage_root=storage_root,
        job_id="job-media",
    )

    assert item.status == "media_registration_failed"
    assert item.warning_code == "media_registration_failed"
    assert item.media_id is not None
    assert item.storage_path is not None


@pytest.mark.parametrize(("unsupported", "missing", "limit"), [(0, 5, 3), (1003, 0, 1000), (6, 2, 3)])
def test_preview_and_run_hydration_cap_response_items(tmp_path, monkeypatch, unsupported, missing, limit):
    allowed_root = tmp_path / "allowed"
    data_root = allowed_root / "openwebui"
    uploads_dir = data_root / "uploads"
    uploads_dir.mkdir(parents=True)
    _write_openwebui_hydration_db(data_root)
    _patch_allowed_roots(monkeypatch, allowed_root)
    monkeypatch.setattr(chatbook_service_mod, "MAX_OPENWEBUI_HYDRATION_RESPONSE_ITEMS", limit)
    monkeypatch.setattr(chatbook_service_mod, "MAX_PREVIEW_WARNING_ITEMS", limit)
    monkeypatch.setattr(hydration, "MAX_PREVIEW_WARNING_ITEMS", limit)
    refs = [{"name": "missing-id"}] * unsupported + [{"id": f"missing-{index}"} for index in range(missing)]
    db = FakeChaChaDB(
        messages_by_conversation={"conv-a": [{"id": "msg-a", "conversation_id": "conv-a"}]},
        metadata_by_message_id={"msg-a": _metadata(refs=refs)},
    )
    service = ChatbookService("101", db, user_id_int=101)
    monkeypatch.setattr(service, "_get_media_db", lambda: None)

    preview = service.preview_openwebui_attachment_hydration(
        openwebui_data_root=str(data_root),
        scope={"conversation_ids": ["conv-a"], "source_user_id": "ow-user"},
    )
    result = service.run_openwebui_attachment_hydration(
        openwebui_data_root=str(data_root),
        scope={"conversation_ids": ["conv-a"], "source_user_id": "ow-user"},
        job_id="job-run",
    )

    total = unsupported + missing
    for response in (preview, result):
        summary = response["summary"]
        assert summary["referenced_files"] == summary["warning_count"] == total
        assert summary["unsupported_files"] == unsupported
        assert summary["missing_files"] == missing
        assert summary["returned_items"] == len(response["items"]) == limit
        assert summary["omitted_items"] == total - limit
    assert len(result["warnings"]) == limit


@pytest.mark.parametrize(
    ("data", "kind", "mime"),
    [
        (PNG_BYTES, "image", "image/png"),
        (b"\xff\xd8\xff", "image", "image/jpeg"),
        (b"GIF87a", "image", "image/gif"),
        (b"GIF89a", "image", "image/gif"),
        (b"RIFF1234WEBP", "image", "image/webp"),
        (PDF_BYTES, "document", "application/pdf"),
        (b"RIFF1234WEB", "file", None),
        (b"", "file", None),
    ],
)
def test_image_sniffing_matches_preview(tmp_path, data, kind, mime):
    path = tmp_path / "upload"
    path.write_bytes(data)
    assert hydration.classify_openwebui_file(path) == (kind, mime)
    assert hydration._sniff_image_mime(data) == (mime if kind == "image" else None)


def test_image_identity_hashes_only_without_a_source_id(monkeypatch):
    sha256 = hashlib.sha256
    calls = []

    def digest(data):
        calls.append(data)
        return sha256(data)

    monkeypatch.setattr(hydration.hashlib, "sha256", digest)
    assert hydration._source_key_for_reference(_reference(), PNG_BYTES) == "openwebui:file:file-image"
    assert not calls
    key = hydration._source_key_for_reference(_reference(file_id=""), PNG_BYTES)
    assert key == f"openwebui:hash:{sha256(PNG_BYTES).hexdigest()}"
    assert calls == [PNG_BYTES]


@pytest.mark.parametrize("failure_stage", ["copy", "registration"])
def test_failed_hydration_retries_remove_attempt_owned_files(
    real_hydration_db: CharactersRAGDB,
    media_db: MediaDatabase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    """Failed copying or registration cleans up each retry's unique original file."""
    source_path = tmp_path / "source.pdf"
    source_path.write_bytes(PDF_BYTES)
    storage_root = tmp_path / "storage"

    def fail_copy(source: Any, target: Any, **kwargs: Any) -> None:
        """Leave partial output before simulating a full disk."""
        target.write(source.read(4))
        raise OSError("disk full")

    def fail_insert(**kwargs: Any) -> None:
        """Reject database registration after the original has been copied."""
        raise RuntimeError("registration unavailable")

    if failure_stage == "copy":
        monkeypatch.setattr(hydration.shutil, "copyfileobj", fail_copy)
    else:
        monkeypatch.setattr(media_db, "insert_media_file", fail_insert)
    for _ in range(2):
        item = hydration.register_non_image_reference(
            real_hydration_db,
            media_db,
            _reference(file_id="failed-retry"),
            _resolved_file(source_path, file_id="failed-retry"),
            owner_user_id=101,
            storage_root=storage_root,
        )
        assert item.status == "media_registration_failed"
        assert item.media_id is not None
        assert media_db.get_media_files(item.media_id) == []
    assert [path for path in storage_root.rglob("*") if path.is_file()] == []
    assert source_path.read_bytes() == PDF_BYTES


def test_openwebui_attachment_storage_root_is_private(tmp_path, monkeypatch):
    storage_root = tmp_path / "media-storage"
    storage_root.mkdir(mode=0o755)
    storage_root.chmod(0o755)
    monkeypatch.setenv("OPENWEBUI_HYDRATION_MEDIA_STORAGE_PATH", str(storage_root))
    service = ChatbookService(
        "101",
        FakeChaChaDB(messages_by_conversation={}, metadata_by_message_id={}),
        user_id_int=101,
    )

    resolved = service._openwebui_attachment_storage_root()

    assert resolved == storage_root
    if os.name == "nt":
        assert resolved.exists()
    else:
        assert stat.S_IMODE(resolved.stat().st_mode) == 0o700


def test_run_openwebui_attachment_hydration_hydrates_resolved_image(
    real_hydration_db,
    tmp_path,
    monkeypatch,
):
    allowed_root = tmp_path / "allowed"
    data_root = allowed_root / "openwebui"
    uploads_dir = data_root / "uploads"
    uploads_dir.mkdir(parents=True)
    (uploads_dir / "file-image_image.png").write_bytes(PNG_BYTES)
    _write_openwebui_hydration_db(data_root)
    _patch_allowed_roots(monkeypatch, allowed_root)
    service = ChatbookService("101", real_hydration_db, user_id_int=101)

    result = service.run_openwebui_attachment_hydration(
        openwebui_data_root=str(data_root),
        scope={"conversation_ids": ["conv-a"], "source_user_id": "ow-user"},
        job_id="job-run",
    )

    assert result["summary"]["hydrated_images"] == 1
    assert result["summary"]["resolved_files"] == 1
    assert len(real_hydration_db.get_message_images("msg-a")) == 2


def test_hydration_job_registers_scoped_pdf(real_hydration_db, media_db, tmp_path, monkeypatch):
    data_root = tmp_path / "allowed" / "openwebui"
    source = data_root / "uploads" / "notes.pdf"
    source.parent.mkdir(parents=True)
    source.write_bytes(PDF_BYTES)
    storage = tmp_path / "owned"
    _write_openwebui_hydration_db(data_root, files=[{
        "id": "file-pdf", "user_id": "ow-user", "filename": "notes.pdf",
        "path": "uploads/notes.pdf", "hash": "source-metadata-hash",
    }])
    _patch_allowed_roots(monkeypatch, data_root.parent)
    real_hydration_db.add_message_metadata("msg-a", extra=_metadata(refs=[{"id": "file-pdf"}])["extra"])
    service = ChatbookService("101", real_hydration_db, user_id_int=101)
    monkeypatch.setattr(service, "_get_media_db", lambda: media_db)
    monkeypatch.setenv("OPENWEBUI_HYDRATION_MEDIA_STORAGE_PATH", str(storage))
    result = service.run_openwebui_attachment_hydration(
        openwebui_data_root=str(data_root),
        scope={"conversation_ids": ["conv-a"], "source_user_id": "ow-user"},
        job_id="job-pdf",
    )
    assert result["summary"]["registered_media_files"] == 1
    item, = result["items"]
    row = media_db.get_media_file(item["media_id"], "original")
    assert (storage / row["storage_path"]).read_bytes() == PDF_BYTES
    assert row["file_size"] == len(PDF_BYTES)
    assert row["checksum"] == hashlib.sha256(PDF_BYTES).hexdigest()
    assert media_db.get_media_by_id(item["media_id"])["owner_user_id"] == 101


def test_legacy_replay_without_cached_checksum_uses_registered_original(real_hydration_db, media_db, tmp_path):
    source = tmp_path / "legacy.pdf"
    source.write_bytes(PDF_BYTES)
    resolved = _resolved_file(source, file_id="legacy")
    reference = _reference(file_id="legacy")
    storage = tmp_path / "owned"
    first = hydration.register_non_image_reference(
        real_hydration_db, media_db, reference, resolved, owner_user_id=101, storage_root=storage,
    )
    extra = real_hydration_db.get_message_metadata("msg-a")["extra"]
    del extra["openwebui_import"]["hydration"]["items"][0]["checksum"]
    real_hydration_db.add_message_metadata("msg-a", extra=extra)
    source.write_bytes(PDF_BYTES + b"updated later")
    replay = hydration.register_non_image_reference(
        real_hydration_db, media_db, reference, resolved, owner_user_id=101, storage_root=storage,
    )
    assert replay.media_file_id == first.media_file_id
    assert replay.checksum == hashlib.sha256(PDF_BYTES).hexdigest()

@pytest.fixture(params=["sqlite", "postgres"])
def selection_db(request, tmp_path, monkeypatch):
    """Use an actual ChaCha destination and an OpenWebUI source for both service paths."""
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(str(tmp_path / "selection.db"), client_id="101", backend=backend)
    try:
        character = db.add_character_card({"name": "Imported"})
        db.add_conversation({"id": "conv-a", "character_id": character, "title": "Files"})
        db.upsert_conversation_settings(
            "conv-a",
            {
                "openwebui_import": {
                    "metadata": {
                        "row_id": "source-chat",
                        "import_scope_id": "scope-a",
                        "source_user_id": "ow-user",
                    }
                }
            },
        )
        root = tmp_path / "openwebui"
        uploads = root / "uploads"
        uploads.mkdir(parents=True)
        (uploads / "file-image_image.png").write_bytes(PNG_BYTES)
        _write_openwebui_hydration_db(root)
        _patch_allowed_roots(monkeypatch, tmp_path)
        service = ChatbookService("101", db, user_id_int=101)
        monkeypatch.setattr(service, "_get_media_db", lambda: None)
        monkeypatch.setenv("OPENWEBUI_HYDRATION_MEDIA_STORAGE_PATH", str(tmp_path / "hydrated"))
        yield db, service, root
    finally:
        db.close_all_connections()


def _add_source_file_links(root, source_ids):
    with sqlite3.connect(root / "webui.db") as conn:
        conn.executemany(
            "INSERT INTO chat_file (id, chat_id, file_id, message_id, user_id, created_at, updated_at) "
            "VALUES (?, 'source-chat', 'file-image', ?, 'ow-user', 1, 1)",
            [(str(i), source_id) for i, source_id in enumerate(source_ids)],
        )


def test_hydration_reads_every_live_message_without_selecting_blobs(selection_db, monkeypatch):
    db, service, root = selection_db
    # Equal sort times put the page boundary on the ID tie-breaker.
    db.execute_many(
        "INSERT INTO messages (id, conversation_id, sender, content, timestamp, last_modified, deleted, client_id) "
        "VALUES (?, 'conv-a', 'user', 'Imported', '2026-01-01 00:00:00', '2026-01-01 00:00:00', ?, '101')",
        [(f"msg-{i:04}", i == 0) for i in range(1002)],
        commit=True,
    )
    for i in (0, 1, 1000, 1001):
        db.add_message_metadata(
            f"msg-{i:04}",
            extra=_metadata(
                refs=["file-image"] if i != 1001 else [],
                source_message_id=f"source-{i}",
            )["extra"],
        )
    _add_source_file_links(root, ["source-1001"])
    queries = []
    metadata_batch_sizes = []
    execute_query = db.execute_query
    get_metadata = db.message_store.get_message_metadata_map

    def trace_query(query, *args, **kwargs):
        sql = query.lower()
        if "image_data" in sql or "message_images" in sql or "m.content" in sql:
            queries.append(sql.splitlines()[0])
        return execute_query(query, *args, **kwargs)

    def trace_metadata(ids):
        metadata_batch_sizes.append(len(ids))
        return get_metadata(ids)

    monkeypatch.setattr(db, "execute_query", trace_query)
    monkeypatch.setattr(db.message_store, "get_message_metadata_map", trace_metadata)
    args = {"openwebui_data_root": str(root), "scope": {"import_scope_id": "scope-a"}}
    preview = service.preview_openwebui_attachment_hydration(**args)
    expected = [("msg-0001", "message_metadata"), ("msg-1000", "message_metadata"), ("msg-1001", "chat_file")]
    assert [(item["message_id"], item["source"]) for item in preview["items"]] == expected  # nosec B101
    assert preview["summary"]["resolved_files"] == 3  # nosec B101
    assert not queries  # nosec B101
    assert metadata_batch_sizes and max(metadata_batch_sizes) <= 500  # nosec B101
    run = service.run_openwebui_attachment_hydration(**args, job_id="page-job")
    assert [(item["message_id"], item["source"]) for item in run["items"]] == expected  # nosec B101
    assert run["summary"]["hydrated_images"] == 3  # nosec B101

    db.execute_query("UPDATE conversations SET deleted = TRUE WHERE id = ?", ("conv-a",), commit=True)
    hidden = service.preview_openwebui_attachment_hydration(
        openwebui_data_root=str(root),
        scope={"conversation_ids": ["conv-a"], "source_user_id": "ow-user"},
    )
    assert hidden["items"] == []  # nosec B101


def test_hydration_keeps_one_reference_per_destination_and_file(selection_db, monkeypatch):
    db, service, root = selection_db
    for name in ("a", "b"):
        _add_hydration_message(db, f"msg-{name}")
        db.add_message_metadata(f"msg-{name}", extra=_metadata(refs=["file-image"], source_message_id=name)["extra"])
    _add_source_file_links(root, ["a", None])
    args = {"openwebui_data_root": str(root), "scope": {"conversation_ids": ["conv-a"], "source_user_id": "ow-user"}}
    expected = [("msg-a", "message_metadata"), ("msg-b", "message_metadata"), (None, "chat_file")]
    preview = service.preview_openwebui_attachment_hydration(**args)
    assert [(item["message_id"], item["source"]) for item in preview["items"]] == expected  # nosec B101
    assert preview["summary"]["referenced_files"] == preview["summary"]["resolved_files"] == 3  # nosec B101

    source_opens = []
    open_source = hydration.open_safe_local_path

    def track_source(path, allowed_root, *, mode):
        source_opens.append(path)
        return open_source(path, allowed_root, mode=mode)

    monkeypatch.setattr(hydration, "open_safe_local_path", track_source)
    run = service.run_openwebui_attachment_hydration(**args, job_id="dedupe-job")
    assert [(item["message_id"], item["source"]) for item in run["items"]] == expected  # nosec B101
    assert run["summary"]["referenced_files"] == 3  # nosec B101
    assert source_opens == [root / "uploads" / "file-image_image.png"] * 2  # nosec B101
    for message_id in ("msg-a", "msg-b"):
        assert [image["image_data"] for image in db.get_message_images(message_id)] == [PNG_BYTES]  # nosec B101
