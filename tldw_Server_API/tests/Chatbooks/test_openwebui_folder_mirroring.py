from concurrent.futures import ThreadPoolExecutor

import pytest

from tldw_Server_API.app.core.Chatbooks.openwebui_folders import (
    build_openwebui_namespace_segments,
    mirror_openwebui_folder_for_conversation,
    sanitize_openwebui_folder_segment,
)
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendManagedTransaction,
    BackendType,
    CharactersRAGDB,
    TransactionContextManager,
)
from tldw_Server_API.app.core.Sync.v2 import server_origin

pytestmark = pytest.mark.unit

_MIRROR_BACKENDS = pytest.mark.parametrize(
    "folder_db", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True,
)


@pytest.fixture()
def folder_db(tmp_path, request, monkeypatch):
    backend = request.getfixturevalue("pg_restricted_backend") if getattr(request, "param", None) == "postgres" else None
    db = CharactersRAGDB(
        db_path=str(tmp_path / "openwebui-folder-mirroring.sqlite"),
        client_id="openwebui-folder-user",
        backend=backend,
    )
    monkeypatch.setattr(server_origin, "get_active_server_origin_sync_service_for_user", lambda _owner: None)
    try:
        with chacha_operation(independent=True):
            character_id = db.add_character_card({"name": "Folder Assistant"})
            conversation_id = db.add_conversation({"character_id": character_id, "title": "Foldered Chat"})
            assert character_id is not None and conversation_id is not None
            yield db, conversation_id
    finally:
        db.close_all_connections()


def test_sanitize_openwebui_folder_segment_keeps_safe_readable_name():
    assert sanitize_openwebui_folder_segment(" Research / Papers ") == "Research _ Papers"
    assert sanitize_openwebui_folder_segment("") == "Untitled"
    assert sanitize_openwebui_folder_segment("   ") == "Untitled"


def test_build_openwebui_namespace_segments_uses_label_and_user_id():
    assert build_openwebui_namespace_segments("Alice Example", "user-a") == [
        "OpenWebUI",
        "Alice Example (user-a)",
    ]


def test_mirror_openwebui_folder_creates_namespace_path_and_links_conversation(folder_db):
    db, conversation_id = folder_db
    namespace = build_openwebui_namespace_segments("Alice", "user-a")

    result = mirror_openwebui_folder_for_conversation(
        db,
        conversation_id=conversation_id,
        namespace_segments=namespace,
        source_path_segments=["Research", "Papers"],
        source_folder_id="folder-papers",
        metadata={"source": "test"},
        owner_user_id="openwebui-folder-user",
    )

    assert result.final_collection_id is not None
    assert result.created_collections == 4
    assert result.conversation_keyword_linked is True
    assert db.get_keyword_collection_by_name("OpenWebUI") is not None
    assert db.get_keyword_collection_by_name("Alice (user-a)") is not None
    final_collection = db.get_keyword_collection_by_id(result.final_collection_id)
    assert final_collection["name"] == "Papers"

    collection_keywords = db.get_keywords_for_collection(result.final_collection_id)
    conversation_keywords = db.get_keywords_for_conversation(conversation_id)
    collection_keyword_ids = {keyword["id"] for keyword in collection_keywords}
    conversation_keyword_ids = {keyword["id"] for keyword in conversation_keywords}
    assert collection_keyword_ids & conversation_keyword_ids

    rerun = mirror_openwebui_folder_for_conversation(
        db,
        conversation_id=conversation_id,
        namespace_segments=namespace,
        source_path_segments=["Research", "Papers"],
        source_folder_id="folder-papers",
        metadata={"source": "test"},
        owner_user_id="openwebui-folder-user",
    )

    assert rerun.final_collection_id == result.final_collection_id
    assert rerun.created_collections == 0
    assert rerun.conversation_keyword_linked is False


def test_mirror_openwebui_folder_disambiguates_global_collection_name_collision(folder_db):
    db, conversation_id = folder_db
    existing_id = db.add_keyword_collection("Research")
    assert existing_id is not None

    result = mirror_openwebui_folder_for_conversation(
        db,
        conversation_id=conversation_id,
        namespace_segments=build_openwebui_namespace_segments("Alice", "user-a"),
        source_path_segments=["Research"],
        source_folder_id="folder-research",
        metadata={},
        owner_user_id="openwebui-folder-user",
    )

    assert result.final_collection_id != existing_id
    final_collection = db.get_keyword_collection_by_id(result.final_collection_id)
    assert final_collection["name"].startswith("Research ")
    assert any("disambiguated" in warning for warning in result.warnings)


def test_mirror_openwebui_folder_reuses_keyword_across_chats_in_same_folder(folder_db):
    db, first_conversation_id = folder_db
    character_id = db.add_character_card({"name": "Second Folder Assistant"})
    second_conversation_id = db.add_conversation(
        {"character_id": character_id, "title": "Second Foldered Chat"}
    )
    namespace = build_openwebui_namespace_segments("Alice", "user-a")

    first = mirror_openwebui_folder_for_conversation(
        db,
        conversation_id=first_conversation_id,
        namespace_segments=namespace,
        source_path_segments=["Research", "Papers"],
        source_folder_id="folder-papers",
        metadata={"source_user_id": "user-a", "external_ref": "chat-a"},
        owner_user_id="openwebui-folder-user",
    )
    second = mirror_openwebui_folder_for_conversation(
        db,
        conversation_id=second_conversation_id,
        namespace_segments=namespace,
        source_path_segments=["Research", "Papers"],
        source_folder_id="folder-papers",
        metadata={"source_user_id": "user-a", "external_ref": "chat-b"},
        owner_user_id="openwebui-folder-user",
    )

    assert second.final_collection_id == first.final_collection_id
    assert second.keyword_id == first.keyword_id


def test_mirror_openwebui_folder_collision_reuses_disambiguated_collection_for_same_folder(folder_db):
    db, first_conversation_id = folder_db
    character_id = db.add_character_card({"name": "Second Collision Assistant"})
    second_conversation_id = db.add_conversation(
        {"character_id": character_id, "title": "Second Collision Chat"}
    )
    existing_id = db.add_keyword_collection("Research")
    assert existing_id is not None
    namespace = build_openwebui_namespace_segments("Alice", "user-a")

    first = mirror_openwebui_folder_for_conversation(
        db,
        conversation_id=first_conversation_id,
        namespace_segments=namespace,
        source_path_segments=["Research"],
        source_folder_id="folder-research",
        metadata={"source_user_id": "user-a", "external_ref": "chat-a"},
        owner_user_id="openwebui-folder-user",
    )
    second = mirror_openwebui_folder_for_conversation(
        db,
        conversation_id=second_conversation_id,
        namespace_segments=namespace,
        source_path_segments=["Research"],
        source_folder_id="folder-research",
        metadata={"source_user_id": "user-a", "external_ref": "chat-b"},
        owner_user_id="openwebui-folder-user",
    )

    assert first.final_collection_id != existing_id
    assert second.final_collection_id == first.final_collection_id
    assert second.keyword_id == first.keyword_id


@_MIRROR_BACKENDS
@pytest.mark.parametrize("failure", ["last_link", "outer_caller"])
def test_local_mirror_hierarchy_keyword_and_links_settle_together(folder_db, monkeypatch, failure):
    db, conversation_id = folder_db
    root_id = db.add_keyword_collection("OpenWebUI")
    arguments = {
        "conversation_id": conversation_id,
        "namespace_segments": ["OpenWebUI", "Atomic"],
        "source_path_segments": ["Research", "Papers"],
        "source_folder_id": "atomic-folder",
        "metadata": {"source_user_id": "user-a"},
        "owner_user_id": db.client_id,
    }

    def snapshot():
        return {
            "collections": db.list_keyword_collections(),
            "keywords": db.list_keywords(),
            "collection_links": db.keyword_store.list_collection_keyword_links(100, 0),
            "conversation_links": db.keyword_store.list_conversation_keyword_links(100, 0),
        }

    def read_committed():
        with chacha_operation(independent=True), db.transaction():
            return snapshot()

    pending = []
    link = db.link_conversation_to_keyword

    def fail_after_link(*args, **kwargs):
        assert link(*args, **kwargs)
        pending.append(snapshot())
        raise RuntimeError("synthetic interruption after both links")

    with ThreadPoolExecutor(max_workers=1) as reader:
        def committed_snapshot():
            return reader.submit(read_committed).result(timeout=20)

        before = committed_snapshot()
        with pytest.raises(RuntimeError, match="synthetic interruption"):
            if failure == "last_link":
                with monkeypatch.context() as patch:
                    patch.setattr(db, "link_conversation_to_keyword", fail_after_link)
                    mirror_openwebui_folder_for_conversation(db, **arguments)
            else:
                with db._keyword_publication():
                    result = mirror_openwebui_folder_for_conversation(db, **arguments)
                    assert result.collection_keyword_linked and result.conversation_keyword_linked
                    pending.append(snapshot())
                    raise RuntimeError("synthetic interruption from caller")

        assert committed_snapshot() == before
        result = mirror_openwebui_folder_for_conversation(db, **arguments)
        saved = committed_snapshot()
        retry = mirror_openwebui_folder_for_conversation(db, **arguments)
        assert committed_snapshot() == saved

    assert result.created_collections == 3 and result.reused_collections == 1
    assert retry.collection_ids == result.collection_ids
    assert retry.keyword_id == result.keyword_id
    assert not retry.collection_keyword_linked and not retry.conversation_keyword_linked
    [staged] = pending
    for state in (staged, saved):
        folders = {row["name"]: row for row in state["collections"]}
        assert set(folders) == {"OpenWebUI", "Atomic", "Research", "Papers"}
        assert folders["OpenWebUI"] == before["collections"][0]
        assert folders["Atomic"]["parent_id"] == root_id
        assert folders["Research"]["parent_id"] == folders["Atomic"]["id"]
        assert folders["Papers"]["parent_id"] == folders["Research"]["id"]
        [keyword] = state["keywords"]
        assert keyword["keyword"].startswith("OpenWebUI folder: OpenWebUI / Atomic / Research / Papers")
        assert state["collection_links"] == [{"collection_id": folders["Papers"]["id"], "keyword_id": keyword["id"]}]
        assert state["conversation_links"] == [{"conversation_id": conversation_id, "keyword_id": keyword["id"]}]
    assert result.keyword_id == saved["keywords"][0]["id"]


@_MIRROR_BACKENDS
def test_local_mirror_reuses_a_merged_folder_keywords_survivor(folder_db):
    db, first_conversation = folder_db
    arguments = {
        "namespace_segments": ["OpenWebUI", "Atomic"],
        "source_path_segments": ["Papers"],
        "source_folder_id": "merged-folder",
        "owner_user_id": db.client_id,
    }
    first = mirror_openwebui_folder_for_conversation(db, conversation_id=first_conversation, **arguments)
    source = db.get_keyword_by_id(first.keyword_id)
    survivor_id = db.add_keyword("Canonical Papers")
    survivor = db.get_keyword_by_id(survivor_id)
    db.merge_keywords(
        source_keyword_id=source["id"],
        target_keyword_id=survivor["id"],
        expected_source_version=source["version"],
        expected_target_version=survivor["version"],
    )
    second_conversation = db.add_conversation({"title": "Next chat in the same folder"})
    second = mirror_openwebui_folder_for_conversation(db, conversation_id=second_conversation, **arguments)
    assert second.collection_ids == first.collection_ids
    assert second.keyword_id == survivor_id
    assert second.conversation_keyword_linked and not second.collection_keyword_linked
    assert db.get_keyword_by_id(source["id"]) is None
    assert [row["id"] for row in db.get_keywords_for_conversation(second_conversation)] == [survivor_id]
    assert [row["id"] for row in db.get_keywords_for_collection(second.final_collection_id)] == [survivor_id]


@_MIRROR_BACKENDS
def test_local_mirror_reports_committed_result_after_checkout_discard(folder_db, monkeypatch):
    db, conversation_id = folder_db
    manager = BackendManagedTransaction if db.backend_type == BackendType.POSTGRESQL else TransactionContextManager
    finish = manager._finish_publication
    discarded = []

    def discard_after_commit(transaction, *, discard=False):
        if transaction._publication_admission.native_outcome == "committed":
            discarded.append(True)
            discard = True
        return finish(transaction, discard=discard)

    monkeypatch.setattr(manager, "_finish_publication", discard_after_commit)
    result = mirror_openwebui_folder_for_conversation(
        db,
        conversation_id=conversation_id,
        namespace_segments=["OpenWebUI", "Atomic"],
        source_path_segments=["Papers"],
        owner_user_id=db.client_id,
    )
    assert discarded == [True]
    assert result.created_collections == 3
    assert result.collection_keyword_linked and result.conversation_keyword_linked
    assert [row["id"] for row in db.get_keywords_for_collection(result.final_collection_id)] == [result.keyword_id]
    assert [row["id"] for row in db.get_keywords_for_conversation(conversation_id)] == [result.keyword_id]
