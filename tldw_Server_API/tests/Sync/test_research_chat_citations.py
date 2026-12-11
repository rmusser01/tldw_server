"""Workspace Chat citation snapshots use acknowledged Media associations only."""

from uuid import uuid4

import pytest


def cited(media, **changes):
    row = {
        "originalId": media,
        "mediaId": media,
        "type": "document",
        "title": "Survey",
        "sourceType": "text",
        "excerpt": "The formation is basalt. 🪨",
        "url": "https://example.org/survey",
        "pageNumber": 2,
        "citationIndex": 1,
    }
    return {"origin": "knowledge_qa", "sources": [{**row, **changes}]}


def test_only_bounded_passive_assistant_citations_travel():
    from tldw_Server_API.app.core.DB_Management.research_chat_citations import validate_citations

    media, source = str(uuid4()), str(uuid4())
    citations = cited(media, source_id=source)
    message = {"sender": "Assistant", "content": "Basalt [1].", "deleted": False}
    validate_citations(message)
    validate_citations({**message, "citations": citations})
    for changes in (
        {"sender": "tool"},
        {"sender": "User"},
        {"sender": "system"},
        {"sender": "developer"},
        {"deleted": True},
        {"content": ""},
    ):
        with pytest.raises(ValueError):
            validate_citations({**message, **changes, "citations": citations})
    for invalid in (
        None,
        {**citations, "origin": "unverified"},
        {**citations, "sources": []},
        {**citations, "sources": citations["sources"] * 65},
        cited(1, source_id=source),
        cited(media),
        cited(media, source_id="bad"),
        cited(media, source_id=source, url="https:example.org"),
        cited(media, source_id=source, title="unsafe\x1b[2J"),
        *(
            cited(media, source_id=source, **field)
            for field in (
                {"mediaId": str(uuid4())},
                {"originalId": 1},
                {"snapshotMediaId": 3},
                {"pageNumber": True},
                {"citationIndex": 0},
                {"type": []},
                {"title": " "},
                {"sourceType": "x" * 513},
                {"url": "file:///etc/config"},
                {"url": "https://secret@host.example"},
                {"url": "http://bad host"},
                {"url": "http://host.example:90000"},
                {"excerpt": "界" * 40_000},
                {"excerpt": ""},
                {"permissions": {"read": True}},
            )
        ),
    ):
        with pytest.raises(ValueError):
            validate_citations({**message, "citations": invalid})


def test_native_citation_identity_is_bound_to_the_owned_source(tmp_path, monkeypatch):
    import hashlib

    from tldw_Server_API.app.api.v1.schemas.chat_session_schemas import MessageCreate
    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
    from tldw_Server_API.app.core.DB_Management import research_source_exchange as sources
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.DB_Management.research_chat_citations import capture_citations, restore_citations
    from tldw_Server_API.app.core.Sync.v2 import media_originals

    monkeypatch.setenv("FILE_STORAGE_PATH", str(tmp_path / "storage"))
    db = CharactersRAGDB(tmp_path / "chat.sqlite", "101")
    media = MediaDatabase(str(tmp_path / "media.sqlite"), client_id="101")
    try:
        device = ("home", "phone")
        db.workspace_store.upsert_workspace("local", "Survey")
        epoch = parents.selection(db, *device)["owner_epoch"]
        parents.selection(db, *device, enable_epoch=epoch)
        (workspace,) = parents.scan(db, *device, epoch, None, 10)["items"]
        uid = workspace["id"]
        sources.selection(db, *device, enable_epoch=epoch)
        media_originals.enable_owner(media, "101", *device)
        key, portable, _ = media.add_media_with_keywords(
            url="https://example.org/survey",
            title="Survey",
            media_type="document",
            content="Basalt.",
            visibility="personal",
            owner_user_id=101,
        )
        location = f"101/media/{key}/document.txt"
        path = tmp_path / "storage" / location
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"Basalt.")
        media.insert_media_file(
            key,
            "original",
            location,
            original_filename="document.txt",
            mime_type="text/plain",
            file_size=7,
            checksum=hashlib.sha256(b"Basalt.").hexdigest(),
        )
        source = str(uuid4())
        record = {"v": 1, "sources": [{"id": source, "media_id": portable}], "selection": None}
        sources.put(db, media, *device, epoch, uid, str(uuid4()), None, record)
        extra = {"workspace_rag_sources_v1": cited(key)}
        extra["workspace_rag_sources_v1"]["sources"].extend(
            cited(key, originalId=None, snapshotMediaId=key, pageNumber=9, citationIndex=2)["sources"]
        )
        message = MessageCreate(role="assistant", content="Basalt [1].", metadata_extra=extra)
        remaining = {"version": 1}
        stored = {**message.metadata_extra, **remaining}
        with db.transaction() as conn:
            wire = capture_citations(db, conn, uid, stored)
            expected = cited(portable, source_id=source)
            expected["sources"].extend(
                cited(
                    portable, source_id=source, originalId=None, snapshotMediaId=portable, pageNumber=9, citationIndex=2
                )["sources"]
            )
            assert wire == expected
            assert stored == remaining
            assert capture_citations(db, conn, uid, remaining) is None
            for workspace_id, invalid in (
                (str(uuid4()), wire),
                (uid, cited(portable, source_id=str(uuid4()))),
                (uid, cited(str(uuid4()), source_id=source)),
                (uid, {**wire, "sources": [wire["sources"][0], {**wire["sources"][1], "source_id": str(uuid4())}]}),
            ):
                with pytest.raises(ValueError):
                    restore_citations(db, conn, workspace_id, invalid, stored)
                assert stored == remaining
            restore_citations(db, conn, uid, wire, stored)
            assert stored == {**extra, **remaining}
            with pytest.raises(ValueError):
                capture_citations(db, conn, uid, {"workspace_rag_sources_v1": cited(key + 1)})
        _check_history(db, device, epoch, uid, wire, extra)
        native = db.workspace_store.list_workspace_sources("local")[0]
        db.workspace_store.update_workspace_source_selection("local", selected_ids=[])
        with db.transaction() as conn, pytest.raises(ValueError):
            restore_citations(db, conn, uid, wire, {})
        sources.scan(db, media, *device, epoch, None, 10)
        with db.transaction() as conn:
            recovered = {}
            restore_citations(db, conn, uid, wire, recovered)
            assert recovered == extra
        db.workspace_store.delete_workspace_source("local", native["id"])
        with db.transaction() as conn, pytest.raises(ValueError):
            restore_citations(db, conn, uid, wire, {})
    finally:
        db.close_all_connections()
        media.close_connection()


def _check_history(db, device, epoch, workspace, wire, extra):
    """An unresolved second source must roll back the message graph and its receipt."""
    from copy import deepcopy

    from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict
    from tldw_Server_API.app.core.DB_Management import research_chat_exchange as chat
    from tldw_Server_API.app.core.Sync_Contracts.research_chat import portable_id

    chat.selection(db, *device, enable_epoch=epoch)
    chat.selection(db, *device, enable_epoch=epoch, details=True)
    mid, cid, mutation = str(uuid4()), str(uuid4()), str(uuid4())
    stamp = "2026-12-11T01:02:03.123456+00:00"
    record = {
        "v": 2,
        "id": cid,
        "workspace_id": workspace,
        "title": "Survey",
        "created_at": stamp,
        "state": "in-progress",
        "deleted": False,
        "messages": [
            {
                "id": mid,
                "parent_message_id": None,
                "sender": "assistant",
                "content": "Basalt [1].",
                "timestamp": stamp,
                "deleted": False,
                "citations": wire,
            }
        ],
    }
    bad = deepcopy(record)
    bad["messages"][0]["citations"]["sources"][1]["source_id"] = str(uuid4())
    args = (db, *device, epoch, portable_id(cid), mutation, None)
    with pytest.raises(BookmarkConflict):
        chat.put(*args, bad, details=True)
    assert db.get_conversation_by_id(cid) is None
    assert db.get_message_by_id(mid) is None
    head = chat.put(*args, record, details=True)
    assert db.get_message_metadata(mid)["extra"] == extra
    assert chat.put(*args, record, details=True) == head
    assert not chat.scan(db, *device, epoch, None, 10)["items"]
    (current,) = chat.scan(db, *device, epoch, None, 10, details=True)["items"]
    assert current["record"] == record
    assert current["head"] == head["head"]
