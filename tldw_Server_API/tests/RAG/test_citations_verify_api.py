"""Unit tests for X06 Citation Provenance Verification endpoint (ADR-138)."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.citations_verify import (
    router as citations_router,
)
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.unit


class _StubMediaDB:
    def __init__(self, rows: dict[int, dict]):
        self._rows = rows

    def get_media_by_id(self, media_id: int, include_deleted: bool = False):
        return self._rows.get(media_id)


def test_citation_verification_reports_verified_drifted_deleted_locked_and_external(tmp_path) -> None:
    chat_db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="owner-1")
    note_id = chat_db.add_note(title="Canon Note", content="Original note body")
    assert note_id
    note_row = chat_db.get_note_by_id(note_id)
    assert note_row
    original_ver = str(note_row.get("version") or 1)

    media_db = _StubMediaDB(
        {
            10: {"id": 10, "version": "3", "content": "PDF text", "deleted": 0, "owner_user_id": "1"},
            11: {"id": 11, "version": "1", "content": "Trashed", "deleted": 1, "owner_user_id": "1"},
            12: {"id": 12, "version": "1", "content": "Private", "deleted": 0, "owner_user_id": "999"},
        }
    )

    user = User(id=1, username="tester", email="t@example.com", is_active=True, roles=["user"])
    app = FastAPI()
    app.include_router(citations_router, prefix="/api/v1")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: chat_db
    app.dependency_overrides[get_media_db_for_user] = lambda: media_db
    app.dependency_overrides[get_request_user] = lambda: user
    client = TestClient(app)

    resp = client.post(
        "/api/v1/rag/citations/verify",
        json={
            "citations": [
                {"citation_id": "c1", "source_type": "note", "source_id": note_id, "revision_id": original_ver},
                {"citation_id": "c2", "source_type": "media", "source_id": "10", "revision_id": "2"},
                {"citation_id": "c3", "source_type": "media", "source_id": "11", "revision_id": "1"},
                {"citation_id": "c4", "source_type": "media", "source_id": "12", "revision_id": "1"},
                {"citation_id": "c5", "source_type": "web", "url": "https://example.com/spec"},
            ]
        },
    )
    assert resp.status_code == 200, resp.text
    results = {r["citation_id"]: r for r in resp.json()["results"]}
    assert results["c1"]["status"] == "verified"
    assert results["c1"]["can_open"] is True
    assert results["c2"]["status"] == "drifted"
    assert results["c2"]["current_revision"] == "3"
    assert results["c3"]["status"] == "deleted"
    assert results["c3"]["can_open"] is False
    assert results["c4"]["status"] == "locked"
    assert results["c4"]["can_open"] is False
    assert results["c5"]["status"] == "external"
    assert results["c5"]["can_open"] is True


def test_citation_verification_db_errors_report_unverified_and_different_client_id_own_note_is_verified(tmp_path) -> None:
    chat_db = CharactersRAGDB(db_path=str(tmp_path / "chacha_err.db"), client_id="web-client-2")
    # Note written by a different client_id in the SAME user's DB (e.g., mobile sync) is still the user's own note!
    note_id = chat_db.add_note(title="Synced Device Note", content="Synced body")
    assert note_id
    with chat_db.transaction() as conn:
        conn.execute("UPDATE notes SET client_id = 'mobile-device-9' WHERE id = ?", (note_id,))

    class _ExplodingMediaDB:
        def get_media_by_id(self, media_id: int, include_deleted: bool = False):
            raise RuntimeError("transient media DB outage")

    user = User(id=1, username="tester", email="t@example.com", is_active=True, roles=["user"])
    app = FastAPI()
    app.include_router(citations_router, prefix="/api/v1")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: chat_db
    app.dependency_overrides[get_media_db_for_user] = lambda: _ExplodingMediaDB()
    app.dependency_overrides[get_request_user] = lambda: user
    client = TestClient(app)

    resp = client.post(
        "/api/v1/rag/citations/verify",
        json={
            "citations": [
                {"citation_id": "own-synced-note", "source_type": "note", "source_id": note_id},
                {"citation_id": "media-outage", "source_type": "media", "source_id": "42"},
            ]
        },
    )
    assert resp.status_code == 200
    results = {r["citation_id"]: r for r in resp.json()["results"]}
    assert results["own-synced-note"]["status"] == "verified"
    assert results["own-synced-note"]["can_open"] is True
    assert results["media-outage"]["status"] == "unverified"
    assert results["media-outage"]["status"] != "deleted"
    assert results["media-outage"]["can_open"] is False


def test_citation_verification_real_media_db_chunks_trash_web_schemes_and_chat_drift(tmp_path) -> None:
    import hashlib
    from tldw_Server_API.app.core.DB_Management.media_db.media_database_impl import MediaDatabase

    chat_db = CharactersRAGDB(db_path=str(tmp_path / "chacha_real.db"), client_id="owner-1")
    media_db = MediaDatabase(db_path=str(tmp_path / "media_real.db"), client_id="owner-1")

    # Seed real MediaDatabase rows: one active with chunk, one moved to trash
    active_id, _, _ = media_db.add_media_with_keywords(
        url="https://example.com/paper",
        title="Active Paper",
        media_type="document",
        content="Verified paper full body",
        keywords=["paper"],
    )
    trash_id, _, _ = media_db.add_media_with_keywords(
        url="https://example.com/old",
        title="Trashed Paper",
        media_type="document",
        content="Old trashed content",
        keywords=["old"],
    )
    assert active_id is not None and trash_id is not None
    media_db.execute_query(
        "UPDATE Media SET is_trash = 1, version = version + 1 WHERE id = ?",
        (trash_id,),
        commit=True,
    )

    chunk_uuid = "chunk-uuid-real-1"
    chunk_text = "Exact cited paragraph from paper"
    chunk_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
    media_db.execute_query(
        "INSERT INTO UnvectorizedMediaChunks "
        "(uuid, media_id, chunk_text, chunk_index, deleted, last_modified, client_id, version) "
        "VALUES (?, ?, ?, 0, 0, '2026-12-09T00:00:00Z', 'owner-1', 1)",
        (chunk_uuid, active_id, chunk_text),
        commit=True,
    )

    # Seed a chat conversation + message to verify chat content_hash drift & message chunk lookup
    conv_id = chat_db.add_conversation({"title": "Design Review", "character_id": None})
    assert conv_id
    msg_id = chat_db.add_message(
        {"conversation_id": conv_id, "sender": "assistant", "content": "Updated chat content"}
    )
    assert msg_id
    stale_hash = hashlib.sha256(b"Original chat content").hexdigest()
    fresh_hash = hashlib.sha256(b"Updated chat content").hexdigest()

    user = User(id=1, username="tester", email="t@example.com", is_active=True, roles=["user"])
    app = FastAPI()
    app.include_router(citations_router, prefix="/api/v1")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: chat_db
    app.dependency_overrides[get_media_db_for_user] = lambda: media_db
    app.dependency_overrides[get_request_user] = lambda: user
    client = TestClient(app)

    resp = client.post(
        "/api/v1/rag/citations/verify",
        json={
            "citations": [
                {
                    "citation_id": "m-chunk-ok",
                    "source_type": "media",
                    "source_id": str(active_id),
                    "chunk_id": chunk_uuid,
                    "content_hash": chunk_hash,
                },
                {
                    "citation_id": "m-chunk-missing",
                    "source_type": "media",
                    "source_id": str(active_id),
                    "chunk_id": "nonexistent-chunk-999",
                },
                {
                    "citation_id": "m-trashed",
                    "source_type": "media",
                    "source_id": str(trash_id),
                },
                {
                    "citation_id": "web-xss",
                    "source_type": "web",
                    "url": "javascript:alert(1)",
                },
                {
                    "citation_id": "web-data",
                    "source_type": "web",
                    "url": "data:text/html,<script>alert(1)</script>",
                },
                {
                    "citation_id": "chat-drifted",
                    "source_type": "chat",
                    "source_id": conv_id,
                    "chunk_id": msg_id,
                    "content_hash": stale_hash,
                },
                {
                    "citation_id": "chat-verified",
                    "source_type": "chat",
                    "source_id": conv_id,
                    "chunk_id": msg_id,
                    "content_hash": fresh_hash,
                },
            ]
        },
    )
    assert resp.status_code == 200, resp.text
    res = {r["citation_id"]: r for r in resp.json()["results"]}
    assert res["m-chunk-ok"]["status"] == "verified"
    assert res["m-chunk-ok"]["chunk_verified"] is True
    assert res["m-chunk-missing"]["status"] == "deleted"
    assert res["m-chunk-missing"]["chunk_verified"] is False
    assert res["m-chunk-missing"]["can_open"] is False
    assert res["m-trashed"]["status"] == "deleted"
    assert res["m-trashed"]["can_open"] is False
    assert res["web-xss"]["status"] == "external"
    assert res["web-xss"]["can_open"] is False
    assert res["web-data"]["status"] == "external"
    assert res["web-data"]["can_open"] is False
    assert res["chat-drifted"]["status"] == "drifted"
    assert res["chat-drifted"]["chunk_verified"] is True
    assert res["chat-verified"]["status"] == "verified"
    assert res["chat-verified"]["chunk_verified"] is True
