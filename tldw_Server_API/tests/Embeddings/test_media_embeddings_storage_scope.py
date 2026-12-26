from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime
from tldw_Server_API.app.api.v1.endpoints import embeddings_v5_production_enhanced
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db import api as media_api
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError, InputError
from tldw_Server_API.app.core.DB_Management.media_db.legacy_state import mark_media_as_processed
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Embeddings import media_embeddings


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def snapshot_source(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[tuple[MediaDatabase, int]]:
    """Use the same non-admin owner on both real Media backends."""
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    with scoped_context(user_id=401):
        db = MediaDatabase(str(tmp_path / "vectors.sqlite"), client_id="401", backend=backend)
        try:
            media_id, _, _ = db.add_media_with_keywords(
                title="Vector source",
                media_type="document",
                content="first last",
                owner_user_id=401,
                chunks=[],
            )
            yield db, media_id
        finally:
            db.close_connection()


def test_vector_snapshot_full_order_and_revision(snapshot_source: tuple[MediaDatabase, int]) -> None:
    db, media_id = snapshot_source
    db.process_unvectorized_chunks(
        media_id,
        [
            {"chunk_text": "last", "chunk_index": 1},
            {"chunk_text": "first", "chunk_index": 0, "start_char": 0, "end_char": 5, "is_processed": True},
        ],
    )
    snapshot = media_api.read_vector_snapshot(db, media_id)
    parent = db.get_media_by_id(media_id)
    rows = db.execute_query(
        "SELECT id FROM UnvectorizedMediaChunks WHERE media_id = ? ORDER BY chunk_index", (media_id,)
    ).fetchall()
    assert isinstance(snapshot, media_api.VectorSnapshot)  # nosec B101
    assert (snapshot.media_id, snapshot.media_uuid, snapshot.revision) == (media_id, parent["uuid"], parent["version"])  # nosec B101
    assert snapshot.chunks == (  # nosec B101
        media_api.VectorChunk(rows[0]["id"], "first", 0, 5),
        media_api.VectorChunk(rows[1]["id"], "last", None, None),
    )
    assert snapshot == media_api.read_vector_snapshot(db, media_id)  # nosec B101
    with pytest.raises(FrozenInstanceError):
        snapshot.chunks[0].text = "changed"  # type: ignore[misc]  # Verify runtime immutability.
    with pytest.raises(FrozenInstanceError):
        snapshot.chunks = ()  # type: ignore[misc]  # Verify runtime immutability.

    db.execute_query(
        "UPDATE UnvectorizedMediaChunks SET start_char = 1, version = version + 1 WHERE id = ?",
        (rows[0]["id"],),
        commit=True,
    )
    moved = media_api.read_vector_snapshot(db, media_id)
    assert moved.input_revision != snapshot.input_revision  # nosec B101
    db.execute_query(
        "UPDATE UnvectorizedMediaChunks SET chunk_text = ?, version = version + 1 WHERE id = ?",
        ("other", rows[0]["id"]),
        commit=True,
    )
    edited = media_api.read_vector_snapshot(db, media_id)
    assert edited.input_revision != moved.input_revision  # nosec B101
    db.execute_query(
        "UPDATE Media SET title = ?, version = version + 1 WHERE id = ?",
        ("Renamed", media_id),
        commit=True,
    )
    renamed = media_api.read_vector_snapshot(db, media_id)
    assert renamed.revision > edited.revision  # nosec B101
    assert renamed == edited  # nosec B101
    db.execute_query(
        "UPDATE Media SET content = ?, content_hash = ?, chunking_status = 'pending', version = version + 1 WHERE id = ?",
        ("other last", "other", media_id),
        commit=True,
    )
    with pytest.raises(InputError, match="current chunks"):
        media_api.read_vector_snapshot(db, media_id)
    db.execute_query(
        "UPDATE Media SET chunking_status = 'completed', version = version + 1 WHERE id = ?", (media_id,), commit=True
    )
    revised = media_api.read_vector_snapshot(db, media_id)
    assert revised.revision > edited.revision  # nosec B101
    assert revised.input_revision != edited.input_revision  # nosec B101
    assert db.mark_as_trash(media_id)  # nosec B101
    with pytest.raises(InputError):
        media_api.read_vector_snapshot(db, media_id)
    assert db.restore_from_trash(media_id)  # nosec B101
    restored = media_api.read_vector_snapshot(db, media_id)
    assert restored.chunks == edited.chunks  # nosec B101
    assert restored.revision > revised.revision  # nosec B101
    assert restored.input_revision == revised.input_revision  # nosec B101
    assert db.soft_delete_media(media_id)  # nosec B101
    with pytest.raises(InputError):
        media_api.read_vector_snapshot(db, media_id)


def _overwrite_media(db: MediaDatabase, media_id: int) -> None:
    """Store the same item again with other chunks, as a new ingestion does."""
    url = db.get_media_by_id(media_id)["url"]
    again, _, _ = db.add_media_with_keywords(
        url=url, title="Vector source", media_type="document", content="other text", owner_user_id=401,
        overwrite=True, chunks=[{"text": "other", "chunk_type": "text"}, {"text": "text", "chunk_type": "text"}],
    )
    assert again == media_id  # nosec B101


def _reprocess(db: MediaDatabase, media_id: int) -> None:
    parent = db.get_media_by_id(media_id)
    db.update_media_reprocess_state(
        media_id,
        chunking_status="completed",
        reset_vector_processing=True,
        source_revision=(parent["uuid"], parent["version"]),
        replacement_chunks=[{"chunk_text": "other", "chunk_index": 0}, {"chunk_text": "last", "chunk_index": 1}],
    )


_OTHER_CHUNKS = [{"chunk_text": "other", "chunk_index": 0}, {"chunk_text": "last", "chunk_index": 1}]
_CHUNK_WRITERS = {
    "added": lambda db, mid: db.process_unvectorized_chunks(mid, [{"chunk_text": "third", "chunk_index": 2}]),
    "cleared": lambda db, mid: db.clear_unvectorized_chunks(mid),
    "replaced": lambda db, mid: db.replace_unvectorized_chunk_snapshot(mid, _OTHER_CHUNKS),
    "ingested_again": _overwrite_media,
    "reprocessed": _reprocess,
    "content_edited": lambda db, mid: db.apply_media_item_update(media_id=mid, fields={"content": "revised"}),
    "trashed": lambda db, mid: db.mark_as_trash(mid),
    "deleted": lambda db, mid: db.soft_delete_media(mid),
    # What synchronization applies: another device's row, with its next version.
    "updated_in_place": lambda db, mid: db.execute_query(
        "UPDATE UnvectorizedMediaChunks SET chunk_text = ?, version = version + 1 WHERE media_id = ? AND chunk_index = 0",
        ("other", mid),
        commit=True,
    ),
}


@pytest.mark.parametrize("writer", _CHUNK_WRITERS)
def test_every_chunk_writer_moves_the_vector_marker(
    snapshot_source: tuple[MediaDatabase, int], monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    """Search trusts an unmoved marker instead of hashing the text again, so none may miss a change."""
    db, media_id = snapshot_source
    # The coarsest possible clock: the marker must not depend on two writes having different times.
    now = db._get_current_utc_timestamp_str()
    monkeypatch.setattr(db, "_get_current_utc_timestamp_str", lambda: now)
    db.process_unvectorized_chunks(
        media_id, [{"chunk_text": "first", "chunk_index": 0}, {"chunk_text": "last", "chunk_index": 1}]
    )
    markers = media_api.read_vector_markers(db, [media_id])
    text = media_api.read_vector_snapshot(db, media_id).input_revision
    assert len(markers) == 1 and markers == media_api.read_vector_markers(db, [media_id])  # nosec B101

    _CHUNK_WRITERS[writer](db, media_id)

    try:
        changed = media_api.read_vector_snapshot(db, media_id).input_revision != text
    except InputError:
        changed = True
    assert changed  # nosec B101
    assert media_api.read_vector_markers(db, [media_id]) != markers  # nosec B101


def test_vector_markers_are_owner_scoped_and_read_once(
    snapshot_source: tuple[MediaDatabase, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    db, media_id = snapshot_source
    db.process_unvectorized_chunks(media_id, [{"chunk_text": "first", "chunk_index": 0}])
    second, _, _ = db.add_media_with_keywords(
        title="Second", media_type="document", content="second", owner_user_id=401, chunks=[{"text": "second"}]
    )
    reads = []
    fetch = db._fetchall_with_connection
    monkeypatch.setattr(db, "_fetchall_with_connection", lambda *args: reads.append(args[1]) or fetch(*args))
    markers = media_api.read_vector_markers(db, [second, media_id])
    assert [marker[0] for marker in markers] == sorted([media_id, second])  # nosec B101
    assert len(reads) == 1 and "chunk_text" not in reads[0]  # nosec B101
    with pytest.raises(InputError):
        media_api.read_vector_markers(db, [True])
    with scoped_context(user_id=402), pytest.raises(InputError):
        media_api.read_vector_markers(db, [media_id])


def test_vector_snapshot_owner_and_active_only(snapshot_source: tuple[MediaDatabase, int]) -> None:
    db, media_id = snapshot_source
    db.process_unvectorized_chunks(media_id, [{"chunk_text": "first", "chunk_index": 0}])
    db.execute_query(
        "UPDATE Media SET owner_user_id = NULL, version = version + 1 WHERE id = ?", (media_id,), commit=True
    )
    assert media_api.read_vector_snapshot(db, media_id).media_id == media_id  # nosec B101
    with scoped_context(user_id=402, is_admin=True), pytest.raises(InputError):
        media_api.read_vector_snapshot(db, media_id)
    with scoped_context(user_id=401, is_admin=True):
        db.execute_query(
            "UPDATE Media SET owner_user_id = 402, version = version + 1 WHERE id = ?", (media_id,), commit=True
        )
        with pytest.raises(InputError):
            media_api.read_vector_snapshot(db, media_id)


def test_vector_snapshot_concurrent_edit(
    snapshot_source: tuple[MediaDatabase, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A committed edit between pages must never produce a mixed snapshot."""
    db, media_id = snapshot_source
    db.process_unvectorized_chunks(media_id, [{"chunk_text": "old", "chunk_index": i} for i in range(129)])
    before = media_api.read_vector_snapshot(db, media_id)
    fetch = db._fetchall_with_connection
    page_sizes = []

    def interleave(conn, query, params=None):
        page = fetch(conn, query, params)
        if "UnvectorizedMediaChunks" in query:
            page_sizes.append(len(page))
            if len(page_sizes) == 1:
                with db.backend.transaction() as writer:
                    db._execute_with_connection(
                        writer,
                        "UPDATE UnvectorizedMediaChunks SET chunk_text = ?, version = version + 1 WHERE media_id = ?",
                        ("new", media_id),
                    )
        return page

    with monkeypatch.context() as patch:
        patch.setattr(db, "_fetchall_with_connection", interleave)
        assert media_api.read_vector_snapshot(db, media_id) == before  # nosec B101
    assert max(page_sizes) <= 128  # nosec B101
    assert {chunk.text for chunk in media_api.read_vector_snapshot(db, media_id).chunks} == {"new"}  # nosec B101


@pytest.mark.parametrize("boundary", ["count", "chunk", "total"])
def test_vector_snapshot_utf8_limits(snapshot_source: tuple[MediaDatabase, int], boundary: str) -> None:
    db, media_id = snapshot_source
    count = {"count": 1024, "chunk": 1, "total": 128}[boundary]
    text = "x" if boundary == "count" else "\u00e9" * 16384
    db.process_unvectorized_chunks(media_id, [{"chunk_text": text, "chunk_index": i} for i in range(count)])
    assert len(media_api.read_vector_snapshot(db, media_id).chunks) == count  # nosec B101
    if boundary == "chunk":
        db.execute_query(
            "UPDATE UnvectorizedMediaChunks SET chunk_text = ?, version = version + 1 WHERE media_id = ?",
            (text + "x", media_id),
            commit=True,
        )
    else:
        db.process_unvectorized_chunks(media_id, [{"chunk_text": "x", "chunk_index": count}])
    with pytest.raises(InputError, match="limit"):
        media_api.read_vector_snapshot(db, media_id)


def test_vector_snapshot_requires_nonempty_input(snapshot_source: tuple[MediaDatabase, int]) -> None:
    db, media_id = snapshot_source
    with pytest.raises(InputError):
        media_api.read_vector_snapshot(db, media_id)
    db.process_unvectorized_chunks(media_id, [{"chunk_text": "   ", "chunk_index": 0}])
    with pytest.raises(InputError):
        media_api.read_vector_snapshot(db, media_id)


def test_user_embedding_config_prefers_resolved_test_db_base(monkeypatch, tmp_path):
    monkeypatch.setattr(
        media_embeddings,
        "settings",
        {"EMBEDDING_CONFIG": {}, "USER_DB_BASE_DIR": "Databases/user_databases"},
    )
    monkeypatch.setattr(
        DatabasePaths,
        "get_user_db_base_dir",
        staticmethod(lambda: tmp_path / "isolated-user-dbs"),
    )

    config = media_embeddings._user_embedding_config()

    assert config["USER_DB_BASE_DIR"] == str(tmp_path / "isolated-user-dbs")


def test_endpoint_chroma_manager_uses_canonical_resolved_base(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    resolved_base = tmp_path / "canonical-user-dbs"
    created: dict[str, object] = {}

    class FakeChromaDBManager:
        def __init__(
            self,
            *,
            user_id: str,
            user_embedding_config: dict[str, object],
        ) -> None:
            created["user_id"] = user_id
            created["user_embedding_config"] = user_embedding_config

    monkeypatch.setattr(
        "tldw_Server_API.app.core.config.settings",
        {
            "EMBEDDING_CONFIG": {"provider": "test"},
            "USER_DB_BASE_DIR": "Databases/user_databases",
            "SINGLE_USER_FIXED_ID": "1",
        },
    )
    monkeypatch.setattr(
        DatabasePaths,
        "get_user_db_base_dir",
        staticmethod(lambda: resolved_base),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Embeddings.ChromaDB_Library.ChromaDBManager",
        FakeChromaDBManager,
    )

    user = type("User", (), {"id": 7})()
    embeddings_v5_production_enhanced._chroma_manager_for_user(user)

    assert created["user_id"] == "7"
    config = created["user_embedding_config"]
    assert isinstance(config, dict)
    assert config["USER_DB_BASE_DIR"] == str(resolved_base)


def test_endpoint_chroma_manager_fails_closed_when_base_resolution_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager_constructed = False

    class FakeChromaDBManager:
        def __init__(self, **_kwargs: object) -> None:
            nonlocal manager_constructed
            manager_constructed = True

    def _fail_resolution() -> Path:
        raise OSError("synthetic canonical path failure")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.config.settings",
        {
            "EMBEDDING_CONFIG": {},
            "USER_DB_BASE_DIR": "Databases/stale-user-databases",
            "SINGLE_USER_FIXED_ID": "1",
        },
    )
    monkeypatch.setattr(
        DatabasePaths,
        "get_user_db_base_dir",
        staticmethod(_fail_resolution),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Embeddings.ChromaDB_Library.ChromaDBManager",
        FakeChromaDBManager,
    )

    user = type("User", (), {"id": 7})()
    with pytest.raises(OSError, match="synthetic canonical path failure"):
        embeddings_v5_production_enhanced._chroma_manager_for_user(user)

    assert manager_constructed is False


@pytest.mark.asyncio
async def test_generate_embeddings_for_media_uses_user_scoped_chroma_manager(monkeypatch, tmp_path):
    async def fake_create_embeddings_batch_async(*, texts, provider, model_id, metadata):
        assert texts == ["hello world"]
        assert provider == "test-provider"
        assert model_id == "test-model"
        assert metadata.get("user_id") == "tenant-7"
        return [[0.1, 0.2, 0.3]]

    created: dict[str, object] = {}
    stored: dict[str, object] = {}

    class FakeChromaDBManager:
        def __init__(self, *, user_id, user_embedding_config):
            created["user_id"] = user_id
            created["user_embedding_config"] = user_embedding_config

        def close(self):
            pass

        def publish_media_vectors(self, media_id, generation, *, texts, embeddings, metadatas, model):
            stored["media_id"] = media_id
            stored["texts"] = texts
            stored["embeddings"] = embeddings
            stored["metadatas"] = metadatas
            stored["embedding_model_id_for_dim_check"] = model

    monkeypatch.setattr(
        emb_runtime,
        "create_embeddings_batch_async",
        fake_create_embeddings_batch_async,
    )
    monkeypatch.setattr(
        media_embeddings,
        "chunk_media_content",
        lambda *_args, **_kwargs: [{"text": "hello world", "index": 0, "start": 0, "end": 11}],
    )
    monkeypatch.setattr(
        media_embeddings,
        "_user_embedding_config",
        lambda: {"USER_DB_BASE_DIR": str(tmp_path)},
    )
    monkeypatch.setattr(media_embeddings, "ChromaDBManager", FakeChromaDBManager)

    media_content = {
        "media_item": {"title": "Doc", "author": "Author", "metadata": {}},
        "content": {"content": "hello world"},
    }
    result = await media_embeddings.generate_embeddings_for_media(
        media_id=42,
        media_content=media_content,
        embedding_model="test-model",
        embedding_provider="test-provider",
        chunk_size=1000,
        chunk_overlap=200,
        user_id="tenant-7",
    )

    assert result["status"] == "success"
    assert result["embedding_count"] == 1
    assert created["user_id"] == "tenant-7"
    assert stored["media_id"] == 42  # nosec B101
    assert stored["metadatas"][0]["chunk_type"] == "text"
    assert stored["embedding_model_id_for_dim_check"] == "test-model"


def _split(text: str, placed: bool) -> list[dict]:
    """One chunk per line, with or without the offsets that most chunkers store."""
    chunks, start = [], 0
    for line in text.splitlines(keepends=True):
        offsets = {"start_char": start, "end_char": start + len(line)} if placed else {}
        chunks.append({"chunk_text": line, "chunk_index": len(chunks), **offsets})
        start += len(line)
    return chunks


def _rechunk(db: MediaDatabase, media_id: int, chunks: list[dict]) -> None:
    """Replace the stored chunks as the reprocess endpoint does."""
    row = db.get_media_by_id(media_id)
    db.update_media_reprocess_state(
        media_id, chunking_status="completed", reset_vector_processing=True,
        source_revision=(row["uuid"], row["version"]), replacement_chunks=chunks,
    )


def _embed(db: MediaDatabase, media_id: int, outcome: str) -> None:
    """Record the end of an ordinary embedding run, which never splits the text again."""
    if outcome == "failed":
        db.mark_embeddings_error(media_id, "provider unavailable")
    else:
        mark_media_as_processed(db, media_id)


def _copy(db: MediaDatabase, media_id: int, operation: str) -> int:
    """Copy one source the way a workspace clone does."""
    snapshot = db.read_media_clone_snapshots([media_id])[media_id]
    proof = {
        "operation_id": operation, "source_identity": f"source-{operation}",
        "expected_content_hash": media_api.hash_media_clone_snapshot(snapshot),
    }
    copied = db.insert_operation_owned_clone_media(snapshot=snapshot, **proof)
    assert db.confirm_operation_owned_clone_media(**proof) == 1  # nosec B101
    return copied.media_id


def _texts(db: MediaDatabase, media_id: int) -> list[str]:
    return [chunk.text for chunk in media_api.read_vector_snapshot(db, media_id).chunks]


def _assert_outdated(db: MediaDatabase, media_id: int) -> None:
    with pytest.raises(InputError, match="current chunks"):
        media_api.read_vector_snapshot(db, media_id)


OLD = "First line.\nSecond line.\n"


@pytest.mark.parametrize("placed", [True, False], ids=["offsets", "no_offsets"])
@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
@pytest.mark.parametrize("route", ["edit", "append", "shorten", "overwrite", "sync", "rollback"])
def test_text_changed_after_splitting_needs_new_chunks(
    snapshot_source: tuple[MediaDatabase, int], route: str, outcome: str, placed: bool,
) -> None:
    """Only replaced chunks make changed text indexable again, for the source and for its copies."""
    db, media_id = snapshot_source
    new = {"append": OLD + "Third line.\n", "shorten": "First line.\n"}.get(route, "Other line.\nSecond line.\n")
    db.apply_media_item_update(media_id=media_id, fields={"content": new if route == "rollback" else OLD})
    if route == "rollback":
        db.apply_media_item_update(media_id=media_id, fields={"content": OLD})
    _rechunk(db, media_id, _split(OLD, placed))
    assert _texts(db, media_id) == OLD.splitlines(keepends=True)  # nosec B101
    if route == "sync":
        db.apply_synced_document_content_update(media_id=media_id, content=new)
    elif route == "rollback":
        assert db.rollback_to_version(media_id, 2)["success"]  # nosec B101
    elif route == "overwrite":
        row = db.get_media_by_id(media_id)
        db.add_media_with_keywords(
            url=row["url"], title=row["title"], media_type="document", content=new, owner_user_id=401, overwrite=True,
        )
    else:
        db.apply_media_item_update(media_id=media_id, fields={"content": new})
    assert db.get_media_by_id(media_id)["content"] == new  # nosec B101

    _embed(db, media_id, outcome)
    _assert_outdated(db, media_id)
    copy = _copy(db, media_id, "outdated")
    _embed(db, copy, outcome)
    _assert_outdated(db, copy)
    again = _copy(db, copy, "outdated-again")
    _embed(db, again, outcome)
    _assert_outdated(db, again)

    for item in (media_id, copy):
        _rechunk(db, item, _split(new, placed))
        assert _texts(db, item) == new.splitlines(keepends=True)  # nosec B101
    assert _texts(db, _copy(db, media_id, "current")) == new.splitlines(keepends=True)  # nosec B101


@pytest.mark.parametrize("chunks", ["offsets", "no_offsets", "rewritten", "partial"])
@pytest.mark.parametrize("history", ["embedded", "embedding_failed", "analysis_saved", "draft_saved", "draft_then_split"])
def test_unedited_text_stays_indexable(
    snapshot_source: tuple[MediaDatabase, int], history: str, chunks: str,
) -> None:
    """A saved version is no edit, and some chunkers rewrite the text or store no offsets."""
    db, media_id = snapshot_source
    db.apply_media_item_update(media_id=media_id, fields={"content": OLD})
    stored = _split(OLD, chunks != "no_offsets")
    if chunks == "rewritten":
        stored = [{**chunk, "chunk_text": f"Summary {index}"} for index, chunk in enumerate(stored)]
    elif chunks == "partial":
        stored = [*stored[:1], {"chunk_text": "Image caption: a chart", "chunk_index": 1}]
    _rechunk(db, media_id, stored)
    expected = [chunk["chunk_text"] for chunk in stored]
    if history == "analysis_saved":
        db.create_document_version(media_id=media_id, content=OLD, analysis_content="Notes")
    elif history.startswith("draft"):
        # The version API stores a text without making it the source's text.
        db.create_document_version(media_id=media_id, content="A draft.\n")
        if history == "draft_then_split":
            _rechunk(db, media_id, stored)
        else:
            db.create_document_version(media_id=media_id, content=OLD, analysis_content="Notes")
    _embed(db, media_id, "failed" if history == "embedding_failed" else "succeeded")
    assert _texts(db, media_id) == expected  # nosec B101
    copy = _copy(db, media_id, "unedited")
    _embed(db, copy, "succeeded")
    assert _texts(db, copy) == expected  # nosec B101


def test_draft_made_current_after_splitting_needs_new_chunks(snapshot_source: tuple[MediaDatabase, int]) -> None:
    """Splitting the text after a draft was saved does not make the chunks hold the draft."""
    db, media_id = snapshot_source
    db.apply_media_item_update(media_id=media_id, fields={"content": OLD})
    draft = db.create_document_version(media_id=media_id, content="Other line.\nSecond line.\n")
    # The latest version cannot be restored.
    db.create_document_version(media_id=media_id, content="Another draft.\n")
    _rechunk(db, media_id, _split(OLD, True))
    assert db.rollback_to_version(media_id, draft["version_number"])["success"]  # nosec B101
    _embed(db, media_id, "succeeded")
    _assert_outdated(db, media_id)


@pytest.mark.parametrize("method", ["sentences", "json", "xml"])
def test_real_chunkers_are_not_mistaken_for_old_text(
    snapshot_source: tuple[MediaDatabase, int], method: str,
) -> None:
    """XML chunks rewrite their range, JSON chunks end before the text does."""
    from tldw_Server_API.app.api.v1.endpoints.media.reprocess import _normalize_chunks
    from tldw_Server_API.app.core.Chunking import improved_chunking_process

    db, media_id = snapshot_source
    text = {
        "sentences": "One  sentence.\r\n\r\nAnother caf\u00e9 one. \U0001f600 Last?\n",
        "json": '{"items": [{"id": 1, "text": "one"}, {"id": 2, "text": "two"}]}',
        "xml": "<doc><item><t>one</t><b>x &amp; y</b></item><item><t>two</t></item></doc>",
    }[method]
    db.apply_media_item_update(media_id=media_id, fields={"content": text})
    chunks = _normalize_chunks(improved_chunking_process(text, {"method": method, "max_size": 5, "overlap": 0}))
    _rechunk(db, media_id, chunks)
    db.create_document_version(media_id=media_id, content=text, analysis_content="Notes")
    _embed(db, media_id, "succeeded")
    assert _texts(db, media_id) == [chunk["chunk_text"] for chunk in chunks]  # nosec B101
    db.apply_media_item_update(media_id=media_id, fields={"content": text.replace("o", "0")})
    _embed(db, media_id, "succeeded")
    _assert_outdated(db, media_id)


@pytest.mark.parametrize("entry", ["ingest", "reprocess"])
@pytest.mark.parametrize(
    "special",
    ["Dana \u2068Levi\u2069", "\u202b\u05e9\u05dc\u05d5\u05dd\u202c", "10 k\u2126", "inter\x02national", "a\x85b", "a\x00b"],
    ids=["bidi_isolate", "bidi_embedding", "ohm", "control", "next_line", "nul"],
)
def test_characters_the_chunker_replaces_are_no_edit(
    snapshot_source: tuple[MediaDatabase, int], monkeypatch: pytest.MonkeyPatch, special: str, entry: str,
) -> None:
    """The chunker swaps some characters one for one. Only a real edit makes such chunks outdated."""
    from tldw_Server_API.app.api.v1.endpoints.media.reprocess import _normalize_chunks
    from tldw_Server_API.app.core.Chunking import chunker, improved_chunking_process

    db, _ = snapshot_source
    text = f"The first sentence has {special} in it. A second one follows.\n\nA last paragraph.\n"
    if "\x00" in text and db.backend_type.name == "POSTGRESQL":
        # PostgreSQL cannot store this character, so no source there can contain it.
        with pytest.raises(DatabaseError):
            db.add_media_with_keywords(title="NUL", media_type="document", content=text, owner_user_id=401)
        return

    def split(content: str) -> list[dict]:
        with monkeypatch.context() as production:
            # In a test run the chunker keeps control characters. Production replaces them.
            production.delenv("PYTEST_CURRENT_TEST")
            production.setattr(chunker, "is_test_mode", lambda: False)
            if entry == "ingest":
                return chunker.Chunker().chunk_text_hierarchical_flat(content, method="sentences", max_size=1, overlap=0)
            return improved_chunking_process(content, {"method": "sentences", "max_size": 1, "overlap": 0})

    chunks = _normalize_chunks(split(text))
    assert special not in "".join(chunk["chunk_text"] for chunk in chunks)  # nosec B101
    ingested = [
        {"text": chunk["chunk_text"], "start_char": chunk["start_char"], "end_char": chunk["end_char"]} for chunk in chunks
    ]
    media_id, _, _ = db.add_media_with_keywords(
        title="Special", media_type="document", content=text, owner_user_id=401,
        chunks=ingested if entry == "ingest" else [],
    )
    if entry == "reprocess":
        _rechunk(db, media_id, chunks)
    expected = [chunk["chunk_text"] for chunk in chunks]
    _embed(db, media_id, "succeeded")
    assert _texts(db, media_id) == expected  # nosec B101
    copy = _copy(db, media_id, "special")
    _embed(db, copy, "succeeded")
    assert _texts(db, copy) == expected  # nosec B101

    edited = text.replace("second", "other")
    db.apply_media_item_update(media_id=media_id, fields={"content": edited})
    _embed(db, media_id, "succeeded")
    _assert_outdated(db, media_id)
    _assert_outdated(db, _copy(db, media_id, "special-edited"))
    _rechunk(db, media_id, _normalize_chunks(split(edited)))
    assert "other" in "".join(_texts(db, media_id))  # nosec B101
