"""A note version that moves without its text keeps its semantic vectors (W5-4, W5-5).

Tag and folder relinks (``bump_note_version``) and metadata-only ``update_note`` calls
advance the note version but leave the title and body alone. The semantic record is
bound to that version, so before this fix a relink re-embedded the note, and a
metadata-only update left the record behind: the note fell out of semantic results
(the projection requires ``notes.version`` to equal the record's version) until its
text next changed. Both now re-bind the indexed manifest to the new version and keep
its vectors. A real text change still re-embeds.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.note_semantic_models import (
    SemanticChunkRecord,
    SemanticDimensionState,
    SemanticNoteState,
    SemanticSnapshotSeed,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import BackendConnectionWrapper, CharactersRAGDB
from tldw_Server_API.app.core.Notes_Graph.semantic_content import (
    build_semantic_chunks,
    reconstruct_semantic_chunk,
    semantic_content_fingerprint,
)

pytestmark = pytest.mark.integration

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
OWNER_ID = "semantic-advance-owner"
DATASET_ID = "semantic-advance-dataset"
NOTE_ID = "33333333-3333-4333-8333-333333333333"
GENERATION_FENCE = "advance-job-fence"
TITLE = "Title"
BODY = "A body long enough to be worth keeping its vectors."


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request, tmp_path):
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    database = CharactersRAGDB(tmp_path / "semantic-advance.db", client_id=OWNER_ID, backend=backend)
    try:
        yield database
    finally:
        database.close_all_connections()
        if backend:
            backend.get_pool().close_all()


def _index_note(db: CharactersRAGDB) -> tuple[str, tuple[str, ...]]:
    """Publish NOTE_ID at version 1 into an active generation; return it and its vector ids."""
    store = db.note_semantic_store
    db.note_store.add_note(TITLE, BODY, note_id=NOTE_ID)
    config = store.create_configuration(
        dataset_id=DATASET_ID,
        capability_revision="capability-v1",
        disclosure_hash="disclosure-v1",
        provider="openai",
        model="embedding-model-v1",
        endpoint_origin_revision="origin-v1",
        endpoint_origin_display="https://api.example.test",
        data_boundary="provider",
        vector_backend="chromadb",
        storage_boundary="server_local",
        storage_label="local semantic vectors",
        normalization_version="notes-semantic-normalization-v1",
        chunker_version="notes-semantic-chunker-v1",
        now=NOW,
    )
    enabled = store.enable_configuration(
        dataset_id=DATASET_ID,
        expected_configuration_revision=config.configuration_revision,
        capability_revision="capability-v1",
        now=NOW,
    )
    assert enabled is not None
    generation = store.create_generation(
        dataset_id=DATASET_ID,
        configuration_revision=enabled.configuration_revision,
        compatibility_hash=None,
        dimension_state=SemanticDimensionState.PENDING,
        dimensions=None,
        root_job_id=GENERATION_FENCE,
        now=NOW,
    )
    resolved = store.resolve_generation_dimensions(
        dataset_id=DATASET_ID,
        generation_id=generation.id,
        expected_configuration_revision=enabled.configuration_revision,
        dimensions=2,
        compatibility_hash="compatibility-v1",
        now=NOW,
    )
    assert resolved is not None
    chunks = build_semantic_chunks(
        generation_id=generation.id,
        note_id=NOTE_ID,
        title=TITLE,
        content=BODY,
        content_version=1,
    )
    assert store.seed_generation_snapshot(
        dataset_id=DATASET_ID,
        generation_id=generation.id,
        expected_configuration_revision=resolved.configuration_revision,
        generation_fencing_token=GENERATION_FENCE,
        seeds=(
            SemanticSnapshotSeed(
                note_id=NOTE_ID,
                content_version=1,
                content_fingerprint=chunks[0].content_fingerprint,
                state="pending",
                planned_chunk_count=len(chunks),
                error_code=None,
            ),
        ),
        now=NOW,
    )
    claim = store.claim_work_batch(
        dataset_id=DATASET_ID,
        generation_id=generation.id,
        kind="index_note",
        limit=1,
        now=NOW,
    )[0]
    assert store.publish_indexed_manifest(
        owner_user_id=OWNER_ID,
        dataset_id=DATASET_ID,
        generation_id=generation.id,
        generation_fencing_token=GENERATION_FENCE,
        expected_configuration_revision=resolved.configuration_revision,
        work_id=claim.id,
        claim_token=claim.claim_token or "",
        work_fencing_token=claim.fencing_token,
        claimed_dirty_generation=claim.dirty_generation or 0,
        content_version=1,
        content_fingerprint=chunks[0].content_fingerprint,
        chunks=tuple(
            SemanticChunkRecord(
                chunk_id=chunk.vector_id,
                generation_id=chunk.generation_id,
                note_id=chunk.note_id,
                content_version=chunk.content_version,
                ordinal=chunk.ordinal,
                field=chunk.field,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
                chunk_fingerprint=chunk.chunk_fingerprint,
                normalization_version=chunk.normalization_version,
                chunker_version=chunk.chunker_version,
            )
            for chunk in chunks
        ),
        now=NOW,
    )
    assert store.activate_generation(
        dataset_id=DATASET_ID,
        generation_id=generation.id,
        expected_configuration_revision=resolved.configuration_revision,
        publication_receipt="advance-receipt",
        now=NOW,
    )
    return generation.id, tuple(chunk.vector_id for chunk in chunks)


def _visible_chunks(db: CharactersRAGDB, generation_id: str, vector_ids: tuple[str, ...]):
    """The chunks the semantic projector would admit for NOTE_ID right now."""
    loaded = db.note_semantic_store.load_projection_chunks(
        dataset_id=DATASET_ID,
        generation_id=generation_id,
        vector_ids=vector_ids,
    )
    return tuple(
        chunk
        for chunk in loaded
        if reconstruct_semantic_chunk(
            chunk,
            title=chunk.title,
            content=chunk.content,
            content_version=chunk.content_version,
        )
        is not None
    )


def _assert_advanced_without_reembedding(
    db: CharactersRAGDB,
    generation_id: str,
    vector_ids: tuple[str, ...],
    *,
    version: int,
    dirty_generation: int,
    semantic_index_revision: int,
) -> None:
    record = db.note_semantic_store.get_note_state(DATASET_ID, generation_id, NOTE_ID)
    assert record is not None
    assert (record.state, record.content_version, record.content_fingerprint) == (
        SemanticNoteState.INDEXED,
        version,
        semantic_content_fingerprint(TITLE, BODY, version),
    )
    # No new index work: the vectors embed the same text, so nothing is re-embedded.
    assert record.dirty_generation == dirty_generation
    assert db.note_semantic_store.has_pending_index_work(DATASET_ID, generation_id) is False
    visible = _visible_chunks(db, generation_id, vector_ids)
    assert tuple(chunk.vector_id for chunk in visible) == vector_ids
    assert {chunk.content_version for chunk in visible} == {version}
    integrity = db.note_semantic_store.get_generation_integrity(DATASET_ID, generation_id)
    assert integrity.vector_ids == vector_ids
    assert (integrity.published_note_count, integrity.published_chunk_count) == (1, len(vector_ids))
    config = db.note_semantic_store.get_configuration(DATASET_ID)
    assert config is not None and config.semantic_index_revision == semantic_index_revision


def test_version_only_bump_keeps_an_indexed_note_visible_without_reembedding(db: CharactersRAGDB) -> None:
    generation_id, vector_ids = _index_note(db)
    before = db.note_semantic_store.get_note_state(DATASET_ID, generation_id, NOTE_ID)
    revision = db.note_semantic_store.get_configuration(DATASET_ID).semantic_index_revision
    assert before is not None and _visible_chunks(db, generation_id, vector_ids)

    assert db.note_store.bump_note_version(NOTE_ID, 1, semantic_dataset_id=DATASET_ID) == 2

    _assert_advanced_without_reembedding(
        db,
        generation_id,
        vector_ids,
        version=2,
        dirty_generation=before.dirty_generation,
        semantic_index_revision=revision + 1,
    )


def _sync_revision(
    db: CharactersRAGDB,
    version: int,
    content: str = BODY,
    *,
    conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
) -> None:
    assert db.note_store.upsert_note_from_sync(
        note_id=NOTE_ID,
        title=TITLE,
        content=content,
        conversation_id=None,
        message_id=None,
        sync_client_id=OWNER_ID,
        object_revision=version,
        object_hash=f"hash-{version}",
        semantic_dataset_id=DATASET_ID,
        conn=conn,
    )


def test_sync_revision_preserves_vectors_and_replay_is_a_semantic_noop(db: CharactersRAGDB) -> None:
    generation_id, vector_ids = _index_note(db)
    store = db.note_semantic_store
    before = store.get_note_state(DATASET_ID, generation_id, NOTE_ID)
    revision = store.get_configuration(DATASET_ID).semantic_index_revision

    _sync_revision(db, 2)
    _sync_revision(db, 2)
    _assert_advanced_without_reembedding(
        db,
        generation_id,
        vector_ids,
        version=2,
        dirty_generation=before.dirty_generation,
        semantic_index_revision=revision + 1,
    )

    _sync_revision(db, 3, "New text")
    assert _visible_chunks(db, generation_id, vector_ids) == ()
    assert store.has_pending_index_work(DATASET_ID, generation_id)
    _sync_revision(db, 4, "New text")
    pending = store.get_note_state(DATASET_ID, generation_id, NOTE_ID)
    assert (pending.state, pending.content_version) == (SemanticNoteState.PENDING, 4)
    assert pending.content_fingerprint == semantic_content_fingerprint(TITLE, "New text", 4)


def test_sync_semantic_advance_rolls_back_with_the_note(db: CharactersRAGDB) -> None:
    generation_id, vector_ids = _index_note(db)
    store = db.note_semantic_store
    before = store.get_note_state(DATASET_ID, generation_id, NOTE_ID)
    revision = store.get_configuration(DATASET_ID).semantic_index_revision

    with pytest.raises(RuntimeError, match="abort sync"):
        with db._keyword_publication() as conn:
            _sync_revision(db, 2, conn=conn)
            manifest = store.load_indexed_note_manifest(
                dataset_id=DATASET_ID, generation_id=generation_id, note_id=NOTE_ID, tx=conn
            )
            assert manifest is not None and manifest[0].content_version == 2
            raise RuntimeError("abort sync")

    assert db.note_store.get_note_by_id(NOTE_ID)["version"] == 1
    _assert_advanced_without_reembedding(
        db,
        generation_id,
        vector_ids,
        version=1,
        dirty_generation=before.dirty_generation,
        semantic_index_revision=revision,
    )


def test_metadata_only_update_keeps_an_indexed_note_visible(db: CharactersRAGDB) -> None:
    generation_id, vector_ids = _index_note(db)
    before = db.note_semantic_store.get_note_state(DATASET_ID, generation_id, NOTE_ID)
    revision = db.note_semantic_store.get_configuration(DATASET_ID).semantic_index_revision
    conversation_id = db.add_conversation({"id": "advance-conversation", "title": "Source"})

    assert db.note_store.update_note(
        NOTE_ID,
        {"conversation_id": conversation_id},
        expected_version=1,
        semantic_dataset_id=DATASET_ID,
    )

    _assert_advanced_without_reembedding(
        db,
        generation_id,
        vector_ids,
        version=2,
        dirty_generation=before.dirty_generation,
        semantic_index_revision=revision + 1,
    )


def test_a_text_change_after_an_advance_still_reembeds(db: CharactersRAGDB) -> None:
    generation_id, vector_ids = _index_note(db)
    before = db.note_semantic_store.get_note_state(DATASET_ID, generation_id, NOTE_ID)
    assert db.note_store.bump_note_version(NOTE_ID, 1, semantic_dataset_id=DATASET_ID) == 2

    assert db.note_store.update_note(
        NOTE_ID,
        {"content": "A different body."},
        expected_version=2,
        semantic_dataset_id=DATASET_ID,
    )

    record = db.note_semantic_store.get_note_state(DATASET_ID, generation_id, NOTE_ID)
    assert record is not None
    assert (record.state, record.content_version, record.dirty_generation) == (
        SemanticNoteState.PENDING,
        3,
        before.dirty_generation + 1,
    )
    assert record.content_fingerprint == semantic_content_fingerprint(TITLE, "A different body.", 3)
    assert db.note_semantic_store.has_pending_index_work(DATASET_ID, generation_id) is True
    assert _visible_chunks(db, generation_id, vector_ids) == ()


def test_a_relink_during_a_rebuild_keeps_the_note_in_the_searched_generation(db: CharactersRAGDB) -> None:
    """While a staging generation rebuilds, the active one is searched; it must advance too."""
    active_id, vector_ids = _index_note(db)
    store = db.note_semantic_store
    config = store.get_configuration(DATASET_ID)
    assert config is not None
    revision = config.semantic_index_revision
    staging = store.create_generation(
        dataset_id=DATASET_ID,
        configuration_revision=config.configuration_revision,
        compatibility_hash="compatibility-v1",
        dimension_state=SemanticDimensionState.RESOLVED,
        dimensions=2,
        root_job_id="rebuild-job-fence",
        now=NOW,
        model_revision=config.model_revision,
    )
    assert store.seed_generation_snapshot(
        dataset_id=DATASET_ID,
        generation_id=staging.id,
        expected_configuration_revision=config.configuration_revision,
        generation_fencing_token="rebuild-job-fence",
        seeds=(
            SemanticSnapshotSeed(
                note_id=NOTE_ID,
                content_version=1,
                content_fingerprint=semantic_content_fingerprint(TITLE, BODY, 1),
                state="pending",
                planned_chunk_count=len(vector_ids),
                error_code=None,
            ),
        ),
        now=NOW,
    )

    assert db.note_store.bump_note_version(NOTE_ID, 1, semantic_dataset_id=DATASET_ID) == 2

    # The searched (active) generation keeps the note, re-bound to version 2.
    active = store.get_note_state(DATASET_ID, active_id, NOTE_ID)
    assert active is not None
    assert (active.state, active.content_version) == (SemanticNoteState.INDEXED, 2)
    visible = _visible_chunks(db, active_id, vector_ids)
    assert tuple(chunk.vector_id for chunk in visible) == vector_ids
    assert {chunk.content_version for chunk in visible} == {2}
    assert store.get_configuration(DATASET_ID).semantic_index_revision == revision + 1
    # The staging generation, not yet embedded, is still asked to index the new version.
    staged = store.get_note_state(DATASET_ID, staging.id, NOTE_ID)
    assert staged is not None
    assert (staged.state, staged.content_version) == (SemanticNoteState.PENDING, 2)
