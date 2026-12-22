"""Verified workspace publication against real persistent owner storage."""

import json
from dataclasses import asdict, replace
from functools import partial
from uuid import uuid4

import pytest

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db import api as media
from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorSearchUnavailable, VectorSpace
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create
from tldw_Server_API.app.core.Jobs.resource_contracts import ResourceAttempt, ResourceBinding, ResourceScope
from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space
from tldw_Server_API.app.core.workspace_vector_contract import DOMAIN, RESOURCE
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import make_command

OWNER = "401"
VALUES = [[0.25, 1.0], [1.0, 0.25]]


@pytest.fixture
def storage(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setitem(config.settings, "RAG", {"vector_store_type": "chromadb"})
    cfg = {"chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setitem(config.settings, "EMBEDDING_CONFIG", cfg)
    return {**cfg, "USER_DB_BASE_DIR": str(DatabasePaths.get_user_db_base_dir())}


@pytest.fixture
def space(monkeypatch):
    models = {"local_api:test": {"provider": "local_api", "api_url": "http://localhost:9999/v1"}}
    runtime = {"embedding_config": {"models": models, "default_model_id": "local_api:test"}}
    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: runtime)
    return resolve_vector_space(runtime, "local_api", "test", 2)


@pytest.fixture
def source(request, storage, monkeypatch):
    if getattr(request, "param", "sqlite") == "postgres":
        backend = request.getfixturevalue("pg_restricted_backend")
        monkeypatch.setattr(media, "create_media_database", partial(media.create_media_database, backend=backend))
        monkeypatch.setattr(media, "managed_media_database", partial(media.managed_media_database, backend=backend))
    with (
        scoped_context(user_id=int(OWNER)),
        media.managed_media_database(
            OWNER, db_path=str(DatabasePaths.get_media_db_path(OWNER)), initialize=False
        ) as db,
    ):
        mid, _, _ = db.add_media_with_keywords(
            title="Index target", media_type="document", content="first last", owner_user_id=int(OWNER),
            chunks=[],
        )
        assert mid is not None
        db.process_unvectorized_chunks(
            mid,
            [
                {"chunk_index": 1, "chunk_text": "last"},
                {"chunk_index": 0, "chunk_text": "first", "is_processed": True},
            ],
        )
        snapshot = media.read_vector_snapshot(db, mid)
        binding = ResourceBinding(ResourceScope(DOMAIN, OWNER, RESOURCE), str(uuid4()), 17)
        attempt = ResourceAttempt(1, str(uuid4()), "worker", "lease", binding)
        payload = make_command(
            owner_user_id=OWNER,
            media_uuid=snapshot.media_uuid,
            media_generation=journal.reserve_media_generation(OWNER, storage),
        ).payload
        yield db, snapshot, attempt, payload


def test_preparation_records_preserve_reservations(tmp_path):
    """A worker may encounter an existing journal before any native index."""
    config = {"USER_DB_BASE_DIR": str(tmp_path)}
    generation = journal.reserve_media_generation("401", config)
    path = DatabasePaths.resolve_user_chroma_directory("401", base_dir_override=str(tmp_path))
    with journal.publication_database(path, None) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM prepared").fetchone() == (0,)
    assert journal.reserve_media_generation("401", config) == generation + 1


@pytest.mark.parametrize("source", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
def test_publication_matches_projected_revision_and_survives_deletion(source, storage, space):
    from tldw_Server_API.app.core.Workspaces import vector_publication as worker

    db, snapshot, attempt, payload = source
    mid = snapshot.media_id
    assert worker.preflight_vectors(OWNER, snapshot, space) is None
    worker.prepare_publication(attempt, payload, snapshot, space)
    worker.prepare_publication(attempt, payload, snapshot, space)
    path = DatabasePaths.resolve_user_chroma_directory(OWNER)
    assert not path.exists()
    result = worker.publish_vectors(attempt, payload, snapshot, space, VALUES)
    assert result == journal.PublicationOutcome(True, payload["media_generation"], 2)
    current = media.read_vector_snapshot(db, mid)
    assert current.chunks == snapshot.chunks
    assert db.get_media_by_id(mid)["vector_processing"] == 1
    proof = worker.preflight_vectors(OWNER, current, space)
    assert proof == journal.read_proofs(OWNER, [mid], config=storage)[mid]
    assert proof.input_revision == current.input_revision
    assert proof.resource_authority == attempt.binding.generation
    assert proof.job_uuid == attempt.job_uuid
    assert VectorSpace.from_proof(proof) == space
    with ChromaDBManager(OWNER, storage) as manager, manager.storage_access():
        rows = manager.get_collection(journal.media_embedding_collection(OWNER)).get()
        assert {m["chunk_index"]: str(m["chunk_id"]) for m in rows["metadatas"]} == {
            i: str(chunk.id) for i, chunk in enumerate(snapshot.chunks)
        }
        assert journal.delete_media_generation(manager, mid)
    assert db.soft_delete_media(mid)
    assert worker.recover_publication(replace(attempt, lease_id="next"), payload) == result
    assert journal.read_proofs(OWNER, [mid], config=storage) == {}


def test_persisted_invalid_proof_authorizes_only_exact_rebuild(source, storage, space):
    """Confirmed damage survives preflight without becoming search or projection authority."""
    from tldw_Server_API.app.core.Workspaces import vector_policy
    from tldw_Server_API.app.core.Workspaces import vector_publication as worker

    db, snapshot, attempt, payload = source
    mid = snapshot.media_id
    worker.prepare_publication(attempt, payload, snapshot, space)
    outcome = worker.publish_vectors(attempt, payload, snapshot, space, VALUES)
    current = media.read_vector_snapshot(db, mid)
    invalid = replace(journal.read_proofs(OWNER, [mid], config=storage)[mid], valid=False)
    with ChromaDBManager(OWNER, storage) as manager, manager.storage_access():
        with manager.media_publication_database() as receipts, receipts:
            receipts.execute("UPDATE media_vector_proof SET data=? WHERE media=?", (json.dumps(asdict(invalid)), mid))
        assert journal.current_publication(manager, mid) is None
    assert journal.read_proofs(OWNER, [mid], config=storage) == {}
    proof = worker.preflight_vectors(OWNER, current, space)
    assert proof == invalid
    with pytest.raises(VectorSearchUnavailable):
        VectorSpace.from_proof(proof)
    assert worker.preflight_vectors(OWNER, replace(snapshot, input_revision="older"), space) is None
    pointer = {
        "phase": "settled",
        "status": "completed",
        "job_uuid": attempt.job_uuid,
        "binding_revision": payload["binding_revision"],
        "media_generation": outcome.generation,
        "resource_generation": attempt.binding.generation,
    }
    assert vector_policy._precondition(pointer, payload["binding_revision"], proof, outcome.generation) == (
        "rebuild",
        attempt.job_uuid,
        outcome.generation,
    )
    with pytest.raises(ValueError, match="vector_proof_uncertain"):
        vector_policy._precondition(
            dict(pointer, job_uuid=str(uuid4())), payload["binding_revision"], proof, outcome.generation
        )
    assert worker.recover_publication(attempt, payload) == outcome
    assert journal.read_proofs(OWNER, [mid], config=storage) == {}
    runtime = Embeddings_Create.get_embedding_config()
    runtime["embedding_config"]["models"]["local_api:test"]["revision"] = "changed"
    changed = resolve_vector_space(runtime, space.provider, space.model, space.dimensions)
    assert worker.preflight_vectors(OWNER, current, changed) is None


@pytest.mark.parametrize("fence", ["publication", "deletion", "abandonment"])
def test_prepared_generation_rechecks_persistent_fences(source, storage, space, fence):
    """Later dispatch and cutoff checks must observe intervening owner journal changes."""
    from tldw_Server_API.app.core.Workspaces import vector_publication as worker

    db, snapshot, attempt, payload = source
    worker.prepare_publication(attempt, payload, snapshot, space)
    renewed = replace(attempt, lease_id="renewed")
    assert worker.preflight_vectors(OWNER, snapshot, space, prepared=(renewed, payload)) is None
    assert not DatabasePaths.resolve_user_chroma_directory(OWNER).exists()
    with pytest.raises(ChromaStorageError, match="media_vector_receipt_mismatch"):
        worker.preflight_vectors(OWNER, snapshot, space, prepared=(attempt, dict(payload, source_id="different")))
    with pytest.raises(ChromaStorageError, match="media_vector_receipt_mismatch"):
        worker.preflight_vectors(OWNER, snapshot, space, prepared=(replace(attempt, job_uuid=str(uuid4())), payload))
    if fence == "publication":
        successor = replace(attempt, job_uuid=str(uuid4()))
        newer = dict(payload, media_generation=journal.reserve_media_generation(OWNER, storage))
        worker.prepare_publication(successor, newer, snapshot, space)
        worker.publish_vectors(successor, newer, snapshot, space, VALUES)
    elif fence == "deletion":
        with ChromaDBManager(OWNER, storage) as manager:
            journal.delete_media_generation(manager, snapshot.media_id)
    else:
        assert not worker.recover_publication(attempt, payload).committed
    before = media.read_vector_snapshot(db, snapshot.media_id)
    with pytest.raises(journal.MediaGenerationSuperseded):
        worker.preflight_vectors(OWNER, snapshot, space, prepared=(attempt, payload))
    with pytest.raises(journal.MediaGenerationSuperseded):
        worker.publish_vectors(attempt, payload, snapshot, space, VALUES)
    assert not worker.recover_publication(attempt, payload).committed
    assert media.read_vector_snapshot(db, snapshot.media_id) == before
    proof = worker.preflight_vectors(OWNER, before, space)
    if fence == "publication":
        assert proof is not None and proof.job_uuid == successor.job_uuid
    else:
        assert proof is None


def test_abandoned_after_deletion_cannot_be_resurrected(source, space):
    from tldw_Server_API.app.core.Workspaces import vector_publication as worker

    db, snapshot, attempt, payload = source
    worker.prepare_publication(attempt, payload, snapshot, space)
    assert db.soft_delete_media(snapshot.media_id)
    assert worker.recover_publication(attempt, payload) == journal.PublicationOutcome(False, 1, 0)
    with pytest.raises(journal.MediaGenerationSuperseded):
        worker.publish_vectors(attempt, payload, snapshot, space, VALUES)
    assert not DatabasePaths.resolve_user_chroma_directory(OWNER).exists()


def test_preparation_is_immutable_and_mandatory(source, space):
    from tldw_Server_API.app.core.Workspaces import vector_publication as worker

    _, snapshot, attempt, payload = source
    with pytest.raises(ChromaStorageError):
        worker.recover_publication(attempt, payload)
    with pytest.raises(ChromaStorageError):
        worker.publish_vectors(attempt, payload, snapshot, space, VALUES)
    worker.prepare_publication(attempt, payload, snapshot, space)
    wrong = replace(attempt, binding=replace(attempt.binding, generation=18))
    with pytest.raises(ChromaStorageError):
        worker.recover_publication(wrong, payload)
    with pytest.raises(ChromaStorageError):
        worker.prepare_publication(wrong, payload, snapshot, space)
    with pytest.raises(ChromaStorageError):
        worker.recover_publication(attempt, dict(payload, source_id="different"))
    with pytest.raises(ValueError):
        worker.publish_vectors(attempt, payload, snapshot, space, [[1.0], [2.0]])
    assert not worker.recover_publication(attempt, payload).committed


def test_edited_chunk_or_delete_fence_blocks_late_write(source, storage, space):
    from tldw_Server_API.app.core.Workspaces import vector_publication as worker

    db, snapshot, attempt, payload = source
    worker.prepare_publication(attempt, payload, snapshot, space)
    db.execute_query(
        "UPDATE UnvectorizedMediaChunks SET chunk_text=?, version=version+1 WHERE id=?",
        ("changed", snapshot.chunks[0].id),
        commit=True,
    )
    with pytest.raises(ValueError, match="changed"):
        worker.publish_vectors(attempt, payload, snapshot, space, VALUES)
    with ChromaDBManager.existing_media_writer(OWNER, storage) as manager:
        if manager is None:
            journal.fence_absent_media(OWNER, storage, snapshot.media_id)
        else:
            journal.delete_media_generation(manager, snapshot.media_id)
    with pytest.raises(journal.MediaGenerationSuperseded):
        worker.prepare_publication(attempt, payload, media.read_vector_snapshot(db, snapshot.media_id), space)
    assert db.get_media_by_id(snapshot.media_id)["vector_processing"] == 0


def test_incompatible_existing_dimensions_and_route(source, storage, space):
    from tldw_Server_API.app.core.Workspaces import vector_publication as worker

    _, snapshot, attempt, payload = source
    with pytest.raises(VectorSearchUnavailable):
        worker.preflight_vectors(OWNER, snapshot, replace(space, space_fingerprint="different"))
    with ChromaDBManager(OWNER, storage) as manager, manager.storage_access():
        collection = manager.get_or_create_collection(journal.media_embedding_collection(OWNER))
        collection.upsert(ids=["sibling"], embeddings=[[1.0, 2.0, 3.0]], metadatas=[{"media_id": "9"}])
    with pytest.raises(VectorSearchUnavailable):
        worker.prepare_publication(attempt, payload, snapshot, space)


def test_storage_preflight_rejects_unsupported_config(storage, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_publication as worker

    identity = worker.vector_storage_id()
    assert len(identity) == 64 and identity == worker.vector_storage_id()
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "1")
    with pytest.raises(ChromaStorageError):
        worker.vector_storage_id()
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setitem(config.settings["RAG"], "vector_store_type", "pgvector")
    with pytest.raises(ChromaStorageError):
        worker.vector_storage_id()


@pytest.mark.parametrize("source", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
def test_interruption_after_native_commit_repairs_projection_only(source, storage, space, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_publication as worker

    db, snapshot, attempt, payload = source
    worker.prepare_publication(attempt, payload, snapshot, space)

    def interrupt(*args):
        raise RuntimeError("lost response")

    with monkeypatch.context() as fault:
        fault.setattr(journal, "_invalidate", interrupt)
        with pytest.raises(RuntimeError, match="lost response"):
            worker.publish_vectors(attempt, payload, snapshot, space, VALUES)
    assert media.read_vector_snapshot(db, snapshot.media_id) == snapshot
    proof = journal.read_proofs(OWNER, [snapshot.media_id], config=storage)[snapshot.media_id]
    monkeypatch.setattr(ChromaDBManager, "publish_media_vectors", interrupt)
    for _ in range(2):
        assert worker.recover_publication(attempt, payload) == journal.PublicationOutcome(True, 1, 2)
        current = media.read_vector_snapshot(db, snapshot.media_id)
        assert current.input_revision == proof.input_revision
        assert worker.preflight_vectors(OWNER, current, space) == proof


def test_failed_native_verification_rolls_back_projection(source, storage, space, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_publication as worker

    db, snapshot, attempt, payload = source
    worker.prepare_publication(attempt, payload, snapshot, space)

    def reject(*args):
        raise ChromaStorageError("media_vector_verification_failed", retryable=False)

    monkeypatch.setattr(journal, "verify_generation", reject)
    with pytest.raises(ChromaStorageError, match="media_vector_verification_failed"):
        worker.publish_vectors(attempt, payload, snapshot, space, VALUES)
    assert media.read_vector_snapshot(db, snapshot.media_id) == snapshot
    assert db.get_media_by_id(snapshot.media_id)["vector_processing"] == 0
    assert not worker.recover_publication(attempt, payload).committed
    assert journal.read_proofs(OWNER, [snapshot.media_id], config=storage) == {}


def test_preflight_checks_undo_ceiling_and_foreign_ids(source, storage, space):
    from tldw_Server_API.app.core.Workspaces import vector_publication as worker

    _, snapshot, _, _ = source
    with ChromaDBManager(OWNER, storage) as manager, manager.storage_access():
        collection = manager.get_or_create_collection(journal.media_embedding_collection(OWNER))
        collection.upsert(
            ids=[f"media_{snapshot.media_id}_chunk_0"], embeddings=[[1.0, 1.0]], metadatas=[{"media_id": "99"}]
        )
        with pytest.raises(ChromaStorageError, match="media_vector_id_collision"):
            worker.preflight_vectors(OWNER, snapshot, space)
        collection.delete(ids=[f"media_{snapshot.media_id}_chunk_0"])
        for start in range(0, 1024, 128):
            collection.upsert(
                ids=[f"old-{i}" for i in range(start, start + 128)],
                documents=["previous"] * 128,
                embeddings=[[1.0, 1.0]] * 128,
                metadatas=[{"media_id": str(snapshot.media_id)}] * 128,
            )
        assert worker.preflight_vectors(OWNER, snapshot, space) is None
        collection.upsert(ids=["excess"], embeddings=[[1.0, 1.0]], metadatas=[{"media_id": str(snapshot.media_id)}])
        with pytest.raises(ChromaStorageError, match="media_vector_undo_limit"):
            worker.preflight_vectors(OWNER, snapshot, space)


def test_preparation_checks_current_source_before_dispatch(source, space):
    from tldw_Server_API.app.core.Workspaces import vector_publication as worker

    db, snapshot, attempt, payload = source
    assert db.mark_as_trash(snapshot.media_id)
    with pytest.raises(ValueError):
        worker.prepare_publication(attempt, payload, snapshot, space)
    with pytest.raises(ChromaStorageError):
        worker.recover_publication(attempt, payload)
