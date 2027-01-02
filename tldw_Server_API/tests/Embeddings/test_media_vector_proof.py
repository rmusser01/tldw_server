"""Publication proof against the owner's persistent native Chroma store."""

import hashlib
import json
import struct
from dataclasses import asdict, replace
from datetime import datetime

import pytest

from tldw_Server_API.app.core.DB_Management import media_vector_proof as proof
from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
from tldw_Server_API.app.core.DB_Management.media_vector_publication import read_proofs, reserve_media_generation
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager


@pytest.fixture
def collection(tmp_path, monkeypatch):
    """Exercise the same guarded collection and lock as publication."""
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    with ChromaDBManager("43", config) as manager, manager.storage_access():
        yield manager.get_or_create_collection("user_43_media_embeddings")


def test_verify_native_generation(collection):
    """Only the exact stored rows may certify a candidate, even on replay."""
    metadata = {
        "media_id": "8",
        "chunk_id": 21,
        "chunk_index": 0,
        "embedding_provider": "local",
        "embedding_model": "fixture",
    }
    collection.upsert(ids=["media_8_chunk_0"], documents=["first"], metadatas=[metadata], embeddings=[[0.1, -0.7]])
    provenance = proof.VectorProvenance("media", "revision", "space", "job", 5, ("21",), "local")
    candidate = proof.VectorCandidate("43", 8, 17, ("first",), ((0.1, -0.7),), (metadata,), "fixture", provenance)
    result = proof.verify_generation(candidate, collection)
    assert json.loads(json.dumps(asdict(result))) == {
        "media_id": 8,
        "generation": 17,
        "collection_id": str(collection.id),
        "media_uuid": "media",
        "input_revision": "revision",
        "space_fingerprint": "space",
        "job_uuid": "job",
        "resource_authority": 5,
        "chunks": 1,
        "verified_at": result.verified_at,
        "valid": True,
        "provider": "local",
        "model": "fixture",
        "dimensions": 2,
        "vector_digest": hashlib.sha256(struct.pack("<2f", 0.1, -0.7)).hexdigest(),
    }
    assert datetime.fromisoformat(result.verified_at).tzinfo is not None
    legacy = asdict(result)
    for field in ("provider", "model", "dimensions"):
        del legacy[field]
    with pytest.raises(proof.VectorSearchUnavailable):
        proof.VectorSpace.from_proof(proof.VectorProof(**legacy))
    collection.update(ids=candidate.ids, embeddings=[[0.1, -0.70001]])
    with pytest.raises(ChromaStorageError, match="media_vector_verification_failed"):
        proof.verify_generation(candidate, collection)


def _candidate(count=2, *, legacy=False):
    metadata: list[dict[str, str | int]] = [{"media_id": "8"} for _ in range(count)]
    provenance = None
    if not legacy:
        chunks = tuple(str(i + 21) for i in range(count))
        provenance = proof.VectorProvenance("media", "revision", "space", "job", 5, chunks, "local")
        for i, row in enumerate(metadata):
            row.update(chunk_id=chunks[i], chunk_index=i, embedding_model="fixture", embedding_provider="local")
    return proof.VectorCandidate(
        "43",
        8,
        -17 if legacy else 17,
        [f"chunk {i}" for i in range(count)],
        [[0.1, -0.7]] * count,
        metadata,
        "fixture",
        provenance,
    )


def _store(collection, candidate):
    for start in range(0, len(candidate.texts), 128):
        page = slice(start, start + 128)
        collection.upsert(
            ids=candidate.ids[page],
            documents=candidate.texts[page],
            metadatas=candidate.metadatas[page],
            embeddings=candidate.embeddings[page],
        )


def test_legacy_and_empty_do_not_certify(collection):
    assert not proof.verify_generation(_candidate(0, legacy=True), collection).valid
    with pytest.raises(ValueError, match="media_vector_candidate_invalid"):
        proof.verify_generation(_candidate(0), collection)
    candidate = _candidate(1025, legacy=True)
    _store(collection, candidate)
    result = proof.verify_generation(candidate, collection)
    assert not result.valid and result.chunks == 1025
    with pytest.raises(ChromaStorageError):
        proof.verify_generation(_candidate(0, legacy=True), collection)


def test_empty_proven_publication_preserves_previous_generation(tmp_path, monkeypatch):
    """An empty workspace result is not authorization to delete a verified generation."""
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    original = replace(_candidate(1), generation=reserve_media_generation("43", config))
    with ChromaDBManager("43", config) as manager:
        receipt = manager.publish_media_vectors(
            original.media_id,
            original.generation,
            texts=original.texts,
            embeddings=original.embeddings,
            metadatas=original.metadatas,
            model=original.model,
            provenance=original.provenance,
        )
        assert receipt.valid
        newer = reserve_media_generation("43", config)
        with pytest.raises(ValueError, match="media_vector_candidate_invalid"):
            manager.publish_media_vectors(
                original.media_id,
                newer,
                texts=[],
                embeddings=[],
                metadatas=[],
                model=original.model,
                provenance=_candidate(0).provenance,
            )

    assert read_proofs("43", [original.media_id], config=config) == {original.media_id: receipt}
    with ChromaDBManager("43", config) as manager, manager.storage_access():
        collection = manager.get_collection("user_43_media_embeddings")
        assert proof.verify_generation(original, collection).valid


@pytest.mark.parametrize("fault", ["wrong_media", "missing", "extra", "text", "metadata", "zero"])
def test_corrupt_tail_does_not_verify(collection, fault):
    candidate = _candidate(129)
    _store(collection, candidate)
    tail = ["media_8_chunk_128"]
    if fault == "wrong_media":
        collection.update(ids=tail, metadatas=[{"media_id": "9"}])
    elif fault == "missing":
        collection.delete(ids=tail)
    elif fault == "extra":
        collection.upsert(ids=["extra"], documents=["extra"], metadatas=[{"media_id": "8"}], embeddings=[[1, 2]])
    elif fault == "text":
        collection.upsert(ids=tail, documents=["private text"], embeddings=[[0.1, -0.7]])
    elif fault == "metadata":
        collection.update(ids=tail, metadatas=[{"private": "private metadata"}])
    else:
        collection.update(ids=tail, embeddings=[[0.0, 0.0]])
    with pytest.raises(ChromaStorageError, match="^media_vector_verification_failed$"):
        proof.verify_generation(candidate, collection)


@pytest.mark.parametrize("fault", ["nan", "dimension", "duplicate", "truncated", "metadata_type"])
def test_malformed_native_result_fails_closed(collection, monkeypatch, fault):
    """Inject on read because the native writer already rejects NaN and bad widths."""
    candidate = _candidate()
    _store(collection, candidate)
    native_get = collection.get

    def read(**kwargs):
        result = native_get(**kwargs)
        if fault == "nan":
            result["embeddings"][0][0] = float("nan")
        elif fault == "dimension":
            result["embeddings"] = result["embeddings"][:, :1]
        elif fault == "duplicate":
            result["ids"][1] = result["ids"][0]
        elif fault == "truncated":
            result["documents"].pop()
        else:
            result["metadatas"][0]["chunk_index"] = False
        return result

    monkeypatch.setattr(collection, "get", read)
    with pytest.raises(ChromaStorageError, match="^media_vector_verification_failed$"):
        proof.verify_generation(candidate, collection)


def test_each_read_path_checks_payload_and_caps_pages(collection, monkeypatch):
    candidate = _candidate(5)
    _store(collection, candidate)
    collection.upsert(ids=["sibling"], documents=["other"], metadatas=[{"media_id": "9"}], embeddings=[[1, 2]])
    assert proof.page_size(collection) == 128
    monkeypatch.setattr(collection._guard, "get_max_batch_size", lambda: 2)
    assert proof.page_size(collection) == 2
    native_get = collection.get
    calls = []

    def read(**kwargs):
        calls.append(kwargs)
        result = native_get(**kwargs)
        if _corrupt in kwargs and result["ids"]:
            result["documents"][0] = "changed"
        return result

    monkeypatch.setattr(collection, "get", read)
    _corrupt = "none"
    assert proof.verify_generation(candidate, collection).valid
    assert sum(len(call.get("ids", [])) for call in calls) == 5
    assert all(len(call["ids"]) <= 2 if "ids" in call else call["limit"] <= 2 for call in calls)
    for _corrupt in ("ids", "where"):
        with pytest.raises(ChromaStorageError):
            proof.verify_generation(candidate, collection)


_ZERO_VECTORS = [[0, 0], [1e-60, 0]]


@pytest.mark.parametrize(
    ("bad", "legacy"),
    [
        (bad, legacy)
        for bad in ([], [1], [float("nan"), 1], [float("inf"), 2], [1e50, 0], *_ZERO_VECTORS)
        for legacy in (False, True)
        if not (legacy and bad in _ZERO_VECTORS)
    ],
)
def test_reject_bad_or_inconsistent_vectors(bad, legacy):
    candidate = _candidate(legacy=legacy)
    with pytest.raises(ValueError):
        proof.validate_candidate(replace(candidate, embeddings=[[1, 2], bad]))


@pytest.mark.parametrize("zero", _ZERO_VECTORS)
def test_ordinary_indexing_keeps_an_all_zero_vector(tmp_path, monkeypatch, zero):
    """A blank chunk can embed to zeros. Only a workspace proof needs every vector to rank."""
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    ordinary = _candidate(legacy=True)
    with ChromaDBManager("43", config) as manager:
        manager.publish_media_vectors(
            ordinary.media_id,
            reserve_media_generation("43", config),
            texts=ordinary.texts,
            embeddings=[zero, [0.5, 0.5]],
            metadatas=ordinary.metadatas,
            model=ordinary.model,
        )
        rows = manager.get_collection("user_43_media_embeddings").get(ids=ordinary.ids, include=["embeddings"])
    assert dict(zip(rows["ids"], rows["embeddings"].tolist(), strict=True)) == {
        "media_8_chunk_0": [0.0, 0.0],
        "media_8_chunk_1": [0.5, 0.5],
    }


@pytest.mark.parametrize("field", ["media_id", "chunk_index", "chunk_id", "embedding_model", "embedding_provider"])
def test_provenance_requires_exact_mapping(field):
    candidate = _candidate()
    metadata = candidate.metadatas[1]
    del metadata[field]
    with pytest.raises(ValueError):
        proof.validate_candidate(candidate)
    metadata[field] = "incorrect"
    with pytest.raises(ValueError):
        proof.validate_candidate(candidate)


def test_workspace_limits_are_inclusive_and_byte_based():
    full = "\u00e9" * 16384
    proof.validate_candidate(replace(_candidate(128), texts=[full] * 128))
    proof.validate_candidate(replace(_candidate(1), embeddings=[[1] * 4096]))
    proof.validate_candidate(_candidate(1024))
    for candidate in (
        replace(_candidate(1), texts=[" "]),
        replace(_candidate(1), texts=[full + "x"]),
        replace(_candidate(129), texts=[full] * 128 + ["x"]),
        replace(_candidate(1), embeddings=[[1] * 4097]),
        _candidate(1025),
    ):
        with pytest.raises(ValueError):
            proof.validate_candidate(candidate)


def test_require_owner_collection_with_stable_identity(collection, monkeypatch):
    candidate = _candidate()
    _store(collection, candidate)
    with pytest.raises(ChromaStorageError, match="media_vector_verification_failed"):
        proof.verify_generation(replace(candidate, owner="44"), collection)
    monkeypatch.setattr(collection, "id", None)
    with pytest.raises(ChromaStorageError, match="media_vector_verification_failed"):
        proof.verify_generation(candidate, collection)


def test_storage_error_does_not_disclose_data_or_confirm_damage(collection, monkeypatch):
    def unavailable(**kwargs):
        raise RuntimeError("private document")

    monkeypatch.setattr(collection, "get", unavailable)
    with pytest.raises(ChromaStorageError, match="^media_vector_read_unavailable$") as exc:
        proof.verify_generation(_candidate(), collection)
    assert exc.value.retryable
