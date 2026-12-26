"""Free readback of existing, journal-bound workspace vectors."""

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from functools import partial
from shutil import copyfile
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db import api as media
from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorSearchUnavailable
from tldw_Server_API.app.core.Embeddings.chroma_storage import ExistingCollection
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create
from tldw_Server_API.app.core.Jobs.resource_contracts import ResourceAttempt, ResourceBinding, ResourceScope
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter
from tldw_Server_API.app.core.workspace_vector_contract import DOMAIN, RESOURCE
from tldw_Server_API.app.core.Workspaces import vector_publication as worker
from tldw_Server_API.tests.Workspaces.test_workspace_vector_publication import (
    OWNER,
    VALUES,
)
from tldw_Server_API.tests.Workspaces.test_workspace_vector_publication import (
    source as source,
)
from tldw_Server_API.tests.Workspaces.test_workspace_vector_publication import (
    space as space,
)
from tldw_Server_API.tests.Workspaces.test_workspace_vector_publication import (
    storage as storage,
)


@pytest.fixture
def published(source, space):
    """Use actual projected Media revisions and a closed persistent writer."""
    db, snapshot, attempt, payload = source
    worker.prepare_publication(attempt, payload, snapshot, space)
    worker.publish_vectors(attempt, payload, snapshot, space, VALUES)
    current = media.read_vector_snapshot(db, snapshot.media_id)
    return current, worker.preflight_vectors(OWNER, current, space)


def test_absent_journal_and_tombstone_do_not_open_chroma(storage, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    path = DatabasePaths.resolve_user_chroma_directory(OWNER)
    monkeypatch.setattr(ChromaDBManager, "__init__", lambda *a, **kw: pytest.fail("native lookup"))
    assert checks.read_vector_state(OWNER, [11]) == ({}, {})
    assert not path.parent.exists()
    journal.fence_absent_media(OWNER, storage, 11)
    assert checks.read_vector_heads(OWNER, [11, 11]) == {11: (1, True)}
    assert checks.read_vector_evidence(OWNER, [11]) == {}
    assert not path.exists()


@pytest.mark.parametrize("source", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
def test_free_check_refresh_damage_and_restore(published, storage, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    mid = current.media_id
    key = f"media_{mid}_chunk_0"
    with monkeypatch.context() as guard:
        guard.setattr(ChromaDBManager, "publish_media_vectors", lambda *a, **kw: pytest.fail("write"))
        guard.setattr(journal, "reserve_media_generation", lambda *a: pytest.fail("reserve"))
        refreshed = checks.recheck_vectors(OWNER, current, proof)
    assert refreshed.verified_at > proof.verified_at
    assert refreshed == replace(proof, verified_at=refreshed.verified_at)
    with ChromaDBManager(OWNER, storage) as manager, manager.storage_access():
        collection = manager.get_existing_collection_strict(journal.media_embedding_collection(OWNER))
        row = collection.get(ids=[key])
        collection.delete(ids=[key])
    damaged = checks.recheck_vectors(OWNER, current, refreshed)
    assert damaged == replace(refreshed, valid=False)
    assert journal.read_proofs(OWNER, [mid], config=storage) == {}
    with monkeypatch.context() as guard:
        guard.setattr(ChromaDBManager, "__init__", lambda *a, **kw: pytest.fail("native lookup"))
        assert checks.read_vector_state(OWNER, list(range(1, 300)) + [mid], verify_collection=False) == (
            {mid: (proof.generation, False)},
            {mid: damaged},
        )
    with ChromaDBManager(OWNER, storage) as manager, manager.storage_access():
        collection = manager.get_existing_collection_strict(journal.media_embedding_collection(OWNER))
        collection.upsert(ids=[key], documents=row["documents"], metadatas=row["metadatas"], embeddings=VALUES[:1])
    restored = checks.recheck_vectors(OWNER, current, damaged)
    assert restored.valid and restored.generation == proof.generation
    assert journal.read_proofs(OWNER, [mid], config=storage)[mid] == restored
    assert journal.reserve_media_generation(OWNER, storage) == proof.generation + 1


@pytest.mark.parametrize("fault", ["document", "mapping", "vector", "swapped", "tail"])
def test_confirmed_damage_is_durable(published, storage, fault):
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    mid = current.media_id
    key = f"media_{mid}_chunk_0"
    with ChromaDBManager(OWNER, storage) as manager, manager.storage_access():
        collection = manager.get_existing_collection_strict(journal.media_embedding_collection(OWNER))
        if fault == "tail":
            collection.upsert(ids=["extra"], metadatas=[{"media_id": str(mid)}], embeddings=VALUES[:1])
        elif fault == "mapping":
            collection.update(ids=[key], metadatas=[{"chunk_index": 8}])
        elif fault == "document":
            collection.update(ids=[key], documents=["changed"], embeddings=VALUES[:1])
        elif fault == "swapped":
            # Present, finite and of the right width, yet not what was published.
            collection.update(ids=[key], embeddings=[[value + 0.125 for value in VALUES[0]]])
        else:
            collection.update(ids=[key], embeddings=[[0.0, 0.0]])
    assert not checks.recheck_vectors(OWNER, current, proof).valid
    assert checks.read_vector_evidence(OWNER, [mid]) == {mid: replace(proof, valid=False)}


@pytest.mark.parametrize("damaged", [False, True])
def test_transient_error_is_safe_and_preserves_evidence(published, storage, space, monkeypatch, damaged):
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    mid = current.media_id
    key = f"media_{mid}_chunk_0"
    if damaged:
        with ChromaDBManager(OWNER, storage) as manager, manager.storage_access():
            collection = manager.get_existing_collection_strict(journal.media_embedding_collection(OWNER))
            collection.update(ids=[key], embeddings=[[0.0, 0.0]])
        proof = checks.recheck_vectors(OWNER, current, proof)
        assert not proof.valid

    def unavailable(*args, **kwargs):
        raise ValueError("private storage details")

    with monkeypatch.context() as fault:
        fault.setattr(ExistingCollection, "get", unavailable)
        with pytest.raises(RuntimeError, match="^vector_recheck_unavailable$"):
            checks.recheck_vectors(OWNER, current, proof)
    assert checks.read_vector_evidence(OWNER, [mid]) == {mid: proof}
    assert journal.read_proofs(OWNER, [mid], config=storage) == {}
    with pytest.raises(ValueError, match="vector_proof_uncertain"):
        worker.preflight_vectors(OWNER, current, space)
    assert checks.read_vector_status_state(OWNER, [mid]) == ({mid: (proof.generation, False)}, {mid: proof}, {mid})
    checked = checks.recheck_vectors(OWNER, current, proof)
    assert checked.valid is not damaged
    assert checks.read_vector_status_state(OWNER, [mid])[2] == set()
    assert worker.preflight_vectors(OWNER, current, space) == checked


@pytest.mark.parametrize("source", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
def test_storage_resolution_failure_fences_before_lookup(published, storage, monkeypatch, space):
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    mid = current.media_id
    observed = []

    def unavailable():
        observed.append(journal.read_proofs(OWNER, [mid], config=storage))
        raise ChromaStorageError("vector_unsupported_client", retryable=False)

    with monkeypatch.context() as fault:
        fault.setattr(worker, "_storage", unavailable)
        with pytest.raises(RuntimeError, match="^vector_recheck_unavailable$"):
            checks.recheck_vectors(OWNER, current, proof)
    assert observed == [{}]
    assert checks.read_vector_status_state(OWNER, [mid])[1:] == ({mid: proof}, {mid})
    with pytest.raises(ValueError, match="vector_proof_uncertain"):
        worker.preflight_vectors(OWNER, current, space)
    assert checks.recheck_vectors(OWNER, current, proof).valid
    assert checks.read_vector_status_state(OWNER, [mid])[2] == set()


def test_pending_writer_after_failed_read_cannot_lose_fence(published, storage, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    path = DatabasePaths.resolve_user_chroma_directory(OWNER)
    close = ChromaDBManager.__exit__

    def release_then_publish(manager, *args):
        close(manager, *args)
        with journal.publication_database(path, None) as db, db:
            db.execute("INSERT INTO pending_detail VALUES (?, 0, 0)", (proof.media_id,))
            db.execute(
                "INSERT INTO pending VALUES (?, ?, ?)",
                (journal.media_embedding_collection(OWNER), proof.media_id, proof.collection_id),
            )

    def unavailable(*args, **kwargs):
        raise OSError("native read failed")

    with monkeypatch.context() as fault:
        fault.setattr(ChromaDBManager, "__exit__", release_then_publish)
        fault.setattr(ExistingCollection, "get", unavailable)
        with pytest.raises(RuntimeError, match="^vector_recheck_unavailable$"):
            checks.recheck_vectors(OWNER, current, proof)
    with journal.publication_database(path, None) as db, db:
        assert db.execute("DELETE FROM pending_detail").rowcount == 1
        assert db.execute("DELETE FROM pending").rowcount == 1
    assert journal.read_proofs(OWNER, [proof.media_id], config=storage) == {}
    assert checks.read_vector_status_state(OWNER, [proof.media_id])[1:] == ({proof.media_id: proof}, {proof.media_id})


def test_older_read_cannot_clear_a_later_failed_check(published, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    verify = journal._matches_vectors

    def unavailable():
        raise OSError("offline")

    def overlap(collection, receipt):
        with monkeypatch.context() as fault:
            fault.setattr(worker, "_storage", unavailable)
            with pytest.raises(RuntimeError):
                checks.recheck_vectors(OWNER, current, proof)
        return verify(collection, receipt)

    with monkeypatch.context() as fault:
        fault.setattr(journal, "_matches_vectors", overlap)
        with pytest.raises(ValueError, match="vector_refresh_required"):
            checks.recheck_vectors(OWNER, current, proof)
    assert checks.read_vector_status_state(OWNER, [proof.media_id])[1:] == ({proof.media_id: proof}, {proof.media_id})
    assert checks.recheck_vectors(OWNER, current, proof).valid


def test_stale_check_cannot_hide_newer_receipt(published, storage, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    refreshed = checks.recheck_vectors(OWNER, current, proof)
    with monkeypatch.context() as fault:
        fault.setattr(ChromaDBManager, "__init__", lambda *a, **kw: pytest.fail("stale native lookup"))
        with pytest.raises(ValueError, match="vector_refresh_required"):
            checks.recheck_vectors(OWNER, current, proof)
    assert checks.read_vector_status_state(OWNER, [current.media_id])[2] == set()
    assert journal.read_proofs(OWNER, [current.media_id], config=storage) == {current.media_id: refreshed}


def test_stale_snapshot_space_and_tombstone_never_certify(published, storage, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    mid = current.media_id
    with pytest.raises(ValueError):
        checks.recheck_vectors(OWNER, replace(current, input_revision="older"), proof)
    with pytest.raises(ValueError):
        checks.recheck_vectors(OWNER, current, replace(proof, generation=proof.generation + 1))
    with monkeypatch.context() as guard:
        models = Embeddings_Create.get_embedding_config()["embedding_config"]["models"]
        guard.setitem(models["local_api:test"], "revision", "other")
        with pytest.raises(ValueError):
            checks.recheck_vectors(OWNER, current, proof)
    assert checks.read_vector_evidence(OWNER, [mid]) == {mid: proof}
    with ChromaDBManager(OWNER, storage) as manager:
        journal.delete_media_generation(manager, mid)
    with pytest.raises(ValueError):
        checks.recheck_vectors(OWNER, current, proof)
    assert checks.read_vector_state(OWNER, [mid]) == ({mid: (proof.generation + 1, True)}, {})


def test_missing_proof_cannot_be_recreated_from_vectors(published, storage):
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    mid = current.media_id
    with ChromaDBManager(OWNER, storage) as manager:
        journal.invalidate_media_proofs(manager, {mid})
    assert checks.read_vector_state(OWNER, [mid]) == ({mid: (proof.generation, False)}, {})
    with pytest.raises(ValueError):
        checks.recheck_vectors(OWNER, current, proof)
    assert checks.read_vector_evidence(OWNER, [mid]) == {}


def test_status_checks_identity_without_reading_vectors(published, storage, monkeypatch, space):
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    mid = current.media_id
    monkeypatch.setattr(ExistingCollection, "get", lambda *a, **kw: pytest.fail("vector scan"))
    assert checks.read_vector_state(OWNER, [mid]) == ({mid: (proof.generation, False)}, {mid: proof})
    with ChromaDBManager(OWNER, storage) as manager, manager.storage_access():
        name = journal.media_embedding_collection(OWNER)
        manager.client.delete_collection(name=name)
        manager.get_or_create_collection(name)
        sibling = mid + 1
        healthy = manager.publish_media_vectors(
            sibling,
            journal.reserve_media_generation(OWNER, storage),
            texts=["other"],
            embeddings=VALUES[:1],
            model=space.model,
            metadatas=[
                {
                    "media_id": str(sibling),
                    "chunk_id": 33,
                    "chunk_index": 0,
                    "kind": "chunk",
                    "embedding_provider": space.provider,
                    "embedding_model": space.model,
                }
            ],
            provenance=journal.VectorProvenance(
                str(uuid4()),
                "revision",
                space.space_fingerprint,
                str(uuid4()),
                2,
                ("33",),
                space.provider,
            ),
        )
    heads, evidence, uncertain = checks.read_vector_status_state(OWNER, [mid, sibling])
    assert heads == {mid: (proof.generation, False), sibling: (healthy.generation, False)}
    # A replacement collection cannot hold the old vectors, so their proof is gone rather than uncertain.
    assert evidence == {sibling: healthy}
    assert uncertain == set()
    assert journal.read_proofs(OWNER, [mid, sibling], config=storage) == {sibling: healthy}
    assert worker.preflight_vectors(OWNER, current, space) is None
    assert checks.read_vector_state(OWNER, [mid]) == ({mid: (proof.generation, False)}, {})
    assert checks.read_vector_evidence(OWNER, [mid]) == {mid: proof}
    with pytest.raises(ValueError, match="vector_refresh_required"):
        checks.recheck_vectors(OWNER, current, proof)


def test_status_uses_publication_root_and_preserves_unavailable_candidate(
    published, storage, monkeypatch, tmp_path, space
):
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    mid = current.media_id
    path = DatabasePaths.resolve_user_chroma_directory(OWNER)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv("USER_DB_BASE_DIR", str(other))
    monkeypatch.setattr(worker, "_storage", lambda: storage)
    assert checks.read_vector_heads(OWNER, [mid]) == {mid: (proof.generation, False)}
    path.rename(path.with_name("offline"))
    with pytest.raises(RuntimeError):
        checks.read_vector_status_state(OWNER, [mid])
    assert checks.read_vector_evidence(OWNER, [mid]) == {mid: proof}
    with pytest.raises(RuntimeError):
        checks.recheck_vectors(OWNER, current, proof)
    with pytest.raises(ValueError, match="vector_proof_uncertain"):
        worker.preflight_vectors(OWNER, current, space)
    assert not path.exists()
    path.with_name("offline").rename(path)
    assert checks.read_vector_status_state(OWNER, [mid])[2] == {mid}


@pytest.mark.asyncio
@pytest.mark.parametrize("default_copy", [False, True], ids=["override-only", "matching-default"])
async def test_command_recheck_fences_observed_override_and_recovers(
    published, storage, tmp_path, monkeypatch, default_copy
):
    """Lose storage configuration between consent and readback, then retry the same free command."""
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.Workspaces import vector_commands as commands
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    mid = current.media_id
    principal = AuthPrincipal(kind="user", user_id=int(OWNER))
    added = "2026-12-20"
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "true")
    monkeypatch.setattr(commands.policy, "authorized_vector_source", AsyncMock(return_value=(current, added)))
    command = {
        "action": "recheck",
        "generation": proof.generation,
        "offer_revision": commands.policy.recheck_revision(OWNER, "ws", "s", current, added, proof),
    }
    override = {**storage, "USER_DB_BASE_DIR": str(tmp_path / "override")}
    default = DatabasePaths.resolve_user_chroma_directory(OWNER)
    target = DatabasePaths.resolve_user_chroma_directory(OWNER, base_dir_override=override["USER_DB_BASE_DIR"])
    target.parent.mkdir(parents=True)
    default.rename(target)
    journal.journal_path(default).rename(journal.journal_path(target))
    if default_copy:
        copyfile(journal.journal_path(target), journal.journal_path(default))

    resolve = Mock(side_effect=[override, OSError(str(target))])
    monkeypatch.setattr(worker, "_storage", resolve)
    with pytest.raises(commands.VectorCommandError) as failure:
        await commands.submit_vector_command(principal, "ws", "s", command)
    assert (failure.value.status_code, failure.value.code) == (503, "vector_unavailable")
    assert resolve.call_count == 2
    assert journal.read_publication_state(OWNER, [mid], base=storage["USER_DB_BASE_DIR"])[2] == set()
    assert journal.journal_path(default).exists() is default_copy
    assert not default.exists()

    monkeypatch.setattr(worker, "_storage", lambda: override)
    assert checks.read_vector_status_state(OWNER, [mid])[1:] == ({mid: proof}, {mid})
    assert journal.read_proofs(OWNER, [mid], config=override) == {}
    result = await commands.submit_vector_command(principal, "ws", "s", command)
    assert result == commands.VectorCommandResult("checked", None, False)
    _, evidence, uncertain = checks.read_vector_status_state(OWNER, [mid])
    assert not uncertain and evidence[mid].verified_at > proof.verified_at
    assert evidence[mid] == replace(proof, verified_at=evidence[mid].verified_at)


def test_status_finishes_an_abandoned_write_but_never_a_live_one(published, storage, space, monkeypatch):
    """One item's interrupted deletion must not hide its siblings until somebody happens to search."""
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    mid = current.media_id
    other = mid + 1

    def pending():
        with closing(sqlite3.connect(journal.journal_path(DatabasePaths.resolve_user_chroma_directory(OWNER)))) as db:
            return db.execute("SELECT media FROM pending").fetchall()

    with ChromaDBManager(OWNER, storage) as manager:
        manager.publish_media_vectors(
            other, journal.reserve_media_generation(OWNER, storage), texts=["other"], embeddings=VALUES[:1],
            metadatas=[{"media_id": str(other)}], model=space.model,
        )
        monkeypatch.setattr(manager.storage_access(), "timeout", 0.2)
        with manager.storage_access():
            with monkeypatch.context() as crash:
                crash.setattr(journal, "_remove_rows", Mock(side_effect=OSError("died")))
                crash.setattr(journal, "_restore", Mock(side_effect=OSError("died")))
                with pytest.raises(OSError, match="died"):
                    journal.delete_media_generation(manager, other)
            with ThreadPoolExecutor(1) as reader, pytest.raises(RuntimeError, match="vector_evidence_unavailable"):
                reader.submit(checks.read_vector_status_state, OWNER, [mid]).result()
            assert pending() == [(other,)]
        # This process still caches the writer's client; the status read must recover through it too.
        assert checks.read_vector_status_state(OWNER, [mid, other]) == (
            {mid: (proof.generation, False), other: (proof.generation + 2, True)}, {mid: proof}, set(),
        )
        assert pending() == []


def test_a_store_that_could_not_start_works_again_once_repaired(published, storage, monkeypatch):
    """A full or read-only disk must not lock the owner's store until the API restarts."""
    from chromadb.api import rust

    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    current, proof = published
    with monkeypatch.context() as fault:
        fault.setattr(rust.chromadb_rust_bindings, "Bindings", Mock(side_effect=OSError("no space left")))
        with pytest.raises(RuntimeError, match="ChromaDB client initialization failed"):
            ChromaDBManager(OWNER, storage)
    assert checks.read_vector_status_state(OWNER, [current.media_id])[1] == {current.media_id: proof}
    with ChromaDBManager(OWNER, storage) as manager:
        assert manager.count_items_in_collection(journal.media_embedding_collection(OWNER)) == proof.chunks


def test_unconfigured_first_admission_does_not_create_root(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_recheck as checks

    base = tmp_path / "unconfigured"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base))
    assert checks.read_vector_state(OWNER, [1]) == ({}, {})
    assert not base.exists()


@pytest.mark.parametrize("source", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
@pytest.mark.parametrize("change", ["none", "title", "text", "republished", "damaged"])
def test_later_passes_reuse_the_pin_and_hash_the_text_once(source, published, storage, space, monkeypatch, change):
    """A second pass may skip the work only while both the journal and the source are unchanged."""
    db, _, _, payload = source
    current, proof = published
    mid = current.media_id
    adapter = ChromaDBAdapter(VectorStoreConfig(VectorStoreType.CHROMADB, {}, 2, user_id=OWNER))
    hashed = Mock(side_effect=media.read_vector_snapshot)
    opened = Mock(side_effect=ChromaDBManager.existing_media_writer)

    async def scenario():
        first = await adapter.vector_search_snapshot((mid,))
        assert (hashed.call_count, opened.call_count) == (1, 1)
        if change == "title":
            db.apply_media_item_update(media_id=mid, fields={"title": "Renamed"})
        elif change == "text":
            db.replace_unvectorized_chunk_snapshot(mid, [{"chunk_text": "revised", "chunk_index": 0}])
        elif change == "republished":
            generation = journal.reserve_media_generation(OWNER, storage)
            binding = ResourceBinding(ResourceScope(DOMAIN, OWNER, RESOURCE), str(uuid4()), 18)
            again = ResourceAttempt(2, str(uuid4()), "worker", "lease", binding)
            newer = {**payload, "media_generation": generation}
            snapshot = media.read_vector_snapshot(db, mid)
            worker.prepare_publication(again, newer, snapshot, space)
            worker.publish_vectors(again, newer, snapshot, space, VALUES)
        elif change == "damaged":
            check = journal.begin_recheck(OWNER, storage["USER_DB_BASE_DIR"], proof)
            assert check
        hashed.reset_mock()
        opened.reset_mock()
        if change in ("text", "damaged"):
            with pytest.raises(VectorSearchUnavailable):
                await adapter.vector_search_snapshot((mid,), first)
        else:
            later = await adapter.vector_search_snapshot((mid,), first)
            assert (later == first) is (change != "republished")
        assert hashed.call_count == {"none": 0, "damaged": 0}.get(change, 1)
        assert opened.call_count == {"republished": 1, "damaged": 1}.get(change, 0)
        if change == "title":
            # The refreshed marker counts from here on.
            assert await adapter.vector_search_snapshot((mid,), later) == first
            assert hashed.call_count == 1

    with monkeypatch.context() as counting:
        counting.setattr(media, "read_vector_snapshot", hashed)
        counting.setattr(ChromaDBManager, "existing_media_writer", opened)
        counting.setattr(adapter, "_embedding_config", lambda: storage)
        asyncio.run(scenario())


def test_locked_journal_sends_a_later_pass_through_the_guard(published, storage, monkeypatch):
    """An ordinary write can hold the journal for seconds. Waiting for it must not cost the pinned vectors."""
    current, _ = published
    adapter = ChromaDBAdapter(VectorStoreConfig(VectorStoreType.CHROMADB, {}, 2, user_id=OWNER))
    monkeypatch.setattr(adapter, "_embedding_config", lambda: storage)
    first = asyncio.run(adapter.vector_search_snapshot((current.media_id,)))
    path = journal.journal_path(DatabasePaths.resolve_user_chroma_directory(OWNER))
    read, refused = journal.read_publication_state, []
    with closing(sqlite3.connect(path, check_same_thread=False, isolation_level=None)) as writer:
        writer.execute("BEGIN EXCLUSIVE")

        def read_until_released(*args, **kwargs):
            try:
                with monkeypatch.context() as impatient:
                    # SQLite's default wait only delays the same refusal.
                    impatient.setattr(sqlite3, "connect", partial(sqlite3.connect, timeout=0))
                    return read(*args, **kwargs)
            except sqlite3.OperationalError as exc:
                refused.append(str(exc))
                writer.execute("ROLLBACK")
                raise

        monkeypatch.setattr(journal, "read_publication_state", read_until_released)
        assert asyncio.run(adapter.vector_search_snapshot((current.media_id,), first)) == first
    assert refused == ["database is locked"]
