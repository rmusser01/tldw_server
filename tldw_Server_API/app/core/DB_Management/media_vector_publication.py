"""Owner-local undo journal and ordered publication of native Chroma media rows."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast
from uuid import uuid4

from .chroma_storage_errors import ChromaStorageError
from .db_path_utils import DatabasePaths
from .media_vector_proof import (
    VectorCandidate,
    VectorProof,
    VectorProvenance,
    VectorSearchUnavailable,
    VectorSpace,
    page_size,
    validate_candidate,
    vector_digest,
    verify_generation,
)

if TYPE_CHECKING:
    from .backends.postgresql_backend import PostgreSQLBackend
    from .media_db.api import VectorSnapshot

_T = TypeVar("_T")

_BATCH = 128


class MediaGenerationSuperseded(ValueError):
    def __init__(self, chunks: int):
        super().__init__("Media embedding generation superseded by a newer publication")
        self.result = {
            "status": "success",
            "superseded": True,
            "embedding_count": chunks,
            "chunks_processed": 0,
            "total_chunks": chunks,
        }


def journal_path(chroma_path: Path) -> Path:
    return chroma_path.with_name(f".{chroma_path.name}-media-publications.sqlite3")


def _initialize(db: sqlite3.Connection) -> None:
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version not in (0, 1):
        raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
    if version == 0:
        # Reclaim transient copies of documents and vectors after settlement.
        db.execute("PRAGMA auto_vacuum=FULL")
        with db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA user_version").fetchone()[0] != 0:
                return
            if db.execute("SELECT 1 FROM sqlite_master").fetchone():
                raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
            db.execute("CREATE TABLE IF NOT EXISTS sequence (id INTEGER PRIMARY KEY, value INTEGER NOT NULL)")
            db.execute("INSERT OR IGNORE INTO sequence VALUES (1, 0)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS published (media INTEGER PRIMARY KEY, generation INTEGER NOT NULL, chunks INTEGER NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS pending (name TEXT NOT NULL, media INTEGER NOT NULL, collection_id TEXT)"
            )
            db.execute("CREATE TABLE IF NOT EXISTS prior (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
            db.execute("PRAGMA user_version=1")


@contextmanager
def _database(path: Path):
    # The private journal temporarily holds complete embedding inputs.
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ChromaStorageError("media_vector_journal_invalid", retryable=False) from None
    else:
        os.close(fd)
    with closing(sqlite3.connect(path, timeout=10)) as db:
        _initialize(db)
        yield db


def reserve_media_generation(user_id, config) -> int:
    """Assign a durable order before starting provider work or queueing a root."""
    path = DatabasePaths.resolve_user_chroma_directory(user_id, base_dir_override=config["USER_DB_BASE_DIR"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with _database(journal_path(path)) as db, db:
        return int(db.execute("UPDATE sequence SET value=value+1 WHERE id=1 RETURNING value").fetchone()[0])


@contextmanager
def media_status_current(user_id, config, media_id: int, generation: int):
    """Serialize an external readiness projection with successful publication receipts."""
    path = DatabasePaths.resolve_user_chroma_directory(user_id, base_dir_override=config["USER_DB_BASE_DIR"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with _database(journal_path(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT generation, chunks FROM published WHERE media=?", (media_id,)).fetchone()
        abandoned = (
            _extended(db)
            and db.execute("SELECT 1 FROM abandoned WHERE media=? AND generation=?", (media_id, generation)).fetchone()
        )
        if (row and row[0] > generation) or abandoned:
            yield MediaGenerationSuperseded(row[1] if row else 0).result
        else:
            yield None


# Fences one attempt only: nothing newer was published, so older reserved work may still settle.
_ABANDONED = "CREATE TABLE abandoned(media INTEGER NOT NULL, generation INTEGER NOT NULL, PRIMARY KEY(media, generation))"


def _fences_attempts(db: sqlite3.Connection) -> bool:
    """An earlier build kept one fence per item, so another attempt's fence was silently dropped."""
    keys = db.execute("SELECT count(*) FROM pragma_table_info('abandoned') WHERE pk>0").fetchone()[0]
    return bool(keys == 2)


def _extended(db: sqlite3.Connection) -> bool:
    """All extension tables arrive in one transaction, so one stands for the rest."""
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='prepared'").fetchone() is not None


def _extend(db: sqlite3.Connection) -> None:
    """Add this release's records beside the version 1 tables, inside the owner storage session.

    The previous release still inserts by position into ``pending`` and ``published``, so
    their shape and ``user_version`` stay as they are and a rollback keeps working. That
    release cannot maintain a proof: the triggers drop one as soon as it arms or settles
    undo, and ``published_detail`` counts only for the generation that wrote it.
    """
    if _extended(db) and _fences_attempts(db):
        return
    with db:
        db.execute("BEGIN IMMEDIATE")
        if _extended(db):
            if not _fences_attempts(db):
                fences = db.execute("SELECT media, generation FROM abandoned").fetchall()
                db.execute("DROP TABLE abandoned")
                db.execute(_ABANDONED)
                db.executemany("INSERT INTO abandoned VALUES (?,?)", fences)
            return
        if db.execute("SELECT 1 FROM pending").fetchone() or db.execute("SELECT 1 FROM prior").fetchone():
            raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
        db.execute(
            "CREATE TABLE pending_detail(media INTEGER PRIMARY KEY, attempted INTEGER NOT NULL, "
            "prior_count INTEGER NOT NULL)"
        )
        db.execute(
            "CREATE TABLE published_detail(media INTEGER PRIMARY KEY, generation INTEGER NOT NULL, "
            "fingerprint TEXT NOT NULL, tombstone INTEGER NOT NULL, deletion_revision TEXT)"
        )
        db.execute("CREATE TABLE media_vector_proof(media INTEGER PRIMARY KEY, data TEXT NOT NULL)")
        db.execute(_ABANDONED)
        # A newer publication can replace live proof before Jobs observes the commit.
        db.execute(
            "CREATE TABLE committed(job TEXT PRIMARY KEY, media INTEGER NOT NULL, generation INTEGER NOT NULL UNIQUE, "
            "authority INTEGER NOT NULL, chunks INTEGER NOT NULL)"
        )
        db.execute(
            "CREATE TABLE prepared(job TEXT PRIMARY KEY, media INTEGER NOT NULL, generation INTEGER NOT NULL UNIQUE, "
            "authority INTEGER NOT NULL, command TEXT NOT NULL, revision TEXT NOT NULL, space TEXT NOT NULL)"
        )
        db.execute(
            "CREATE TRIGGER previous_release_write AFTER INSERT ON pending "
            "WHEN NOT EXISTS (SELECT 1 FROM pending_detail WHERE media=NEW.media) "
            "BEGIN DELETE FROM media_vector_proof WHERE media=NEW.media; END"
        )
        db.execute(
            "CREATE TRIGGER previous_release_undo AFTER DELETE ON pending "
            "WHEN EXISTS (SELECT 1 FROM pending_detail WHERE media=OLD.media) "
            "BEGIN DELETE FROM media_vector_proof WHERE media=OLD.media; "
            "DELETE FROM pending_detail WHERE media=OLD.media; END"
        )
        db.execute("UPDATE sequence SET value=MAX(value, COALESCE((SELECT MAX(generation) FROM published), 0))")


def _clear_undo(db: sqlite3.Connection) -> None:
    """Retire undo without tripping the triggers that watch the previous release."""
    if _extended(db):
        db.execute("DELETE FROM pending_detail")
    db.execute("DELETE FROM pending")
    db.execute("DELETE FROM prior")


def _pages(ids: list[_T], size: int) -> Iterator[list[_T]]:
    for start in range(0, len(ids), size):
        yield ids[start : start + size]


def _target_pages(collection: Any, media_id: int) -> Iterator[dict[str, Any]]:
    """Use the native filter independently from the deterministic ID lookup."""
    size = page_size(collection)
    offset = 0
    while True:
        page = collection.get(
            where={"media_id": str(media_id)},
            limit=size,
            offset=offset,
            include=["documents", "embeddings", "metadatas"],
        )
        if not page["ids"]:
            return
        yield page
        if len(page["ids"]) < size:
            return
        offset += len(page["ids"])


def _canonical_row(doc: str, vector: Iterable[float], metadata: dict[str, Any]) -> str:
    """Normalize legacy numeric vectors, preserving JSON types in filter metadata."""
    return json.dumps([doc, list(map(float, vector)), metadata], sort_keys=True, allow_nan=False)


def _rows(page: dict[str, Any]) -> Iterator[tuple[str, str]]:
    for key, doc, vector, metadata in zip(
        page["ids"], page["documents"], page["embeddings"], page["metadatas"], strict=True
    ):
        yield key, _canonical_row(doc, vector, metadata)


def _undo_rows(target: Any, media_id: int, bounded: bool) -> Iterator[tuple[str, str]]:
    """Apply the same rollback budget before dispatch and immediately before mutation."""
    count = size = 0
    for page in _target_pages(target, media_id):
        for key, data in _rows(page):
            count += 1
            size += len(data.encode("utf-8"))
            if bounded and (count > 1024 or size > 128 * 1024 * 1024):
                raise ChromaStorageError("media_vector_undo_limit", retryable=False)
            yield key, data


def _snapshot(db: sqlite3.Connection, target: Any, candidate: VectorCandidate) -> None:
    """Capture old rows and reject ID collisions before the first native mutation."""
    media_id = candidate.media_id
    bounded = candidate.provenance is not None
    count = 0
    with db:
        db.execute("BEGIN IMMEDIATE")
        for key, data in _undo_rows(target, media_id, bounded):
            count += 1
            db.execute("INSERT INTO prior VALUES (?,?)", (key, data))
        for ids in _pages(candidate.ids, page_size(target)):
            for key in target.get(ids=ids, include=[])["ids"]:
                if not db.execute("SELECT 1 FROM prior WHERE id=?", (key,)).fetchone():
                    raise ValueError("Canonical vector ID belongs to another Media item")
        db.execute("INSERT INTO pending_detail VALUES (?,?,?)", (media_id, len(candidate.texts), count))
        db.execute("INSERT INTO pending VALUES (?,?,?)", (target.name, media_id, str(target.id)))


def _advance_head(
    db: sqlite3.Connection, candidate: VectorCandidate, tombstone: bool, fingerprint: str, deletion_revision: str | None
) -> None:
    """Name the item's latest generation, inside the caller's transaction."""
    media_id, generation = candidate.media_id, candidate.generation
    db.execute("UPDATE sequence SET value=MAX(value, ?)", (generation,))
    db.execute("INSERT OR REPLACE INTO published VALUES (?,?,?)", (media_id, generation, len(candidate.texts)))
    db.execute(
        "INSERT OR REPLACE INTO published_detail VALUES (?,?,?,?,?)",
        (media_id, generation, fingerprint, tombstone, deletion_revision),
    )


def _arm_deletion(
    db: sqlite3.Connection, target: Any, candidate: VectorCandidate, fingerprint: str, deletion_revision: str | None
) -> None:
    """Record a deletion with nothing to put back, so recovery in either release finishes it.

    It is never undone, so its tombstone is written here: a caller that dies may never retry,
    and late work must stay fenced. Readers refuse the head until the undo record is retired.
    """
    media_id = candidate.media_id
    with db:
        db.execute("BEGIN IMMEDIATE")
        _advance_head(db, candidate, True, fingerprint, deletion_revision)
        # Its rows are about to go and will never be restored.
        db.execute("DELETE FROM media_vector_proof WHERE media=?", (media_id,))
        db.execute("INSERT INTO pending_detail VALUES (?,0,0)", (media_id,))
        db.execute("INSERT INTO pending VALUES (?,?,?)", (target.name, media_id, str(target.id)))


def _remove_rows(collection: Any, media_id: int) -> None:
    """Drain the media filter from offset zero and detect silent or partial deletes."""
    size = page_size(collection)
    while ids := collection.get(where={"media_id": str(media_id)}, limit=size, include=[])["ids"]:
        delete_media_vector_ids(collection, ids)
        if collection.get(ids=ids, include=[])["ids"]:
            raise ChromaStorageError("media_vector_undo_incomplete", retryable=True)


def _prior_matches(db: sqlite3.Connection, collection: Any, media_id: int, count: int) -> bool:
    restored: set[str] = set()
    for native_page in _target_pages(collection, media_id):
        for key, data in _rows(native_page):
            if key in restored:
                return False
            old = db.execute("SELECT data FROM prior WHERE id=?", (key,)).fetchone()
            if not old or _canonical_row(*json.loads(old[0])) != data:
                return False
            restored.add(key)
    return len(restored) == count


def _restore(db: sqlite3.Connection, collection: Any, media_id: int) -> None:
    """Leave undo armed until the entire old set, including values, is back."""
    size = page_size(collection)
    count = db.execute("SELECT count(*) FROM prior").fetchone()[0]
    detail = (
        db.execute("SELECT attempted, prior_count FROM pending_detail WHERE media=?", (media_id,)).fetchone()
        if _extended(db)
        else None
    )
    # The previous release records neither; its undo is the media filter alone.
    if detail:
        attempted, expected = detail
        if expected != count or attempted < 0:
            raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
        # A torn upsert can leave even the media_id field pointing at a sibling.
        for start in range(0, attempted, size):
            ids = [f"media_{media_id}_chunk_{i}" for i in range(start, min(start + size, attempted))]
            collection.delete(ids=ids)
            if collection.get(ids=ids, include=[])["ids"]:
                raise ChromaStorageError("media_vector_undo_incomplete", retryable=True)
    if not _prior_matches(db, collection, media_id, count):
        _remove_rows(collection, media_id)
        rows = db.execute("SELECT id, data FROM prior ORDER BY id")
        while page := rows.fetchmany(size):
            documents, embeddings, metadatas = zip(*(json.loads(data) for _, data in page), strict=True)
            collection.upsert(
                ids=[key for key, _ in page],
                documents=list(documents),
                embeddings=list(embeddings),
                metadatas=list(metadatas),
            )
        if not _prior_matches(db, collection, media_id, count):
            raise ChromaStorageError("media_vector_undo_incomplete", retryable=True)
    with db:
        _clear_undo(db)


def recover_media_publication(path: Path, client: Any = None) -> None:
    """Undo an interrupted write from either release. Strict readers cannot repair it."""
    journal = journal_path(path)
    try:
        mode = journal.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISREG(mode):
        raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
    with closing(sqlite3.connect(f"{journal.as_uri()}?mode=ro", uri=True)) as reader:
        version = reader.execute("PRAGMA user_version").fetchone()[0]
        if version == 0 and not reader.execute("SELECT 1 FROM sqlite_master").fetchone():
            return
        if version != 1:
            raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
        rows = reader.execute("SELECT name, media, collection_id FROM pending LIMIT 2").fetchall()
        if len(rows) > 1 or (not rows and reader.execute("SELECT 1 FROM prior").fetchone()):
            raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
    if not rows:
        return
    if client is None:
        raise ChromaStorageError("media_vector_recovery_required", retryable=True)
    with _database(journal) as db:
        name, media_id, identity = rows[0]
        collection = client.get_collection(name=name)
        if not identity or str(collection.id) != identity:
            raise ChromaStorageError("media_vector_collection_changed", retryable=False)
        _restore(db, collection, media_id)


def media_embedding_collection(user_id: str) -> str:
    """Name the owner's shared collection for generated Media chunks."""
    return f"user_{user_id}_media_embeddings"


def delete_media_vector_ids(collection, ids: list[str]) -> None:
    """Delete an explicit batch in the caller's locked, existing collection."""
    if ids:
        collection.delete(ids=ids)


@dataclass(frozen=True)
class PublicationAttempt:
    """Immutable identity of a workspace Job that crossed the publication cutoff."""

    owner: str
    config: dict[str, Any]
    media_id: int
    generation: int
    job_uuid: str
    resource_authority: int


@dataclass(frozen=True)
class PublicationOutcome:
    committed: bool
    generation: int
    chunks: int


def _invalidate(owner: str, media_id: int) -> None:
    from tldw_Server_API.app.core.RAG.rag_service.cache_invalidation import invalidate_rag_caches

    invalidate_rag_caches(None, namespaces=[owner], media_id=media_id)


def _commit(
    db: sqlite3.Connection,
    candidate: VectorCandidate,
    proof: VectorProof | None,
    *,
    tombstone: bool,
    fingerprint: str,
    deletion_revision: str | None = None,
) -> None:
    """Advance the publication head and retire undo in one journal transaction."""
    media_id, generation = candidate.media_id, candidate.generation
    with db:
        _advance_head(db, candidate, tombstone, fingerprint, deletion_revision)
        db.execute("DELETE FROM media_vector_proof WHERE media=?", (media_id,))
        if proof and proof.valid:
            db.execute("INSERT INTO media_vector_proof VALUES (?,?)", (media_id, json.dumps(asdict(proof))))
            db.execute(
                "INSERT INTO committed VALUES (?,?,?,?,?)",
                (proof.job_uuid, media_id, generation, proof.resource_authority, proof.chunks),
            )
        _clear_undo(db)


def _fingerprint(candidate: VectorCandidate) -> str:
    """Bind replay to the requested values as well as native readback."""
    digest = hashlib.sha256()
    provenance = asdict(candidate.provenance) if candidate.provenance else None
    digest.update(json.dumps([candidate.model, provenance], sort_keys=True).encode())
    for text, vector, meta in zip(candidate.texts, candidate.embeddings, candidate.metadatas, strict=True):
        digest.update(json.dumps([text, list(map(float, vector)), meta], sort_keys=True).encode())
    return digest.hexdigest()


def _publish(
    manager: Any,
    db: sqlite3.Connection,
    candidate: VectorCandidate,
    collection: Any,
    *,
    tombstone: bool = False,
    deletion_revision: str | None = None,
) -> VectorProof:
    media_id, generation = candidate.media_id, candidate.generation
    name = media_embedding_collection(candidate.owner)
    fingerprint = _fingerprint(candidate)
    last = db.execute(
        "SELECT p.generation, p.chunks, d.fingerprint FROM published p "
        "LEFT JOIN published_detail d ON d.media=p.media AND d.generation=p.generation WHERE p.media=?",
        (media_id,),
    ).fetchone()
    fence = db.execute("SELECT 1 FROM abandoned WHERE media=? AND generation=?", (media_id, generation)).fetchone()
    if (last and generation < last[0]) or fence:
        raise MediaGenerationSuperseded(last[1] if last else 0)
    if candidate.provenance and (
        not manager.is_persistent or generation > db.execute("SELECT value FROM sequence WHERE id=1").fetchone()[0]
    ):
        raise ChromaStorageError("media_vector_unreserved_generation", retryable=False)
    if last and generation == last[0]:
        # The previous release kept no fingerprint. Its replay is still settled by readback below.
        if last[2] != fingerprint and (last[2] is not None or candidate.provenance):
            raise ValueError("Generation replay input mismatch")
        verified = verify_generation(candidate, collection)
        if verified.valid:
            row = db.execute("SELECT data FROM media_vector_proof WHERE media=?", (media_id,)).fetchone()
            receipt, uncertain = _decode_receipt(row[0]) if row else (None, False)
            if uncertain:
                raise ValueError("vector_proof_uncertain")
            if receipt is None or receipt != replace(verified, verified_at=receipt.verified_at):
                raise ChromaStorageError("media_vector_proof_invalidated", retryable=False)
            return receipt
        return verified

    if collection is None:
        collection = manager.get_or_create_collection(name)
    armed = False

    def prepare(target: Any) -> None:
        nonlocal armed, collection
        if armed:
            if str(target.id) != str(collection.id):
                raise ChromaStorageError("media_vector_collection_changed", retryable=False)
            return
        # The manager may have recreated an empty, wrong-dimension collection.
        collection = target
        if tombstone:
            _arm_deletion(db, target, candidate, fingerprint, deletion_revision)
            armed = True
            _remove_rows(target, media_id)
            return
        _snapshot(db, target, candidate)
        armed = True
        # Upsert merges old metadata; deleting first prevents obsolete fields
        # surviving replacement. Readers remain excluded through verification.
        prior = db.execute("SELECT id FROM prior")
        while batch := prior.fetchmany(page_size(target)):
            delete_media_vector_ids(target, [key for (key,) in batch])

    try:
        if candidate.texts:
            offset = 0
            for ids in _pages(candidate.ids, page_size(collection)):
                end = offset + len(ids)
                manager.store_in_chroma(
                    name,
                    list(candidate.texts[offset:end]),
                    list(candidate.embeddings[offset:end]),
                    ids,
                    list(candidate.metadatas[offset:end]),
                    candidate.model,
                    before_upsert=prepare,
                )
                offset = end
        else:
            prepare(collection)
        proof = verify_generation(candidate, collection)
        _commit(db, candidate, proof, tombstone=tombstone, fingerprint=fingerprint, deletion_revision=deletion_revision)
    except BaseException:
        if not armed:
            raise
        try:
            # A commit error can be ambiguous. Never undo a durable commit.
            committed = db.execute(
                "SELECT 1 FROM published_detail WHERE media=? AND generation=? AND fingerprint=?",
                (media_id, generation, fingerprint),
            ).fetchone()
            pending = db.execute("SELECT 1 FROM pending").fetchone()
            if tombstone and pending:
                committed = None  # Arming already wrote the head. The rows may still be there.
            if not committed and pending:
                _restore(db, collection, media_id)
            elif not committed or pending:
                raise ChromaStorageError("media_vector_recovery_required", retryable=True)
        except BaseException:
            manager.require_media_recovery()
            raise
        if not committed:
            raise
    return proof


def replace_media_vectors(
    manager: Any,
    media_id: int,
    generation: int,
    *,
    texts: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict[str, Any]],
    model: str,
    provenance: VectorProvenance | None = None,
) -> VectorProof:
    """Publish a verified native snapshot. Only proven workspace writes certify readiness."""
    candidate = VectorCandidate(
        str(manager.user_id),
        media_id,
        generation,
        texts,
        embeddings,
        [manager._clean_metadata(row) for row in metadatas],
        model,
        provenance,
    )
    validate_candidate(candidate)
    with manager.storage_access():
        # Reject unbound clients before touching the index. Strict lookup
        # triggers pending recovery without provisioning a stale writer's target.
        database = manager.media_publication_database()
        collection = _existing_collection(manager, candidate.owner)
        with database as db:
            proof = _publish(manager, db, candidate, collection)
    if provenance:
        _invalidate(candidate.owner, media_id)
    return proof


def invalidate_media_proofs(manager: Any, media_ids: set[int] | None = None) -> None:
    """Invalidate before any non-journaled canonical mutation under the owner session."""
    with manager.storage_access(), manager.media_publication_database() as db, db:
        if media_ids is None:
            db.execute("DELETE FROM media_vector_proof")
        else:
            db.executemany("DELETE FROM media_vector_proof WHERE media=?", ((mid,) for mid in media_ids))


def _journal_exists(journal: Path) -> bool:
    """Only genuine absence is equivalent to an empty journal."""
    try:
        mode = journal.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
    return True


def _decode_receipt(data: str) -> tuple[VectorProof, bool]:
    """Keep uncertainty separate from the last verified result, including confirmed damage."""
    fields = json.loads(data)
    uncertain = fields.pop("uncertain", False)
    return VectorProof(**fields), uncertain is not False


def _journal_state(
    db: sqlite3.Connection, ids: list[int], *, fencing: bool = False
) -> tuple[dict[int, tuple[int, bool]], dict[int, VectorProof], set[int]]:
    """Read one consistent head and optional independent workspace receipt per ID."""
    if db.execute("PRAGMA user_version").fetchone()[0] != 1:
        raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
    # A pending replacement can still roll back to this receipt. It may be
    # fenced, but never read as ready or certified until recovery completes.
    if not fencing and (db.execute("SELECT 1 FROM pending").fetchone() or db.execute("SELECT 1 FROM prior").fetchone()):
        raise ChromaStorageError("media_vector_recovery_required", retryable=True)
    extended = _extended(db)
    heads = {}
    evidence = {}
    uncertain = set()
    for batch in _pages(ids, _BATCH):
        keys = json.dumps(batch)
        if not extended:
            for mid, generation in db.execute(
                "SELECT media, generation FROM published WHERE media IN (SELECT value FROM json_each(?))",
                (keys,),
            ):
                heads[mid] = (generation, False)
            continue
        rows = db.execute(
            "SELECT p.media, p.generation, d.tombstone, p.chunks, v.data, c.job, c.authority "
            "FROM published p LEFT JOIN published_detail d ON d.media=p.media AND d.generation=p.generation "
            "LEFT JOIN media_vector_proof v ON v.media=p.media "
            "LEFT JOIN committed c ON c.generation=p.generation AND c.media=p.media AND c.chunks=p.chunks "
            "WHERE p.media IN (SELECT value FROM json_each(?))",
            (keys,),
        )
        for mid, generation, tombstone, chunks, data, job, authority in rows:
            heads[mid] = (generation, bool(tombstone))
            if tombstone or not data or not job:
                continue
            proof, pending_check = _decode_receipt(data)
            if (
                type(proof.valid) is bool
                and type(proof.media_id) is int
                and proof.media_id == mid
                and type(proof.generation) is int
                and proof.generation == generation > 0
                and type(proof.chunks) is int
                and proof.chunks == chunks > 0
                and type(proof.resource_authority) is int
                and proof.resource_authority == authority > 0
                and proof.job_uuid == job
                and type(proof.dimensions) is int
                and 1 <= proof.dimensions <= 4096
                and all(
                    isinstance(value, str) and value.strip()
                    for value in (
                        proof.collection_id,
                        proof.media_uuid,
                        proof.input_revision,
                        proof.space_fingerprint,
                        proof.provider,
                        proof.model,
                        proof.verified_at,
                        proof.vector_digest,
                    )
                )
            ):
                evidence[mid] = proof
                if pending_check:
                    uncertain.add(mid)
    return heads, evidence, uncertain


def read_publication_state(
    owner: str, media_ids: list[int], *, base: str
) -> tuple[dict[int, tuple[int, bool]], dict[int, VectorProof], set[int]]:
    """Batch read journal heads even for deleted, absent and legacy Chroma stores."""
    path = DatabasePaths.resolve_user_chroma_directory(owner, base_dir_override=base)
    return _read_journal_state(path, media_ids)


def _read_journal_state(
    chroma_path: Path, media_ids: list[int]
) -> tuple[dict[int, tuple[int, bool]], dict[int, VectorProof], set[int]]:
    """Read a single journal snapshot without provisioning or migrating it."""
    ids = list(dict.fromkeys(media_ids))
    path = journal_path(chroma_path)
    if not ids or not _journal_exists(path):
        return {}, {}, set()
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        return _journal_state(db, ids)


class StaleVectorProof(ValueError):
    """The source or journal no longer describes the offered generation."""


def _matches_documents(collection: Any, snapshot: VectorSnapshot, proof: VectorProof) -> bool:
    """Compare the independent media filter with every canonical document and typed field."""
    from .chroma_read_validation import existing_sqlite

    # ExistingCollection.get exposes vectors only. Use its validated metadata
    # segment, including buffered collections that must never open a writer.
    catalog = collection._guard._snapshot
    state = catalog.collections[collection.name]
    if state.dimension != proof.dimensions:
        return False
    expected: dict[tuple[str, str], str | int] = {}
    for i, chunk in enumerate(snapshot.chunks):
        key = f"media_{proof.media_id}_chunk_{i}"
        fields: dict[str, str | int] = {
            "chroma:document": chunk.text,
            "media_id": str(proof.media_id),
            "kind": "chunk",
            "chunk_index": i,
            "chunk_id": chunk.id,
            "embedding_provider": proof.provider,
            "embedding_model": proof.model,
        }
        expected.update({(key, name): value for name, value in fields.items()})
    with existing_sqlite(catalog.path, catalog.budget) as db:
        rows = db.execute(
            "SELECT e.embedding_id, m.key, m.string_value, m.int_value, m.float_value, m.bool_value "
            "FROM embeddings e JOIN embedding_metadata target ON e.id=target.id "
            "JOIN embedding_metadata m ON e.id=m.id "
            "WHERE e.segment_id=? AND target.key='media_id' AND target.string_value=? LIMIT ?",
            (state.metadata_segment, str(proof.media_id), len(expected) + 1),
        )
        while page := rows.fetchmany(_BATCH):
            for key, name, text, number, real, flag in page:
                value = expected.pop((key, name), None)
                if value is None or real is not None or flag is not None:
                    return False
                if (text, number) != ((value, None) if isinstance(value, str) else (None, value)):
                    return False
    return not expected


def _matches_vectors(collection: Any, proof: VectorProof) -> bool:
    """Check exact canonical IDs, width and the published values in bounded pages."""
    space = VectorSpace(proof.provider, proof.model, proof.dimensions, proof.space_fingerprint)
    ids = [f"media_{proof.media_id}_chunk_{i}" for i in range(proof.chunks)]

    def stored() -> Iterator[list[float]]:
        for page in _pages(ids, page_size(collection)):
            rows = collection.get(ids=page, include=["embeddings"])
            if sorted(rows["ids"]) != sorted(page):
                raise VectorSearchUnavailable("media_vector_result_invalid")
            found = dict(zip(rows["ids"], rows["embeddings"], strict=True))
            for key in page:
                yield space.query_vector(found[key])

    try:
        return vector_digest(stored()) == proof.vector_digest
    except VectorSearchUnavailable:
        return False


def recheck_publication(manager: Any, snapshot: VectorSnapshot, proof: VectorProof, check_id: str) -> VectorProof:
    """Under existing-only storage and Media guards, update only the exact observed receipt."""
    owner = str(manager.user_id)
    mid = snapshot.media_id
    base = manager.user_embedding_config["USER_DB_BASE_DIR"]
    if not manager.existing_only or read_publication_state(owner, [mid], base=base)[1].get(mid) != proof:
        raise StaleVectorProof()
    name = media_embedding_collection(owner)
    if manager.client.validate(name) != proof.collection_id:
        raise StaleVectorProof()
    collection = manager.get_existing_collection_strict(name)
    valid = _matches_documents(collection, snapshot, proof) and _matches_vectors(collection, proof)
    if manager.client.validate(name) != proof.collection_id:
        raise StaleVectorProof()
    updated = replace(
        proof, valid=valid, verified_at=datetime.now(timezone.utc).isoformat() if valid else proof.verified_at
    )
    _record_check(manager.user_chroma_path, proof, check_id, updated)
    return updated


def _record_check(chroma_path: Path, proof: VectorProof, check_id: str, result: VectorProof | None) -> None:
    """Fence the exact receipt, or settle it only if no later check has started."""
    mid = proof.media_id
    path = journal_path(chroma_path)
    if not _journal_exists(path):
        raise StaleVectorProof()
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if _journal_state(db, [mid], fencing=result is None)[1].get(mid) != proof:
            raise StaleVectorProof()
        if result is None:
            # Older boolean markers and new per-check tokens both fail closed.
            db.execute(
                "UPDATE media_vector_proof SET data=json_set(data, '$.uncertain', ?) WHERE media=?", (check_id, mid)
            )
        elif not db.execute(
            "UPDATE media_vector_proof SET data=? WHERE media=? AND json_extract(data, '$.uncertain')=?",
            (json.dumps(asdict(result)), mid, check_id),
        ).rowcount:
            raise StaleVectorProof()


def begin_recheck(owner: str, base: str, proof: VectorProof) -> str | None:
    """Persist uncertainty before native access; never create an absent journal."""
    _require_projection_owner(owner)
    path = DatabasePaths.resolve_user_chroma_directory(owner, base_dir_override=base)
    if not _journal_exists(journal_path(path)):
        return None
    check_id = uuid4().hex
    _record_check(path, proof, check_id, None)
    _invalidate(owner, proof.media_id)
    return check_id


def read_proofs(
    owner: str,
    media_ids: Iterable[int],
    *,
    config: dict[str, Any] | None = None,
) -> dict[int, VectorProof]:
    """Read verified receipts, never create an index or certify legacy rows.

    Callers must still match current source revision and embedding space.
    """
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    if config is None:
        from tldw_Server_API.app.core.Embeddings.media_embeddings import _user_embedding_config

        config = _user_embedding_config()
    path = DatabasePaths.resolve_user_chroma_directory(owner, base_dir_override=config["USER_DB_BASE_DIR"])
    if not _journal_exists(journal_path(path)):
        return {}
    ids = list(dict.fromkeys(media_ids))
    if not ids:
        return {}
    try:
        path.stat()
    except FileNotFoundError:
        recover_media_publication(path)
        return {}
    with ChromaDBManager(owner, config, existing_only=True) as manager, manager.storage_access():
        identity = manager.client.validate(media_embedding_collection(owner))
        return read_session_proofs(manager, identity, ids)


def read_session_proofs(manager: Any, identity: str | None, ids: list[int]) -> dict[int, VectorProof]:
    """Only valid receipts authorize retrieval or recovery of the Media projection."""
    evidence = _read_session_evidence(manager, identity, ids)
    return {mid: proof for mid, proof in evidence.items() if proof.valid is True}


def bind_collection(
    identity: str | None, state: tuple[dict[int, tuple[int, bool]], dict[int, VectorProof], set[int]]
) -> tuple[dict[int, tuple[int, bool]], dict[int, VectorProof], set[int]]:
    """Drop proof of a replaced collection. A missing one may only be unreadable, so keep that uncertain."""
    heads, evidence, uncertain = state
    if identity is None:
        return heads, evidence, uncertain | evidence.keys()
    kept = {mid: proof for mid, proof in evidence.items() if proof.collection_id == identity}
    return heads, kept, uncertain & kept.keys()


def proofs_match_sources(
    owner: str, proofs: tuple[VectorProof, ...], hashed: tuple[Any, ...] = ()
) -> tuple[Any, ...] | None:
    """Compare each receipt with the owner's current text, so an edit retires its vectors at once.

    Returns the markers to offer as ``hashed`` on a later pass over the same receipts, which
    then rereads the text only if they moved. None means that some text changed.
    """
    from .media_db import api as media
    from .media_db.errors import InputError
    from .scope_context import scoped_context

    with (
        scoped_context(user_id=int(owner), is_admin=False),
        media.managed_media_database(
            owner, db_path=str(DatabasePaths.get_media_db_path(owner)), initialize=False
        ) as db,
    ):
        # Read first: an edit during the hashing below then moves the next pass's markers.
        markers = media.read_vector_markers(db, [proof.media_id for proof in proofs])
        if markers == hashed:
            return markers
        for proof in proofs:
            try:
                snapshot = media.read_vector_snapshot(db, proof.media_id)
            except InputError:
                return None
            if (snapshot.media_uuid, snapshot.input_revision) != (proof.media_uuid, proof.input_revision):
                return None
    return markers


def _read_session_evidence(
    manager: Any, identity: str | None, ids: list[int], *, admission: bool = False
) -> dict[int, VectorProof]:
    """Omit uncertain search results, but never admit paid work on apparent absence."""
    _, evidence, uncertain = bind_collection(identity, _read_journal_state(manager.user_chroma_path, ids))
    if admission and uncertain:
        raise ValueError("vector_proof_uncertain")
    return {mid: proof for mid, proof in evidence.items() if mid not in uncertain}


def _delete(
    db: sqlite3.Connection,
    owner: str,
    media_id: int,
    sweep: bool,
    manager: Any = None,
    collection: Any = None,
    *,
    deletion_revision: str | None = None,
) -> bool:
    """Fence even a provider that has not yet written its first row."""
    present = bool(
        collection is not None and collection.get(where={"media_id": str(media_id)}, limit=1, include=[])["ids"]
    )
    if (
        sweep
        and not present
        and deletion_revision
        and db.execute(
            "SELECT 1 FROM published p JOIN published_detail d ON d.media=p.media AND d.generation=p.generation "
            "WHERE p.media=? AND d.tombstone=1 AND d.deletion_revision=?",
            (media_id, deletion_revision),
        ).fetchone()
    ):
        return False
    with db:
        generation = db.execute("UPDATE sequence SET value=value+1 WHERE id=1 RETURNING value").fetchone()[0]
    empty = VectorCandidate(owner, media_id, generation, [], [], [], "")
    if collection is None:
        _commit(db, empty, None, tombstone=True, fingerprint=_fingerprint(empty), deletion_revision=deletion_revision)
    else:
        _publish(manager, db, empty, collection, tombstone=True, deletion_revision=deletion_revision)
    return present


def _existing_collection(manager: Any, owner: str) -> Any:
    from chromadb.errors import NotFoundError

    try:
        return manager.get_existing_collection_strict(media_embedding_collection(owner))
    except NotFoundError:
        return None


@dataclass(frozen=True)
class _AbsentStore:
    """Retain the guarded journal path for per-media admission when Chroma is absent."""

    user_chroma_path: Path


@contextmanager
def existing_publication_session(owner: str, config: dict[str, Any]) -> Iterator[Any]:
    """Hold the owner guard even for an absent store; never create an index to inspect it."""
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    with ChromaDBManager.existing_media_writer(owner, config) as manager:
        if manager is None:
            path = DatabasePaths.resolve_user_chroma_directory(owner, base_dir_override=config["USER_DB_BASE_DIR"])
            recover_media_publication(path)
            yield _AbsentStore(path) if _journal_exists(journal_path(path)) else None
        else:
            if not manager.is_persistent:
                raise ChromaStorageError("vector_unsupported_client", retryable=False)
            with manager.storage_access():
                yield manager


def current_publication(manager: Any, media_id: int) -> VectorProof | None:
    """Check live collection identity under the recovery guard, without rescanning vectors."""
    if isinstance(manager, _AbsentStore):
        return None
    collection = _existing_collection(manager, str(manager.user_id))
    if collection is None:
        return None
    return read_session_proofs(manager, str(collection.id), [media_id]).get(media_id)


def inspect_publication(manager: Any, media_id: int, chunks: int, dimensions: int) -> VectorProof | None:
    """Check capacity and ID ownership; return evidence including invalid receipts for rebuild."""
    if manager is None:
        return None
    collection = None if isinstance(manager, _AbsentStore) else _existing_collection(manager, str(manager.user_id))
    identity = str(collection.id) if collection is not None else None
    evidence = _read_session_evidence(manager, identity, [media_id], admission=True)
    if collection is None:
        return None
    from .chroma_existing_state import preflight_existing_chroma
    from .chroma_read_validation import ChromaPreflightLimits

    catalog = preflight_existing_chroma(manager.user_chroma_path, limits=ChromaPreflightLimits())
    state = catalog.collections[collection.name]
    if state.collection_id != str(collection.id):
        raise ChromaStorageError("media_vector_collection_changed", retryable=True)
    if (
        state.dimension not in (None, dimensions)
        or (collection.metadata or {}).get("embedding_dimension", dimensions) != dimensions
    ):
        raise VectorSearchUnavailable("media_vector_dimension_invalid")
    previous = {key for key, _ in _undo_rows(collection, media_id, True)}
    ids = [f"media_{media_id}_chunk_{i}" for i in range(chunks)]
    for page in _pages(ids, page_size(collection)):
        if not previous.issuperset(collection.get(ids=page, include=[])["ids"]):
            raise ChromaStorageError("media_vector_id_collision", retryable=False)
    return evidence.get(media_id)


def _check_generation(db: sqlite3.Connection, media: int, generation: int) -> None:
    """Refuse a stale or unreserved generation before charging or provisioning."""
    if db.execute("SELECT value FROM sequence WHERE id=1").fetchone()[0] < generation:
        raise ChromaStorageError("media_vector_unreserved_generation", retryable=False)
    head = db.execute("SELECT generation, chunks FROM published WHERE media=?", (media,)).fetchone()
    if (head and head[0] >= generation) or db.execute(
        "SELECT 1 FROM abandoned WHERE media=? AND generation=?", (media, generation)
    ).fetchone():
        raise MediaGenerationSuperseded(head[1] if head else 0)


def record_preparation(manager: Any, attempt: PublicationAttempt, command: str, revision: str, space: str) -> None:
    """Record an immutable dispatch target under the owner's existing publication guard."""
    database = (
        _absent_database(attempt.owner, attempt.config)
        if manager is None or isinstance(manager, _AbsentStore)
        else manager.media_publication_database()
    )
    with database as db, db:
        db.execute("BEGIN IMMEDIATE")
        _check_generation(db, attempt.media_id, attempt.generation)
        values = (
            attempt.job_uuid,
            attempt.media_id,
            attempt.generation,
            attempt.resource_authority,
            command,
            revision,
            space,
        )
        row = db.execute(
            "SELECT job, media, generation, authority, command, revision, space FROM prepared WHERE job=? OR generation=?",
            (attempt.job_uuid, attempt.generation),
        ).fetchone()
        if row is None:
            db.execute("INSERT INTO prepared VALUES (?,?,?,?,?,?,?)", values)
        elif row != values:
            raise ChromaStorageError("media_vector_receipt_mismatch", retryable=False)


def prepared_target(
    owner: str, config: dict[str, Any], job: str, generation: int, authority: int, command: str, *, for_write: bool
) -> tuple[PublicationAttempt, str, str]:
    """Resolve without mutable Media or Jobs rows. Missing evidence must block settlement."""
    path = DatabasePaths.resolve_user_chroma_directory(owner, base_dir_override=config["USER_DB_BASE_DIR"])
    journal = journal_path(path)
    if not _journal_exists(journal):
        raise ChromaStorageError("media_vector_preparation_missing", retryable=False)
    with closing(sqlite3.connect(f"{journal.as_uri()}?mode=ro", uri=True)) as db:
        if not _extended(db):
            raise ChromaStorageError("media_vector_preparation_missing", retryable=False)
        row = db.execute(
            "SELECT media, revision, space FROM prepared WHERE job=? AND generation=? AND authority=? AND command=?",
            (job, generation, authority, command),
        ).fetchone()
        if not row:
            raise ChromaStorageError("media_vector_receipt_mismatch", retryable=False)
        if for_write:
            _check_generation(db, row[0], generation)
        return PublicationAttempt(owner, config, row[0], generation, job, authority), row[1], row[2]


def _require_projection_owner(owner: str) -> None:
    """Check owner scope before any journal or Media projection write."""
    from .scope_context import get_scope

    scope = get_scope()
    if scope is None or scope.is_admin or str(scope.user_id) != owner:
        raise ValueError("media_vector_owner_mismatch")


@contextmanager
def locked_projection(owner: str, media_id: int) -> Iterator[tuple[Any, Callable[[], VectorSnapshot]]]:
    """Lock the exact owned input through journal commit and the Media status transaction."""
    from .media_db import api as media
    from .media_db.repositories.chunks_repository import ChunksRepository

    _require_projection_owner(owner)
    with (
        media.managed_media_database(
            owner, db_path=str(DatabasePaths.get_media_db_path(owner)), initialize=False
        ) as db,
        db.transaction() as conn,
    ):
        if db.backend_type.name == "POSTGRESQL":
            backend = cast("PostgreSQLBackend", db.backend)
            backend.apply_and_verify_scope(conn, fallback_user_id=owner)
            db._fetchone_with_connection(conn, "SELECT id FROM Media WHERE id=? FOR UPDATE", (media_id,))
            db._fetchall_with_connection(
                conn,
                "SELECT id FROM UnvectorizedMediaChunks WHERE media_id=? AND deleted=0 ORDER BY id LIMIT 1025 FOR UPDATE",
                (media_id,),
            )
        repository = ChunksRepository(db)

        def snapshot() -> VectorSnapshot:
            """Recompute the digest on this checkout, including uncommitted status changes."""
            return repository._read_vector_input(conn, media_id, int(owner))

        yield db, snapshot


def delete_media_generation(
    manager: Any, media_id: int, *, sweep: bool = False, deletion_revision: str | None = None
) -> bool:
    """Order deletion with publication without creating a missing collection."""
    owner = str(manager.user_id)
    with manager.storage_access():
        collection = _existing_collection(manager, owner)
        with manager.media_publication_database() as db:
            return _delete(db, owner, media_id, sweep, manager, collection, deletion_revision=deletion_revision)


@contextmanager
def _absent_database(owner: str, config: dict[str, Any]) -> Iterator[sqlite3.Connection]:
    """Caller holds the owner's existing_media_writer guard through this absence."""
    path = DatabasePaths.resolve_user_chroma_directory(owner, base_dir_override=config["USER_DB_BASE_DIR"])
    path.parent.mkdir(parents=True, exist_ok=True)
    recover_media_publication(path)
    with publication_database(path, None) as db:
        yield db


def fence_absent_media(
    user_id: str, config: dict[str, Any], media_id: int, *, sweep: bool = False, deletion_revision: str | None = None
) -> None:
    """Persist the tombstone only, under the caller's existing_media_writer guard."""
    with _absent_database(user_id, config) as db:
        _delete(db, user_id, media_id, sweep, deletion_revision=deletion_revision)


def unsettled_tombstones(
    manager: Any, owner: str, config: dict[str, Any], tombstones: list[tuple[int, str]]
) -> list[tuple[int, str]]:
    """Keep the deletions of one page that are not yet recorded, or whose rows came back since.

    An owner without a store or a journal has reserved no write that could still arrive.
    """
    if manager is None:
        path = DatabasePaths.resolve_user_chroma_directory(owner, base_dir_override=config["USER_DB_BASE_DIR"])
        if not _journal_exists(journal_path(path)):
            return []
        database, collection = _absent_database(owner, config), None
    else:
        database, collection = manager.media_publication_database(), _existing_collection(manager, owner)
    with database as db:
        recorded = set(db.execute(
            "SELECT p.media, d.deletion_revision FROM published p JOIN published_detail d "
            "ON d.media=p.media AND d.generation=p.generation "
            "WHERE d.tombstone=1 AND p.media IN (SELECT value FROM json_each(?))",
            (json.dumps([mid for mid, _ in tombstones]),),
        ))
    settled = [str(item[0]) for item in tombstones if item in recorded]
    if settled and collection is not None and collection.get(
        where={"media_id": {"$in": settled}}, limit=1, include=[]
    )["ids"]:
        return tombstones  # A raw write came later. Let the exact deletions below find it.
    return [item for item in tombstones if item not in recorded]


def _settle(db: sqlite3.Connection, attempt: PublicationAttempt) -> PublicationOutcome:
    """Preserve an older proof when fencing a later abandoned write."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT media, generation, authority, chunks FROM committed WHERE job=?", (attempt.job_uuid,)
        ).fetchone()
        if row:
            if row[:3] != (attempt.media_id, attempt.generation, attempt.resource_authority):
                raise ChromaStorageError("media_vector_receipt_mismatch", retryable=False)
            return PublicationOutcome(True, attempt.generation, row[3])
        if db.execute("SELECT 1 FROM committed WHERE generation=?", (attempt.generation,)).fetchone():
            raise ChromaStorageError("media_vector_receipt_mismatch", retryable=False)
        if db.execute("SELECT value FROM sequence WHERE id=1").fetchone()[0] < attempt.generation:
            raise ChromaStorageError("media_vector_journal_rewound", retryable=False)
        db.execute(
            "INSERT OR IGNORE INTO abandoned(media, generation) VALUES (?,?)", (attempt.media_id, attempt.generation)
        )
        return PublicationOutcome(False, attempt.generation, 0)


def reconcile_generation(attempt: PublicationAttempt) -> PublicationOutcome:
    """Recover first, then resolve the exact durable attempt or permanently fence it."""
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    with ChromaDBManager.existing_media_writer(attempt.owner, attempt.config) as manager:
        if manager is None:
            with _absent_database(attempt.owner, attempt.config) as db:
                outcome = _settle(db, attempt)
        else:
            # Opening the guarded journal forces SDK recovery first.
            with manager.storage_access(), manager.media_publication_database() as db:
                outcome = _settle(db, attempt)
    if outcome.committed:
        _invalidate(attempt.owner, attempt.media_id)
    return outcome


@contextmanager
def publication_database(chroma_path: Path, memory_db: sqlite3.Connection | None):
    """Explicit stubs use their own process-local state, just like their index."""
    if memory_db is None:
        with _database(journal_path(chroma_path)) as db:
            _extend(db)
            yield db
    else:
        _initialize(memory_db)
        _extend(memory_db)
        yield memory_db
