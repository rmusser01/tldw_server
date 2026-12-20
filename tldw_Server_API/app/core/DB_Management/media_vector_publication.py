"""Owner-local undo journal and ordered publication of native Chroma media rows."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

from .chroma_storage_errors import ChromaStorageError
from .db_path_utils import DatabasePaths
from .media_vector_proof import (
    VectorCandidate,
    VectorProof,
    VectorProvenance,
    page_size,
    validate_candidate,
    verify_generation,
)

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
    if version not in (0, 1, 2):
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
        return db.execute("UPDATE sequence SET value=value+1 WHERE id=1 RETURNING value").fetchone()[0]


@contextmanager
def media_status_current(user_id, config, media_id: int, generation: int):
    """Serialize an external readiness projection with successful publication receipts."""
    path = DatabasePaths.resolve_user_chroma_directory(user_id, base_dir_override=config["USER_DB_BASE_DIR"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with _database(journal_path(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT generation, chunks FROM published WHERE media=?", (media_id,)).fetchone()
        abandoned = (
            db.execute("PRAGMA user_version").fetchone()[0] == 2
            and db.execute("SELECT 1 FROM abandoned WHERE media=? AND generation>=?", (media_id, generation)).fetchone()
        )
        if (row and row[0] > generation) or abandoned:
            yield MediaGenerationSuperseded(row[1] if row else 0).result
        else:
            yield None


def _upgrade(db: sqlite3.Connection) -> None:
    """Upgrade only inside the owner storage session, after any v1 undo."""
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == 2:
        return
    if version != 1 or db.execute("SELECT 1 FROM pending").fetchone() or db.execute("SELECT 1 FROM prior").fetchone():
        raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("ALTER TABLE pending ADD COLUMN generation INTEGER NOT NULL")
        db.execute("ALTER TABLE pending ADD COLUMN attempted INTEGER NOT NULL")
        db.execute("ALTER TABLE pending ADD COLUMN prior_count INTEGER NOT NULL")
        db.execute("ALTER TABLE published ADD COLUMN fingerprint TEXT")
        db.execute("ALTER TABLE published ADD COLUMN tombstone INTEGER NOT NULL DEFAULT 0")
        db.execute("ALTER TABLE published ADD COLUMN deletion_revision TEXT")
        db.execute("CREATE TABLE media_vector_proof(media INTEGER PRIMARY KEY, data TEXT NOT NULL)")
        db.execute("CREATE TABLE abandoned(media INTEGER PRIMARY KEY, generation INTEGER NOT NULL)")
        # A newer publication can replace live proof before Jobs observes the commit.
        db.execute(
            "CREATE TABLE committed(job TEXT PRIMARY KEY, media INTEGER NOT NULL, generation INTEGER NOT NULL UNIQUE, "
            "authority INTEGER NOT NULL, chunks INTEGER NOT NULL)"
        )
        db.execute("UPDATE sequence SET value=MAX(value, COALESCE((SELECT MAX(generation) FROM published), 0))")
        db.execute("PRAGMA user_version=2")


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


def _snapshot(db: sqlite3.Connection, target: Any, candidate: VectorCandidate) -> None:
    """Capture old rows and reject ID collisions before the first native mutation."""
    media_id = candidate.media_id
    bounded = candidate.provenance is not None or not candidate.texts
    count = size = 0
    with db:
        db.execute("BEGIN IMMEDIATE")
        for page in _target_pages(target, media_id):
            for key, data in _rows(page):
                count += 1
                size += len(data.encode("utf-8"))
                if bounded and (count > 1024 or size > 128 * 1024 * 1024):
                    raise ChromaStorageError("media_vector_undo_limit", retryable=False)
                db.execute("INSERT INTO prior VALUES (?,?)", (key, data))
        for ids in _pages(candidate.ids, page_size(target)):
            for key in target.get(ids=ids, include=[])["ids"]:
                if not db.execute("SELECT 1 FROM prior WHERE id=?", (key,)).fetchone():
                    raise ValueError("Canonical vector ID belongs to another Media item")
        db.execute(
            "INSERT INTO pending(name, media, collection_id, generation, attempted, prior_count) VALUES (?,?,?,?,?,?)",
            (target.name, media_id, str(target.id), candidate.generation, len(candidate.texts), count),
        )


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
    version = db.execute("PRAGMA user_version").fetchone()[0]
    count = db.execute("SELECT count(*) FROM prior").fetchone()[0]
    if version == 2:
        attempted, expected = db.execute("SELECT attempted, prior_count FROM pending").fetchone()
        if expected != count or attempted < 0:
            raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
        # A torn upsert can leave even the media_id field pointing at a sibling.
        for start in range(0, attempted, size):
            ids = [f"media_{media_id}_chunk_{i}" for i in range(start, min(start + size, attempted))]
            collection.delete(ids=ids)
            if collection.get(ids=ids, include=[])["ids"]:
                raise ChromaStorageError("media_vector_undo_incomplete", retryable=True)
    if not _prior_matches(db, collection, media_id, count):
        while ids := collection.get(where={"media_id": str(media_id)}, limit=size, include=[])["ids"]:
            collection.delete(ids=ids)
            if collection.get(ids=ids, include=[])["ids"]:
                raise ChromaStorageError("media_vector_undo_incomplete", retryable=True)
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
        db.execute("DELETE FROM pending")
        db.execute("DELETE FROM prior")


def recover_media_publication(path: Path, client: Any = None) -> None:
    """Recover the old schema before migration. Strict readers cannot repair it."""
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
        if version not in (1, 2):
            raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
        rows = reader.execute("SELECT name, media, collection_id FROM pending LIMIT 2").fetchall()
        if len(rows) > 1 or (not rows and reader.execute("SELECT 1 FROM prior").fetchone()):
            raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
    if not rows and (version == 2 or client is None):
        return
    if client is None:
        raise ChromaStorageError("media_vector_recovery_required", retryable=True)
    with _database(journal) as db:
        if rows:
            name, media_id, identity = rows[0]
            collection = client.get_collection(name=name)
            if not identity or str(collection.id) != identity:
                raise ChromaStorageError("media_vector_collection_changed", retryable=False)
            _restore(db, collection, media_id)
        _upgrade(db)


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
        db.execute("UPDATE sequence SET value=MAX(value, ?)", (generation,))
        db.execute(
            "INSERT OR REPLACE INTO published(media, generation, chunks, fingerprint, tombstone, deletion_revision) "
            "VALUES (?,?,?,?,?,?)",
            (media_id, generation, len(candidate.texts), fingerprint, tombstone, deletion_revision),
        )
        db.execute("DELETE FROM media_vector_proof WHERE media=?", (media_id,))
        if proof and proof.valid:
            db.execute("INSERT INTO media_vector_proof VALUES (?,?)", (media_id, json.dumps(asdict(proof))))
            db.execute(
                "INSERT INTO committed VALUES (?,?,?,?,?)",
                (proof.job_uuid, media_id, generation, proof.resource_authority, proof.chunks),
            )
        db.execute("DELETE FROM prior")
        db.execute("DELETE FROM pending")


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
    last = db.execute("SELECT generation, chunks, fingerprint FROM published WHERE media=?", (media_id,)).fetchone()
    fence = db.execute("SELECT generation FROM abandoned WHERE media=?", (media_id,)).fetchone()
    if (last and generation < last[0]) or (fence and generation <= fence[0]):
        raise MediaGenerationSuperseded(last[1] if last else 0)
    if candidate.provenance and (
        not manager.is_persistent or generation > db.execute("SELECT value FROM sequence WHERE id=1").fetchone()[0]
    ):
        raise ChromaStorageError("media_vector_unreserved_generation", retryable=False)
    if last and generation == last[0]:
        if last[2] != fingerprint:
            raise ValueError("Generation replay input mismatch")
        verified = verify_generation(candidate, collection)
        if verified.valid:
            row = db.execute("SELECT data FROM media_vector_proof WHERE media=?", (media_id,)).fetchone()
            receipt = VectorProof(**json.loads(row[0])) if row else None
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
                "SELECT 1 FROM published WHERE media=? AND generation=? AND fingerprint=?",
                (media_id, generation, fingerprint),
            ).fetchone()
            pending = db.execute("SELECT 1 FROM pending").fetchone()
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
    """Read the journal for the collection resolved under the caller's storage_access."""
    journal = journal_path(manager.user_chroma_path)
    if not identity or not _journal_exists(journal):
        return {}
    result = {}
    with closing(sqlite3.connect(f"{journal.as_uri()}?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA user_version").fetchone()[0] != 2:
            return {}
        for batch in _pages(ids, _BATCH):
            placeholders = ",".join("?" for _ in batch)
            for mid, generation, chunks, data in db.execute(
                "SELECT p.media, p.generation, p.chunks, v.data FROM published p JOIN media_vector_proof v "
                f"ON p.media=v.media WHERE p.media IN ({placeholders}) AND p.tombstone=0",  # nosec B608
                batch,
            ):
                proof = VectorProof(**json.loads(data))
                if (
                    proof.valid is True
                    and proof.collection_id == identity
                    and proof.media_id == mid
                    and proof.generation == generation
                    and proof.chunks == chunks > 0
                ):
                    result[mid] = proof
    return result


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
            "SELECT 1 FROM published WHERE media=? AND tombstone=1 AND deletion_revision=?",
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
            "INSERT INTO abandoned(media, generation) VALUES (?,?) ON CONFLICT(media) "
            "DO UPDATE SET generation=MAX(generation, excluded.generation)",
            (attempt.media_id, attempt.generation),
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
            _upgrade(db)
            yield db
    else:
        _initialize(memory_db)
        _upgrade(memory_db)
        yield memory_db
