"""Recoverable Chroma and transactional PostgreSQL publication of generated media vectors."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
from contextlib import closing, contextmanager, suppress
from pathlib import Path

from .chroma_storage_errors import ChromaStorageError
from .db_path_utils import DatabasePaths

_BATCH = 128


class MediaVectorConflict(ValueError):
    """An unrelated row already occupies a generated chunk ID."""


def is_generated_media_chunk(key: str, meta: dict | None, media_id: int) -> bool:
    """Require both the deterministic ID and the generating endpoint's metadata."""
    if (
        not isinstance(meta, dict)
        or meta.get("source") != "media_db"
        or type(meta.get("media_id")) is not int
        or meta["media_id"] != media_id
    ):
        return False
    index = meta.get("chunk_index")
    return type(index) is int and index >= 0 and key == f"media_{media_id}_chunk_{index}"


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
    if db.execute("PRAGMA user_version").fetchone()[0] == 0:
        # Reclaim transient copies of documents and vectors after settlement.
        db.execute("PRAGMA auto_vacuum=FULL")
        with db:
            db.execute("BEGIN IMMEDIATE")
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
    if db.execute("PRAGMA user_version").fetchone()[0] == 1:
        # Existing worker journals have no incoming IDs and keep their original recovery semantics.
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS refresh_ids (id TEXT PRIMARY KEY)")
            db.execute("PRAGMA user_version=2")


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
        yield MediaGenerationSuperseded(row[1]).result if row and row[0] > generation else None


def _restore(db, collection, media_id: int) -> None:
    # The StorageSession excludes every native reader until all pages are back.
    if db.execute("SELECT 1 FROM refresh_ids LIMIT 1").fetchone():
        # A user store may also hold manual vectors or imports with matching media_id.
        incoming = db.execute("SELECT id FROM refresh_ids")
        while page := incoming.fetchmany(_BATCH):
            collection.delete(ids=[key for (key,) in page])
    else:
        collection.delete(where={"media_id": str(media_id)})
    rows = db.execute("SELECT id, data FROM prior ORDER BY id")
    while page := rows.fetchmany(_BATCH):
        documents, embeddings, metadatas = zip(*(json.loads(data) for _, data in page), strict=True)
        collection.upsert(
            ids=[key for key, _ in page],
            documents=list(documents),
            embeddings=list(embeddings),
            metadatas=list(metadatas),
        )
    with db:
        db.execute("DELETE FROM pending")
        db.execute("DELETE FROM prior")
        db.execute("DELETE FROM refresh_ids")


def recover_media_publication(path: Path, client=None) -> None:
    """Run once per native SDK lifetime. Read-only sessions must never expose a partial write."""
    journal = journal_path(path)
    try:
        mode = journal.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISREG(mode):
        raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
    with closing(sqlite3.connect(f"{journal.as_uri()}?mode=ro", uri=True)) as reader:
        if reader.execute("PRAGMA user_version").fetchone()[0] == 0:
            return
        pending = reader.execute("SELECT name, media, collection_id FROM pending").fetchone()
    if pending:
        if client is None:
            raise ChromaStorageError("media_vector_recovery_required", retryable=True)
        with _database(journal) as db:
            collection = client.get_collection(name=pending[0])
            if pending[2] is not None and str(collection.id) != pending[2]:
                raise ChromaStorageError("media_vector_collection_changed", retryable=False)
            _restore(db, collection, pending[1])


def media_embedding_collection(user_id: str) -> str:
    """Name the owner's shared collection for generated Media chunks."""
    return f"user_{user_id}_media_embeddings"


def delete_media_vector_ids(collection, ids: list[str]) -> None:
    """Delete an explicit batch in the caller's locked, existing collection."""
    if ids:
        collection.delete(ids=ids)


def replace_media_vectors(
    manager, media_id: int, generation: int | None, *, texts, embeddings, metadatas, model,
    store_name: str | None = None, chunk_ids: list[str] | None = None,
) -> None:
    """Publish one complete media snapshot under the same lock as search and status."""
    refresh = store_name is not None
    if refresh:
        if not chunk_ids or generation is not None:
            raise ValueError("Expected a nonempty vector store refresh")
        name, ids = store_name, chunk_ids
    else:
        if generation is None:
            raise ValueError("Missing worker generation")
        name = media_embedding_collection(manager.user_id)
        ids = [f"media_{media_id}_chunk_{i}" for i in range(len(texts))]
    current = set(ids)
    with manager.storage_access(), manager.media_publication_database() as db:
        if refresh:
            collection = manager.get_existing_collection_strict(name)
            last = None
        else:
            collection = manager.get_or_create_collection(name)
            last = db.execute("SELECT generation, chunks FROM published WHERE media=?", (media_id,)).fetchone()
        if last and generation is not None and generation <= last[0]:
            if generation == last[0] and len(ids) == last[1]:
                return
            raise MediaGenerationSuperseded(last[1])
        armed = False

        def save_previous(target):
            nonlocal armed
            with db:
                snapshot(target)
            armed = True

        def snapshot(target):
            offset = 0
            while True:
                page = target.get(
                    where={"media_id": media_id if refresh else str(media_id)},
                    limit=_BATCH,
                    offset=offset,
                    include=["documents", "embeddings", "metadatas"],
                )
                keys = page["ids"]
                if not keys:
                    break
                db.executemany(
                    "INSERT INTO prior VALUES (?,?)",
                    (
                        (key, json.dumps([doc, list(map(float, vec)), meta]))
                        for key, doc, vec, meta in zip(
                            keys, page["documents"], page["embeddings"], page["metadatas"], strict=True
                        )
                        if not refresh or is_generated_media_chunk(key, meta, media_id)
                    ),
                )
                offset += len(keys)
                if len(keys) < _BATCH:
                    break
            if refresh:
                prior_ids = {key for (key,) in db.execute("SELECT id FROM prior")}
                # An ID collision can be outside the metadata filter, even without any metadata.
                for start in range(0, len(ids), _BATCH):
                    page_ids = ids[start:start + _BATCH]
                    if set(target.get(ids=page_ids, include=[])["ids"]) - prior_ids:
                        raise MediaVectorConflict("A generated chunk ID belongs to an unrelated vector")
                db.executemany("INSERT INTO refresh_ids VALUES (?)", ((key,) for key in ids))
            identity = str(target.id)
            db.execute("INSERT INTO pending VALUES (?,?,?)", (name, media_id, identity))

        try:
            if refresh:
                for start in range(0, len(ids), _BATCH):
                    page = slice(start, start + _BATCH)
                    collection = manager.store_in_chroma(
                        name, texts[page], embeddings[page], ids[page], metadatas[page], model,
                        before_upsert=save_previous if start == 0 else None,
                    )
            elif texts:
                manager.store_in_chroma(name, texts, embeddings, ids, metadatas, model, before_upsert=save_previous)
            else:
                save_previous(collection)
            prior = db.execute("SELECT id FROM prior")
            while batch := prior.fetchmany(_BATCH):
                obsolete = [key for (key,) in batch if key not in current]
                delete_media_vector_ids(collection, obsolete)
            with db:
                if refresh:
                    db.execute("DELETE FROM refresh_ids")
                else:
                    db.execute("INSERT OR REPLACE INTO published VALUES (?,?,?)", (media_id, generation, len(ids)))
                db.execute("DELETE FROM prior")
                db.execute("DELETE FROM pending")
        except BaseException:
            if armed:
                try:
                    # A commit error can be ambiguous. Never delete a committed
                    # replacement if its undo record has already been cleared.
                    if db.execute("SELECT 1 FROM pending").fetchone():
                        _restore(db, manager.get_collection(name), media_id)
                except BaseException:
                    manager.require_media_recovery()
                    raise
            raise


@contextmanager
def publication_database(chroma_path: Path, memory_db: sqlite3.Connection | None):
    """Explicit stubs use their own process-local state, just like their index."""
    if memory_db is None:
        with _database(journal_path(chroma_path)) as db:
            yield db
    else:
        _initialize(memory_db)
        yield memory_db


def replace_pg_store_media_vectors(conn, table: str, media_id: int, ids, vectors, documents, metadatas) -> None:
    """Serialize a refresh with competing writes and commit its exact ID changes together."""
    if not re.fullmatch(r"[a-zA-Z0-9_]+", table):
        raise ValueError("Invalid vector store table")
    current = set(ids)
    try:
        with conn.cursor() as cursor:
            cursor.execute(f"LOCK TABLE {table} IN SHARE ROW EXCLUSIVE MODE")
            cursor.execute(
                f"SELECT id, metadata FROM {table} WHERE metadata->>'media_id' = %s OR id = ANY(%s)",  # nosec B608
                (str(media_id), ids),
            )
            obsolete = []
            for key, meta in cursor:
                if is_generated_media_chunk(key, meta, media_id):
                    if key not in current:
                        obsolete.append(key)
                elif key in current:
                    raise MediaVectorConflict("A generated chunk ID belongs to an unrelated vector")
            cursor.executemany(
                f"INSERT INTO {table} (id, content, metadata, embedding) VALUES (%s, %s, %s, %s) "  # nosec B608
                "ON CONFLICT (id) DO UPDATE SET content=EXCLUDED.content, metadata=EXCLUDED.metadata, "
                "embedding=EXCLUDED.embedding",
                [
                    (key, doc, json.dumps(meta), vec)
                    for key, doc, meta, vec in zip(ids, documents, metadatas, vectors, strict=True)
                ],
            )
            if obsolete:
                cursor.execute(f"DELETE FROM {table} WHERE id = ANY(%s)", (obsolete,))  # nosec B608
        conn.commit()
    except BaseException:
        with suppress(Exception):
            conn.rollback()
        raise
