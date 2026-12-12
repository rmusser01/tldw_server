"""Owner-local undo journal and ordered publication of native Chroma media rows."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from loguru import logger

from .chroma_existing_state import media_embedding_revisions
from .chroma_storage_errors import ChromaStorageError
from .db_path_utils import DatabasePaths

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


def publication_journal_identity(chroma_path: Path) -> tuple[int, int]:
    """Identify the original private publication journal without following aliases."""
    info = journal_path(chroma_path).lstat()
    if (
        not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
        or info.st_uid != os.geteuid() or info.st_mode & 0o077
    ):
        raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
    return info.st_dev, info.st_ino


@dataclass(frozen=True)
class MediaPublication:
    """Settled generation and its optional exact native row binding."""

    generation: int
    count: int
    collection_id: str | None = None
    revisions: str | None = None


def read_settled_media_publications(
    chroma_path: Path, media_ids: tuple[int, ...],
) -> tuple[tuple[int, int], dict[int, MediaPublication]]:
    """Read committed generations while the caller holds the Chroma storage session."""
    path = journal_path(chroma_path)
    identity = publication_journal_identity(chroma_path)
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=1)) as db:
        db.execute("BEGIN")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        schema = db.execute(
            "SELECT name,type FROM sqlite_master WHERE name NOT GLOB 'sqlite_*' ORDER BY name LIMIT 6",
        ).fetchall()
        tables = ["pending", "prior", "published", "sequence"]
        if version == 2:
            tables.insert(3, "published_projection")
        if (
            version not in (1, 2)
            or db.execute("PRAGMA journal_mode").fetchone() != ("delete",)
            or schema != [(name, "table") for name in tables]
        ):
            raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
        if db.execute("SELECT 1 FROM pending LIMIT 1").fetchone() or db.execute("SELECT 1 FROM prior LIMIT 1").fetchone():
            raise ChromaStorageError("media_vector_recovery_required", retryable=True)
        sequence = db.execute("SELECT id,value FROM sequence LIMIT 2").fetchall()
        if len(sequence) != 1 or sequence[0][0] != 1 or type(sequence[0][1]) is not int:
            raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
        views = {}
        for media_id in set(media_ids):
            rows = db.execute(
                "SELECT generation,chunks FROM published WHERE media=? LIMIT 2", (media_id,),
            ).fetchall()
            if not rows:
                continue
            if (
                len(rows) != 1 or any(type(value) is not int for value in rows[0])
                or not 1 <= rows[0][0] <= sequence[0][1] or rows[0][1] < 0
            ):
                raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
            generation, count = rows[0]
            binding = _read_publication_projection(db, media_id, generation) if version == 2 else ()
            views[media_id] = MediaPublication(generation, count, *binding)
    if publication_journal_identity(chroma_path) != identity:
        raise ChromaStorageError("vector_source_changed", retryable=True)
    return identity, views


def _read_publication_projection(db: sqlite3.Connection, media_id: int, generation: int) -> tuple[str, ...]:
    row = db.execute(
        "SELECT collection_id,revisions FROM published_projection WHERE media=? AND generation=?",
        (media_id, generation),
    ).fetchone()
    if row is None:
        return ()
    collection, revisions = row
    try:
        if str(UUID(collection)) == collection and re.fullmatch(r"[0-9a-f]{64}", revisions):
            return row
    except (ValueError, TypeError, AttributeError):
        pass
    raise ChromaStorageError("media_vector_journal_invalid", retryable=False)


def _initialize(db: sqlite3.Connection) -> None:
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == 0:
        # Reclaim transient copies of documents and vectors after settlement.
        db.execute("PRAGMA auto_vacuum=FULL")
    if version in (0, 1):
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
            db.execute(
                """CREATE TABLE IF NOT EXISTS published_projection (
                       media INTEGER PRIMARY KEY, generation INTEGER NOT NULL,
                       collection_id TEXT NOT NULL, revisions TEXT NOT NULL
                   )"""
            )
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
        return db.execute("UPDATE sequence SET value=value+1 WHERE id=1 RETURNING value").fetchone()[0]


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


def replace_media_vectors(manager, media_id: int, generation: int, *, texts, embeddings, metadatas, model) -> None:
    """Publish one complete media snapshot under the same lock as search and status."""
    name = f"user_{manager.user_id}_media_embeddings"
    ids = [f"media_{media_id}_chunk_{i}" for i in range(len(texts))]
    current = set(ids)
    with manager.storage_access(), manager.media_publication_database() as db:
        collection = manager.get_or_create_collection(name)
        last = db.execute("SELECT generation, chunks FROM published WHERE media=?", (media_id,)).fetchone()
        if last and generation <= last[0]:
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
                    where={"media_id": str(media_id)},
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
                    ),
                )
                offset += len(keys)
                if len(keys) < _BATCH:
                    break
            identity = str(target.id)
            db.execute("INSERT INTO pending VALUES (?,?,?)", (name, media_id, identity))

        try:
            if texts:
                collection = manager.store_in_chroma(
                    name, texts, embeddings, ids, metadatas, model, before_upsert=save_previous,
                )
            else:
                save_previous(collection)
            prior = db.execute("SELECT id FROM prior")
            while batch := prior.fetchmany(_BATCH):
                obsolete = [key for (key,) in batch if key not in current]
                if obsolete:
                    collection.delete(ids=obsolete)
            projection = None
            if ids and manager.is_persistent:
                try:
                    projection = media_embedding_revisions(manager.user_chroma_path, str(collection.id), media_id, len(ids))
                except (ChromaStorageError, OSError):
                    logger.debug("Media vector publication has no verifiable native row binding")
            with db:
                db.execute("INSERT OR REPLACE INTO published VALUES (?,?,?)", (media_id, generation, len(ids)))
                db.execute("DELETE FROM published_projection WHERE media=?", (media_id,))
                if projection is not None:
                    db.execute(
                        "INSERT INTO published_projection VALUES (?,?,?,?)",
                        (media_id, generation, str(collection.id), projection),
                    )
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
