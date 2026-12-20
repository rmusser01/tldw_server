"""SQLite storage for the standard RAG security audit."""

from __future__ import annotations

import gzip
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Iterable
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from loguru import logger

_INSERT = """INSERT INTO audit_log
    (id, timestamp, user_id, action, resource, sensitivity, pii_detected, access_granted, metadata)
    VALUES (:id, :timestamp, :user_id, :action, :resource, :sensitivity, :pii_detected, :access_granted, :metadata)"""
_STORAGE_ERRORS = (sqlite3.Error, OSError, ValueError, RuntimeError)


class RagSecurityAuditStore:
    """Keep writers on the same live file and serialize maintenance across processes."""

    def __init__(self, db_path: str, max_size_mb: int, max_age_days: int, interval: int):
        self.path = Path(db_path)
        self.max_bytes = max_size_mb * 1024 * 1024
        self.max_age_days = max_age_days
        self.interval = interval

    def _state(self, conn: sqlite3.Connection) -> tuple[float, bool]:
        """Initialize legacy or new files once, under a SQLite writer transaction."""
        if not conn.execute("SELECT 1 FROM sqlite_schema WHERE name='rag_audit_maintenance'").fetchone():
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            conn.execute("""CREATE TABLE IF NOT EXISTS audit_log (
                id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, user_id TEXT NOT NULL,
                action TEXT NOT NULL, resource TEXT NOT NULL, sensitivity TEXT NOT NULL,
                pii_detected TEXT, access_granted INTEGER, metadata TEXT,
                created_at REAL DEFAULT (unixepoch()))""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_user ON audit_log(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_log(timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_log(action)")
            conn.execute("""CREATE TABLE IF NOT EXISTS rag_audit_maintenance (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), last_checked REAL NOT NULL, archived INTEGER NOT NULL)""")
            conn.execute("INSERT OR IGNORE INTO rag_audit_maintenance VALUES (1, ?, 0)", (time.time(),))
        checked, archived = conn.execute(
            "SELECT last_checked, archived FROM rag_audit_maintenance WHERE singleton=1"
        ).fetchone()
        return checked, bool(archived)

    def append(self, rows: Iterable[dict[str, Any]]) -> None:
        """Commit a page atomically, streaming the bindings into SQLite."""
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            last_checked, _ = self._state(conn)
            conn.executemany(_INSERT, rows)
        self._maintain_if_due(last_checked)

    def read(self, user_id: str | None, start: datetime | None, end: datetime | None, limit: int) -> list[dict]:
        """Read the active audit trail after giving due maintenance a turn."""
        sql = "SELECT * FROM audit_log WHERE 1=1"
        args: list[Any] = []
        if user_id is not None:
            sql += " AND user_id = ?"
            args.append(user_id)
        if start:
            sql += " AND timestamp >= ?"
            args.append(start.isoformat())
        if end:
            sql += " AND timestamp <= ?"
            args.append(end.isoformat())
        with closing(sqlite3.connect(self.path)) as conn:
            with conn:
                last_checked, _ = self._state(conn)
            self._maintain_if_due(last_checked)
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute(sql + " ORDER BY timestamp DESC LIMIT ?", [*args, limit])]

    def _maintain_if_due(self, last_checked: float) -> None:
        if time.time() - last_checked < self.interval:
            return
        try:
            self._maintain()
        except _STORAGE_ERRORS as exc:
            logger.error("Error checking audit maintenance: {}", type(exc).__name__)

    def _maintain(self) -> None:
        """Recheck the interval under a write lock and preserve the active inode on rotation."""
        archive = None
        deleted = 0
        with closing(sqlite3.connect(self.path)) as conn:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                last_checked, archived = self._state(conn)
                now = time.time()
                if now - last_checked < self.interval:
                    return
                cutoff = (datetime.fromtimestamp(now) - timedelta(days=self.max_age_days)).isoformat()
                rotation_cutoff = max(cutoff, (datetime.fromtimestamp(now) - timedelta(days=30)).isoformat())
                # A file containing only recent rows cannot shrink by rotating again.
                page_count = conn.execute("PRAGMA page_count").fetchone()[0]
                page_size = conn.execute("PRAGMA page_size").fetchone()[0]
                if page_count * page_size > self.max_bytes and (
                    not archived
                    or conn.execute(
                        "SELECT 1 FROM audit_log WHERE timestamp < ? LIMIT 1", (rotation_cutoff,)
                    ).fetchone()
                ):
                    try:
                        archive = self._archive()
                    except _STORAGE_ERRORS as exc:
                        logger.error("Error rotating audit log: {}", type(exc).__name__)
                        conn.execute("UPDATE rag_audit_maintenance SET last_checked=? WHERE singleton=1", (now,))
                        return
                    archived = True
                    cutoff = rotation_cutoff
                try:
                    deleted = conn.execute("DELETE FROM audit_log WHERE timestamp < ?", (cutoff,)).rowcount
                except sqlite3.Error as exc:
                    logger.error("Error deleting old audit records: {}", type(exc).__name__)
                conn.execute(
                    "UPDATE rag_audit_maintenance SET last_checked=?, archived=? WHERE singleton=1", (now, archived)
                )
            if deleted:
                try:
                    self._compact(conn)
                except _STORAGE_ERRORS as exc:
                    logger.warning("Error compacting audit log: {}", type(exc).__name__)
        if archive is not None:
            try:
                self._compress(archive)
            except _STORAGE_ERRORS as exc:
                logger.warning("Error compressing audit archive: {}", type(exc).__name__)

    def _archive(self) -> Path:
        from .DB_Backups import backup_sqlite_database_file

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = self.path.with_name(f"{self.path.name}.{timestamp}.{uuid4().hex}.archive")
        return backup_sqlite_database_file(self.path, target)

    @staticmethod
    def _compact(conn: sqlite3.Connection) -> None:
        conn.execute("VACUUM")

    @staticmethod
    def _compress(archive: Path) -> None:
        """Publish complete compressed bytes before removing the valid raw snapshot."""
        with tempfile.TemporaryDirectory(prefix=".rag-audit-", dir=archive.parent) as staging:
            compressed = Path(staging) / "archive.gz"
            compressed.touch(mode=0o600)
            with archive.open("rb") as source, gzip.open(compressed, "wb") as target:
                shutil.copyfileobj(source, target, length=65536)
            compressed.replace(f"{archive}.gz")
        archive.unlink()
