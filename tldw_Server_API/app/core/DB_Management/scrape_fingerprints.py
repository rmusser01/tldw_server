"""Private, bounded SQLite cache for the enhanced scraper's content history."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

LegacyRecords = dict[str, dict[str, str]]


class ScrapeFingerprintStore:
    """Serialize claims across workers without retaining open connections."""

    def __init__(
        self,
        path: Path,
        max_entries: int,
        load_legacy: Callable[[], LegacyRecords | None],
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.path = path
        self._max_entries = max_entries
        self._load_legacy = load_legacy
        self._ready = False

    @contextmanager
    def _transaction(self, owner: str) -> Iterator[sqlite3.Connection]:
        """Lock before checking for a claim, including during first use."""
        if not self._ready:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as conn:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                if not self._ready:
                    self._initialize(conn)
                # A restarted worker may have a smaller limit. Expire old claims
                # before a lookup or refresh can mistake them for live matches.
                conn.execute(
                    """DELETE FROM fingerprints
                       WHERE owner = ? AND sequence <=
                           (SELECT MAX(sequence) FROM fingerprints WHERE owner = ?) - ?""",
                    (owner, owner, self._max_entries),
                )
                yield conn
            self._ready = True

    def _initialize(self, conn: sqlite3.Connection) -> None:
        """Import ownerless history once. An eviction must survive a restart."""
        conn.execute("""CREATE TABLE IF NOT EXISTS fingerprints (
                owner TEXT NOT NULL,
                digest TEXT NOT NULL,
                sequence INTEGER NOT NULL,
                url TEXT NOT NULL,
                title TEXT NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                PRIMARY KEY(owner, digest),
                UNIQUE(owner, sequence)
            )""")
        if conn.execute("PRAGMA user_version").fetchone()[0]:
            return
        legacy = self._load_legacy()
        if legacy is None:
            # A disabled or unreadable pickle may be deliberately migrated later.
            return
        # Legacy JSON preserves insertion order. Later opt-in imports must not
        # displace newer observations recorded while pickle loading was disabled.
        slots = self._max_entries - conn.execute("SELECT COUNT(*) FROM fingerprints WHERE owner = ''").fetchone()[0]
        # Earlier evictions can leave the first live sequence well above 1.
        # Keep legacy entries adjacent so one insertion evicts just one entry.
        sequence = conn.execute("SELECT COALESCE(MIN(sequence) - 1, 0) FROM fingerprints WHERE owner = ''").fetchone()[
            0
        ]
        for digest in reversed(legacy):
            if slots <= 0:
                break
            row = legacy[digest]
            inserted = conn.execute(
                """INSERT INTO fingerprints (owner, digest, sequence, url, title, first_seen, last_seen)
                   VALUES ('', ?, ?, ?, ?, ?, ?) ON CONFLICT(owner, digest) DO NOTHING""",
                (digest, sequence, row["url"], row["title"], row["first_seen"], row["last_seen"]),
            )
            if inserted.rowcount:
                slots -= 1
                sequence -= 1
        conn.execute("PRAGMA user_version = 1")

    def _insert(
        self,
        conn: sqlite3.Connection,
        owner: str,
        digest: str,
        url: str,
        title: str,
        first_seen: str,
        last_seen: str,
    ) -> None:
        """Keep insertion order per owner via the index, without counting history."""
        sequence = conn.execute(
            "SELECT COALESCE(MAX(sequence), 0) + 1 FROM fingerprints WHERE owner = ?",
            (owner,),
        ).fetchone()[0]
        conn.execute(
            """INSERT INTO fingerprints (owner, digest, sequence, url, title, first_seen, last_seen)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (owner, digest, sequence, url, title, first_seen, last_seen),
        )
        conn.execute(
            "DELETE FROM fingerprints WHERE owner = ? AND sequence <= ?",
            (owner, sequence - self._max_entries),
        )

    def check_and_record(self, owner: str, digest: str, url: str, title: str) -> bool:
        """Return whether another URL already claimed this owner's digest."""
        with self._transaction(owner) as conn:
            row = conn.execute(
                "SELECT url FROM fingerprints WHERE owner = ? AND digest = ?",
                (owner, digest),
            ).fetchone()
            now = datetime.now(timezone.utc).isoformat()
            if row is None:
                self._insert(conn, owner, digest, url, title, now, now)
                return False
            conn.execute(
                """UPDATE fingerprints
                   SET last_seen = ?, title = CASE WHEN url = ? THEN ? ELSE title END
                   WHERE owner = ? AND digest = ?""",
                (now, url, title, owner, digest),
            )
            return bool(row[0] != url)

    def lookup(self, owner: str, digest: str) -> dict[str, str] | None:
        """Read a single record, preserving the historical field names."""
        with self._transaction(owner) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT url, title, first_seen, last_seen FROM fingerprints WHERE owner = ? AND digest = ?",
                (owner, digest),
            ).fetchone()
            return dict(row) if row else None

    def update_seen(self, owner: str, digest: str) -> None:
        """Touch a known fingerprint without changing its original URL."""
        with self._transaction(owner) as conn:
            conn.execute(
                "UPDATE fingerprints SET last_seen = ? WHERE owner = ? AND digest = ?",
                (datetime.now(timezone.utc).isoformat(), owner, digest),
            )
