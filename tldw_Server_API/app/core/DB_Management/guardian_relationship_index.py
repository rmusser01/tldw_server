"""Rebuildable dependent-to-owner pointers. Relationship state lives only with the guardian."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from tldw_Server_API.app.core.DB_Management.db_path_utils import (
    DatabasePaths,
    resolve_trusted_database_path,
)
from tldw_Server_API.app.core.DB_Management.sqlite_policy import (
    configure_sqlite_connection,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Guardian_DB import GuardianDB, GuardianRelationship


def _index_path() -> Path:
    path = DatabasePaths.resolve_user_db_base_dir() / "guardian_relationship_index.db"
    if path.is_symlink():
        raise ValueError("Guardian relationship index must be a regular database")
    return resolve_trusted_database_path(path, label="guardian relationship index")


def _personal_store(uid: str) -> Path | None:
    if not (uid.isascii() and uid.isdecimal() and len(uid) <= 19 and int(uid) > 0):
        return None
    path = DatabasePaths.resolve_guardian_db_path(int(uid))
    if path.is_symlink() or path.parent.is_symlink():
        return None
    return path


@contextmanager
def _index() -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(str(_index_path()), timeout=10, isolation_level=None)) as conn:
        configure_sqlite_connection(conn)
        conn.execute(
            """CREATE TABLE IF NOT EXISTS participants (
                dependent TEXT NOT NULL, relationship TEXT NOT NULL, guardian TEXT NOT NULL,
                PRIMARY KEY (dependent, relationship)
            )"""
        )
        yield conn


def backfill_owner(owner_id: int) -> None:
    """Repair pointers for a named owner without enumerating account directories."""
    path = _personal_store(str(owner_id))
    if not path or not path.is_file():
        raise FileNotFoundError("Guardian DB does not exist")
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as source:
        rows = source.execute(
            """SELECT dependent_user_id, id, guardian_user_id
               FROM guardian_relationships WHERE guardian_user_id = ?""",
            (str(owner_id),),
        ).fetchall()
    _repair_pointers(rows)


def _repair_pointers(rows: list[tuple[str, str, str]]) -> None:
    if not rows:
        return
    with _index() as index, index:
        missing = [
            row
            for row in rows
            if not index.execute(
                "SELECT 1 FROM participants WHERE dependent = ? AND relationship = ?",
                row[:2],
            ).fetchone()
        ]
        if missing:
            index.execute("BEGIN")
            index.executemany("INSERT OR IGNORE INTO participants VALUES (?, ?, ?)", missing)


def guardian_relationships(db: GuardianDB, uid: str, status: str | None = None) -> list[GuardianRelationship]:
    """Repair historical pointers on owner access, including rows omitted by filters."""
    rels = db.get_relationships_for_guardian(uid)
    if rels and _personal_store(uid) == Path(db.db_path):
        _repair_pointers([(rel.dependent_user_id, rel.id, uid) for rel in rels])
    return [rel for rel in rels if not status or rel.status == status]


def register_relationship(conn: sqlite3.Connection, db_path: str, rel: GuardianRelationship) -> None:
    """Include the pointer in the pending insert transaction for canonical owner stores."""
    if _personal_store(rel.guardian_user_id) != Path(db_path):
        return
    with _index():
        conn.execute("ATTACH DATABASE ? AS discovery", (str(_index_path()),))
    conn.execute(
        "INSERT INTO discovery.participants VALUES (?, ?, ?)",
        (rel.dependent_user_id, rel.id, rel.guardian_user_id),
    )


def _indexed_owners_for_user(uid: str, relationship_id: str | None = None) -> list[tuple[str, str]]:
    if _personal_store(uid) is None:
        return []
    path = _index_path()
    if not path.is_file():
        return []
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as index:
        if relationship_id is None:
            return index.execute(
                "SELECT relationship, guardian FROM participants WHERE dependent = ?", (uid,)
            ).fetchall()
        return index.execute(
            """SELECT relationship, guardian FROM participants
               WHERE dependent = ? AND relationship = ?""",
            (uid, relationship_id),
        ).fetchall()


def _indexed_owners(db: GuardianDB | None, uid: str, relationship_id: str | None) -> list[tuple[str, str]]:
    if db is not None and _personal_store(uid) != Path(db.db_path):
        return []
    return _indexed_owners_for_user(uid, relationship_id)


def has_indexed_relationships_for_user_id(uid: str | int) -> bool:
    return bool(_indexed_owners_for_user(str(uid), None))


def has_indexed_relationships(db: GuardianDB | None, uid: str) -> bool:
    return bool(_indexed_owners(db, uid, None))


def participant_relationships(
    db: GuardianDB | None, uid: str, *, relationship_id: str | None = None, status: str | None = None
) -> list[tuple[GuardianDB, GuardianRelationship]]:
    """Prefer a validated guardian row over any legacy local copy, including on revocation."""
    from tldw_Server_API.app.core.DB_Management.guardian_db_resolver import (
        resolve_existing_guardian_db_for_user_id,
    )

    matches: dict[str, tuple[GuardianDB, GuardianRelationship]] = {}
    if db is not None:
        if relationship_id is None:
            for local in db.get_relationships_for_dependent(uid):
                matches[local.id] = (db, local)
        else:
            candidate = db.get_relationship(relationship_id)
            if candidate and uid in (candidate.guardian_user_id, candidate.dependent_user_id):
                matches[candidate.id] = (db, candidate)

    for rid, guardian in _indexed_owners(db, uid, relationship_id):
        matches.pop(rid, None)
        if _personal_store(guardian) is None:
            continue
        try:
            owner = resolve_existing_guardian_db_for_user_id(guardian)
        except FileNotFoundError:
            continue
        rel = owner.get_relationship(rid)
        if rel and rel.guardian_user_id == guardian and rel.dependent_user_id == uid:
            matches[rid] = (owner, rel)

    return sorted(
        (pair for pair in matches.values() if not status or pair[1].status == status),
        key=lambda pair: pair[1].created_at,
        reverse=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Index legacy relationships for named Guardian owners")
    parser.add_argument("owners", type=int, nargs="+")
    for owner_id in parser.parse_args().owners:
        backfill_owner(owner_id)
