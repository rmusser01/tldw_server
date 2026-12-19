"""Owner-scoped, restartable retention work on the original Collections output row."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from .backends.base import BackendType
from .Collections_DB import (
    CollectionsDatabase,
    _extract_output_byte_size,
    _is_audiobook_output_type,
    _output_instant,
)


@dataclass
class PurgeState:
    """The original file choice and the evidence required to finish history delivery."""

    token: str
    file: list[int] | str | None
    history: bool = True
    linked_history: bool = False

    @classmethod
    def decode(cls, raw: str) -> PurgeState:
        data = json.loads(raw)
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("token"), str)
            or type(data.get("history")) is not bool
            or type(data.get("linked_history", False)) is not bool
        ):
            raise ValueError("invalid_output_cleanup_state")
        file = data.get("file")
        if (
            file is not None
            and file != "unverified"
            and not (isinstance(file, list) and len(file) == 4 and all(type(x) is int for x in file))
        ):
            raise ValueError("invalid_output_cleanup_file")
        return cls(data["token"], file, data["history"], data.get("linked_history", False))

    def encode(self) -> str:
        fields = asdict(self)
        if not self.linked_history:
            # Preserve the canonical bytes of existing pending rows until a link is observed.
            del fields["linked_history"]
        return json.dumps(fields, separators=(",", ":"))


def pending(db: CollectionsDatabase) -> Iterator[int]:
    """Resume admitted work by ID even when its original selection policy is disabled."""
    limit = CollectionsDatabase.OUTPUT_PURGE_PAGE_SIZE
    after = None
    while True:
        query = "SELECT id FROM outputs WHERE user_id = ? AND purge_state IS NOT NULL"
        params = [db.user_id]
        if after is not None:
            query += " AND id > ?"
            params.append(after)
        rows = db.backend.execute(query + " ORDER BY id LIMIT ?", (*params, limit)).rows
        for row in rows:
            yield row["id"]
        if len(rows) < limit:
            return
        after = rows[-1]["id"]


@contextmanager
def _locked(db: CollectionsDatabase, output_id: int, *, account_usage: bool = False) -> Iterator[tuple[Any, dict | None]]:
    with db.transaction() as connection:
        # Lock all retention decisions for the same owner filename in the same order.
        # SQLite's BEGIN IMMEDIATE already does this. PostgreSQL has independent row locks.
        before = db.backend.execute(
            "SELECT storage_path, type, deleted FROM outputs WHERE user_id=? AND id=?",
            (db.user_id, output_id),
            connection=connection,
        ).first
        if not before:
            yield connection, None
            return
        if account_usage and not before["deleted"] and _is_audiobook_output_type(before["type"]):
            db.lock_audiobook_usage(connection)
        query = (
            "SELECT id, storage_path, retention_until, deleted, deleted_at, metadata_json, type, purge_state, purge_keep_identity "
            "FROM outputs WHERE user_id = ? AND id = ?"
        )
        if db.backend_type == BackendType.POSTGRESQL:
            basename = Path(before["storage_path"]).name.lower()
            db.backend.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(?, 0))",
                (f"tldw-output-purge:{db.user_id}:{basename}",),
                connection=connection,
            )
            query += " FOR UPDATE"
        row = db.backend.execute(query, (db.user_id, output_id), connection=connection).first
        yield connection, row if row and row["storage_path"] == before["storage_path"] else None


def _shared_rows(db: CollectionsDatabase, connection: Any, output_id: int, stored: str) -> list[dict]:
    """Include historical absolute paths as well as current relative filenames."""
    name = Path(stored).name.lower()
    suffix = "%/" + name.replace("^", "^^").replace("%", "^%").replace("_", "^_")
    return db.backend.execute(
        "SELECT id, storage_path, purge_state FROM outputs WHERE user_id=? AND id<>? "
        "AND (LOWER(storage_path)=? OR LOWER(storage_path) LIKE ? ESCAPE '^')",
        (db.user_id, output_id, name, suffix),
        connection=connection,
    ).rows


def _references_file(
    stored: str,
    other: str,
    identity: list[int] | str | None,
    describe: Callable[[str], list[int] | str | None],
) -> bool:
    """Validate a candidate alias using the owner's actual file generation."""
    return isinstance(identity, list) and (stored == other or describe(other) == identity)


def admit(
    db: CollectionsDatabase,
    output_id: int,
    *,
    expected_path: str | None,
    now_iso: str,
    grace_days: int,
    include_retention: bool,
    delete_files: bool,
    describe_file: Callable[[str], list[int] | str | None],
) -> PurgeState | None:
    """Freeze the winning request only if this owner's current row is still due."""
    with _locked(db, output_id, account_usage=True) as (connection, row):
        if not row:
            return None
        if row["purge_state"] is not None:
            state = PurgeState.decode(row["purge_state"])
            if not state.history:
                # Earlier manual admissions skipped linked history. Promote them under
                # the same lock so even an older competing worker loses its stale fence.
                state.history = True
                db.backend.execute(
                    "UPDATE outputs SET purge_state=? WHERE user_id=? AND id=?",
                    (state.encode(), db.user_id, output_id),
                    connection=connection,
                )
            return state
        if expected_path is None or row["storage_path"] != expected_path:
            return None
        now = _output_instant(now_iso)
        if now is None:
            raise ValueError("invalid_output_purge_time")
        expiry = _output_instant(row["retention_until"]) if include_retention else None
        deleted = _output_instant(row["deleted_at"]) if row["deleted"] else None
        if not ((expiry is not None and expiry <= now) or (deleted is not None and (now - deleted).days >= grace_days)):
            return None
        # Keep requests transfer their decision to existing co-owners of these exact
        # bytes, even when the keeping row finishes before another worker unlinks.
        shared = [] if delete_files else _shared_rows(db, connection, output_id, expected_path)
        size = (
            _extract_output_byte_size(row["metadata_json"])
            if not row["deleted"] and _is_audiobook_output_type(row["type"])
            else 0
        )
        file = describe_file(expected_path) if delete_files or shared or size is None else None
        if size is None:
            if file == "unverified":
                raise ValueError("audiobook_output_size_unavailable")
            size = file[2] if isinstance(file, list) else 0
        for other in shared:
            if _references_file(expected_path, other["storage_path"], file, describe_file):
                db.backend.execute(
                    "UPDATE outputs SET purge_keep_identity=? WHERE user_id=? AND id=?",
                    (json.dumps(file), db.user_id, other["id"]),
                    connection=connection,
                )
        state = PurgeState(uuid4().hex, file if delete_files else None)
        db.backend.execute(
            "UPDATE outputs SET deleted=TRUE, deleted_at=NULL, retention_until=NULL, purge_state=? "
            "WHERE user_id=? AND id=?",
            (state.encode(), db.user_id, output_id),
            connection=connection,
        )
        if size:
            db.update_audiobook_output_usage(-size, connection=connection)
        return state


def finish_file(
    db: CollectionsDatabase,
    output_id: int,
    state: PurgeState,
    resolve_file: Callable[[str, list[int] | str], bool],
    describe_file: Callable[[str], list[int] | str | None],
) -> bool:
    """Serialize file disposal and its acknowledgement across competing sweepers."""
    with _locked(db, output_id) as (connection, row):
        if not row or row["purge_state"] != state.encode() or state.file is None:
            return False

        retained = isinstance(state.file, list) and row["purge_keep_identity"] == json.dumps(state.file)
        if not retained:
            for other in _shared_rows(db, connection, output_id, row["storage_path"]):
                if not _references_file(row["storage_path"], other["storage_path"], state.file, describe_file):
                    continue
                if other["purge_state"] is None:
                    retained = True
                    break
                # Only one pending deleter is responsible if every reference is being
                # removed. A worker that already released the file transfers that duty.
                if other["id"] > output_id and PurgeState.decode(other["purge_state"]).file == state.file:
                    retained = True
                    break
        removed = False if retained else resolve_file(row["storage_path"], state.file)
        state.file = None
        db.backend.execute(
            "UPDATE outputs SET purge_state=? WHERE user_id=? AND id=?",
            (state.encode(), db.user_id, output_id),
            connection=connection,
        )
    return removed


def confirm_history_owner(db: CollectionsDatabase, output_id: int, state: PurgeState, watermark: int) -> bool:
    """Fence the delivery and remember a live link before it can be lost during an outage."""
    if watermark and not state.linked_history:
        previous = state.encode()
        state.linked_history = True
        return (
            db.backend.execute(
                "UPDATE outputs SET purge_state=? WHERE user_id=? AND id=? AND purge_state=?",
                (state.encode(), db.user_id, output_id, previous),
            ).rowcount
            == 1
        )
    return bool(
        db.backend.execute(
            "SELECT 1 FROM outputs WHERE user_id=? AND id=? AND purge_state=?",
            (db.user_id, output_id, state.encode()),
        ).first
    )


def finish(db: CollectionsDatabase, output_id: int, state: PurgeState) -> bool:
    """Count only a deletion won by this exact request after its external effects."""
    if state.file is not None:
        return False
    result = db.backend.execute(
        "DELETE FROM outputs WHERE user_id=? AND id=? AND purge_state=?",
        (db.user_id, output_id, state.encode()),
    )
    return result.rowcount == 1
