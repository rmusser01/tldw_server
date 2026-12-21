"""Locked, owner-bound reads of native Library originals shared by Media and Research."""

from __future__ import annotations

import stat
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from tldw_Server_API.app.core.Utils.sync_wire.media_original_contract import (
    attachment_identity,
    fingerprint,
    validate_record,
)

from .db_path_utils import DatabasePaths


class MediaOwnerMismatch(Exception):
    """The current database actor cannot read the requested Library."""


class _PostgresSession:
    """Use the native Media connection adapter and enforce the same actor as the request."""

    def __init__(self, db, raw, user):
        self.db, self.raw = db, raw
        if raw.execute("SELECT current_setting('app.current_user_id',true) AS actor").fetchone()["actor"] != user:
            raise MediaOwnerMismatch("Library owner and content session differ.")
        raw.execute("SELECT pg_advisory_xact_lock(hashtextextended('tldw-media-original/'||%s,0))", (user,))

    def execute(self, sql, params=()):
        return self.db._execute_with_connection(self.raw, sql, params)


@contextmanager
def owner_session(db, user):
    with db.transaction() as raw:
        yield _PostgresSession(db, raw, user) if db.backend_type.name == "POSTGRESQL" else raw


def device_selected(conn, user, dataset, device) -> bool:
    return bool(
        (
            isinstance(conn, _PostgresSession)
            or conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='media_original_enrollments'"
            ).fetchone()
        )
        and conn.execute(
            "SELECT 1 FROM media_original_enrollments WHERE user_id=? AND dataset=? AND device=?",
            (user, dataset, device),
        ).fetchone()
    )


def imported_root(user: str, media_id: int, uid: str, key: str) -> Path | None:
    """Verify the key's owner and row. Managed keys use the configured storage backend."""
    if not isinstance(key, str) or "\\" in key or "\x00" in key:
        raise ValueError("Unowned original file")
    parts = PurePosixPath(key).parts
    if "/".join(parts) != key or any(p in (".", "..") for p in parts):
        raise ValueError("Unowned original file")
    if len(parts) == 4 and parts[:2] == (user, "media") and parts[2] in (str(media_id), "sync-" + uid):
        return None
    if len(parts) == 3 and parts[:2] == ("imported_media", f"media_{media_id}"):
        return DatabasePaths.resolve_user_base_directory(user).resolve()
    raise ValueError("Unowned original file")


def checked_path(root: Path, key: str) -> Path:
    """A validated native key must never traverse a link to another row or tenant."""
    candidate = root.joinpath(*PurePosixPath(key).parts)
    if candidate.resolve() != candidate:
        raise ValueError("Unowned original file")
    return candidate


def entry(conn, user: str, uid: str):
    event = conn.execute(
        "SELECT seq,personal,purged FROM media_original_events WHERE media_uuid=? ORDER BY seq DESC LIMIT 1", (uid,)
    ).fetchone()
    if event is None:
        return None
    seq = event["seq"]
    row = conn.execute(
        """SELECT * FROM Media WHERE uuid=? AND COALESCE(visibility,'personal')='personal' AND org_id IS NULL AND team_id IS NULL
                      AND system_operation_id IS NULL AND (CAST(owner_user_id AS TEXT)=? OR
                      (owner_user_id IS NULL AND (? OR client_id=?)))""",
        (uid, user, not isinstance(conn, _PostgresSession), user),
    ).fetchone()
    if not event["personal"]:
        return None
    if row is None or row["deleted"]:
        if row is None and not event["purged"]:
            return None
        record: dict[str, object] = {"media_uuid": uid, "state": "purged"}
        key = None
    else:
        file = conn.execute(
            """SELECT * FROM MediaFiles WHERE media_id=? AND file_type='original' AND NOT deleted
                            ORDER BY id DESC LIMIT 1""",
            (row["id"],),
        ).fetchone()
        if file is None:
            return None
        mime = file["mime_type"] or "application/octet-stream"
        digest = "sha256:" + str(file["checksum"] or "").removeprefix("sha256:")
        original = {
            "filename": file["original_filename"],
            "content_type": mime,
            "size_bytes": file["file_size"],
            "payload_hash": digest,
            "attachment_id": attachment_identity(uid, digest, mime),
        }
        record = {
            "media_uuid": uid,
            "state": "trash" if row["is_trash"] else "active",
            "title": row["title"],
            "author": row["author"] or None,
            "media_type": row["type"],
            "original": original,
        }
        key = file["storage_path"]
        root = imported_root(user, row["id"], uid, key) or DatabasePaths.resolve_file_storage_root()
        path = checked_path(root, key)
        try:
            status = path.stat()
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1 or status.st_size != original["size_bytes"]:
            return None
    validate_record(record)
    entry = {"seq": seq, "record": record}
    return {**entry, "head": fingerprint(entry)}, key, row["id"] if row else None
