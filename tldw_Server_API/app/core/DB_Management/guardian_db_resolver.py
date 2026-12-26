"""
Guardian DB resolution helpers shared by core and API layers.
"""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from typing import Any

from tldw_Server_API.app.core.DB_Management.Guardian_DB import GuardianDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths, resolve_trusted_database_path
from tldw_Server_API.app.core.exceptions import StoragePathValidationError


def coerce_guardian_storage_user_id(raw_user_id: object) -> int:
    """Normalize user IDs to the integer storage key used for guardian DB paths.

    Accepts ``int`` and non-empty ``str`` values that are convertible to ``int``.
    All other types (``None``, ``bool``, ``float``, empty strings, arbitrary
    objects) are rejected with a ``ValueError`` so that invalid or
    non-canonical user IDs never silently map to a real storage key.
    """
    # Reject None, booleans (bool is a subclass of int in Python), floats,
    # and any non-string/non-int type outright.
    if raw_user_id is None or isinstance(raw_user_id, bool):
        raise ValueError(
            f"Invalid guardian user ID: {raw_user_id!r} (type {type(raw_user_id).__name__})"
        )

    if isinstance(raw_user_id, int):
        return raw_user_id

    if isinstance(raw_user_id, str):
        stripped = raw_user_id.strip()
        if not stripped:
            raise ValueError("Invalid guardian user ID: empty or blank string")
        try:
            return int(stripped)
        except (ValueError, TypeError):
            raise ValueError(
                f"Invalid guardian user ID: string {raw_user_id!r} is not a valid integer"
            ) from None

    raise ValueError(
        f"Invalid guardian user ID: unsupported type {type(raw_user_id).__name__} ({raw_user_id!r})"
    )


def resolve_guardian_db_for_user_id(user_id: object) -> GuardianDB:
    """Return a GuardianDB instance bound to the provided user ID."""
    storage_user_id = coerce_guardian_storage_user_id(user_id)
    db_path = DatabasePaths.get_guardian_db_path(storage_user_id)
    # lgtm[py/path-injection] storage_user_id is coerced to int before path resolution.
    return GuardianDB(str(db_path))


def resolve_existing_guardian_db_for_user_id(user_id: object) -> GuardianDB:
    """Return an existing GuardianDB for ``user_id`` without creating storage."""
    storage_user_id = coerce_guardian_storage_user_id(user_id)
    db_path = DatabasePaths.resolve_guardian_db_path(storage_user_id)
    # lgtm[py/path-injection] storage_user_id is coerced to int before path resolution.
    if not db_path.parent.is_dir() or not db_path.is_file():
        raise FileNotFoundError("Guardian DB does not exist")
    # lgtm[py/path-injection] storage_user_id is coerced to int before path resolution.
    return GuardianDB(str(db_path))


def resolve_household_invite(token: str) -> tuple[GuardianDB, dict[str, Any]] | None:
    """Verify an issued owner.id.nonce link before opening a writable GuardianDB."""
    match = re.fullmatch(r"([0-9]{1,19})[.]([0-9a-f]{16})[.][0-9a-f]{16}", token)
    if not match:
        return None
    owner, invite_id = match.groups()
    storage_id = coerce_guardian_storage_user_id(owner)
    if storage_id < 1:
        return None

    try:
        path = resolve_trusted_database_path(
            DatabasePaths.resolve_guardian_db_path(storage_id), label="guardian database"
        )
        if not path.is_file():
            return None
        # GuardianDB initializes and migrates on construction. Probe by primary key
        # first, keeping the original owner spelling for previously issued links.
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=1)) as conn:
            found = conn.execute(
                """SELECT 1 FROM guardian_household_member_invites AS i
                   JOIN guardian_household_drafts AS h ON h.id = i.household_draft_id
                   WHERE i.id = ? AND i.invite_token = ? AND h.owner_user_id = ?""",
                (invite_id, token, owner),
            ).fetchone()
        if not found:
            return None
        db = GuardianDB(str(path))
        invite = db.get_household_member_invite(invite_id)
    except (OSError, sqlite3.Error, StoragePathValidationError, ValueError):
        return None
    # Confirm the writable read still refers to the same link as the probe.
    if not invite or invite["invite_token"] != token:
        return None
    return db, invite
