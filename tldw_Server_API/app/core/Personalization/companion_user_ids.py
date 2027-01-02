from __future__ import annotations

"""Helpers for resolving companion storage IDs from logical user identities."""

import hashlib
import hmac
import sqlite3
from pathlib import Path

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Personalization_DB import OWNER_TABLES, PersonalizationDB

_COMPANION_STORAGE_ID_NAMESPACE = b"tldw-companion-storage-user-id"


def _normalized_raw_user_id(user_id: str | int) -> str:
    raw = str(user_id).strip()
    if not raw:
        raise ValueError("user_id must not be empty")
    return raw


def resolve_companion_storage_user_id(user_id: str | int) -> str:
    """Return the stable storage key used for companion personalization DB paths."""
    raw = _normalized_raw_user_id(user_id)
    try:
        return str(int(raw))
    except (TypeError, ValueError):
        digest = hmac.digest(
            _COMPANION_STORAGE_ID_NAMESPACE,
            raw.encode("utf-8"),
            "sha256",
        )
        storage_id = int.from_bytes(digest[:16], byteorder="big", signed=False)
        if storage_id <= 0:
            storage_id = int.from_bytes(digest, byteorder="big", signed=False)
        return str(storage_id)


def _legacy_companion_hmac32_storage_user_id(raw_user_id: str) -> str:
    digest = hmac.digest(
        _COMPANION_STORAGE_ID_NAMESPACE,
        raw_user_id.encode("utf-8"),
        "sha256",
    )
    return str(int.from_bytes(digest[:4], byteorder="big", signed=False))


def _legacy_api_sha1_32_storage_user_id(raw_user_id: str) -> str:
    # lgtm[py/weak-sensitive-data-hashing]
    # Compatibility-only lookup for DB directories created by an older non-security ID scheme.
    digest = hashlib.sha1(raw_user_id.encode("utf-8"), usedforsecurity=False).digest()
    return str(int.from_bytes(digest[:4], byteorder="big", signed=False))


def resolve_legacy_companion_storage_user_ids(user_id: str | int) -> list[str]:
    """Return legacy companion storage keys that may contain existing DBs."""
    raw = _normalized_raw_user_id(user_id)
    try:
        str(int(raw))
    except (TypeError, ValueError):
        legacy_ids = [
            _legacy_companion_hmac32_storage_user_id(raw),
            _legacy_api_sha1_32_storage_user_id(raw),
        ]
        return [candidate for candidate in dict.fromkeys(legacy_ids) if candidate != "0"]
    return []


def resolve_companion_storage_user_id_candidates(user_id: str | int) -> list[str]:
    """Return preferred and legacy storage keys for companion DB lookup."""
    preferred = resolve_companion_storage_user_id(user_id)
    candidates = [preferred, *resolve_legacy_companion_storage_user_ids(user_id)]
    return list(dict.fromkeys(candidates))


def _personalization_db_path(storage_user_id: str) -> Path:
    return (
        DatabasePaths.resolve_user_base_directory(storage_user_id)
        / DatabasePaths.PERSONALIZATION_DB_NAME
    )


def _personalization_db_exists(storage_user_id: str) -> bool:
    return _personalization_db_path(storage_user_id).is_file()


def _inspect_legacy_profile(storage_user_id: str, logical_user_id: str) -> tuple[bool, bool] | None:
    """Return ``(is_purged, is_worker_stub)`` for a legacy owner profile, or ``None`` if absent."""
    db_path = _personalization_db_path(storage_user_id)
    if not db_path.is_file():
        return None
    try:
        conn = sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(profiles)")}
            if not cols or "user_id" not in cols:
                return None
            row = conn.execute(
                "SELECT * FROM profiles WHERE user_id = ? LIMIT 1",
                (logical_user_id,),
            ).fetchone()
            if row is None:
                return None
            enabled = bool(row["enabled"]) if "enabled" in cols else False
            purged_at = row["purged_at"] if "purged_at" in cols else None
            tables = {
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
            }
            has_purge_receipt = False
            has_any_receipt = False
            if "personalization_legacy_imports" in tables:
                has_purge_receipt = (
                    conn.execute(
                        "SELECT 1 FROM personalization_legacy_imports WHERE user_id = ? AND storage_id = '*' LIMIT 1",
                        (logical_user_id,),
                    ).fetchone()
                    is not None
                )
                has_any_receipt = has_purge_receipt or (
                    conn.execute(
                        "SELECT 1 FROM personalization_legacy_imports WHERE user_id = ? LIMIT 1",
                        (logical_user_id,),
                    ).fetchone()
                    is not None
                )
            is_purged = bool(purged_at) or has_purge_receipt
            has_owner_rows = has_any_receipt
            if not is_purged and not enabled and not has_owner_rows:
                for table in OWNER_TABLES:
                    if table not in tables:
                        continue
                    query = f"SELECT 1 FROM {table} WHERE user_id = ? LIMIT 1"  # nosec B608 -- fixed OWNER_TABLES tuple
                    if conn.execute(query, (logical_user_id,)).fetchone() is not None:
                        has_owner_rows = True
                        break
            is_worker_stub = (not enabled) and (not is_purged) and (not has_owner_rows)
            return (is_purged, is_worker_stub)
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def _ordered_present_legacy_candidates(logical_user_id: str, candidates: list[str]) -> list[str]:
    """Order present legacy stores so purges run first and active stores beat empty worker stubs."""
    ranked: list[tuple[int, int, str]] = []
    for index, candidate in enumerate(candidates):
        info = _inspect_legacy_profile(candidate, logical_user_id)
        if info is None:
            continue
        is_purged, is_worker_stub = info
        if is_purged:
            tier = 0
        elif not is_worker_stub:
            tier = 1
        else:
            tier = 2
        ranked.append((tier, index, candidate))
    ranked.sort()
    return [candidate for _, _, candidate in ranked]


def resolve_existing_companion_storage_user_id(user_id: str | int) -> str:
    """Return the storage key for an existing companion DB, falling back to new key.

    The lookup is intentionally read-only: it resolves candidate paths without
    creating user directories, so checking legacy locations cannot create
    partial storage trees as a side effect.
    """
    raw = _normalized_raw_user_id(user_id)
    candidates = resolve_companion_storage_user_id_candidates(raw)
    preferred = candidates[0]
    if _personalization_db_exists(preferred):
        return preferred
    ordered_legacy = _ordered_present_legacy_candidates(raw, candidates[1:])
    if ordered_legacy:
        return ordered_legacy[0]
    return preferred


def open_companion_database(user_id: str | int) -> PersonalizationDB:
    """Open the chosen store and recover split legacy rows for this logical owner."""
    owner = _normalized_raw_user_id(user_id)
    storage_id = resolve_existing_companion_storage_user_id(owner)
    database = PersonalizationDB.for_user(storage_id)
    legacy_candidates = [
        candidate for candidate in resolve_legacy_companion_storage_user_ids(owner) if candidate != storage_id
    ]
    for candidate in _ordered_present_legacy_candidates(owner, legacy_candidates):
        database.recover_legacy_owner(owner, candidate)
    return database


__all__ = [
    "open_companion_database",
    "resolve_companion_storage_user_id",
    "resolve_companion_storage_user_id_candidates",
    "resolve_existing_companion_storage_user_id",
    "resolve_legacy_companion_storage_user_ids",
]
