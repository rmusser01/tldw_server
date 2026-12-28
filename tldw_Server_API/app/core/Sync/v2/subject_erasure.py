"""Erase everything Sync holds for one data subject and unlink their devices (ADR-373)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import cast

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.subject_sync import (
    count_sync_history,
    erase_sync_state_in_notes,
    erase_sync_store,
    has_note_files,
)
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.DB_Management.sync_owner_storage import _sync_store_key, _sync_store_lock, _sync_stores
from tldw_Server_API.app.core.DB_Management.sync_storage_target import (
    SYNC_DB_FILENAME,
    parse_sync_storage_target,
    sync_storage_target_for_user,
)

from .chat_h4_continuity import ChatSyncH4Service
from .factory import _sync_v2_blob_store_for_user, _sync_v2_store_for_user


def _stores(owner: str) -> list[SyncDatabase]:
    """Open the selected store and, if a configured store replaced it, the subject's own older file."""
    own_file = DatabasePaths.resolve_user_base_directory(owner) / SYNC_DB_FILENAME
    selected = sync_storage_target_for_user(owner)
    default = parse_sync_storage_target("", "", own_file)
    targets = [selected] if selected.location == default.location else [selected, default]
    stores = []
    for target in targets:
        with _sync_store_lock:
            exists = _sync_store_key(owner, target) in _sync_stores if target.in_memory else target.available()
        if exists:
            stores.append(_sync_v2_store_for_user(owner, target).db)
    return stores


def _chat_continuity_path(owner: str) -> Path:
    return DatabasePaths.resolve_user_base_directory(owner) / "sync_v2_chat_h4.db"


def count_subject_sync_history(user_id: int) -> int:
    """Count the subject's synced changes without creating a store."""
    owner = str(user_id)
    total = sum(count_sync_history(db, owner) for db in _stores(owner))
    path = _chat_continuity_path(owner)
    if path.is_file():
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            total += conn.execute("SELECT COUNT(*) FROM sync_h4_envelopes").fetchone()[0]
    return total


def subject_has_note_files_only_in_sync(user_id: int) -> bool:
    """Whether erasing Sync would destroy files attached to the subject's notes."""
    owner = str(user_id)
    return any(has_note_files(db, owner) for db in _stores(owner))


def erase_subject_sync_history(user_id: int, *, erase_note_files: bool) -> int:
    """Erase the subject's Sync history. Every step can run again after an interruption."""
    owner = str(user_id)
    files = _sync_v2_blob_store_for_user(owner)
    user_files = set(DatabasePaths.resolve_user_db_base_dir().glob(f"*/{SYNC_DB_FILENAME}"))
    erased = 0
    # Devices go first, so nothing can upload while the other steps run.
    stores = _stores(owner)
    for db in stores:
        current = db.backend.config.sqlite_path
        others = [path for path in user_files if not current or path.resolve() != Path(current).resolve()]
        # The subject's own older file is already among these paths.
        configured = [store for store in stores[:1] if store is not db]
        erased += erase_sync_store(db, owner, files, others, configured, erase_note_files=erase_note_files)
    path = _chat_continuity_path(owner)
    if path.is_file():
        # Erasure never materializes chats, so the service needs no chat database.
        erased += ChatSyncH4Service(path, cast(CharactersRAGDB, None), owner).erase_history()
    erase_sync_state_in_notes(user_id, DatabasePaths.get_chacha_db_path(user_id))
    return erased
