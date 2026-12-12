"""Sync v2 H4 Chat Continuity service: consent_revision detach fencing (F04),
CAS versioned chat.message edits/restore & structured conflicts (F06),
and atomic receiver-gated chat attachment/structured-state manifests (F07).

Stored in an isolated per-user SQLite operational database (outside ``ChaChaNotes_DB``)
so ``ChaChaNotes_DB`` DDL remains strictly untouched (ADR-138).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import json
import re
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from tldw_Server_API.app.core.Chat.retained_thinking import strip_run_bound_continuation
from tldw_Server_API.app.core.DB_Management.chacha.conversation_store import (
    _sync_cannot_carry_conversation,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Sync_DB_chat_erasure import SyncChatAuthorityError

if TYPE_CHECKING:
    from .store import SyncV2Store

SyncH4Operation = Literal["upsert", "append", "edit", "tombstone", "restore"]
SyncH4Domain = Literal["chat.conversation", "chat.message"]
ConflictAction = Literal["overwrite", "duplicate_rename", "skip"]

MAX_SYNC_BLOB_BYTES = 25 * 1024 * 1024  # 25 MiB decoded blob cap
CHAT_H4_DB_FILENAME = "sync_v2_chat_h4.db"
_CHAT_H4_BLOB_DIRECTORY = "sync_v2_h4_blobs"
_H4_COPY_TABLES = (
    "sync_h4_objects", "sync_h4_envelopes", "sync_h4_conflicts",
    "sync_h4_manifests", "sync_h4_staged_blobs",
)

_RESERVED_DEVICE_IDS = frozenset(
    {
        "server",
        "server-origin",
        "server_origin",
        "__server__",
        "system",
        "conflict-resolve",
    }
)
_SHA256_BLOB_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$")
_DB_LOCKS_GUARD = threading.Lock()
_DB_LOCKS: dict[str, threading.RLock] = {}


def _lock_for_db(path: Path) -> threading.RLock:
    """Return a process-wide reentrant lock keyed by resolved SQLite path."""
    key = str(path.resolve())
    with _DB_LOCKS_GUARD:
        lock = _DB_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _DB_LOCKS[key] = lock
        return lock


class SyncH4Error(ValueError):
    """Typed Sync v2 H4 error with stable wire code and HTTP status."""

    def __init__(self, code: str, message: str, *, status_code: int = 409) -> None:
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(message)


def require_no_h4_chat_copies(path: Path) -> None:
    """Refuse verification if the legacy H4 journal has unattributed copies."""
    try:
        blobs = path.with_name(_CHAT_H4_BLOB_DIRECTORY)
        if path.is_symlink() or blobs.is_symlink() or (blobs.exists() and next(blobs.iterdir(), None) is not None):
            raise SyncChatAuthorityError("h4_copy_store_unqualified")
        if not path.exists():
            return
        with contextlib.closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
            for table in _H4_COPY_TABLES:
                if conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is not None:  # nosec B608 - fixed table names.
                    raise SyncChatAuthorityError("h4_copy_store_unqualified")
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise SyncChatAuthorityError("h4_copy_store_unqualified") from exc


def _utc_now() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _payload_hash(payload: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 hex digest over a canonical JSON payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _normalize_sha256_hex(blob_hash: str) -> str:
    """Validate and extract the lowercase 64-character SHA-256 hex digest."""
    match = _SHA256_BLOB_RE.match((blob_hash or "").strip())
    if not match:
        raise SyncH4Error(
            "invalid_blob_hash",
            f"Expected sha256:<64-hex> digest, got {blob_hash!r}.",
            status_code=422,
        )
    return match.group(1).lower()


def _sanitize_chat_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip run-bound provider_continuation_v1 handles before storing/syncing."""
    cleaned = dict(payload)
    extra = cleaned.get("extra_metadata")
    if isinstance(extra, dict):
        next_extra, _ = strip_run_bound_continuation(extra)
        cleaned["extra_metadata"] = next_extra
    return cleaned


@dataclass(frozen=True)
class SyncConsentState:
    """Immutable snapshot of a user's monotonic Sync v2 H4 consent fence."""

    user_id: str
    consent_revision: int
    sync_enabled: bool
    detached_epochs: dict[str, int]
    updated_at: str


class ChatSyncH4Service:
    """Durable Sync v2 H4 coordinator backed by a lightweight per-user SQLite DB."""

    def __init__(
        self, state_db_path: str | Path, chat_db: CharactersRAGDB, user_id: str, *, copy_store: SyncV2Store | None = None,
    ) -> None:
        self._state_db_path = Path(state_db_path)
        self._state_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._blobs_dir = self._state_db_path.parent / _CHAT_H4_BLOB_DIRECTORY
        self._blobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = _lock_for_db(self._state_db_path)
        self._chat_db = chat_db
        self._user_id = str(user_id)
        self._copy_store = copy_store
        self._init_schema()

    @contextmanager
    def _chat_copy_guard(self) -> Iterator[None]:
        if self._copy_store is None:
            yield
            return
        from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

        try:
            admission = self._chat_db.capture_chat_write_admission()
            with self._chat_db.savepoint_transaction() as product:
                self._chat_db.require_chat_write_admission(admission, conn=product)
                db = self._copy_store.db
                with db.backend.transaction() as conn:
                    db.chat_copies.require_write(self._user_id, None, connection=conn)
                    yield
        except SyncChatAuthorityError as exc:
            raise SyncH4Error(exc.error_code, exc.error_code) from None
        except ConflictError as exc:
            if exc.args and str(exc.args[0]).startswith("native_owner_"):
                raise SyncH4Error("native_owner_sync_h4_admission_unavailable", "Chat admission is unavailable") from None
            raise

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._state_db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Connection]:
        """Serialize writers via RLock + SQLite BEGIN IMMEDIATE transaction with guaranteed close."""
        with self._lock:
            with contextlib.closing(
                sqlite3.connect(str(self._state_db_path), timeout=30.0, isolation_level=None)
            ) as conn:
                conn.row_factory = sqlite3.Row
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    yield conn
                    conn.execute("COMMIT")
                except BaseException:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise

    def _init_schema(self) -> None:
        with self._lock:
            with contextlib.closing(self._connect()) as conn:
                with conn:
                    conn.executescript(
                        """
                        CREATE TABLE IF NOT EXISTS sync_h4_consent (
                            user_id TEXT PRIMARY KEY,
                            consent_revision INTEGER NOT NULL DEFAULT 1,
                            sync_enabled INTEGER NOT NULL DEFAULT 1,
                            detached_epochs_json TEXT NOT NULL DEFAULT '{}',
                            updated_at TEXT NOT NULL
                        );
                        CREATE TABLE IF NOT EXISTS sync_h4_devices (
                            user_id TEXT NOT NULL,
                            device_id TEXT NOT NULL,
                            status TEXT NOT NULL DEFAULT 'active',
                            authorized_datasets_json TEXT,
                            revoked_at TEXT,
                            updated_at TEXT NOT NULL,
                            PRIMARY KEY (user_id, device_id)
                        );
                        CREATE TABLE IF NOT EXISTS sync_h4_objects (
                            user_id TEXT NOT NULL,
                            dataset_id TEXT NOT NULL,
                            domain TEXT NOT NULL,
                            object_id TEXT NOT NULL,
                            revision INTEGER NOT NULL,
                            content_hash TEXT NOT NULL,
                            deleted INTEGER NOT NULL DEFAULT 0,
                            payload_json TEXT NOT NULL,
                            manifest_id TEXT,
                            server_cursor INTEGER NOT NULL,
                            updated_at TEXT NOT NULL,
                            PRIMARY KEY (user_id, dataset_id, domain, object_id)
                        );
                        CREATE TABLE IF NOT EXISTS sync_h4_envelopes (
                            server_cursor INTEGER PRIMARY KEY AUTOINCREMENT,
                            user_id TEXT NOT NULL,
                            dataset_id TEXT NOT NULL,
                            device_id TEXT NOT NULL,
                            client_envelope_id TEXT NOT NULL,
                            domain TEXT NOT NULL,
                            object_id TEXT NOT NULL,
                            operation TEXT NOT NULL,
                            object_revision INTEGER NOT NULL,
                            content_hash TEXT NOT NULL,
                            payload_json TEXT NOT NULL,
                            manifest_id TEXT,
                            materialized INTEGER NOT NULL DEFAULT 1,
                            created_at TEXT NOT NULL,
                            UNIQUE (user_id, dataset_id, client_envelope_id)
                        );
                        CREATE TABLE IF NOT EXISTS sync_h4_conflicts (
                            conflict_id TEXT PRIMARY KEY,
                            user_id TEXT NOT NULL,
                            dataset_id TEXT NOT NULL,
                            domain TEXT NOT NULL,
                            object_id TEXT NOT NULL,
                            client_envelope_id TEXT NOT NULL,
                            base_revision INTEGER,
                            server_revision INTEGER NOT NULL,
                            local_payload_json TEXT NOT NULL,
                            remote_payload_json TEXT NOT NULL,
                            status TEXT NOT NULL DEFAULT 'unresolved',
                            resolution_action TEXT,
                            created_duplicate_id TEXT,
                            created_at TEXT NOT NULL,
                            resolved_at TEXT
                        );
                        CREATE TABLE IF NOT EXISTS sync_h4_manifests (
                            user_id TEXT NOT NULL,
                            dataset_id TEXT NOT NULL,
                            manifest_id TEXT NOT NULL,
                            conversation_id TEXT NOT NULL,
                            state TEXT NOT NULL,
                            fork_lineage_json TEXT,
                            settings_json TEXT,
                            required_blobs_json TEXT NOT NULL,
                            staged_blobs_json TEXT NOT NULL,
                            tombstones_json TEXT NOT NULL DEFAULT '[]',
                            updated_at TEXT NOT NULL,
                            PRIMARY KEY (user_id, dataset_id, manifest_id)
                        );
                        CREATE TABLE IF NOT EXISTS sync_h4_staged_blobs (
                            user_id TEXT NOT NULL,
                            dataset_id TEXT NOT NULL,
                            sha256_hex TEXT NOT NULL,
                            size_bytes INTEGER NOT NULL,
                            storage_path TEXT NOT NULL,
                            staged_at TEXT NOT NULL,
                            PRIMARY KEY (user_id, dataset_id, sha256_hex)
                        );
                        """
                    )
                    self._upgrade_legacy_tables_if_needed(conn)

    def _upgrade_legacy_tables_if_needed(self, conn: sqlite3.Connection) -> None:
        """Add missing columns on any pre-hardening operational DB created on an older build."""
        upgrades: tuple[tuple[str, str, str, str | None], ...] = (
            (
                "sync_h4_conflicts",
                "created_duplicate_id",
                "ALTER TABLE sync_h4_conflicts ADD COLUMN created_duplicate_id TEXT",
                None,
            ),
            (
                "sync_h4_conflicts",
                "user_id",
                "ALTER TABLE sync_h4_conflicts ADD COLUMN user_id TEXT NOT NULL DEFAULT ''",
                "UPDATE sync_h4_conflicts SET user_id = ? WHERE user_id = ''",
            ),
            (
                "sync_h4_objects",
                "user_id",
                "ALTER TABLE sync_h4_objects ADD COLUMN user_id TEXT NOT NULL DEFAULT ''",
                "UPDATE sync_h4_objects SET user_id = ? WHERE user_id = ''",
            ),
            (
                "sync_h4_envelopes",
                "user_id",
                "ALTER TABLE sync_h4_envelopes ADD COLUMN user_id TEXT NOT NULL DEFAULT ''",
                "UPDATE sync_h4_envelopes SET user_id = ? WHERE user_id = ''",
            ),
            (
                "sync_h4_envelopes",
                "materialized",
                "ALTER TABLE sync_h4_envelopes ADD COLUMN materialized INTEGER NOT NULL DEFAULT 1",
                None,
            ),
            (
                "sync_h4_manifests",
                "user_id",
                "ALTER TABLE sync_h4_manifests ADD COLUMN user_id TEXT NOT NULL DEFAULT ''",
                "UPDATE sync_h4_manifests SET user_id = ? WHERE user_id = ''",
            ),
            (
                "sync_h4_staged_blobs",
                "user_id",
                "ALTER TABLE sync_h4_staged_blobs ADD COLUMN user_id TEXT NOT NULL DEFAULT ''",
                "UPDATE sync_h4_staged_blobs SET user_id = ? WHERE user_id = ''",
            ),
        )
        for table, column, alter_sql, backfill_sql in upgrades:
            cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}  # nosec B608 - fixed allowlisted table names.
            if column not in cols:
                conn.execute(alter_sql)
                if backfill_sql is not None:
                    conn.execute(backfill_sql, (self._user_id,))

    def _read_consent_in_tx(self, conn: sqlite3.Connection) -> SyncConsentState:
        row = conn.execute(
            "SELECT * FROM sync_h4_consent WHERE user_id = ?", (self._user_id,)
        ).fetchone()
        if row is None:
            now = _utc_now()
            conn.execute(
                "INSERT INTO sync_h4_consent (user_id, consent_revision, sync_enabled, detached_epochs_json, updated_at) "
                "VALUES (?, 1, 1, '{}', ?)",
                (self._user_id, now),
            )
            return SyncConsentState(self._user_id, 1, True, {}, now)
        return SyncConsentState(
            user_id=row["user_id"],
            consent_revision=int(row["consent_revision"]),
            sync_enabled=bool(row["sync_enabled"]),
            detached_epochs=json.loads(row["detached_epochs_json"] or "{}"),
            updated_at=row["updated_at"],
        )

    def _assert_consent_fence_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        dataset_id: str,
        expected_consent_revision: int,
    ) -> SyncConsentState:
        state = self._read_consent_in_tx(conn)
        if not state.sync_enabled:
            raise SyncH4Error(
                "sync_disabled_by_consent_fence",
                "Sync is disabled; stale in-flight request rejected.",
                status_code=409,
            )
        if expected_consent_revision != state.consent_revision:
            raise SyncH4Error(
                "sync_consent_revision_stale",
                f"Expected consent_revision {state.consent_revision}, received {expected_consent_revision}.",
                status_code=409,
            )
        if dataset_id in state.detached_epochs:
            detached_epoch = state.detached_epochs[dataset_id]
            raise SyncH4Error(
                "sync_dataset_detached",
                f"Dataset {dataset_id} was detached at consent revision {detached_epoch}.",
                status_code=409,
            )
        return state

    def register_device(
        self,
        *,
        device_id: str,
        dataset_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Register an active client device authorized to participate in Sync v2 H4."""
        clean_id = (device_id or "").strip()
        if not clean_id or clean_id.lower() in _RESERVED_DEVICE_IDS:
            raise SyncH4Error(
                "reserved_device_id",
                f"Device identifier {device_id!r} is reserved or invalid.",
                status_code=403,
            )
        now = _utc_now()
        auth_datasets = (
            json.dumps(sorted({str(d) for d in dataset_ids if str(d).strip()}))
            if dataset_ids is not None
            else None
        )
        with self._immediate_tx() as conn:
            existing = conn.execute(
                "SELECT status, revoked_at FROM sync_h4_devices WHERE user_id = ? AND device_id = ?",
                (self._user_id, clean_id),
            ).fetchone()
            if existing is not None and (existing["status"] == "revoked" or existing["revoked_at"] is not None):
                raise SyncH4Error(
                    "device_revoked",
                    f"Device {clean_id} has been revoked and cannot be re-registered.",
                    status_code=403,
                )
            conn.execute(
                "INSERT INTO sync_h4_devices (user_id, device_id, status, authorized_datasets_json, revoked_at, updated_at) "
                "VALUES (?, ?, 'active', ?, NULL, ?) "
                "ON CONFLICT(user_id, device_id) DO UPDATE SET "
                "authorized_datasets_json = excluded.authorized_datasets_json, updated_at = excluded.updated_at",
                (self._user_id, clean_id, auth_datasets, now),
            )
        return {
            "user_id": self._user_id,
            "device_id": clean_id,
            "status": "active",
            "dataset_ids": dataset_ids,
            "updated_at": now,
        }

    def revoke_device(self, *, device_id: str) -> dict[str, Any]:
        """Permanently revoke a device so future Sync v2 H4 operations from it are rejected."""
        clean_id = (device_id or "").strip()
        if not clean_id or clean_id.lower() in _RESERVED_DEVICE_IDS:
            raise SyncH4Error(
                "reserved_device_id",
                f"Device identifier {device_id!r} is reserved or invalid.",
                status_code=403,
            )
        now = _utc_now()
        with self._immediate_tx() as conn:
            conn.execute(
                "INSERT INTO sync_h4_devices (user_id, device_id, status, authorized_datasets_json, revoked_at, updated_at) "
                "VALUES (?, ?, 'revoked', NULL, ?, ?) "
                "ON CONFLICT(user_id, device_id) DO UPDATE SET status = 'revoked', revoked_at = excluded.revoked_at, "
                "updated_at = excluded.updated_at",
                (self._user_id, clean_id, now, now),
            )
        return {
            "user_id": self._user_id,
            "device_id": clean_id,
            "status": "revoked",
            "revoked_at": now,
        }

    def _assert_device_authorized_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        device_id: str | None,
        dataset_id: str,
        required: bool = True,
    ) -> None:
        """Verify device_id is non-reserved, registered, active, and authorized for dataset_id."""
        if device_id is None:
            if required:
                raise SyncH4Error(
                    "device_not_registered",
                    "A registered device_id is required for this Sync v2 operation.",
                    status_code=403,
                )
            # Backward-compatible mode for callers omitting device_id: if the user has revoked
            # devices and zero active devices, fail closed so revoked clients cannot bypass checks.
            counts = conn.execute(
                "SELECT "
                "SUM(CASE WHEN status = 'active' AND revoked_at IS NULL THEN 1 ELSE 0 END) AS active_cnt, "
                "SUM(CASE WHEN status = 'revoked' OR revoked_at IS NOT NULL THEN 1 ELSE 0 END) AS revoked_cnt "
                "FROM sync_h4_devices WHERE user_id = ?",
                (self._user_id,),
            ).fetchone()
            active_cnt = int((counts["active_cnt"] or 0) if counts else 0)
            revoked_cnt = int((counts["revoked_cnt"] or 0) if counts else 0)
            if revoked_cnt > 0 and active_cnt == 0:
                raise SyncH4Error(
                    "device_revoked",
                    "All registered devices for this user are revoked; provide an active registered device_id.",
                    status_code=403,
                )
            return

        clean_id = (device_id or "").strip()
        if not clean_id or clean_id.lower() in _RESERVED_DEVICE_IDS:
            raise SyncH4Error(
                "reserved_device_id",
                f"Device identifier {device_id!r} is reserved or invalid.",
                status_code=403,
            )
        row = conn.execute(
            "SELECT status, authorized_datasets_json, revoked_at FROM sync_h4_devices "
            "WHERE user_id = ? AND device_id = ?",
            (self._user_id, clean_id),
        ).fetchone()
        if row is None:
            raise SyncH4Error(
                "device_not_registered",
                f"Device {clean_id} is not registered for Sync v2.",
                status_code=403,
            )
        if row["status"] != "active" or row["revoked_at"] is not None:
            raise SyncH4Error(
                "device_revoked",
                f"Device {clean_id} is revoked.",
                status_code=403,
            )
        if row["authorized_datasets_json"] is not None:
            allowed = set(json.loads(row["authorized_datasets_json"] or "[]"))
            if dataset_id not in allowed:
                raise SyncH4Error(
                    "device_dataset_unauthorized",
                    f"Device {clean_id} is not authorized for dataset {dataset_id}.",
                    status_code=403,
                )

    def get_consent(self) -> SyncConsentState:
        """Return the current monotonic Sync v2 H4 consent state."""
        with self._immediate_tx() as conn:
            return self._read_consent_in_tx(conn)

    def update_consent(
        self,
        *,
        sync_enabled: bool,
        detach_dataset_id: str | None = None,
        reattach_dataset_id: str | None = None,
    ) -> SyncConsentState:
        """Monotonically bump ``consent_revision`` on disable, re-enable, detach, or explicit re-attach (F04)."""
        with self._immediate_tx() as conn:
            current = self._read_consent_in_tx(conn)
            next_rev = current.consent_revision + 1
            detached = dict(current.detached_epochs)
            if detach_dataset_id:
                detached[detach_dataset_id] = next_rev
            if reattach_dataset_id and reattach_dataset_id != detach_dataset_id:
                detached.pop(reattach_dataset_id, None)
            now = _utc_now()
            conn.execute(
                "UPDATE sync_h4_consent SET consent_revision = ?, sync_enabled = ?, "
                "detached_epochs_json = ?, updated_at = ? WHERE user_id = ?",
                (next_rev, 1 if sync_enabled else 0, json.dumps(detached, sort_keys=True), now, self._user_id),
            )
            return SyncConsentState(self._user_id, next_rev, sync_enabled, detached, now)

    def _validate_envelope_input(
        self,
        env: dict[str, Any],
        *,
        batch_message_ids: set[str] | None = None,
    ) -> None:
        """Fail fast on invalid envelope payloads before mutating any state."""
        domain = env.get("domain")
        operation = env.get("operation")
        object_id = str(env.get("object_id") or "").strip()
        if not object_id:
            raise SyncH4Error("invalid_envelope", "Envelope object_id is required.", status_code=422)
        if domain == "chat.message" and operation not in {"tombstone", "restore"}:
            payload = env.get("payload") or {}
            conv_id = str(payload.get("conversation_id") or "").strip()
            existing_msg = self._chat_db.get_message_by_id(object_id)
            in_batch = batch_message_ids is not None and object_id in batch_message_ids
            if existing_msg is None and not in_batch and not conv_id:
                raise SyncH4Error(
                    "invalid_envelope",
                    f"Message envelope {object_id} requires a non-empty payload.conversation_id.",
                    status_code=422,
                )
            if batch_message_ids is not None and conv_id:
                batch_message_ids.add(object_id)

    def _assert_conversation_sync_eligible(self, conv_row: dict[str, Any] | None) -> None:
        """Refuse Sync mutations against workspace or native-fork conversations."""
        if conv_row is not None and _sync_cannot_carry_conversation(conv_row):
            raise SyncH4Error(
                "sync_cannot_carry_conversation",
                "Workspace or native-fork conversations cannot be mutated by Sync v2.",
                status_code=409,
            )

    def _materialize_to_chacha(
        self,
        domain: SyncH4Domain,
        object_id: str,
        operation: SyncH4Operation,
        payload: dict[str, Any],
    ) -> None:
        """Apply accepted H4 envelope to ChaChaNotes_DB cleanly with client_id scoping & sync guardrails."""
        now_iso = self._chat_db._get_current_utc_timestamp_iso()
        client_id = self._chat_db.client_id
        if domain == "chat.conversation":
            existing = self._chat_db.get_conversation_by_id(object_id)
            self._assert_conversation_sync_eligible(existing)
            if operation == "tombstone":
                if existing:
                    with self._chat_db.transaction() as conn:
                        if hasattr(self._chat_db, "native_forks"):
                            self._chat_db.native_forks.mark_child_gone(client_id, object_id, conn=conn)
                        conn.execute(
                            "UPDATE conversations SET deleted = 1, version = COALESCE(version, 1) + 1, "
                            "last_modified = ? WHERE id = ? AND client_id = ?",
                            (now_iso, object_id, client_id),
                        )
                return
            if operation == "restore":
                with self._chat_db.transaction() as conn:
                    conn.execute(
                        "UPDATE conversations SET deleted = 0, version = COALESCE(version, 1) + 1, "
                        "last_modified = ? WHERE id = ? AND client_id = ?",
                        (now_iso, object_id, client_id),
                    )
                return
            if existing is None:
                conv_data: dict[str, Any] = {
                    "id": object_id,
                    "title": payload.get("title") or "Synced Conversation",
                    "character_id": payload.get("character_id"),
                }
                if payload.get("root_id"):
                    conv_data["root_id"] = payload["root_id"]
                if payload.get("parent_conversation_id"):
                    conv_data["parent_conversation_id"] = payload["parent_conversation_id"]
                if payload.get("forked_from_message_id"):
                    conv_data["forked_from_message_id"] = payload["forked_from_message_id"]
                self._chat_db.add_conversation(conv_data)
            else:
                with self._chat_db.transaction() as conn:
                    conn.execute(
                        "UPDATE conversations SET title = ?, deleted = 0, version = COALESCE(version, 1) + 1, "
                        "last_modified = ? WHERE id = ? AND client_id = ?",
                        (
                            payload.get("title") or existing.get("title") or "Synced Conversation",
                            now_iso,
                            object_id,
                            client_id,
                        ),
                    )
            if isinstance(payload.get("settings"), dict) and hasattr(self._chat_db, "upsert_conversation_settings"):
                self._chat_db.upsert_conversation_settings(object_id, payload["settings"])
            return

        # domain == "chat.message"
        existing_msg = self._chat_db.get_message_by_id(object_id)
        target_conv_id = (
            str(existing_msg.get("conversation_id") or "")
            if existing_msg is not None
            else str(payload.get("conversation_id") or "").strip()
        )
        if target_conv_id:
            self._assert_conversation_sync_eligible(self._chat_db.get_conversation_by_id(target_conv_id))
        if operation == "tombstone":
            if existing_msg:
                with self._chat_db.transaction() as conn:
                    conn.execute(
                        "UPDATE messages SET deleted = 1, version = COALESCE(version, 1) + 1, "
                        "last_modified = ? WHERE id = ? AND client_id = ?",
                        (now_iso, object_id, client_id),
                    )
            return
        if operation == "restore":
            with self._chat_db.transaction() as conn:
                conn.execute(
                    "UPDATE messages SET deleted = 0, version = COALESCE(version, 1) + 1, "
                    "last_modified = ? WHERE id = ? AND client_id = ?",
                    (now_iso, object_id, client_id),
                )
            return
        if existing_msg is None:
            conv_id = str(payload.get("conversation_id") or "").strip()
            if not conv_id:
                raise SyncH4Error(
                    "invalid_envelope",
                    f"Message envelope {object_id} requires a non-empty payload.conversation_id.",
                    status_code=422,
                )
            if self._chat_db.get_conversation_by_id(conv_id) is None:
                self._chat_db.add_conversation({"id": conv_id, "title": "Synced Conversation", "character_id": None})
            self._chat_db.add_message(
                {
                    "id": object_id,
                    "conversation_id": conv_id,
                    "sender": payload.get("sender") or payload.get("role") or "user",
                    "content": payload.get("content") or "",
                    "parent_message_id": payload.get("parent_message_id"),
                }
            )
        else:
            with self._chat_db.transaction() as conn:
                conn.execute(
                    "UPDATE messages SET content = ?, deleted = 0, version = COALESCE(version, 1) + 1, "
                    "last_modified = ? WHERE id = ? AND client_id = ?",
                    (
                        payload.get("content") if payload.get("content") is not None else existing_msg.get("content", ""),
                        now_iso,
                        object_id,
                        client_id,
                    ),
                )
        extra = payload.get("extra_metadata")
        tool_calls = payload.get("tool_calls")
        if (extra or tool_calls) and hasattr(self._chat_db, "add_message_metadata"):
            self._chat_db.add_message_metadata(
                object_id,
                tool_calls=tool_calls if isinstance(tool_calls, list) else None,
                extra=extra if isinstance(extra, dict) else None,
            )

    def _is_manifest_ready_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        dataset_id: str,
        manifest_id: str | None,
    ) -> bool:
        """Return True if no manifest is referenced or the referenced manifest is ``ready``."""
        if not manifest_id:
            return True
        row = conn.execute(
            "SELECT state FROM sync_h4_manifests WHERE user_id = ? AND dataset_id = ? AND manifest_id = ?",
            (self._user_id, dataset_id, manifest_id),
        ).fetchone()
        return row is not None and row["state"] == "ready"

    def _flush_pending_manifest_envelopes_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        dataset_id: str,
        manifest_id: str,
    ) -> int:
        """Materialize all staged envelopes bound to ``manifest_id`` once it reaches ``ready``."""
        pending_rows = conn.execute(
            "SELECT server_cursor, domain, object_id, operation, payload_json FROM sync_h4_envelopes "
            "WHERE user_id = ? AND dataset_id = ? AND manifest_id = ? AND materialized = 0 "
            "ORDER BY server_cursor ASC",
            (self._user_id, dataset_id, manifest_id),
        ).fetchall()
        flushed = 0
        for row in pending_rows:
            payload = json.loads(row["payload_json"])
            self._materialize_to_chacha(
                row["domain"],
                str(row["object_id"]),
                row["operation"],
                payload,
            )
            conn.execute(
                "UPDATE sync_h4_envelopes SET materialized = 1 WHERE server_cursor = ? AND user_id = ?",
                (int(row["server_cursor"]), self._user_id),
            )
            flushed += 1
        return flushed

    def push(
        self,
        *,
        dataset_id: str,
        device_id: str,
        expected_consent_revision: int,
        envelopes: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Apply CAS-checked chat envelopes with idempotent client_envelope_id replay (F04/F06)."""
        accepted: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []

        with self._chat_copy_guard(), self._lock:
            with self._immediate_tx() as conn:
                self._assert_consent_fence_in_tx(
                    conn,
                    dataset_id=dataset_id,
                    expected_consent_revision=expected_consent_revision,
                )
                self._assert_device_authorized_in_tx(
                    conn,
                    device_id=device_id,
                    dataset_id=dataset_id,
                    required=True,
                )
            batch_msg_ids: set[str] = set()
            for env in envelopes:
                self._validate_envelope_input(env, batch_message_ids=batch_msg_ids)

            for env in envelopes:
                client_env_id = str(env["client_envelope_id"])
                domain: SyncH4Domain = env["domain"]
                object_id = str(env["object_id"])
                operation: SyncH4Operation = env["operation"]
                payload = _sanitize_chat_payload(dict(env.get("payload") or {}))
                base_revision = env.get("base_revision")
                base_hash = env.get("base_content_hash")
                manifest_id = env.get("manifest_id")
                content_hash = _payload_hash(payload)

                with self._immediate_tx() as conn:
                    self._assert_consent_fence_in_tx(
                        conn,
                        dataset_id=dataset_id,
                        expected_consent_revision=expected_consent_revision,
                    )
                    self._assert_device_authorized_in_tx(
                        conn,
                        device_id=device_id,
                        dataset_id=dataset_id,
                        required=True,
                    )

                    dup = conn.execute(
                        "SELECT server_cursor, object_revision, content_hash FROM sync_h4_envelopes "
                        "WHERE user_id = ? AND dataset_id = ? AND client_envelope_id = ?",
                        (self._user_id, dataset_id, client_env_id),
                    ).fetchone()
                    if dup is not None:
                        accepted.append(
                            {
                                "client_envelope_id": client_env_id,
                                "object_id": object_id,
                                "server_cursor": int(dup["server_cursor"]),
                                "object_revision": int(dup["object_revision"]),
                                "idempotent_replay": True,
                            }
                        )
                        continue

                    current = conn.execute(
                        "SELECT * FROM sync_h4_objects "
                        "WHERE user_id = ? AND dataset_id = ? AND domain = ? AND object_id = ?",
                        (self._user_id, dataset_id, domain, object_id),
                    ).fetchone()

                    has_conflict = False
                    if current is not None:
                        cur_rev = int(current["revision"])
                        cur_hash = str(current["content_hash"])
                        if base_revision is not None and int(base_revision) != cur_rev:
                            has_conflict = True
                        elif base_hash is not None and str(base_hash) != cur_hash:
                            has_conflict = True
                        elif operation == "append" and cur_hash != content_hash:
                            has_conflict = True
                        elif operation == "edit" and base_revision is None and base_hash is None:
                            has_conflict = True

                    if has_conflict and current is not None:
                        conflict_id = str(uuid.uuid4())
                        now = _utc_now()
                        conn.execute(
                            "INSERT INTO sync_h4_conflicts "
                            "(conflict_id, user_id, dataset_id, domain, object_id, client_envelope_id, base_revision, "
                            "server_revision, local_payload_json, remote_payload_json, status, created_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unresolved', ?)",
                            (
                                conflict_id,
                                self._user_id,
                                dataset_id,
                                domain,
                                object_id,
                                client_env_id,
                                base_revision,
                                int(current["revision"]),
                                json.dumps(payload, sort_keys=True),
                                current["payload_json"],
                                now,
                            ),
                        )
                        conflicts.append(
                            {
                                "conflict_id": conflict_id,
                                "client_envelope_id": client_env_id,
                                "domain": domain,
                                "object_id": object_id,
                                "server_revision": int(current["revision"]),
                                "local_payload": payload,
                                "remote_payload": json.loads(current["payload_json"]),
                            }
                        )
                        continue

                    manifest_ready = self._is_manifest_ready_in_tx(
                        conn,
                        dataset_id=dataset_id,
                        manifest_id=manifest_id,
                    )
                    # Hold ChaCha materialization until the bound manifest reaches 'ready' (F07).
                    if manifest_ready:
                        self._materialize_to_chacha(domain, object_id, operation, payload)
                    next_rev = (int(current["revision"]) + 1) if current is not None else 1
                    now = _utc_now()
                    cur = conn.execute(
                        "INSERT INTO sync_h4_envelopes "
                        "(user_id, dataset_id, device_id, client_envelope_id, domain, object_id, operation, "
                        "object_revision, content_hash, payload_json, manifest_id, materialized, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            self._user_id,
                            dataset_id,
                            device_id,
                            client_env_id,
                            domain,
                            object_id,
                            operation,
                            next_rev,
                            content_hash,
                            json.dumps(payload, sort_keys=True),
                            manifest_id,
                            1 if manifest_ready else 0,
                            now,
                        ),
                    )
                    server_cursor = int(cur.lastrowid or 0)
                    deleted_int = 1 if operation == "tombstone" else 0
                    conn.execute(
                        "INSERT INTO sync_h4_objects "
                        "(user_id, dataset_id, domain, object_id, revision, content_hash, deleted, payload_json, "
                        "manifest_id, server_cursor, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(user_id, dataset_id, domain, object_id) DO UPDATE SET "
                        "revision=excluded.revision, content_hash=excluded.content_hash, deleted=excluded.deleted, "
                        "payload_json=excluded.payload_json, manifest_id=excluded.manifest_id, "
                        "server_cursor=excluded.server_cursor, updated_at=excluded.updated_at",
                        (
                            self._user_id,
                            dataset_id,
                            domain,
                            object_id,
                            next_rev,
                            content_hash,
                            deleted_int,
                            json.dumps(payload, sort_keys=True),
                            manifest_id,
                            server_cursor,
                            now,
                        ),
                    )
                    accepted.append(
                        {
                            "client_envelope_id": client_env_id,
                            "object_id": object_id,
                            "server_cursor": server_cursor,
                            "object_revision": next_rev,
                            "materialized": manifest_ready,
                            "idempotent_replay": False,
                        }
                    )

            with self._immediate_tx() as conn:
                max_row = conn.execute(
                    "SELECT COALESCE(MAX(server_cursor), 0) AS m FROM sync_h4_envelopes "
                    "WHERE user_id = ? AND dataset_id = ?",
                    (self._user_id, dataset_id),
                ).fetchone()
                next_cursor = int(max_row["m"]) if max_row else 0

        return {
            "dataset_id": dataset_id,
            "consent_revision": expected_consent_revision,
            "accepted": accepted,
            "conflicts": conflicts,
            "next_cursor": next_cursor,
        }

    def register_manifest(
        self,
        *,
        dataset_id: str,
        expected_consent_revision: int,
        manifest_id: str,
        conversation_id: str,
        required_blobs: list[dict[str, Any]],
        fork_lineage: dict[str, Any] | None = None,
        settings: dict[str, Any] | None = None,
        tombstones: list[dict[str, Any]] | None = None,
        device_id: str | None = None,
    ) -> dict[str, Any]:
        """Register an attachment & structured-state manifest gated by receiver readiness (F07)."""
        tombstone_hashes = {
            str(t.get("blob_hash") or t.get("asset_id") or "")
            for t in (tombstones or [])
            if isinstance(t, dict)
        }
        unresolved = [
            b for b in required_blobs
            if str(b.get("blob_hash") or "") not in tombstone_hashes
        ]
        state = "ready" if len(unresolved) == 0 else "staging"
        required_json = json.dumps(required_blobs, sort_keys=True)
        tombstones_json = json.dumps(tombstones or [], sort_keys=True)
        now = _utc_now()
        with self._chat_copy_guard(), self._immediate_tx() as conn:
            self._assert_consent_fence_in_tx(
                conn,
                dataset_id=dataset_id,
                expected_consent_revision=expected_consent_revision,
            )
            self._assert_device_authorized_in_tx(
                conn,
                device_id=device_id,
                dataset_id=dataset_id,
                required=False,
            )
            existing = conn.execute(
                "SELECT required_blobs_json, staged_blobs_json FROM sync_h4_manifests "
                "WHERE user_id = ? AND dataset_id = ? AND manifest_id = ?",
                (self._user_id, dataset_id, manifest_id),
            ).fetchone()
            # Reset staged_blobs_json whenever required_blobs changes so stale staged entries
            # cannot silently satisfy a modified manifest.
            if existing is not None and existing["required_blobs_json"] == required_json:
                staged_json = existing["staged_blobs_json"]
            else:
                staged_json = "[]"
            staged_list = json.loads(staged_json)
            if state != "ready" and staged_list:
                staged_hexes = set()
                for entry in staged_list:
                    try:
                        staged_hexes.add(_normalize_sha256_hex(entry))
                    except SyncH4Error:
                        pass
                all_ready = True
                for b in unresolved:
                    try:
                        if _normalize_sha256_hex(str(b.get("blob_hash") or "")) not in staged_hexes:
                            all_ready = False
                            break
                    except SyncH4Error:
                        all_ready = False
                        break
                if all_ready:
                    state = "ready"
            conn.execute(
                "INSERT INTO sync_h4_manifests "
                "(user_id, dataset_id, manifest_id, conversation_id, state, fork_lineage_json, settings_json, "
                "required_blobs_json, staged_blobs_json, tombstones_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(user_id, dataset_id, manifest_id) DO UPDATE SET "
                "conversation_id=excluded.conversation_id, state=excluded.state, "
                "fork_lineage_json=excluded.fork_lineage_json, settings_json=excluded.settings_json, "
                "required_blobs_json=excluded.required_blobs_json, staged_blobs_json=excluded.staged_blobs_json, "
                "tombstones_json=excluded.tombstones_json, updated_at=excluded.updated_at",
                (
                    self._user_id,
                    dataset_id,
                    manifest_id,
                    conversation_id,
                    state,
                    json.dumps(fork_lineage) if fork_lineage else None,
                    json.dumps(settings) if settings else None,
                    required_json,
                    staged_json,
                    tombstones_json,
                    now,
                ),
            )
            if state == "ready":
                self._flush_pending_manifest_envelopes_in_tx(
                    conn,
                    dataset_id=dataset_id,
                    manifest_id=manifest_id,
                )
        return {
            "manifest_id": manifest_id,
            "conversation_id": conversation_id,
            "state": state,
            "required_count": len(required_blobs),
            "staged_count": len(staged_list),
        }

    def stage_manifest_blob(
        self,
        *,
        dataset_id: str,
        expected_consent_revision: int,
        manifest_id: str,
        blob_hash: str,
        content_bytes: bytes | None = None,
        content_base64: str | None = None,
        device_id: str | None = None,
    ) -> dict[str, Any]:
        """Verify actual blob bytes & SHA-256 digest in receiver storage before promoting manifest."""
        expected_hex = _normalize_sha256_hex(blob_hash)
        canonical_blob_hash = f"sha256:{expected_hex}"
        raw_bytes: bytes | None = content_bytes
        if raw_bytes is None and content_base64 is not None:
            try:
                raw_bytes = base64.b64decode(content_base64, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise SyncH4Error(
                    "blob_verification_failed",
                    "Invalid base64 blob content.",
                    status_code=422,
                ) from exc
        if raw_bytes is not None and len(raw_bytes) > MAX_SYNC_BLOB_BYTES:
            raise SyncH4Error(
                "blob_too_large",
                f"Blob exceeds maximum allowed size of {MAX_SYNC_BLOB_BYTES} bytes.",
                status_code=422,
            )

        blob_path = self._blobs_dir / f"{expected_hex}.bin"

        with self._chat_copy_guard(), self._immediate_tx() as conn:
            self._assert_consent_fence_in_tx(
                conn,
                dataset_id=dataset_id,
                expected_consent_revision=expected_consent_revision,
            )
            self._assert_device_authorized_in_tx(
                conn,
                device_id=device_id,
                dataset_id=dataset_id,
                required=False,
            )
            row = conn.execute(
                "SELECT * FROM sync_h4_manifests WHERE user_id = ? AND dataset_id = ? AND manifest_id = ?",
                (self._user_id, dataset_id, manifest_id),
            ).fetchone()
            if row is None:
                raise SyncH4Error("manifest_not_found", f"Manifest {manifest_id} not found.", status_code=404)
            required = json.loads(row["required_blobs_json"])
            matched_req = None
            for req in required:
                req_hash = str(req.get("blob_hash") or "")
                try:
                    if _normalize_sha256_hex(req_hash) == expected_hex:
                        matched_req = req
                        break
                except SyncH4Error:
                    continue
            if matched_req is None:
                raise SyncH4Error(
                    "blob_not_in_manifest",
                    f"Blob {canonical_blob_hash} is not declared by manifest {manifest_id}.",
                    status_code=422,
                )

            expected_size = matched_req.get("size_bytes")
            if raw_bytes is not None:
                actual_hex = hashlib.sha256(raw_bytes).hexdigest()
                if actual_hex != expected_hex:
                    raise SyncH4Error(
                        "blob_verification_failed",
                        f"Blob digest mismatch: expected {expected_hex}, got {actual_hex}.",
                        status_code=422,
                    )
                if expected_size is not None and len(raw_bytes) != int(expected_size):
                    raise SyncH4Error(
                        "blob_verification_failed",
                        f"Blob size mismatch: expected {expected_size} bytes, got {len(raw_bytes)}.",
                        status_code=422,
                    )
                blob_path.write_bytes(raw_bytes)
                verified_size = len(raw_bytes)
            else:
                if not blob_path.is_file():
                    raise SyncH4Error(
                        "blob_verification_failed",
                        f"Blob {canonical_blob_hash} is not present in receiver storage; upload content_base64.",
                        status_code=422,
                    )
                disk_bytes = blob_path.read_bytes()
                actual_hex = hashlib.sha256(disk_bytes).hexdigest()
                if actual_hex != expected_hex:
                    raise SyncH4Error(
                        "blob_verification_failed",
                        f"Stored blob digest mismatch for {canonical_blob_hash}.",
                        status_code=422,
                    )
                if expected_size is not None and len(disk_bytes) != int(expected_size):
                    raise SyncH4Error(
                        "blob_verification_failed",
                        f"Stored blob size mismatch for {canonical_blob_hash}.",
                        status_code=422,
                    )
                verified_size = len(disk_bytes)

            now = _utc_now()
            conn.execute(
                "INSERT INTO sync_h4_staged_blobs (user_id, dataset_id, sha256_hex, size_bytes, storage_path, staged_at) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(user_id, dataset_id, sha256_hex) DO UPDATE SET size_bytes=excluded.size_bytes, "
                "storage_path=excluded.storage_path, staged_at=excluded.staged_at",
                (self._user_id, dataset_id, expected_hex, verified_size, str(blob_path), now),
            )
            staged = list(
                dict.fromkeys([*json.loads(row["staged_blobs_json"]), str(matched_req.get("blob_hash") or canonical_blob_hash)])
            )
            staged_hexes = set()
            for entry in staged:
                try:
                    staged_hexes.add(_normalize_sha256_hex(entry))
                except SyncH4Error:
                    pass
            tombstones = json.loads(row["tombstones_json"] or "[]")
            tombstone_tokens = {
                str(t.get("blob_hash") or t.get("asset_id") or "")
                for t in tombstones
                if isinstance(t, dict)
            }
            all_ready = True
            for b in required:
                bh = str(b.get("blob_hash") or "")
                if bh in tombstone_tokens:
                    continue
                try:
                    if _normalize_sha256_hex(bh) not in staged_hexes:
                        all_ready = False
                        break
                except SyncH4Error:
                    all_ready = False
                    break
            next_state = "ready" if all_ready else "staging"
            conn.execute(
                "UPDATE sync_h4_manifests SET staged_blobs_json = ?, state = ?, updated_at = ? "
                "WHERE user_id = ? AND dataset_id = ? AND manifest_id = ?",
                (json.dumps(staged), next_state, now, self._user_id, dataset_id, manifest_id),
            )
            if next_state == "ready":
                self._flush_pending_manifest_envelopes_in_tx(
                    conn,
                    dataset_id=dataset_id,
                    manifest_id=manifest_id,
                )
        return {
            "manifest_id": manifest_id,
            "state": next_state,
            "staged_blobs": staged,
            "required_count": len(required),
            "staged_count": len(staged),
            "verified_size_bytes": verified_size,
        }

    def pull(
        self,
        *,
        dataset_id: str,
        expected_consent_revision: int,
        after_cursor: int = 0,
        limit: int = 100,
        device_id: str | None = None,
    ) -> dict[str, Any]:
        """Return envelopes after cursor without advancing past unready manifest-bound envelopes (F07)."""
        with self._immediate_tx() as conn:
            self._assert_consent_fence_in_tx(
                conn,
                dataset_id=dataset_id,
                expected_consent_revision=expected_consent_revision,
            )
            self._assert_device_authorized_in_tx(
                conn,
                device_id=device_id,
                dataset_id=dataset_id,
                required=False,
            )
            unready_rows = conn.execute(
                "SELECT manifest_id FROM sync_h4_manifests "
                "WHERE user_id = ? AND dataset_id = ? AND state <> 'ready'",
                (self._user_id, dataset_id),
            ).fetchall()
            unready_manifests = {r["manifest_id"] for r in unready_rows}

            rows = conn.execute(
                "SELECT * FROM sync_h4_envelopes "
                "WHERE user_id = ? AND dataset_id = ? AND server_cursor > ? "
                "ORDER BY server_cursor ASC LIMIT ?",
                (self._user_id, dataset_id, after_cursor, limit),
            ).fetchall()

            envelopes: list[dict[str, Any]] = []
            held_manifest_ids: list[str] = []
            last_delivered_cursor = after_cursor
            for row in rows:
                mid = row["manifest_id"]
                if mid and mid in unready_manifests:
                    if mid not in held_manifest_ids:
                        held_manifest_ids.append(mid)
                    break
                envelopes.append(
                    {
                        "server_cursor": int(row["server_cursor"]),
                        "client_envelope_id": row["client_envelope_id"],
                        "domain": row["domain"],
                        "object_id": row["object_id"],
                        "operation": row["operation"],
                        "object_revision": int(row["object_revision"]),
                        "content_hash": row["content_hash"],
                        "payload": json.loads(row["payload_json"]),
                        "manifest_id": mid,
                        "created_at": row["created_at"],
                    }
                )
                last_delivered_cursor = int(row["server_cursor"])

        return {
            "dataset_id": dataset_id,
            "consent_revision": expected_consent_revision,
            "envelopes": envelopes,
            "held_manifest_ids": held_manifest_ids,
            "next_cursor": last_delivered_cursor,
        }

    def resolve_conflict(
        self,
        *,
        dataset_id: str,
        expected_consent_revision: int,
        conflict_id: str,
        action: ConflictAction,
        device_id: str | None = None,
    ) -> dict[str, Any]:
        """Resolve an unresolved conflict via explicit overwrite, duplicate_rename, or skip (F06)."""
        with self._chat_copy_guard(), self._immediate_tx() as conn:
            self._assert_consent_fence_in_tx(
                conn,
                dataset_id=dataset_id,
                expected_consent_revision=expected_consent_revision,
            )
            self._assert_device_authorized_in_tx(
                conn,
                device_id=device_id,
                dataset_id=dataset_id,
                required=False,
            )
            row = conn.execute(
                "SELECT * FROM sync_h4_conflicts WHERE conflict_id = ? AND user_id = ? AND dataset_id = ?",
                (conflict_id, self._user_id, dataset_id),
            ).fetchone()
            if row is None:
                raise SyncH4Error("conflict_not_found", f"Conflict {conflict_id} not found.", status_code=404)
            if row["status"] == "resolved":
                if row["resolution_action"] == action:
                    return {
                        "conflict_id": conflict_id,
                        "action": action,
                        "status": "resolved",
                        "created_duplicate_id": row["created_duplicate_id"],
                        "idempotent_replay": True,
                    }
                raise SyncH4Error(
                    "conflict_already_resolved",
                    f"Conflict {conflict_id} was already resolved with action {row['resolution_action']!r}.",
                    status_code=409,
                )

            domain: SyncH4Domain = row["domain"]
            object_id = str(row["object_id"])
            local_payload = json.loads(row["local_payload_json"])
            remote_payload = json.loads(row["remote_payload_json"])
            created_duplicate_id: str | None = None

            if action == "overwrite":
                cur_obj = conn.execute(
                    "SELECT revision FROM sync_h4_objects "
                    "WHERE user_id = ? AND dataset_id = ? AND domain = ? AND object_id = ?",
                    (self._user_id, dataset_id, domain, object_id),
                ).fetchone()
                next_rev = (int(cur_obj["revision"]) + 1) if cur_obj else 1
                h = _payload_hash(local_payload)
                now = _utc_now()
                self._materialize_to_chacha(domain, object_id, "edit", local_payload)
                cur = conn.execute(
                    "INSERT INTO sync_h4_envelopes "
                    "(user_id, dataset_id, device_id, client_envelope_id, domain, object_id, operation, "
                    "object_revision, content_hash, payload_json, manifest_id, materialized, created_at) "
                    "VALUES (?, ?, 'conflict-resolve', ?, ?, ?, 'edit', ?, ?, ?, NULL, 1, ?)",
                    (
                        self._user_id,
                        dataset_id,
                        f"resolve-{conflict_id}",
                        domain,
                        object_id,
                        next_rev,
                        h,
                        json.dumps(local_payload, sort_keys=True),
                        now,
                    ),
                )
                cursor_id = int(cur.lastrowid or 0)
                conn.execute(
                    "UPDATE sync_h4_objects SET revision = ?, content_hash = ?, deleted = 0, "
                    "payload_json = ?, server_cursor = ?, updated_at = ? "
                    "WHERE user_id = ? AND dataset_id = ? AND domain = ? AND object_id = ?",
                    (
                        next_rev,
                        h,
                        json.dumps(local_payload, sort_keys=True),
                        cursor_id,
                        now,
                        self._user_id,
                        dataset_id,
                        domain,
                        object_id,
                    ),
                )
            elif action == "duplicate_rename":
                created_duplicate_id = str(uuid.uuid4())
                dup_payload = dict(local_payload)
                if domain == "chat.conversation":
                    dup_payload["title"] = f"{dup_payload.get('title') or 'Conversation'} (Conflict Copy)"
                elif domain == "chat.message":
                    # Edit conflicts may omit conversation_id/sender; inherit from existing server message.
                    if not str(dup_payload.get("conversation_id") or "").strip():
                        existing_msg = self._chat_db.get_message_by_id(object_id) or {}
                        inherited_conv = (
                            existing_msg.get("conversation_id")
                            or remote_payload.get("conversation_id")
                        )
                        if inherited_conv:
                            dup_payload["conversation_id"] = inherited_conv
                    if not (dup_payload.get("sender") or dup_payload.get("role")):
                        existing_msg = self._chat_db.get_message_by_id(object_id) or {}
                        inherited_sender = (
                            existing_msg.get("sender")
                            or remote_payload.get("sender")
                            or remote_payload.get("role")
                        )
                        if inherited_sender:
                            dup_payload["sender"] = inherited_sender
                h = _payload_hash(dup_payload)
                now = _utc_now()
                self._materialize_to_chacha(domain, created_duplicate_id, "upsert", dup_payload)
                cur = conn.execute(
                    "INSERT INTO sync_h4_envelopes "
                    "(user_id, dataset_id, device_id, client_envelope_id, domain, object_id, operation, "
                    "object_revision, content_hash, payload_json, manifest_id, materialized, created_at) "
                    "VALUES (?, ?, 'conflict-resolve', ?, ?, ?, 'upsert', 1, ?, ?, NULL, 1, ?)",
                    (
                        self._user_id,
                        dataset_id,
                        f"dup-{conflict_id}",
                        domain,
                        created_duplicate_id,
                        h,
                        json.dumps(dup_payload, sort_keys=True),
                        now,
                    ),
                )
                cursor_id = int(cur.lastrowid or 0)
                conn.execute(
                    "INSERT INTO sync_h4_objects "
                    "(user_id, dataset_id, domain, object_id, revision, content_hash, deleted, "
                    "payload_json, manifest_id, server_cursor, updated_at) "
                    "VALUES (?, ?, ?, ?, 1, ?, 0, ?, NULL, ?, ?)",
                    (
                        self._user_id,
                        dataset_id,
                        domain,
                        created_duplicate_id,
                        h,
                        json.dumps(dup_payload, sort_keys=True),
                        cursor_id,
                        now,
                    ),
                )

            now = _utc_now()
            updated = conn.execute(
                "UPDATE sync_h4_conflicts SET status = 'resolved', resolution_action = ?, "
                "created_duplicate_id = ?, resolved_at = ? "
                "WHERE conflict_id = ? AND user_id = ? AND status = 'unresolved'",
                (action, created_duplicate_id, now, conflict_id, self._user_id),
            )
            if updated.rowcount != 1:
                raise SyncH4Error(
                    "conflict_already_resolved",
                    f"Conflict {conflict_id} was concurrently resolved.",
                    status_code=409,
                )

        return {
            "conflict_id": conflict_id,
            "action": action,
            "status": "resolved",
            "created_duplicate_id": created_duplicate_id,
        }
