"""Sync v2 H4 Chat Continuity service: consent_revision detach fencing (F04),
CAS versioned chat.message edits/restore & structured conflicts (F06),
and atomic receiver-gated chat attachment/structured-state manifests (F07).

Stored in an isolated per-user SQLite operational database (outside ``ChaChaNotes_DB``)
so ``ChaChaNotes_DB`` DDL remains strictly untouched (ADR-138).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from tldw_Server_API.app.core.Chat.retained_thinking import strip_run_bound_continuation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

SyncH4Operation = Literal["upsert", "append", "edit", "tombstone", "restore"]
SyncH4Domain = Literal["chat.conversation", "chat.message"]
ConflictAction = Literal["overwrite", "duplicate_rename", "skip"]


class SyncH4Error(ValueError):
    """Typed Sync v2 H4 error with stable wire code and HTTP status."""

    def __init__(self, code: str, message: str, *, status_code: int = 409) -> None:
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(message)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _payload_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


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
    user_id: str
    consent_revision: int
    sync_enabled: bool
    detached_epochs: dict[str, int]
    updated_at: str


class ChatSyncH4Service:
    """Durable Sync v2 H4 coordinator backed by a lightweight per-user SQLite DB."""

    def __init__(self, state_db_path: str | Path, chat_db: CharactersRAGDB, user_id: str) -> None:
        self._state_db_path = Path(state_db_path)
        self._state_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._chat_db = chat_db
        self._user_id = str(user_id)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._state_db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sync_h4_consent (
                    user_id TEXT PRIMARY KEY,
                    consent_revision INTEGER NOT NULL DEFAULT 1,
                    sync_enabled INTEGER NOT NULL DEFAULT 1,
                    detached_epochs_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sync_h4_objects (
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
                    PRIMARY KEY (dataset_id, domain, object_id)
                );
                CREATE TABLE IF NOT EXISTS sync_h4_envelopes (
                    server_cursor INTEGER PRIMARY KEY AUTOINCREMENT,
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
                    created_at TEXT NOT NULL,
                    UNIQUE (dataset_id, client_envelope_id)
                );
                CREATE TABLE IF NOT EXISTS sync_h4_conflicts (
                    conflict_id TEXT PRIMARY KEY,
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
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                );
                CREATE TABLE IF NOT EXISTS sync_h4_manifests (
                    manifest_id TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    fork_lineage_json TEXT,
                    settings_json TEXT,
                    required_blobs_json TEXT NOT NULL,
                    staged_blobs_json TEXT NOT NULL,
                    tombstones_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                );
                """
            )

    def get_consent(self) -> SyncConsentState:
        with self._connect() as conn:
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

    def update_consent(
        self,
        *,
        sync_enabled: bool,
        detach_dataset_id: str | None = None,
    ) -> SyncConsentState:
        """Monotonically bump ``consent_revision`` on disable, re-enable, or dataset detach (F04)."""
        current = self.get_consent()
        next_rev = current.consent_revision + 1
        detached = dict(current.detached_epochs)
        if detach_dataset_id:
            detached[detach_dataset_id] = next_rev
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "UPDATE sync_h4_consent SET consent_revision = ?, sync_enabled = ?, "
                "detached_epochs_json = ?, updated_at = ? WHERE user_id = ?",
                (next_rev, 1 if sync_enabled else 0, json.dumps(detached, sort_keys=True), now, self._user_id),
            )
        return SyncConsentState(self._user_id, next_rev, sync_enabled, detached, now)

    def _assert_consent_fence(self, *, dataset_id: str, expected_consent_revision: int) -> SyncConsentState:
        state = self.get_consent()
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
        detached_epoch = state.detached_epochs.get(dataset_id)
        if detached_epoch is not None and detached_epoch >= expected_consent_revision:
            raise SyncH4Error(
                "sync_dataset_detached",
                f"Dataset {dataset_id} was detached at consent revision {detached_epoch}.",
                status_code=409,
            )
        return state

    def _materialize_to_chacha(
        self,
        domain: SyncH4Domain,
        object_id: str,
        operation: SyncH4Operation,
        payload: dict[str, Any],
    ) -> None:
        """Apply accepted H4 envelope to ChaChaNotes_DB cleanly without DDL changes."""
        if domain == "chat.conversation":
            existing = self._chat_db.get_conversation_by_id(object_id)
            if operation == "tombstone":
                if existing:
                    with self._chat_db.transaction() as conn:
                        conn.execute("UPDATE conversations SET deleted = 1 WHERE id = ?", (object_id,))
                return
            if operation == "restore":
                with self._chat_db.transaction() as conn:
                    conn.execute("UPDATE conversations SET deleted = 0 WHERE id = ?", (object_id,))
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
                        "UPDATE conversations SET title = ?, deleted = 0 WHERE id = ?",
                        (payload.get("title") or existing.get("title") or "Synced Conversation", object_id),
                    )
            if isinstance(payload.get("settings"), dict) and hasattr(self._chat_db, "upsert_conversation_settings"):
                self._chat_db.upsert_conversation_settings(object_id, payload["settings"])
            return

        # domain == "chat.message"
        existing_msg = self._chat_db.get_message_by_id(object_id)
        if operation == "tombstone":
            if existing_msg:
                with self._chat_db.transaction() as conn:
                    conn.execute("UPDATE messages SET deleted = 1 WHERE id = ?", (object_id,))
            return
        if operation == "restore":
            with self._chat_db.transaction() as conn:
                conn.execute("UPDATE messages SET deleted = 0 WHERE id = ?", (object_id,))
            return
        if existing_msg is None:
            conv_id = str(payload.get("conversation_id") or "")
            if conv_id and self._chat_db.get_conversation_by_id(conv_id) is None:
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
                    "UPDATE messages SET content = ?, deleted = 0 WHERE id = ?",
                    (payload.get("content") if payload.get("content") is not None else existing_msg.get("content", ""), object_id),
                )
        extra = payload.get("extra_metadata")
        tool_calls = payload.get("tool_calls")
        if (extra or tool_calls) and hasattr(self._chat_db, "add_message_metadata"):
            self._chat_db.add_message_metadata(
                object_id,
                tool_calls=tool_calls if isinstance(tool_calls, list) else None,
                extra=extra if isinstance(extra, dict) else None,
            )

    def push(
        self,
        *,
        dataset_id: str,
        device_id: str,
        expected_consent_revision: int,
        envelopes: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Apply CAS-checked chat envelopes with idempotent client_envelope_id replay (F04/F06)."""
        self._assert_consent_fence(
            dataset_id=dataset_id,
            expected_consent_revision=expected_consent_revision,
        )
        accepted: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []

        with self._connect() as conn:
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

                # Idempotent replay on identical client_envelope_id
                dup = conn.execute(
                    "SELECT server_cursor, object_revision, content_hash FROM sync_h4_envelopes "
                    "WHERE dataset_id = ? AND client_envelope_id = ?",
                    (dataset_id, client_env_id),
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
                    "SELECT * FROM sync_h4_objects WHERE dataset_id = ? AND domain = ? AND object_id = ?",
                    (dataset_id, domain, object_id),
                ).fetchone()

                # CAS conflict check on concurrent edits / deletes / divergent appends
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
                        "(conflict_id, dataset_id, domain, object_id, client_envelope_id, base_revision, "
                        "server_revision, local_payload_json, remote_payload_json, status, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'unresolved', ?)",
                        (
                            conflict_id,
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

                next_rev = (int(current["revision"]) + 1) if current is not None else 1
                now = _utc_now()
                cur = conn.execute(
                    "INSERT INTO sync_h4_envelopes "
                    "(dataset_id, device_id, client_envelope_id, domain, object_id, operation, "
                    "object_revision, content_hash, payload_json, manifest_id, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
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
                        now,
                    ),
                )
                server_cursor = int(cur.lastrowid or 0)
                deleted_int = 1 if operation == "tombstone" else 0
                conn.execute(
                    "INSERT INTO sync_h4_objects "
                    "(dataset_id, domain, object_id, revision, content_hash, deleted, payload_json, manifest_id, server_cursor, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(dataset_id, domain, object_id) DO UPDATE SET "
                    "revision=excluded.revision, content_hash=excluded.content_hash, deleted=excluded.deleted, "
                    "payload_json=excluded.payload_json, manifest_id=excluded.manifest_id, "
                    "server_cursor=excluded.server_cursor, updated_at=excluded.updated_at",
                    (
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
                self._materialize_to_chacha(domain, object_id, operation, payload)
                accepted.append(
                    {
                        "client_envelope_id": client_env_id,
                        "object_id": object_id,
                        "server_cursor": server_cursor,
                        "object_revision": next_rev,
                        "idempotent_replay": False,
                    }
                )

            max_row = conn.execute(
                "SELECT COALESCE(MAX(server_cursor), 0) AS m FROM sync_h4_envelopes WHERE dataset_id = ?",
                (dataset_id,),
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
    ) -> dict[str, Any]:
        """Register an attachment & structured-state manifest gated by receiver readiness (F07)."""
        self._assert_consent_fence(
            dataset_id=dataset_id,
            expected_consent_revision=expected_consent_revision,
        )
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
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sync_h4_manifests "
                "(manifest_id, dataset_id, conversation_id, state, fork_lineage_json, settings_json, "
                "required_blobs_json, staged_blobs_json, tombstones_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, '[]', ?, ?) "
                "ON CONFLICT(manifest_id) DO UPDATE SET state=excluded.state, "
                "required_blobs_json=excluded.required_blobs_json, tombstones_json=excluded.tombstones_json, "
                "updated_at=excluded.updated_at",
                (
                    manifest_id,
                    dataset_id,
                    conversation_id,
                    state,
                    json.dumps(fork_lineage) if fork_lineage else None,
                    json.dumps(settings) if settings else None,
                    json.dumps(required_blobs),
                    json.dumps(tombstones or []),
                    now,
                ),
            )
        return {
            "manifest_id": manifest_id,
            "conversation_id": conversation_id,
            "state": state,
            "required_count": len(required_blobs),
            "staged_count": 0,
        }

    def stage_manifest_blob(
        self,
        *,
        dataset_id: str,
        expected_consent_revision: int,
        manifest_id: str,
        blob_hash: str,
    ) -> dict[str, Any]:
        """Mark one verified blob staged; promote manifest to ``ready`` atomically when complete."""
        self._assert_consent_fence(
            dataset_id=dataset_id,
            expected_consent_revision=expected_consent_revision,
        )
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sync_h4_manifests WHERE manifest_id = ? AND dataset_id = ?",
                (manifest_id, dataset_id),
            ).fetchone()
            if row is None:
                raise SyncH4Error("manifest_not_found", f"Manifest {manifest_id} not found.", status_code=404)
            required = json.loads(row["required_blobs_json"])
            staged = list(dict.fromkeys([*json.loads(row["staged_blobs_json"]), blob_hash]))
            tombstones = json.loads(row["tombstones_json"] or "[]")
            satisfied = set(staged) | {
                str(t.get("blob_hash") or t.get("asset_id") or "")
                for t in tombstones
                if isinstance(t, dict)
            }
            all_ready = all(str(b.get("blob_hash") or "") in satisfied for b in required)
            next_state = "ready" if all_ready else "staging"
            now = _utc_now()
            conn.execute(
                "UPDATE sync_h4_manifests SET staged_blobs_json = ?, state = ?, updated_at = ? WHERE manifest_id = ?",
                (json.dumps(staged), next_state, now, manifest_id),
            )
        return {
            "manifest_id": manifest_id,
            "state": next_state,
            "staged_blobs": staged,
            "required_count": len(required),
            "staged_count": len(staged),
        }

    def pull(
        self,
        *,
        dataset_id: str,
        expected_consent_revision: int,
        after_cursor: int = 0,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Return envelopes after cursor while withholding unready manifest-bound envelopes (F07)."""
        self._assert_consent_fence(
            dataset_id=dataset_id,
            expected_consent_revision=expected_consent_revision,
        )
        with self._connect() as conn:
            unready_rows = conn.execute(
                "SELECT manifest_id FROM sync_h4_manifests WHERE dataset_id = ? AND state <> 'ready'",
                (dataset_id,),
            ).fetchall()
            unready_manifests = {r["manifest_id"] for r in unready_rows}

            rows = conn.execute(
                "SELECT * FROM sync_h4_envelopes WHERE dataset_id = ? AND server_cursor > ? "
                "ORDER BY server_cursor ASC LIMIT ?",
                (dataset_id, after_cursor, limit),
            ).fetchall()

            envelopes: list[dict[str, Any]] = []
            held_manifest_ids: list[str] = []
            last_delivered_cursor = after_cursor
            for row in rows:
                mid = row["manifest_id"]
                if mid and mid in unready_manifests:
                    if mid not in held_manifest_ids:
                        held_manifest_ids.append(mid)
                    continue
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
    ) -> dict[str, Any]:
        """Resolve an unresolved conflict via explicit overwrite, duplicate_rename, or skip (F06)."""
        self._assert_consent_fence(
            dataset_id=dataset_id,
            expected_consent_revision=expected_consent_revision,
        )
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sync_h4_conflicts WHERE conflict_id = ? AND dataset_id = ?",
                (conflict_id, dataset_id),
            ).fetchone()
            if row is None:
                raise SyncH4Error("conflict_not_found", f"Conflict {conflict_id} not found.", status_code=404)
            domain: SyncH4Domain = row["domain"]
            object_id = str(row["object_id"])
            local_payload = json.loads(row["local_payload_json"])
            created_duplicate_id: str | None = None

            if action == "overwrite":
                cur_obj = conn.execute(
                    "SELECT revision FROM sync_h4_objects WHERE dataset_id = ? AND domain = ? AND object_id = ?",
                    (dataset_id, domain, object_id),
                ).fetchone()
                next_rev = (int(cur_obj["revision"]) + 1) if cur_obj else 1
                h = _payload_hash(local_payload)
                now = _utc_now()
                cur = conn.execute(
                    "INSERT INTO sync_h4_envelopes "
                    "(dataset_id, device_id, client_envelope_id, domain, object_id, operation, "
                    "object_revision, content_hash, payload_json, manifest_id, created_at) "
                    "VALUES (?, 'conflict-resolve', ?, ?, ?, 'edit', ?, ?, ?, NULL, ?)",
                    (dataset_id, f"resolve-{conflict_id}", domain, object_id, next_rev, h, json.dumps(local_payload, sort_keys=True), now),
                )
                cursor_id = int(cur.lastrowid or 0)
                conn.execute(
                    "UPDATE sync_h4_objects SET revision = ?, content_hash = ?, payload_json = ?, server_cursor = ?, updated_at = ? "
                    "WHERE dataset_id = ? AND domain = ? AND object_id = ?",
                    (next_rev, h, json.dumps(local_payload, sort_keys=True), cursor_id, now, dataset_id, domain, object_id),
                )
                self._materialize_to_chacha(domain, object_id, "edit", local_payload)
            elif action == "duplicate_rename":
                created_duplicate_id = str(uuid.uuid4())
                dup_payload = dict(local_payload)
                if domain == "chat.conversation":
                    dup_payload["title"] = f"{dup_payload.get('title') or 'Conversation'} (Conflict Copy)"
                h = _payload_hash(dup_payload)
                now = _utc_now()
                cur = conn.execute(
                    "INSERT INTO sync_h4_envelopes "
                    "(dataset_id, device_id, client_envelope_id, domain, object_id, operation, "
                    "object_revision, content_hash, payload_json, manifest_id, created_at) "
                    "VALUES (?, 'conflict-resolve', ?, ?, ?, 'upsert', 1, ?, ?, NULL, ?)",
                    (dataset_id, f"dup-{conflict_id}", domain, created_duplicate_id, h, json.dumps(dup_payload, sort_keys=True), now),
                )
                cursor_id = int(cur.lastrowid or 0)
                conn.execute(
                    "INSERT INTO sync_h4_objects "
                    "(dataset_id, domain, object_id, revision, content_hash, deleted, payload_json, manifest_id, server_cursor, updated_at) "
                    "VALUES (?, ?, ?, 1, ?, 0, ?, NULL, ?, ?)",
                    (dataset_id, domain, created_duplicate_id, h, json.dumps(dup_payload, sort_keys=True), cursor_id, now),
                )
                self._materialize_to_chacha(domain, created_duplicate_id, "upsert", dup_payload)

            now = _utc_now()
            conn.execute(
                "UPDATE sync_h4_conflicts SET status = 'resolved', resolution_action = ?, resolved_at = ? "
                "WHERE conflict_id = ?",
                (action, now, conflict_id),
            )

        return {
            "conflict_id": conflict_id,
            "action": action,
            "status": "resolved",
            "created_duplicate_id": created_duplicate_id,
        }
