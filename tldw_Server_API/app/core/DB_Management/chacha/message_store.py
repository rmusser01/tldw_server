from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.Chat.history_selection import (
    REPLY_ACTION_REFUSED_QUESTION,
    HistoryBranchChangedError,
    HistoryEditTargetChangedError,
    HistoryFencesV1,
    HistorySelectionError,
    HistorySelectionSnapshotV1,
    history_branch_leaves,
    reply_action_refusal,
    resolve_legacy_projection,
    resolve_parent_path,
    snapshot_to_wire,
)
from tldw_Server_API.app.core.Chat.history_selection_schemas import (
    HistoryAdmissionReferenceV1,
    HistoryAdmissionV1,
    HistoryResultV1,
    HistorySelectionV1,
)
from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    _CHACHA_NONCRITICAL_EXCEPTIONS,
    BackendType,
    CharactersRAGDBError,
    ConflictError,
    FTSQueryTranslator,
    InputError,
    OwnerScope,
    logger,
)
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError
from tldw_Server_API.app.core.Utils.chat_sender import USER_SENDER_ALIASES
from tldw_Server_API.app.core.Utils.generation_metadata import (
    GENERATION_METADATA_KEYS,
    validate_generation_metadata,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext


MAX_CHAT_ATTACHMENT_READ_BYTES = 32 * 1024 * 1024

class MessageStore:
    """Focused persistence seam for message CRUD operations."""

    def __init__(self, ctx: ChaChaContext) -> None:
        self._ctx = ctx
        self._last_message_order_timestamp: str | None = None
        self._message_order_lock = threading.Lock()

    @staticmethod
    def _history_digest(value: Any) -> str:
        """Hash finite canonical JSON for native storage provenance."""
        encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
            "utf-8"
        )
        return "sha256:" + hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _history_owner_key(owner_client_id: str, owner_key: str | None) -> str:
        """Use an adapter namespace externally; the fallback is internal to this DB."""
        if not isinstance(owner_client_id, str) or not owner_client_id.strip():
            raise NotFoundError("Conversation not found.")
        if owner_key is not None and (not isinstance(owner_key, str) or not owner_key.strip()):
            raise HistorySelectionError("invalid_owner_key")
        return owner_key if owner_key is not None else f"native-client:{owner_client_id}"

    def _lock_history_owner(
        self, conn: Any, conversation_id: str, owner_client_id: str | None = None, *, include_deleted: bool = False
    ) -> None:
        """Serialize the conversation before locking message rows or metadata."""
        if owner_client_id is None and self._ctx.backend_type == BackendType.POSTGRESQL:
            owner_client_id = str(self._ctx.client_id)
        query = "SELECT id FROM conversations WHERE id = ?"
        if not include_deleted:
            query += " AND deleted = FALSE"
        params = (conversation_id,)
        if owner_client_id is not None:
            query += " AND client_id = ?"
            params += (owner_client_id,)
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        if conn.execute(query, params).fetchone() is None:
            raise NotFoundError("Conversation not found.")

    def _lock_message_conversation(self, conn: Any, message_id: str) -> str | None:
        """Keep legacy deleted-row access while acquiring the shared fence first."""
        row = conn.execute("SELECT conversation_id FROM messages WHERE id = ?", (message_id,)).fetchone()
        if row is None:
            return None
        conversation_id = str(self._row_value(row, "conversation_id"))
        self._lock_history_owner(conn, conversation_id, include_deleted=True)
        return conversation_id

    @staticmethod
    def _validate_live_message_parent(conn: Any, conversation_id: str, parent_id: str | None) -> None:
        """A parent must remain live in the same serialized conversation."""
        if (
            parent_id is not None
            and conn.execute(
                "SELECT id FROM messages WHERE id = ? AND conversation_id = ? AND deleted = FALSE",
                (parent_id, conversation_id),
            ).fetchone()
            is None
        ):
            raise InputError("parent_message_unavailable")

    def _read_history_snapshot(
        self,
        conversation_id: str,
        *,
        owner_client_id: str,
        owner_key: str,
        projection_id: str | None,
        conn: Any,
        selected_ids: tuple[str, ...] = (),
        include_message_versions: bool = False,
        edit_precondition: tuple[Mapping[str, Any], str] | None = None,
    ) -> tuple[HistorySelectionSnapshotV1, tuple[dict[str, Any], ...]]:
        """One statement captures all fences, rows, metadata, assets and an optional base.

        Hash binary values in the engine, returning bytes only for requested content.
        Window gating enforces a 32 MiB selected image budget before bytes cross the
        database boundary. No display loader, per-message query or row cap is used.
        """
        postgres = self._ctx.backend_type == BackendType.POSTGRESQL
        image_data_sql = "CASE WHEN mi.message_id IS NOT NULL THEN mi.image_data ELSE m.image_data END"
        if postgres:
            requested_sql = "SELECT jsonb_array_elements_text(CAST(? AS JSONB)) AS id"

            def text_hash(field: str) -> str:
                return f"encode(sha256(convert_to(COALESCE({field}, ''), 'UTF8')), 'hex')"

            binary_hash = f"encode(sha256({image_data_sql}), 'hex')"
            byte_length = "octet_length"
        else:

            requested_sql = "SELECT value AS id FROM json_each(?)"

            def text_hash(field: str) -> str:
                return f"h1_sha256(COALESCE({field}, ''))"

            binary_hash = f"h1_sha256({image_data_sql})"
            byte_length = "length"
        # Keep per-conversation payloads out of the per-message window sort. Even
        # CASE around a joined payload can materialize it once per message first.
        # Scalar reads in the first-row CASE preserve one-statement coherence.
        # All interpolated expressions are fixed backend SQL, never caller identifiers.
        query = f"""
            WITH requested AS ({requested_sql})
            SELECT c.version AS conversation_version, c.history_version,
                   cs.settings_version, cs.conversation_id AS settings_row_id,
                   bs.conversation_id AS behavior_row_id,
                   bs.status AS behavior_status, bs.schema_version AS behavior_schema_version,
                   bs.digest AS behavior_digest, bs.size_bytes AS behavior_size_bytes,
                   CASE WHEN ROW_NUMBER() OVER (ORDER BY m.timestamp, m.last_modified, m.id, mi.position) = 1
                        THEN {text_hash('(SELECT behavior.canonical_json FROM conversation_behavior_snapshots behavior WHERE behavior.conversation_id = c.id)')}
                        END AS behavior_content_hash,
                   CASE WHEN ROW_NUMBER() OVER (ORDER BY m.timestamp, m.last_modified, m.id, mi.position) = 1
                        THEN (SELECT settings.settings_json FROM conversation_settings settings
                              WHERE settings.conversation_id = c.id) END AS settings_json,
                   CASE WHEN ROW_NUMBER() OVER (ORDER BY m.timestamp, m.last_modified, m.id, mi.position) = 1
                        THEN (SELECT projection.confirmation_json FROM conversation_history_projections projection
                              WHERE projection.conversation_id = c.id AND projection.client_id = c.client_id
                                AND projection.owner_key = ? AND projection.projection_id = ?) END AS projection_json,
                   c.character_id, c.assistant_kind, c.assistant_id, c.persona_memory_mode,
                   c.scope_type, c.workspace_id,
                   m.id, m.parent_message_id, m.sender, m.version AS message_version,
                   m.history_admission_json, SUBSTR(COALESCE(m.content, ''), 1, 200) AS preview,
                   {text_hash('m.content')} AS content_hash,
                   mm.message_id AS metadata_id,
                   {text_hash('mm.tool_calls_json')} AS tool_calls_hash,
                   {text_hash('mm.extra_json')} AS extra_hash,
                   CAST(mm.last_modified AS TEXT) AS metadata_modified,
                   mi.message_id AS ordered_image_message_id, mi.position,
                   CASE WHEN mi.message_id IS NOT NULL THEN mi.image_mime_type ELSE m.image_mime_type END AS image_mime,
                   {binary_hash} AS image_hash,
                   CASE WHEN requested.id IS NOT NULL THEN m.content END AS selected_text,
                   CASE WHEN requested.id IS NOT NULL THEN mm.tool_calls_json END AS selected_tools,
                   CASE WHEN requested.id IS NOT NULL THEN mm.extra_json END AS selected_extra,
                   SUM(CASE WHEN requested.id IS NOT NULL
                       THEN COALESCE({byte_length}({image_data_sql}), 0) ELSE 0 END)
                       OVER () AS selected_image_bytes,
                   CASE WHEN requested.id IS NOT NULL AND
                       SUM(CASE WHEN requested.id IS NOT NULL
                           THEN COALESCE({byte_length}({image_data_sql}), 0) ELSE 0 END)
                           OVER () <= 33554432
                       THEN {image_data_sql} END AS selected_image
            FROM conversations c
            LEFT JOIN conversation_settings cs ON cs.conversation_id = c.id
            LEFT JOIN conversation_behavior_snapshots bs ON bs.conversation_id = c.id
            LEFT JOIN messages m ON m.conversation_id = c.id AND m.deleted = FALSE
            LEFT JOIN message_metadata mm ON mm.message_id = m.id
            LEFT JOIN message_images mi ON mi.message_id = m.id
            LEFT JOIN requested ON requested.id = m.id
            WHERE c.id = ? AND c.client_id = ? AND c.deleted = FALSE
            ORDER BY m.timestamp, m.last_modified, m.id, mi.position
        """  # nosec B608 - fixed SQL fragments; all input values are bound
        result = conn.execute(
            query, (json.dumps(selected_ids), owner_key, projection_id, conversation_id, owner_client_id)
        )
        records = result.fetchall()
        if not records:
            raise NotFoundError("Conversation not found.")
        header = dict(records[0])
        if int(header["selected_image_bytes"] or 0) > 33554432:
            raise HistorySelectionError("selected_content_too_large")
        nodes: dict[str, dict[str, Any]] = {}
        contents: dict[str, dict[str, Any]] = {}
        provenance: dict[str, Any] = {}
        selected_set = set(selected_ids)
        for raw in records:
            record = dict(raw)
            mid = record["id"]
            if mid is None:
                continue
            if mid not in nodes:
                try:
                    authority = json.loads(record["history_admission_json"] or "null")
                except (TypeError, ValueError):
                    authority = None
                provenance[mid] = authority
                node = {
                    "id": mid,
                    "conversation_id": conversation_id,
                    "parent_id": record["parent_message_id"],
                    "role": record["sender"],
                    "preview": record["preview"],
                    "settled": not isinstance(authority, dict) or authority.get("settled", True) is True,
                    "metadata": [],
                    "assets": [],
                    "revision": str(record["message_version"]),
                }
                if isinstance(authority, dict) and authority.get("version") == 1:
                    interpretation = authority.get("interpretation", {})
                    if interpretation.get("kind") == "legacy_linear_v1":
                        node["legacy_projection_id"] = interpretation.get("projection_id")
                if record["metadata_id"] is not None:
                    node["metadata"].append(
                        {
                            "id": mid,
                            "kind": "message_metadata",
                            "revision": self._history_digest(
                                [record["tool_calls_hash"], record["extra_hash"], record["metadata_modified"]]
                            ),
                        }
                    )
                nodes[mid] = node
                if mid in selected_set:
                    try:
                        selected_tools = json.loads(record["selected_tools"] or "null")
                        selected_extra = json.loads(record["selected_extra"] or "null")
                    except (TypeError, ValueError) as exc:
                        raise HistorySelectionError("invalid_metadata") from exc
                    contents[mid] = {
                        "id": mid,
                        "message": record["selected_text"] or "",
                        "images": [],
                        "tool_calls": selected_tools,
                        "extra_metadata": selected_extra,
                    }
                    if include_message_versions:
                        # Composition needs the physical version to distinguish an
                        # unedited placeholder; never expose it in capture or hashes.
                        contents[mid]["_message_version"] = record["message_version"]
                node["_source"] = [record["message_version"], record["content_hash"], record["history_admission_json"]]
            if (record["ordered_image_message_id"] is not None
                    or record["image_hash"] is not None or record["image_mime"] is not None):
                position = record["position"] if record["position"] is not None else "primary"
                nodes[mid]["assets"].append(
                    {
                        "id": f"{mid}:{position}",
                        "kind": "image",
                        "revision": self._history_digest([record["image_hash"], record["image_mime"]]),
                    }
                )
                if mid in selected_set:
                    image_bytes = record["selected_image"]
                    if record["ordered_image_message_id"] is not None and (
                        not isinstance(record["position"], int)
                        or record["position"] != len(contents[mid]["images"])
                    ):
                        raise HistorySelectionError("selected_attachment_unavailable")
                    if (not isinstance(image_bytes, (bytes, bytearray, memoryview))
                            or not image_bytes or not record["image_mime"]):
                        raise HistorySelectionError("selected_attachment_unavailable")
                    contents[mid]["images"].append(
                        "data:"
                        + record["image_mime"]
                        + ";base64,"
                        + base64.b64encode(bytes(image_bytes)).decode("ascii")
                    )
        for node in nodes.values():
            source = node.pop("_source")
            node["revision"] = self._history_digest([source, node])
            if node["id"] in contents:
                contents[node["id"]]["revision"] = node["revision"]
                contents[node["id"]]["images"] = tuple(contents[node["id"]]["images"])
        manifest = tuple(nodes.values())
        if edit_precondition is not None:
            original, selection_digest = edit_precondition
            target = nodes.get(original["message_id"])
            if (
                target is None
                or target["role"] != "user"
                or target["settled"] is not True
                or target["revision"] != original["message_revision"]
            ):
                raise HistoryEditTargetChangedError(
                    conversation_id=conversation_id,
                    message_id=original["message_id"],
                    message_revision=original["message_revision"],
                    selection_digest=selection_digest,
                )
        status: dict[str, Any] = {"kind": "legacy_review_required"}
        if projection_id is not None:
            if header["projection_json"] is None:
                raise HistorySelectionError("missing_projection")
            accepted = json.loads(header["projection_json"])
            reviewed = {row["id"]: row["revision"] for row in accepted["source_members"]}
            path = accepted["ordered_path_ids"]
            if any(mid not in nodes or nodes[mid]["revision"] != reviewed[mid] for mid in path):
                raise HistorySelectionError("stale_projection")
            status = {"kind": "legacy_linear_v1", "projection_id": projection_id, "ordered_path_ids": path}
        else:
            try:
                resolve_parent_path(manifest, {"kind": "empty"})
                unversioned = [
                    node
                    for node in manifest
                    if not (
                        isinstance(provenance[node["id"]], dict)
                        and provenance[node["id"]].get("version") == 1
                        and provenance[node["id"]].get("interpretation", {}).get("kind") == "parent_graph_v1"
                    )
                ]
                unversioned_ids = {node["id"] for node in unversioned}
                roots = [node for node in unversioned if node["parent_id"] is None]
                parents = [node["parent_id"] for node in unversioned if node["parent_id"] is not None]
                # Unprotected legacy data must itself be a unique complete chain.
                legacy_chain = not unversioned or (
                    len(roots) == 1
                    and len(parents) == len(set(parents))
                    and all(parent in unversioned_ids for parent in parents)
                )
                if legacy_chain and not any(node.get("legacy_projection_id") for node in manifest):
                    status = {"kind": "parent_graph_v1"}
            except HistorySelectionError:
                status = {"kind": "legacy_review_required"}
        fences = HistoryFencesV1(
            str(header["conversation_version"]), str(header["history_version"]), str(header["settings_version"] or 0)
        )
        context = {
            key: header[key]
            for key in (
                "settings_json",
                "settings_row_id",
                "behavior_row_id",
                "behavior_status",
                "behavior_schema_version",
                "behavior_digest",
                "behavior_size_bytes",
                "behavior_content_hash",
                "character_id",
                "assistant_kind",
                "assistant_id",
                "persona_memory_mode",
                "scope_type",
                "workspace_id",
            )
        }
        # Only the explicitly empty plain policy is representable by H1's legacy copier.
        # Row presence is digest-bound: unreadable required state is never a default.
        plain_settings = header["settings_row_id"] is None
        if not plain_settings:
            try:
                plain_settings = json.loads(header["settings_json"]) == {}
            except (TypeError, ValueError):
                plain_settings = False
        context_digest = self._history_digest(context)
        native_fork_context = {
            "policy": "plain_v1",
            "storage_context_digest": context_digest,
            "supported": plain_settings
            and header["behavior_row_id"] is None
            and all(header[key] is None for key in (
                "character_id", "assistant_kind", "assistant_id", "persona_memory_mode"
            )),
        }
        snapshot = HistorySelectionSnapshotV1(
            version=1,
            owner_key=owner_key,
            conversation_id=conversation_id,
            fences=fences,
            nodes=manifest,
            source_digest=self._history_digest(manifest),
            interpretation_status=status,
            storage_context_digest=context_digest,
            native_fork_context=native_fork_context,
        )
        if any(mid not in contents for mid in selected_ids):
            raise HistorySelectionError("selected_content_mismatch")
        return snapshot, tuple(contents[mid] for mid in selected_ids)

    def get_conversation_history_snapshot(
        self,
        conversation_id: str,
        *,
        owner_client_id: str,
        owner_key: str | None = None,
        projection_id: str | None = None,
        conn: Any | None = None,
        lock_for_update: bool = False,
    ) -> HistorySelectionSnapshotV1:
        """Capture a complete owned manifest, optionally using a caller's admission fence.

        `owner_client_id` is authenticated identity, independently checked against the
        conversation. Browser adapters must supply their verified server/account
        `owner_key`; the default key is only suitable inside this database.
        An explicit projection ID selects the view's immutable accepted legacy base.
        """
        namespace = self._history_owner_key(owner_client_id, owner_key)
        transaction = nullcontext(conn) if conn is not None else self._ctx.transaction()
        with transaction as active:
            if lock_for_update:
                self._lock_history_owner(active, conversation_id, owner_client_id)
            snapshot, _ = self._read_history_snapshot(
                conversation_id,
                owner_client_id=owner_client_id,
                owner_key=namespace,
                projection_id=projection_id,
                conn=active,
            )
            return snapshot

    def read_native_fork_source(
        self,
        view: Mapping[str, Any],
        *,
        owner_client_id: str,
        owner_key: str,
        scope_type: str,
        workspace_id: str | None,
        conn: Any | None = None,
    ) -> tuple[Mapping[str, Any], dict[str, Any], tuple[Mapping[str, Any], ...]]:
        """Detach a fork-purpose read under the existing conversation owner fence.

        Recheck the complete H1 statement snapshot after resume/content reads. A
        concurrent row-first writer may commit after admission, but cannot mix
        settings, accepted snapshot, metadata or image revisions in this result.
        The caller may supply the later atomic fork transaction; no byte I/O or
        live behavior resolution occurs here. H1 send admission is unchanged.
        """
        from tldw_Server_API.app.core.Chat.history_selection import (
            _freeze_json,
            resolve_history_selection,
        )

        namespace = self._history_owner_key(owner_client_id, owner_key)
        if view.get("owner_key") not in {None, namespace}:
            raise HistorySelectionError("owner_conversation_mismatch")
        conversation_id = view["conversation_id"]
        projection_id = view["interpretation"].get("projection_id")
        transaction = nullcontext(conn) if conn is not None else self._ctx.transaction()
        with transaction as active:
            self._lock_history_owner(active, conversation_id, owner_client_id)
            snapshot, _ = self._read_history_snapshot(
                conversation_id,
                owner_client_id=owner_client_id,
                owner_key=namespace,
                projection_id=projection_id,
                conn=active,
            )
            state = self._ctx.db.conversation_resume_store.get_roleplay_resume_state(
                conversation_id,
                conn=active,
                owner_client_id=owner_client_id,
            )
            conversation = state["conversation"]
            if (conversation["scope_type"] or "global", conversation["workspace_id"]) != (scope_type, workspace_id):
                raise HistorySelectionError("scope_mismatch")
            # Unlike the ordinary settings getter, row presence is retained even
            # when required JSON was unreadable. settings_version is NOT NULL.
            state["settings_present"] = state["settings_version"] is not None
            resolved = resolve_history_selection(
                snapshot_to_wire(snapshot),
                {**view, "owner_key": namespace},
                "fork",
                "native-fork-capture-v1",
            )
            if resolved["status"] != "ready":
                raise HistorySelectionError(resolved["code"])
            ids = tuple(row["id"] for row in resolved["rows"])
            fresh, content = self._read_history_snapshot(
                conversation_id,
                owner_client_id=owner_client_id,
                owner_key=namespace,
                projection_id=projection_id,
                conn=active,
                selected_ids=ids,
                include_message_versions=True,
            )
            if (
                snapshot.source_digest != fresh.source_digest
                or snapshot.fences != fresh.fences
                or snapshot.storage_context_digest != fresh.storage_context_digest
            ):
                raise HistorySelectionError("stale_source")
            rows = tuple(_freeze_json({**node, **item}) for node, item in zip(resolved["rows"], content, strict=True))
            return _freeze_json(state), resolved["selection"], rows

    def get_conversation_history_selected_content(
        self,
        conversation_id: str,
        message_ids: Sequence[str],
        *,
        snapshot: HistorySelectionSnapshotV1,
        owner_client_id: str,
        owner_key: str | None = None,
        conn: Any | None = None,
    ) -> tuple[dict[str, Any], ...]:
        """Read all selected text/images/tools/extra metadata bound to a captured source.

        Raises on any source or fence drift; callers must retry capture, never compose
        mixed revisions. Returned dictionaries are detached from database state.
        """
        namespace = self._history_owner_key(owner_client_id, owner_key)
        ids = tuple(message_ids)
        if (
            snapshot.owner_key != namespace
            or snapshot.conversation_id != conversation_id
            or len(set(ids)) != len(ids)
            or any(not isinstance(mid, str) for mid in ids)
        ):
            raise HistorySelectionError("selected_content_mismatch")
        projection_id = snapshot.interpretation_status.get("projection_id")
        transaction = nullcontext(conn) if conn is not None else self._ctx.transaction()
        with transaction as active:
            fresh, content = self._read_history_snapshot(
                conversation_id,
                owner_client_id=owner_client_id,
                owner_key=namespace,
                projection_id=projection_id,
                conn=active,
                selected_ids=ids,
            )
            if (
                snapshot.source_digest != fresh.source_digest
                or snapshot.fences != fresh.fences
                or snapshot.storage_context_digest != fresh.storage_context_digest
            ):
                raise HistorySelectionError("stale_source")
            return content

    def confirm_legacy_history_projection(
        self,
        confirmation: Mapping[str, Any],
        *,
        owner_client_id: str,
        owner_key: str | None = None,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        """Authorize, replay or CAS-insert an immutable LegacyHistoryProjectionV1 wire value.

        A matching authorized replay precedes fresh source validation, including after
        appends or source edits. Reusing its ID for different confirmation bytes fails.
        Caller-owned transactions are never committed here.
        """
        namespace = self._history_owner_key(owner_client_id, owner_key)
        body = dict(confirmation)
        required = {
            "version",
            "projection_id",
            "owner_key",
            "conversation_id",
            "source_digest",
            "fences",
            "source_members",
            "ordered_path_ids",
            "cursor",
            "selection_revision",
        }
        if (
            set(body) != required
            or type(body["version"]) is not int
            or body["version"] != 1
            or body["owner_key"] != namespace
            or not isinstance(body["projection_id"], str)
            or not body["projection_id"]
            or type(body["selection_revision"]) is not int
            or body["selection_revision"] < 0
        ):
            raise HistorySelectionError("invalid_projection")
        try:
            canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise HistorySelectionError("invalid_projection") from exc
        body = json.loads(canonical)
        cursor = body["cursor"]
        path = body["ordered_path_ids"]
        if (
            not isinstance(body["conversation_id"], str)
            or not body["conversation_id"]
            or not isinstance(path, list)
            or any(not isinstance(mid, str) or not mid for mid in path)
            or not isinstance(cursor, dict)
            or cursor.get("kind") not in {"empty", "before_message", "after_message"}
            or set(cursor) != ({"kind"} if cursor.get("kind") == "empty" else {"kind", "message_id"})
            or (cursor.get("kind") != "empty" and not isinstance(cursor.get("message_id"), str))
        ):
            raise HistorySelectionError("invalid_projection")
        cid = body["conversation_id"]
        transaction = nullcontext(conn) if conn is not None else self._ctx.transaction()
        with transaction as active:
            self._lock_history_owner(active, cid, owner_client_id)
            existing = active.execute(
                "SELECT confirmation_json, projection_digest, created_at FROM conversation_history_projections "
                "WHERE client_id = ? AND owner_key = ? AND conversation_id = ? AND projection_id = ?",
                (owner_client_id, namespace, cid, body["projection_id"]),
            ).fetchone()
            if existing is not None:
                record = dict(existing)
                if record["confirmation_json"] != canonical:
                    raise HistorySelectionError("projection_id_conflict")
                return {
                    **json.loads(canonical),
                    "projection_digest": record["projection_digest"],
                    "created_at": record["created_at"],
                }
            fresh, _ = self._read_history_snapshot(
                cid, owner_client_id=owner_client_id, owner_key=namespace, projection_id=None, conn=active
            )
            wire = snapshot_to_wire(fresh)
            members = [{"id": row["id"], "revision": row["revision"]} for row in wire["nodes"]]
            if (
                body["source_digest"] != fresh.source_digest
                or body["fences"] != wire["fences"]
                or body["source_members"] != members
            ):
                raise HistorySelectionError("stale_source")
            try:
                resolve_legacy_projection(wire["nodes"], body["ordered_path_ids"], body["cursor"])
            except (HistorySelectionError, KeyError, TypeError) as exc:
                raise HistorySelectionError("invalid_projection") from exc
            digest = self._history_digest(body)
            created_at = self._ctx.utc_now_iso()
            active.execute(
                "INSERT INTO conversation_history_projections (projection_id, conversation_id, client_id, owner_key, "
                "interpretation_version, source_digest, history_fence, source_members_json, ordered_path_ids_json, "
                "confirmation_json, projection_digest, created_at) VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?)",
                (
                    body["projection_id"],
                    cid,
                    owner_client_id,
                    namespace,
                    body["source_digest"],
                    fresh.fences.history,
                    json.dumps(members),
                    json.dumps(body["ordered_path_ids"]),
                    canonical,
                    digest,
                    created_at,
                ),
            )
            return {**json.loads(canonical), "projection_digest": digest, "created_at": created_at}

    def validate_history_selection(
        self,
        conversation_id: str,
        selection: Mapping[str, Any],
        *,
        owner_client_id: str,
        owner_key: str,
        conn: Any,
        history_edit: Mapping[str, Any] | None = None,
    ) -> tuple[HistorySelectionSnapshotV1, tuple[dict[str, Any], ...]]:
        """Re-resolve retained membership and context under the caller's owner fence."""
        from tldw_Server_API.app.core.Chat.history_selection import resolve_history_selection
        from tldw_Server_API.app.core.Chat.history_selection_schemas import HistorySelectionV1

        body = HistorySelectionV1.model_validate(selection).model_dump(mode="json")
        if body["owner_key"] != owner_key or body["conversation_id"] != conversation_id:
            raise HistorySelectionError("owner_conversation_mismatch")
        fresh, content = self._read_history_snapshot(
            conversation_id,
            owner_client_id=owner_client_id,
            owner_key=owner_key,
            projection_id=body["interpretation"].get("projection_id"),
            conn=conn,
            selected_ids=tuple(row["id"] for row in body["messages"]),
            include_message_versions=True,
            edit_precondition=(history_edit, body["selection_digest"]) if history_edit is not None else None,
        )
        wire = snapshot_to_wire(fresh)
        result = resolve_history_selection(wire, body, body["purpose"], body["request_context_digest"])
        if result["status"] != "ready":
            raise HistorySelectionError(result["code"])
        # Fence changes alone are not evidence of a changed retained path or context.
        if result["selection"]["selection_digest"] != body["selection_digest"] or result["selection"]["messages"] != body["messages"]:
            raise HistorySelectionError("stale_selection")
        return fresh, content

    def _write_history_authority(self, conn: Any, message_id: str, authority: Mapping[str, Any]) -> None:
        """Write owner-only provenance; public CRUD and sync never call this seam."""
        conn.execute(
            "UPDATE messages SET history_admission_json = ? WHERE id = ?",
            (json.dumps(authority, sort_keys=True, ensure_ascii=False, separators=(",", ":")), message_id),
        )

    def _history_message_state(
        self,
        conversation_id: str,
        message_id: str,
        *,
        owner_client_id: str,
        owner_key: str,
        conn: Any,
    ) -> str:
        """Hash the accepted row's state without revalidating its old source projection.

        The immutable interpretation tag is part of row state, but resolving its
        historical base is admission-only. Later source edits are unrelated to
        the accepted input's content, parent, role, metadata and assets.
        """
        fresh, content = self._read_history_snapshot(
            conversation_id,
            owner_client_id=owner_client_id,
            owner_key=owner_key,
            projection_id=None,
            conn=conn,
            selected_ids=(message_id,),
        )
        node = next((row for row in snapshot_to_wire(fresh)["nodes"] if row["id"] == message_id), None)
        if node is None or not content:
            raise HistorySelectionError("stale_parent")
        node.pop("revision")
        item = {key: value for key, value in content[0].items() if key != "revision"}
        return self._history_digest([node, item])

    @staticmethod
    def _history_intent_digest(message: Mapping[str, Any]) -> str:
        """Stable retry identity includes ordered image bytes and explicit parent presence."""

        def encode(value: Any) -> Any:
            if isinstance(value, (bytes, bytearray, memoryview)):
                return {"bytes": base64.b64encode(bytes(value)).decode("ascii")}
            if isinstance(value, Mapping):
                return {key: encode(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [encode(item) for item in value]
            return value

        return MessageStore._history_digest(encode(message))

    @staticmethod
    def _prepare_history_edit(
        selection: Mapping[str, Any],
        messages: Sequence[Mapping[str, Any]],
        history_branch: bool | None,
        history_edit: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Detach strict original intent before the transaction or committed replay."""
        if history_edit is None:
            return None
        from pydantic import ValidationError

        from tldw_Server_API.app.core.Chat.history_selection_schemas import HistoryEditTargetV1

        try:
            target = HistoryEditTargetV1.model_validate(history_edit).model_dump(mode="json")
        except ValidationError as exc:
            raise HistorySelectionError("invalid_history_edit") from exc
        if (
            history_branch is not True
            or selection.get("purpose") != "send"
            or selection.get("cursor") != {"kind": "before_message", "message_id": target["message_id"]}
            or len(messages) != 1
            or messages[0].get("sender") != "user"
        ):
            raise HistorySelectionError("invalid_history_edit")
        return target

    @staticmethod
    def _require_history_tip(
        snapshot: HistorySelectionSnapshotV1,
        parent_id: str | None,
        history_branch: bool | None,
    ) -> None:
        """Refuse a "must extend the latest message" admission whose tip already continued.

        Runs under the owner lock against the validated statement snapshot, so live
        children are exactly the non-deleted rows committed before this admission.
        `None` (field absent) keeps the unchecked admission; `True` is an explicit
        branch. Settlement, which adds replies and regenerated variants, never calls this.
        """
        if history_branch is not False:
            return
        leaves = history_branch_leaves(snapshot.nodes, snapshot.interpretation_status, parent_id)
        if leaves:
            raise HistoryBranchChangedError(
                conversation_id=snapshot.conversation_id,
                parent_message_id=parent_id,
                leaf_ids=leaves,
                history_version=snapshot.fences.history,
            )

    def add_character_alternative(
        self,
        conversation_id: str,
        source_id: str,
        selection: Mapping[str, Any],
        *,
        owner_client_id: str,
        owner_key: str,
        message_id: str,
        content: str,
        validate_limit: Callable[[int], bool],
    ) -> dict[str, Any]:
        """Save one reviewed text sibling under the original parent without moving descendants."""
        if selection.get("purpose") != "send" or selection["interpretation"]["kind"] != "parent_graph_v1":
            raise HistorySelectionError("unsupported_rewrite_history")
        with self._ctx.transaction() as conn:
            self._lock_history_owner(conn, conversation_id, owner_client_id)
            chat = conn.execute(
                "SELECT scope_type, workspace_id, character_id, assistant_kind FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if (
                chat["scope_type"] != "global" or chat["workspace_id"] is not None
                or chat["assistant_kind"] not in (None, "character")
                or (not chat["character_id"] and chat["assistant_kind"] != "character")
            ):
                raise HistorySelectionError("unsupported_rewrite_chat")
            authority = {
                "version": 1,
                "interpretation": {"kind": "parent_graph_v1"},
                "settled": True,
                "alternative_for": source_id,
                "intent_digest": self._history_digest([source_id, selection["selection_digest"], content]),
            }
            # A lost reply is confirmed before the selection check: the chat may have moved on since the save.
            existing = conn.execute(
                "SELECT conversation_id, parent_message_id, sender, content, deleted, history_admission_json "
                "FROM messages WHERE id = ?",
                (message_id,),
            ).fetchone()
            if existing:
                if (
                    existing["conversation_id"] != conversation_id or existing["sender"] != "assistant"
                    or existing["deleted"] or json.loads(existing["history_admission_json"] or "null") != authority
                ):
                    raise HistorySelectionError("message_id_conflict")
                return {"id": message_id, "parent_message_id": existing["parent_message_id"]}
            snapshot, rows = self.validate_history_selection(
                conversation_id, selection, owner_client_id=owner_client_id, owner_key=owner_key, conn=conn,
            )
            original = next((row for row in rows if row["id"] == source_id), None)
            node = next((item for item in snapshot.nodes if item["id"] == source_id), None)
            if not original or not node or node["role"] != "assistant" or not node["settled"]:
                raise HistorySelectionError("invalid_rewrite_target")
            metadata = original.get("extra_metadata") or {}
            if (
                node.get("comparison") or node.get("assets") or original.get("tool_calls") or original.get("images")
                or not original["message"].strip() or metadata.get("sender_role", "assistant") != "assistant"
                or any(key in metadata for key in ("tool_call_id", "function_call", "content_placeholder_reason"))
            ):
                raise HistorySelectionError("unsupported_rewrite_target")
            receipt = {"id": message_id, "parent_message_id": node["parent_id"]}
            validate_limit(len(snapshot.nodes) + 1)
            created = self.add_message(
                {**receipt, "conversation_id": conversation_id, "sender": "assistant",
                 "content": content, "client_id": owner_client_id},
                conn=conn,
            )
            if created != message_id:
                raise HistorySelectionError("alternative_not_saved")
            speaker = {
                key: metadata[key]
                for key in ("sender_role", "sender_name", "speaker_character_id", "speaker_character_name")
                if key in metadata
            }
            if speaker:
                self._add_message_metadata_with_conn(message_id, None, speaker, conn, advance_history=False)
            self._write_history_authority(conn, message_id, authority)
            return receipt

    def append_selected_history_input(
        self,
        conversation_id: str,
        selection: Mapping[str, Any],
        message: Mapping[str, Any],
        *,
        owner_client_id: str,
        owner_key: str,
        conn: Any | None = None,
        history_branch: bool | None = None,
        history_edit: Mapping[str, Any] | None = None,
        document_media_uuid: str | None = None,
    ) -> dict[str, Any]:
        """Atomically validate selected history and append one accepted current input.

        `history_branch=False` requires the selection's last message to have no live
        child (see `_require_history_tip`). A replay of an already-admitted message id
        returns its admission before that check, whatever the flag. Protected Edit
        retains its original excluded-target precondition in immutable replay intent.
        """
        body, data = dict(selection), dict(message)
        if (
            body.get("owner_key") != owner_key
            or body.get("conversation_id") != conversation_id
            or body.get("purpose") != "send"
        ):
            raise HistorySelectionError("owner_conversation_mismatch")
        if not data.get("id") or data.get("sender") not in {"user", "tool", "system"}:
            raise HistorySelectionError("invalid_input")
        if data.get("conversation_id", conversation_id) != conversation_id:
            raise HistorySelectionError("owner_conversation_mismatch")
        target = self._prepare_history_edit(body, [data], history_branch, history_edit)
        intent = self._history_intent_digest({"message": data, "history_edit": target} if target else data)
        with nullcontext(conn) if conn is not None else self._ctx.transaction() as active:
            self._lock_history_owner(active, conversation_id, owner_client_id)
            if document_media_uuid and not self._ctx.db.conversation_store.get_document_chat_link(
                conversation_id, owner_id=owner_client_id, media_uuid=document_media_uuid, conn=active,
            ):
                raise NotFoundError("Document chat unavailable")
            existing = active.execute("SELECT history_admission_json FROM messages WHERE id = ?", (data["id"],)).fetchone()
            if existing is not None:
                authority = json.loads(existing["history_admission_json"] or "null")
                if (
                    not isinstance(authority, dict)
                    or authority.get("intent_digest") != intent
                    or authority.get("selection") != body
                    or authority.get("document_media_uuid") != document_media_uuid
                ):
                    raise HistorySelectionError("message_id_conflict")
                self._validate_history_parent(
                    conversation_id,
                    authority["admission"],
                    owner_client_id=owner_client_id,
                    owner_key=owner_key,
                    conn=active,
                )
                return authority["admission"]
            fresh, _ = self.validate_history_selection(
                conversation_id,
                body,
                owner_client_id=owner_client_id,
                owner_key=owner_key,
                conn=active,
                history_edit=target,
            )
            parent = body["messages"][-1]["id"] if body["messages"] else None
            if "parent_message_id" in data and data["parent_message_id"] != parent:
                raise HistorySelectionError("parent_mismatch")
            self._require_history_tip(fresh, parent, history_branch)
            data.update(conversation_id=conversation_id, parent_message_id=parent, client_id=owner_client_id)
            mid = self.add_message(data, conn=active)
            if mid is None:
                raise HistorySelectionError("message_not_found")
            if data.get("tool_calls") is not None or data.get("extra_metadata") is not None:
                self._add_message_metadata_with_conn(mid, data.get("tool_calls"), data.get("extra_metadata"), active)
            scope = dict(
                active.execute(
                    "SELECT scope_type, workspace_id FROM conversations WHERE id = ?", (conversation_id,)
                ).fetchone()
            )
            admission = {
                "version": 1,
                "owner_key": owner_key,
                "conversation_id": conversation_id,
                "input_message_id": mid,
                "input_message_revision": "1",
                "selection_digest": body["selection_digest"],
                "messages": body["messages"],
                "originating_selection_revision": body["selection_revision"],
            }
            authority = {
                "version": 1,
                "interpretation": body["interpretation"],
                "settled": True,
                "admission": admission,
                "selection": body,
                "intent_digest": intent,
                "storage_context_digest": fresh.storage_context_digest,
                "scope": scope,
                **({"document_media_uuid": document_media_uuid} if document_media_uuid else {}),
            }
            self._write_history_authority(active, mid, authority)
            authority["input_state_digest"] = self._history_message_state(
                conversation_id, mid, owner_client_id=owner_client_id, owner_key=owner_key, conn=active
            )
            self._write_history_authority(active, mid, authority)
            return admission

    def append_selected_history_inputs(
        self,
        conversation_id: str,
        selection: Mapping[str, Any],
        messages: Sequence[Mapping[str, Any]],
        *,
        owner_client_id: str,
        owner_key: str,
        conn: Any | None = None,
        history_branch: bool | None = None,
        history_edit: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Accept a server-owned current-input chain once, under one owner transaction.

        `history_branch` has the same meaning as for `append_selected_history_input`;
        a reused selection still fails first with `selection_already_consumed`.
        Protected Edit checks the original excluded target before any chain insert.
        """
        body = dict(selection)
        if not messages or any(message.get("sender") not in {"user", "tool"} for message in messages):
            raise HistorySelectionError("invalid_input")
        if (
            body.get("owner_key") != owner_key
            or body.get("conversation_id") != conversation_id
            or body.get("purpose") != "send"
        ):
            raise HistorySelectionError("owner_conversation_mismatch")
        target = self._prepare_history_edit(body, messages, history_branch, history_edit)
        with nullcontext(conn) if conn is not None else self._ctx.transaction() as active:
            self._lock_history_owner(active, conversation_id, owner_client_id)
            consumed = active.execute(
                "SELECT history_admission_json FROM messages "
                "WHERE conversation_id = ? AND history_admission_json IS NOT NULL",
                (conversation_id,),
            ).fetchall()
            for row in consumed:
                authority = json.loads(row["history_admission_json"])
                if (
                    authority.get("server_completion") is True
                    and authority.get("admission", {}).get("owner_key") == owner_key
                    and authority.get("admission", {}).get("selection_digest") == body.get("selection_digest")
                ):
                    raise HistorySelectionError("selection_already_consumed")
            fresh, _ = self.validate_history_selection(
                conversation_id,
                body,
                owner_client_id=owner_client_id,
                owner_key=owner_key,
                conn=active,
                history_edit=target,
            )
            scope = dict(
                active.execute(
                    "SELECT scope_type, workspace_id FROM conversations WHERE id = ?", (conversation_id,)
                ).fetchone()
            )
            parent = body["messages"][-1]["id"] if body["messages"] else None
            self._require_history_tip(fresh, parent, history_branch)
            chain: list[dict[str, str]] = []
            for message in messages:
                data = dict(message)
                if "parent_message_id" in data and data["parent_message_id"] != parent:
                    raise HistorySelectionError("parent_mismatch")
                data.update(
                    id=self._ctx.new_uuid(),
                    conversation_id=conversation_id,
                    parent_message_id=parent,
                    client_id=owner_client_id,
                )
                mid = self.add_message(data, conn=active)
                if mid is None:
                    raise HistorySelectionError("message_not_found")
                if data.get("tool_calls") is not None or data.get("extra_metadata") is not None:
                    self._add_message_metadata_with_conn(mid, data.get("tool_calls"), data.get("extra_metadata"), active)
                self._write_history_authority(
                    active, mid, {"version": 1, "interpretation": body["interpretation"], "settled": True}
                )
                chain.append(
                    {
                        "id": mid,
                        "version": "1",
                        "state": self._history_message_state(
                            conversation_id, mid, owner_client_id=owner_client_id, owner_key=owner_key, conn=active
                        ),
                    }
                )
                parent = mid
            admission = {
                "version": 1,
                "owner_key": owner_key,
                "conversation_id": conversation_id,
                "input_message_id": parent,
                "input_message_revision": "1",
                "selection_digest": body["selection_digest"],
                "messages": body["messages"],
                "originating_selection_revision": body["selection_revision"],
            }
            authority = {
                "version": 1,
                "interpretation": body["interpretation"],
                "settled": True,
                "server_completion": True,
                "admission": admission,
                "selection": body,
                "scope": scope,
                "input_state_digest": chain[-1]["state"],
                "input_chain": chain,
            }
            for item in chain:
                self._write_history_authority(active, item["id"], authority)
            return admission

    def reuse_selected_history_admission(
        self,
        conversation_id: str,
        selection: Mapping[str, Any],
        reply_id: str,
        *,
        owner_client_id: str,
        owner_key: str,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        """Reuse a protected user behind the selected reply without rewriting its authority.

        Every ``unsupported_history_regeneration`` here is about the saved
        question (no admission, or the reply does not answer it directly), so it
        carries ``reason: "question"``: Continue reuses the same admission and
        is refused for the same reasons.
        """
        from pydantic import ValidationError

        from tldw_Server_API.app.core.Chat.history_selection_schemas import HistoryAdmissionV1

        body = dict(selection)
        if (
            body.get("owner_key") != owner_key
            or body.get("conversation_id") != conversation_id
            or body.get("purpose") != "send"
        ):
            raise HistorySelectionError("owner_conversation_mismatch")
        if body.get("interpretation", {}).get("kind") != "parent_graph_v1":
            raise reply_action_refusal("unsupported_history_regeneration", REPLY_ACTION_REFUSED_QUESTION)
        with nullcontext(conn) if conn is not None else self._ctx.transaction() as active:
            self._lock_history_owner(active, conversation_id, owner_client_id)
            fresh, _ = self.validate_history_selection(
                conversation_id, body, owner_client_id=owner_client_id, owner_key=owner_key, conn=active
            )
            path = body["messages"]
            if len(path) < 2 or path[-1]["id"] != reply_id:
                raise HistorySelectionError("invalid_regeneration_target")
            nodes = {node["id"]: node for node in fresh.nodes}
            target, user = nodes[reply_id], nodes[path[-2]["id"]]
            if target["role"] != "assistant" or user["role"] != "user" or target["parent_id"] != user["id"]:
                raise reply_action_refusal("unsupported_history_regeneration", REPLY_ACTION_REFUSED_QUESTION)
            row = active.execute(
                "SELECT history_admission_json FROM messages WHERE id = ? AND conversation_id = ? AND deleted = FALSE",
                (user["id"], conversation_id),
            ).fetchone()
            if row is None:
                raise HistorySelectionError("stale_parent")
            try:
                authority = json.loads(row["history_admission_json"] or "null")
            except (TypeError, ValueError) as exc:
                raise HistorySelectionError("invalid_admission") from exc
            if not isinstance(authority, dict) or not isinstance(authority.get("admission"), dict):
                raise reply_action_refusal("unsupported_history_regeneration", REPLY_ACTION_REFUSED_QUESTION)
            try:
                admission = HistoryAdmissionV1.model_validate(authority["admission"]).model_dump(mode="json")
            except ValidationError as exc:
                raise HistorySelectionError("invalid_admission") from exc
            if admission["input_message_id"] != user["id"]:
                raise HistorySelectionError("invalid_admission")
            self._validate_history_parent(
                conversation_id, admission, owner_client_id=owner_client_id, owner_key=owner_key, conn=active
            )
            return admission

    def _validate_history_parent(
        self,
        conversation_id: str,
        reference: Mapping[str, Any],
        *,
        owner_client_id: str,
        owner_key: str,
        conn: Any,
    ) -> dict[str, Any]:
        """Check owner-issued acceptance and live input state without checking current branch."""
        if reference.get("owner_key") != owner_key or reference.get("conversation_id") != conversation_id:
            raise HistorySelectionError("owner_conversation_mismatch")
        row = conn.execute(
            "SELECT version, history_admission_json FROM messages "
            "WHERE id = ? AND conversation_id = ? AND deleted = FALSE",
            (reference["input_message_id"], conversation_id),
        ).fetchone()
        if row is None or str(row["version"]) != reference["input_message_revision"]:
            raise HistorySelectionError("stale_parent")
        try:
            authority = json.loads(row["history_admission_json"] or "null")
        except (TypeError, ValueError) as exc:
            raise HistorySelectionError("invalid_admission") from exc
        if (
            not isinstance(authority, dict)
            or authority.get("version") != 1
            or not isinstance(authority.get("admission"), dict)
            or not isinstance(authority.get("input_state_digest"), str)
            or not authority["input_state_digest"]
            or not isinstance(authority.get("scope"), dict)
            or set(authority["scope"]) != {"scope_type", "workspace_id"}
            or not isinstance(authority.get("interpretation"), dict)
            or not isinstance(authority["interpretation"].get("kind"), str)
            or authority["interpretation"].get("kind") not in {"parent_graph_v1", "legacy_linear_v1"}
            or any(authority["admission"].get(key) != value for key, value in reference.items())
        ):
            raise HistorySelectionError("invalid_admission")
        chain = authority.get("input_chain", [])
        if not isinstance(chain, list) or any(
            not isinstance(item, dict)
            or any(not isinstance(item.get(key), str) or not item[key] for key in ("id", "version", "state"))
            for item in chain
        ):
            raise HistorySelectionError("invalid_admission")
        state = self._history_message_state(
            conversation_id,
            reference["input_message_id"],
            owner_client_id=owner_client_id,
            owner_key=owner_key,
            conn=conn,
        )
        if state != authority["input_state_digest"]:
            raise HistorySelectionError("stale_parent")
        for item in chain:
            version = conn.execute(
                "SELECT version FROM messages WHERE id = ? AND conversation_id = ? AND deleted = FALSE",
                (item["id"], conversation_id),
            ).fetchone()
            if version is None or str(version["version"]) != item["version"]:
                raise HistorySelectionError("stale_parent")
            state = self._history_message_state(
                conversation_id, item["id"], owner_client_id=owner_client_id, owner_key=owner_key, conn=conn
            )
            if state != item["state"]:
                raise HistorySelectionError("stale_parent")
        scope = dict(
            conn.execute(
                "SELECT scope_type, workspace_id FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        )
        if scope != authority["scope"]:
            raise HistorySelectionError("stale_scope")
        return authority

    def validate_history_admission(
        self,
        conversation_id: str,
        reference: Mapping[str, Any],
        *,
        snapshot: HistorySelectionSnapshotV1,
        owner_client_id: str,
        owner_key: str,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        """Bind an unchanged accepted input to this full capture under its owner fence."""
        binding = HistoryAdmissionReferenceV1.model_validate(reference).model_dump(mode="json")
        namespace = self._history_owner_key(owner_client_id, owner_key)
        if snapshot.owner_key != namespace or snapshot.conversation_id != conversation_id:
            raise HistorySelectionError("owner_conversation_mismatch")
        transaction = nullcontext(conn) if conn is not None else self._ctx.transaction()
        with transaction as active:
            self._lock_history_owner(active, conversation_id, owner_client_id)
            self._validate_history_parent(
                conversation_id, binding, owner_client_id=owner_client_id, owner_key=namespace, conn=active
            )
            fresh, _ = self._read_history_snapshot(
                conversation_id, owner_client_id=owner_client_id, owner_key=namespace,
                projection_id=snapshot.interpretation_status.get("projection_id"), conn=active,
            )
            # A row-first writer or metadata ABA must never label a different capture as validated.
            if (
                snapshot.source_digest != fresh.source_digest or snapshot.fences != fresh.fences
                or snapshot.storage_context_digest != fresh.storage_context_digest
            ):
                raise HistorySelectionError("stale_source")
            question = next((node for node in fresh.nodes if node["id"] == binding["input_message_id"]), None)
            if question is None or question["role"] != "user":
                raise HistorySelectionError("stale_parent")
            return {"admission": binding, "input_revision": question["revision"]}

    def settle_history_admission(
        self,
        conversation_id: str,
        reference: Mapping[str, Any],
        message: Mapping[str, Any],
        *,
        owner_client_id: str,
        owner_key: str,
        conn: Any | None = None,
        document_media_uuid: str | None = None,
    ) -> str:
        """Settle an assistant/tool result against its immutable accepted input."""
        from tldw_Server_API.app.core.Chat.history_selection_schemas import HistoryAdmissionReferenceV1

        binding = HistoryAdmissionReferenceV1.model_validate(reference).model_dump(mode="json")
        data = dict(message)
        if not data.get("id") or data.get("sender") not in {"assistant", "tool"}:
            raise HistorySelectionError("invalid_settlement")
        if data.get("conversation_id", conversation_id) != conversation_id:
            raise HistorySelectionError("owner_conversation_mismatch")
        if "parent_message_id" in data and data["parent_message_id"] != binding["input_message_id"]:
            raise HistorySelectionError("parent_mismatch")
        intent = self._history_intent_digest(data)
        with nullcontext(conn) if conn is not None else self._ctx.transaction() as active:
            self._lock_history_owner(active, conversation_id, owner_client_id)
            if document_media_uuid and not self._ctx.db.conversation_store.get_document_chat_link(
                conversation_id, owner_id=owner_client_id, media_uuid=document_media_uuid, conn=active,
            ):
                raise NotFoundError("Document chat unavailable")
            authority = self._validate_history_parent(
                conversation_id, binding, owner_client_id=owner_client_id, owner_key=owner_key, conn=active
            )
            if authority.get("document_media_uuid") != document_media_uuid:
                raise NotFoundError("Document chat unavailable")
            existing = active.execute(
                "SELECT history_admission_json, deleted, version FROM messages WHERE id = ?", (data["id"],)
            ).fetchone()
            if existing is not None:
                saved = json.loads(existing["history_admission_json"] or "null")
                if (
                    existing["deleted"]
                    or existing["version"] != 1
                    or not isinstance(saved, dict)
                    or saved.get("settlement") != binding
                    or saved.get("intent_digest") != intent
                ):
                    raise HistorySelectionError("message_id_conflict")
                state = self._history_message_state(
                    conversation_id, data["id"], owner_client_id=owner_client_id, owner_key=owner_key, conn=active
                )
                if state != saved.get("result_state_digest"):
                    raise HistorySelectionError("message_id_conflict")
                return data["id"]
            data.update(
                conversation_id=conversation_id, parent_message_id=binding["input_message_id"], client_id=owner_client_id
            )
            mid = self.add_message(data, conn=active)
            if mid is None:
                raise HistorySelectionError("message_not_found")
            if data.get("tool_calls") is not None or data.get("extra_metadata") is not None:
                self._add_message_metadata_with_conn(mid, data.get("tool_calls"), data.get("extra_metadata"), active)
            result_authority = {
                "version": 1,
                "interpretation": authority["interpretation"],
                "settled": True,
                "settlement": binding,
                "intent_digest": intent,
            }
            # Install the stable interpretation before hashing the row. Legacy
            # nodes derive their projection tag from this protected provenance.
            self._write_history_authority(active, mid, result_authority)
            result_authority["result_state_digest"] = self._history_message_state(
                conversation_id,
                mid,
                owner_client_id=owner_client_id,
                owner_key=owner_key,
                conn=active,
            )
            self._write_history_authority(active, mid, result_authority)
            return mid

    def settle_selected_existing_input(
        self,
        conversation_id: str,
        selection: Mapping[str, Any],
        message: Mapping[str, Any],
        *,
        owner_client_id: str,
        owner_key: str,
        conn: Any | None = None,
        require_unanswered: bool = False,
    ) -> str:
        """Add one alternative answer to an owner-selected existing user question."""
        from tldw_Server_API.app.core.Chat.history_selection_schemas import HistorySelectionV1

        body = HistorySelectionV1.model_validate(selection).model_dump(mode="json")
        data = dict(message)
        if (body["owner_key"] != owner_key or body["conversation_id"] != conversation_id
                or body["purpose"] != "send"):
            raise HistorySelectionError("owner_conversation_mismatch")
        if (body["cursor"]["kind"] != "after_message" or not body["messages"]
                or body["cursor"]["message_id"] != body["messages"][-1]["id"]):
            raise HistorySelectionError("invalid_selection")
        question_id = body["messages"][-1]["id"]
        if not data.get("id") or data.get("sender") != "assistant":
            raise HistorySelectionError("invalid_settlement")
        if data.get("conversation_id", conversation_id) != conversation_id:
            raise HistorySelectionError("owner_conversation_mismatch")
        if "parent_message_id" in data and data["parent_message_id"] != question_id:
            raise HistorySelectionError("parent_mismatch")
        intent = self._history_intent_digest(data)
        with nullcontext(conn) if conn is not None else self._ctx.transaction() as active:
            self._lock_history_owner(active, conversation_id, owner_client_id)
            scope = dict(active.execute(
                "SELECT scope_type, workspace_id FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone())
            existing = active.execute(
                "SELECT conversation_id, history_admission_json, deleted, version FROM messages WHERE id = ?",
                (data["id"],),
            ).fetchone()
            if existing is not None:
                try:
                    saved = json.loads(existing["history_admission_json"] or "null")
                except (TypeError, ValueError):
                    raise HistorySelectionError("message_id_conflict") from None
                if (existing["conversation_id"] != conversation_id or existing["deleted"]
                        or existing["version"] != 1 or not isinstance(saved, dict)
                        or saved.get("selected_existing_input") != body
                        or saved.get("intent_digest") != intent or saved.get("scope") != scope):
                    raise HistorySelectionError("message_id_conflict")
                fresh, _ = self._read_history_snapshot(
                    conversation_id, owner_client_id=owner_client_id, owner_key=owner_key,
                    projection_id=None, conn=active, selected_ids=(question_id,),
                )
                question = next((row for row in snapshot_to_wire(fresh)["nodes"] if row["id"] == question_id), None)
                if (question is None or question["role"] != "user"
                        or question["revision"] != body["messages"][-1]["revision"]):
                    raise HistorySelectionError("stale_parent")
                if self._history_message_state(
                    conversation_id, data["id"], owner_client_id=owner_client_id,
                    owner_key=owner_key, conn=active,
                ) != saved.get("result_state_digest"):
                    raise HistorySelectionError("message_id_conflict")
                return data["id"]
            fresh, content = self.validate_history_selection(
                conversation_id, body, owner_client_id=owner_client_id,
                owner_key=owner_key, conn=active,
            )
            if require_unanswered:
                from tldw_Server_API.app.core.Chat.history_context import selected_unanswered_text_question
                selected_unanswered_text_question(fresh, content, body)
            question = next((row for row in fresh.nodes if row["id"] == question_id), None)
            if question is None or question["role"] != "user":
                raise HistorySelectionError("invalid_selection")
            data.update(conversation_id=conversation_id, parent_message_id=question_id,
                        client_id=owner_client_id)
            mid = self.add_message(data, conn=active)
            if mid is None:
                raise HistorySelectionError("message_not_found")
            if data.get("tool_calls") is not None or data.get("extra_metadata") is not None:
                self._add_message_metadata_with_conn(mid, data.get("tool_calls"), data.get("extra_metadata"), active)
            authority = {
                "version": 1, "interpretation": body["interpretation"], "settled": True,
                "selected_existing_input": body, "intent_digest": intent, "scope": scope,
            }
            self._write_history_authority(active, mid, authority)
            authority["result_state_digest"] = self._history_message_state(
                conversation_id, mid, owner_client_id=owner_client_id,
                owner_key=owner_key, conn=active,
            )
            self._write_history_authority(active, mid, authority)
            return mid

    def _next_message_order_timestamp(self) -> str:
        """Return a millisecond ISO timestamp that is monotonic for message inserts."""
        with self._message_order_lock:
            now = self._ctx.utc_now_iso()
            last = self._last_message_order_timestamp
            if last is not None and now <= last:
                try:
                    bumped = datetime.fromisoformat(last.replace("Z", "+00:00")) + timedelta(milliseconds=1)
                    now = bumped.isoformat(timespec="milliseconds").replace("+00:00", "Z")
                except ValueError:
                    logger.warning("Could not parse last message timestamp {}; using current timestamp.", last)
            self._last_message_order_timestamp = now
            return now

    def _verified_history_input(
        self, conversation_id: str, message_id: str, *, owner_client_id: str,
        owner_key: str, conn: Any,
    ) -> dict[str, Any]:
        """Validate protected text-input authority without adopting public metadata."""
        row = conn.execute(
            "SELECT id, sender, content, version, history_admission_json FROM messages "
            "WHERE id = ? AND conversation_id = ? AND deleted = FALSE",
            (message_id, conversation_id),
        ).fetchone()
        if row is None or row["sender"] != "user" or row["version"] != 1:
            raise HistorySelectionError("live_state_mismatch")
        authority = json.loads(row["history_admission_json"] or "null")
        if not isinstance(authority, dict) or type(authority.get("version")) is not int or authority["version"] != 1:
            raise HistorySelectionError("no_protected_binding")
        if authority.get("settled") is not True:
            raise HistorySelectionError("live_state_mismatch")
        admission: dict[str, Any] = HistoryAdmissionV1.model_validate(authority["admission"]).model_dump(mode="json")
        selection = HistorySelectionV1.model_validate(authority["selection"]).model_dump(mode="json")
        if (
            admission["input_message_id"] != message_id
            or admission["input_message_revision"] != "1"
            or selection["purpose"] != "send"
            or admission["messages"] != selection["messages"]
            or admission["originating_selection_revision"] != selection["selection_revision"]
            or any(admission[key] != selection[key] for key in ("owner_key", "conversation_id", "selection_digest"))
        ):
            raise HistorySelectionError("live_state_mismatch")
        from uuid import UUID

        UUID(message_id)
        reference = {key: admission[key] for key in (
            "version", "owner_key", "conversation_id", "input_message_id",
            "input_message_revision", "selection_digest",
        )}
        self._validate_history_parent(conversation_id, reference, owner_client_id=owner_client_id,
                                      owner_key=owner_key, conn=conn)
        intent = {"id": message_id, "sender": "user", "content": row["content"]}
        if authority.get("intent_digest") != self._history_intent_digest(intent):
            raise HistorySelectionError("unsupported_projection")
        return admission

    def _history_recovery_projection(
        self, row: Mapping[str, Any], *, scope: dict[str, Any], owner_client_id: str,
        owner_key: str, conn: Any,
    ) -> dict[str, Any]:
        """Return a bounded receipt only after checking live protected input/result state."""
        unverified = {"version": 1, "status": "unverified", "code": "no_protected_binding"}
        try:
            authority = json.loads(row.get("history_admission_json") or "null")
            if not isinstance(authority, dict):
                return unverified
            if row["sender"] == "user" and "admission" in authority:
                admission = self._verified_history_input(row["conversation_id"], row["id"],
                    owner_client_id=owner_client_id, owner_key=owner_key, conn=conn)
                return {"version": 1, "status": "input_verified", "scope": scope, "admission": admission}
            binding = HistoryAdmissionReferenceV1.model_validate(authority["settlement"]).model_dump(mode="json")
            admission = self._verified_history_input(
                row["conversation_id"],
                binding["input_message_id"],
                owner_client_id=owner_client_id,
                owner_key=owner_key,
                conn=conn,
            )
            if any(binding[key] != admission[key] for key in binding):
                raise HistorySelectionError("invalid_admission")
            if (
                type(authority.get("version")) is not int or authority["version"] != 1
                or authority.get("settled") is not True or row["sender"] != "assistant"
                or row["version"] != 1 or row["parent_message_id"] != binding["input_message_id"]
                or row.get("image_data") is not None or row.get("image_mime_type") is not None
                or conn.execute("SELECT 1 FROM message_images WHERE message_id = ? LIMIT 1", (row["id"],)).fetchone()
                or self._history_message_state(row["conversation_id"], row["id"], owner_client_id=owner_client_id,
                    owner_key=owner_key, conn=conn) != authority.get("result_state_digest")
            ):
                raise HistorySelectionError("live_state_mismatch")
            metadata = conn.execute(
                "SELECT tool_calls_json, extra_json FROM message_metadata WHERE message_id = ?", (row["id"],)
            ).fetchone()
            if metadata is None or json.loads(metadata["tool_calls_json"] or "null") is not None:
                raise HistorySelectionError("unsupported_projection")
            extra = json.loads(metadata["extra_json"] or "null")
            required = {"sender_role", "history_result_v1"}
            if (
                not isinstance(extra, dict) or not required.issubset(extra)
                or set(extra) - (required | GENERATION_METADATA_KEYS)
                or extra["sender_role"] != "assistant"
            ):
                raise HistorySelectionError("unsupported_projection")
            generation = {key: extra[key] for key in GENERATION_METADATA_KEYS if key in extra}
            if validate_generation_metadata(generation) != generation:
                raise HistorySelectionError("unsupported_projection")
            payload = extra["history_result_v1"]
            if not isinstance(payload, dict) or set(payload) != {"version", "request_context_digest", "sources"}:
                raise HistorySelectionError("unsupported_projection")
            result = HistoryResultV1.model_validate({**payload, "result_message_id": row["id"],
                "result_message_revision": "1", "admission": binding}).model_dump(mode="json", exclude_none=True)
            intent = {"id": row["id"], "sender": "assistant", "content": row["content"], "images": [],
                "tool_calls": None, "extra_metadata": extra, "parent_message_id": binding["input_message_id"]}
            if authority.get("intent_digest") != self._history_intent_digest(intent):
                raise HistorySelectionError("unsupported_projection")
            return {"version": 1, "status": "result_verified", "scope": scope, "result": result}
        except HistorySelectionError as exc:
            unverified["code"] = exc.code if exc.code in {
                "no_protected_binding", "unsupported_projection",
            } else "live_state_mismatch"
        except (ValueError, TypeError, KeyError):
            unverified["code"] = "unsupported_projection"
        return unverified

    def read_history_recovery_messages(
        self, conversation_id: str, *, owner_client_id: str, owner_key: str,
        scope: Mapping[str, Any], message_id: str | None = None, limit: int = 50, offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """Read exact messages and protected projections in one coherent owner transaction.

        Pagination observes rows, not result uniqueness or inference completion.
        """
        if not 1 <= limit <= 200 or offset < 0:
            raise InputError("Invalid history recovery pagination.")
        with self._ctx.transaction() as conn:
            if self._ctx.backend_type == BackendType.POSTGRESQL:
                conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            conversation = conn.execute(
                "SELECT scope_type, workspace_id FROM conversations "
                "WHERE id = ? AND client_id = ? AND deleted = FALSE", (conversation_id, owner_client_id),
            ).fetchone()
            if conversation is None or dict(conversation) != dict(scope):
                raise NotFoundError("Conversation not found.")
            if conversation["scope_type"] == "workspace":
                workspace = self._ctx.db.workspace_store.get_workspace(
                    conversation["workspace_id"], conn=conn
                )
                if not workspace or workspace.get("client_id") != owner_client_id:
                    raise NotFoundError("Conversation not found.")
            if message_id is not None:
                rows = conn.execute("SELECT * FROM messages WHERE id = ? AND conversation_id = ? AND deleted = FALSE",
                    (message_id, conversation_id)).fetchall()
                if not rows:
                    raise NotFoundError("Message not found.")
                total = 1
            else:
                rows = conn.execute(
                    "SELECT * FROM messages WHERE conversation_id = ? AND deleted = FALSE "
                    "ORDER BY timestamp, last_modified, id LIMIT ? OFFSET ?", (conversation_id, limit, offset),
                ).fetchall()
                total = conn.execute("SELECT COUNT(*) AS n FROM messages WHERE conversation_id = ? AND deleted = FALSE",
                                     (conversation_id,)).fetchone()["n"]
            output = []
            # ponytail: at most 200 rows reuse existing live-state proofs; batch only if read latency warrants it.
            for raw in rows:
                row = dict(raw)
                row["images"] = self.get_message_images(row["id"], strict=True)
                row["tldw_history_recovery_v1"] = self._history_recovery_projection(row, scope=dict(conversation),
                    owner_client_id=owner_client_id, owner_key=owner_key, conn=conn)
                row.pop("history_admission_json", None)
                output.append(row)
            return output, total

    # ------------------------------------------------------------------
    # Message creation
    # ------------------------------------------------------------------

    @staticmethod
    def _row_value(row: Any, key: str, index: int = 0) -> Any:
        if isinstance(row, dict):
            return row.get(key)
        mapping = getattr(row, "_mapping", None)
        if mapping is not None:
            return mapping.get(key)
        try:
            return row[key]
        except (IndexError, KeyError, TypeError):
            return row[index]

    def _advance_history_version(self, conn: Any, conversation_id: str) -> None:
        """Advance the resume history fence within the message mutation transaction."""
        cursor = conn.execute(
            "UPDATE conversations "
            "SET history_version = history_version + 1, last_modified = ? "
            "WHERE id = ? AND deleted = FALSE",
            (self._ctx.utc_now_iso(), conversation_id),
        )
        if cursor.rowcount != 1:
            raise InputError(  # noqa: TRY003
                f"Cannot mutate message history: Conversation ID '{conversation_id}' not found or deleted."
            )

    @contextmanager
    def attachment_metadata_edit(self, message_id: str) -> Iterator[tuple[Any, dict[str, Any]]]:
        """Keep attachment lookup, slot allocation and metadata publication on the same history fence."""
        with ExitStack() as edit:
            try:
                state = edit.enter_context(self._locked_attachment_metadata(message_id))
            except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
                # The failed read has rolled back. Preserve metadata's existing create-on-access contract.
                if not self._heal_message_metadata_table_if_missing(exc):
                    raise
                state = edit.enter_context(self._locked_attachment_metadata(message_id))
            yield state

    @contextmanager
    def _locked_attachment_metadata(self, message_id: str) -> Iterator[tuple[Any, dict[str, Any]]]:
        with self._ctx.transaction(preserve_existing=True) as conn:
            conn.execute("SAVEPOINT attachment_metadata_edit")
            try:
                if self._lock_message_conversation(conn, message_id) is None:
                    raise InputError("Attachment message does not exist")
                current = self._get_message_metadata_for_merge(message_id, conn) or {}
                yield conn, current
            except BaseException:
                conn.execute("ROLLBACK TO SAVEPOINT attachment_metadata_edit")
                raise
            finally:
                conn.execute("RELEASE SAVEPOINT attachment_metadata_edit")

    def lock_message_for_edit(self, message_id: str, *, conn: Any) -> None:
        """Lock a live PostgreSQL message after its conversation fence."""
        if self._ctx.backend_type != BackendType.POSTGRESQL:
            return
        row = conn.execute(
            "SELECT id FROM messages "
            "WHERE id = ? AND deleted = FALSE "
            "FOR UPDATE",
            (message_id,),
        ).fetchone()
        if row is None:
            raise ConflictError(
                f"Message ID {message_id} is no longer available for editing.",
                entity="messages",
                entity_id=message_id,
            )

    def lock_message_metadata_for_edit(self, message_id: str, *, conn: Any) -> None:
        """Ensure and lock metadata after its conversation and message."""
        if self._ctx.backend_type != BackendType.POSTGRESQL:
            return
        conn.execute(
            "INSERT INTO message_metadata(message_id, last_modified) "
            "VALUES (?, CURRENT_TIMESTAMP) "
            "ON CONFLICT(message_id) DO NOTHING",
            (message_id,),
        )
        row = conn.execute(
            "SELECT message_id FROM message_metadata "
            "WHERE message_id = ? FOR UPDATE",
            (message_id,),
        ).fetchone()
        if row is None:
            raise ConflictError(
                f"Message metadata for {message_id} is no longer available.",
                entity="message_metadata",
                entity_id=message_id,
            )

    def add_message(
        self,
        msg_data: dict[str, Any],
        *,
        conn: Any | None = None,
    ) -> str | None:
        """
        Adds a new message to a conversation, optionally with image data.

        `id` (UUID string) is auto-generated if not provided in `msg_data`.
        Requires 'conversation_id', 'sender'. Message must have 'content' (text) or image attachments.
        `client_id` defaults to DB instance's `client_id`. `version` is set to 1.
        `timestamp` defaults to current UTC time if not provided; `last_modified` is set to current UTC time.

        Verifies that the parent conversation (given by `conversation_id`) exists and is not deleted.
        FTS updates (`messages_fts` for content) and `sync_log` entries are handled by SQL triggers.

        Args:
            msg_data: Dictionary with message data.
                      Required: 'conversation_id', 'sender'. At least one of 'content' or images.
                      Optional: 'id', 'parent_message_id', 'content' (str),
                                'image_data' (bytes), 'image_mime_type' (str, required if image_data present),
                                'images' (iterable of {'data','mime'}), 'timestamp', 'ranking', 'client_id'.

        Returns:
            The string UUID of the newly added message.

        Raises:
            InputError: If required fields are missing, if both 'content' and attachments are absent,
                        or if the parent conversation is not found or is deleted.
            ConflictError: If a message with the provided 'id' (if any) already exists.
            CharactersRAGDBError: For other database errors (e.g., FK violation for conversation_id).
        """
        files = msg_data.get("original_files") or []
        images_payload_raw = ([(item["data"], item["mime_type"]) for item in files if item["mime_type"].startswith("image/")]
                              if files else msg_data.pop("images", None))
        normalized_images: list[tuple[bytes, str]] = []
        if images_payload_raw:
            for entry in images_payload_raw:
                img_bytes: bytes | None = None
                img_mime: str | None = None
                if isinstance(entry, dict):
                    img_bytes = entry.get("data") or entry.get("image_data")
                    img_mime = entry.get("mime") or entry.get("image_mime_type")
                elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    img_bytes, img_mime = entry[0], entry[1]
                if img_bytes is None or img_mime is None:
                    continue
                if isinstance(img_bytes, memoryview):
                    img_bytes = img_bytes.tobytes()
                normalized_images.append((img_bytes, str(img_mime)))

        # Enforce maximum image sizes (single and multi-image) using settings override
        try:
            from tldw_Server_API.app.core.config import settings  # noqa: E402
            _max_img_bytes = int(settings.get("MAX_MESSAGE_IMAGE_BYTES", 5 * 1024 * 1024))
        except _CHACHA_NONCRITICAL_EXCEPTIONS:
            _max_img_bytes = 5 * 1024 * 1024  # 5MB default

        # Validate primary image size if present
        primary_img = msg_data.get('image_data')
        if isinstance(primary_img, memoryview):
            primary_img = primary_img.tobytes()
        if isinstance(primary_img, (bytes, bytearray)) and len(primary_img) > _max_img_bytes:
            raise InputError(  # noqa: TRY003
                f"Primary image attachment exceeds maximum size of {_max_img_bytes} bytes"
            )

        # Validate any additional images provided via 'images'
        if normalized_images:
            for b, _m in normalized_images:
                if b is None:
                    continue
                if isinstance(b, memoryview):
                    b = b.tobytes()
                if isinstance(b, (bytes, bytearray)) and len(b) > _max_img_bytes:
                    raise InputError(  # noqa: TRY003
                        f"Message image attachment exceeds maximum size of {_max_img_bytes} bytes"
                    )

        msg_id = msg_data.get('id') or self._ctx.new_uuid()

        required_fields = ['conversation_id', 'sender']
        for field in required_fields:
            if field not in msg_data:
                raise InputError(f"Required field '{field}' is missing for message.")  # noqa: TRY003
        if not msg_data.get('content') and not msg_data.get('image_data') and not normalized_images and not files:
            raise InputError("Message must have text content or image data.")  # noqa: TRY003
        if msg_data.get('image_data') and not msg_data.get('image_mime_type'):
            raise InputError("image_mime_type is required if image_data is provided.")  # noqa: TRY003

        if normalized_images and not msg_data.get('image_data'):
            first_bytes, first_mime = normalized_images[0]
            msg_data['image_data'] = first_bytes
            msg_data['image_mime_type'] = first_mime

        client_id = msg_data.get('client_id') or self._ctx.client_id
        if not client_id:
            raise InputError("Client ID is required for message.")  # noqa: TRY003

        now = self._next_message_order_timestamp()
        timestamp = msg_data.get('timestamp') or now

        query = """
                INSERT INTO messages (id, conversation_id, parent_message_id, sender, content,
                                      image_data, image_mime_type,
                                      timestamp, ranking, last_modified, client_id, version, deleted)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            # Backend errors are redacted; retain duplicate-ID conflicts via rowcount.
            query += " ON CONFLICT (id) DO NOTHING"
            params = (
                msg_id, msg_data['conversation_id'], msg_data.get('parent_message_id'),
                msg_data['sender'], msg_data.get('content', ''),
                msg_data.get('image_data'), msg_data.get('image_mime_type'),
                timestamp, msg_data.get('ranking'), now, client_id, 1, False
            )
        else:
            params = (
                msg_id, msg_data['conversation_id'], msg_data.get('parent_message_id'),
                msg_data['sender'], msg_data.get('content', ''),
                msg_data.get('image_data'), msg_data.get('image_mime_type'),
                timestamp, msg_data.get('ranking'), now, client_id, 1, 0
            )
        try:
            transaction = nullcontext(conn) if conn is not None else self._ctx.transaction()
            with transaction as transaction_conn:
                try:
                    self._lock_history_owner(transaction_conn, msg_data["conversation_id"])
                except NotFoundError as exc:
                    raise InputError(  # noqa: TRY003, TRY301
                        f"Cannot add message: Conversation ID '{msg_data['conversation_id']}' not found or deleted."
                    ) from exc
                self._validate_live_message_parent(
                    transaction_conn, msg_data["conversation_id"], msg_data.get("parent_message_id")
                )
                inserted = transaction_conn.execute(query, params)
                if inserted.rowcount == 0:
                    raise ConflictError(
                        f"Message with ID '{msg_id}' already exists.", entity="messages", entity_id=msg_id
                    )
                if normalized_images:
                    self._insert_message_images(msg_id, normalized_images, conn=transaction_conn)
                if files:
                    from .chat_files import save_files
                    save_files(transaction_conn, msg_id, files)
                self._advance_history_version(transaction_conn, msg_data['conversation_id'])
            logger.info(
                'Added message ID: {} to conversation {} (Images stored: {}).',
                msg_id,
                msg_data['conversation_id'],
                len(normalized_images) if normalized_images else ("Yes" if msg_data.get('image_data') else "No"),
            )
            return msg_id  # noqa: TRY300
        except sqlite3.IntegrityError as e:
            if "UNIQUE constraint failed: messages.id" in str(e):
                raise ConflictError(  # noqa: TRY003
                    f"Message with ID '{msg_id}' already exists.",
                    entity="messages",
                    entity_id=msg_id,
                ) from e
            raise CharactersRAGDBError(f"Database integrity error adding message: {e}") from e  # noqa: TRY003
        except BackendDatabaseError as e:
            error_text = str(e).lower()
            if "duplicate key" in error_text or "unique constraint" in error_text:
                raise ConflictError(  # noqa: TRY003
                    f"Message with ID '{msg_id}' already exists.",
                    entity="messages",
                    entity_id=msg_id,
                ) from e
            raise CharactersRAGDBError(f"Database error adding message: {e}") from e  # noqa: TRY003
        except InputError:
            raise
        except CharactersRAGDBError as e:
            logger.error(f"Database error adding message: {e}")
            raise

    # ------------------------------------------------------------------
    # Image helpers
    # ------------------------------------------------------------------

    def insert_or_validate_user_turn(
        self,
        conversation_id: str,
        user_message_id: str,
        content: str,
        *,
        owner_client_id: str,
        conversation_context: dict[str, Any],
        history_limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Commit one identified text user and return insertion-ordered anchored history.

        The caller authorizes assistant context first. Recheck ownership and its
        scope snapshot under the conversation lock before looking up the ID.
        SQLite's immediate transaction and PostgreSQL's row lock serialize
        competing turns; generic message insertion retains its duplicate errors.
        No transaction or lock survives this call into provider inference.
        history_limit counts previous messages, excluding the mandatory anchor.
        """
        if not content or not owner_client_id or not user_message_id:
            raise InputError("A durable user turn requires an owner, ID, and text.")
        with self._ctx.transaction() as conn:

            def is_user_message(message_id: str, sender: str) -> bool:
                metadata = self.get_message_metadata(message_id, conn=conn) or {}
                extra = metadata.get("extra")
                role: str | None = extra.get("sender_role") if isinstance(extra, dict) else None
                if role not in {"user", "assistant", "system", "tool"}:
                    return (sender or "").strip().lower() in USER_SENDER_ALIASES
                return role == "user"

            state = self._ctx.db.conversation_resume_store.get_roleplay_resume_state(
                conversation_id,
                conn=conn,
                lock_for_update=True,
                owner_client_id=owner_client_id,
            )
            conversation = state["conversation"]
            for key in ("scope_type", "workspace_id", "character_id", "assistant_kind", "assistant_id"):
                if conversation.get(key) != conversation_context.get(key):
                    raise ConflictError(
                        "Conversation scope changed.", entity="conversations", entity_id=conversation_id
                    )
            if conversation.get("scope_type") == "workspace":
                workspace = self._ctx.db.workspace_store.get_workspace(
                    conversation.get("workspace_id"), conn=conn
                )
                if not workspace or str(workspace.get("client_id")) != str(owner_client_id):
                    raise NotFoundError("Conversation not found.")

            cursor = conn.execute("SELECT * FROM messages WHERE id = ?", (user_message_id,))
            row = cursor.fetchone()
            columns = [column[0] for column in cursor.description]
            anchor = {key: self._row_value(row, key, index) for index, key in enumerate(columns)} if row else None
            if anchor is not None:
                if (
                    anchor["conversation_id"] != conversation_id
                    or anchor["deleted"]
                    or not is_user_message(user_message_id, anchor["sender"])
                    or anchor["content"] != content
                    or anchor.get("image_data")
                    or conn.execute(
                        "SELECT 1 FROM message_images WHERE message_id = ? LIMIT 1", (user_message_id,)
                    ).fetchone() is not None
                ):
                    raise ConflictError(
                        "User-turn identity conflicts with stored history.",
                        entity="messages",
                        entity_id=user_message_id,
                    )
            else:
                self.add_message(
                    {
                        "id": user_message_id,
                        "conversation_id": conversation_id,
                        "sender": "user",
                        "content": content,
                    },
                    conn=conn,
                )

            order_row = conn.execute(
                "SELECT sequence FROM message_insertion_order WHERE message_id = ?", (user_message_id,)
            ).fetchone()
            if order_row is None:
                raise ConflictError(
                    "User-turn insertion order is unknown for legacy history.",
                    entity="messages",
                    entity_id=user_message_id,
                )
            anchor_sequence = self._row_value(order_row, "sequence")

            later_messages = conn.execute(
                "SELECT m.id, m.sender FROM messages m "
                "JOIN message_insertion_order o ON o.message_id = m.id "
                "WHERE m.conversation_id = ? AND m.deleted = FALSE AND o.sequence > ?",
                (conversation_id, anchor_sequence),
            ).fetchall()
            if any(
                is_user_message(self._row_value(row, "id"), self._row_value(row, "sender", 1)) for row in later_messages
            ):
                raise ConflictError("A later user turn already exists.", entity="messages", entity_id=user_message_id)
            cursor = conn.execute(
                "SELECT m.* FROM messages m LEFT JOIN message_insertion_order o ON o.message_id = m.id "
                "WHERE m.conversation_id = ? AND m.deleted = FALSE "
                "AND (o.sequence IS NULL OR o.sequence <= ?) "
                "ORDER BY CASE WHEN o.sequence IS NULL THEN 0 ELSE 1 END DESC, "
                "o.sequence DESC, m.timestamp DESC, m.id DESC LIMIT ?",
                (conversation_id, anchor_sequence, max(0, history_limit) + 1),
            )
            columns = [column[0] for column in cursor.description]
            history = [
                {key: self._row_value(row, key, index) for index, key in enumerate(columns)}
                for row in cursor.fetchall()
            ]
            for message in history:
                message.pop("history_admission_json", None)
                message["images"] = self.get_message_images(message["id"])
            return list(reversed(history))

    def _insert_message_images(
        self,
        message_id: str,
        images: list[tuple[bytes, str]],
        *,
        conn: Any | None = None,
    ) -> None:
        """Insert or replace message images for the given message."""
        if not images:
            return
        params: list[tuple[str, int, bytes, str]] = []
        for idx, (img_bytes, img_mime) in enumerate(images):
            if img_bytes is None or img_mime is None:
                continue
            if isinstance(img_bytes, memoryview):
                img_bytes = img_bytes.tobytes()
            params.append((message_id, idx, img_bytes, img_mime))
        if not params:
            return
        query = (
            "INSERT INTO message_images (message_id, position, image_data, image_mime_type) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(message_id, position) DO UPDATE SET "
            "image_data=excluded.image_data, image_mime_type=excluded.image_mime_type, "
            "created_at=CURRENT_TIMESTAMP"
        )
        if conn is not None:
            conn.executemany(query, params)
        else:
            self._ctx.execute_many(query, params, commit=False)

    def append_message_image(
        self,
        message_id: str,
        image_bytes: bytes,
        mime_type: str,
        *,
        commit: bool = True,
        conn: Any | None = None,
    ) -> int:
        """Append one image to a message after the current maximum image position."""
        if isinstance(image_bytes, memoryview):
            image_bytes = image_bytes.tobytes()
        if not isinstance(image_bytes, (bytes, bytearray)):
            raise InputError("image_bytes must be bytes-like.")  # noqa: TRY003
        if not mime_type:
            raise InputError("mime_type is required for message images.")  # noqa: TRY003

        try:
            from tldw_Server_API.app.core.config import settings  # noqa: E402

            max_image_bytes = int(settings.get("MAX_MESSAGE_IMAGE_BYTES", 5 * 1024 * 1024))
        except _CHACHA_NONCRITICAL_EXCEPTIONS:
            max_image_bytes = 5 * 1024 * 1024
        if len(image_bytes) > max_image_bytes:
            raise InputError(  # noqa: TRY003
                f"Message image attachment exceeds maximum size of {max_image_bytes} bytes"
            )

        def _append_once(transaction_conn: Any, *, use_db_executor: bool = False) -> int:
            def _execute(query: str, params: tuple[Any, ...]) -> Any:
                if use_db_executor:
                    return self._ctx.execute_query(query, params)
                return transaction_conn.execute(query, params)

            self._lock_message_conversation(transaction_conn, message_id)
            message_cursor = _execute(
                "SELECT conversation_id FROM messages WHERE id = ? AND deleted = FALSE",
                (message_id,),
            )
            message_row = message_cursor.fetchone()
            if message_row is None:
                raise InputError(  # noqa: TRY003
                    f"Cannot append image: Message ID '{message_id}' not found or deleted."
                )
            conversation_id = str(self._row_value(message_row, "conversation_id"))

            cursor = _execute(
                "SELECT COALESCE(MAX(position), -1) + 1 AS next_position "
                "FROM message_images WHERE message_id = ?",
                (message_id,),
            )
            row = cursor.fetchone()
            position = int(self._row_value(row, "next_position") if row is not None else 0)
            _execute(
                """
                INSERT INTO message_images (message_id, position, image_data, image_mime_type)
                VALUES (?, ?, ?, ?)
                """,
                (message_id, position, bytes(image_bytes), str(mime_type)),
            )
            self._advance_history_version(transaction_conn, conversation_id)
            return position

        def _append_with_retries(existing_conn: Any | None = None) -> int:
            last_error: Exception | None = None
            for _ in range(5):
                try:
                    if existing_conn is not None:
                        return _append_once(existing_conn, use_db_executor=True)
                    with self._ctx.transaction() as owned_conn:
                        return _append_once(owned_conn, use_db_executor=True)
                except sqlite3.IntegrityError as exc:
                    last_error = exc
                    continue
            raise ConflictError(  # noqa: TRY003
                f"Concurrent append conflict for message image positions on message_id={message_id}",
            ) from last_error

        if conn is not None:
            return _append_once(conn)
        if not commit:
            return _append_with_retries(self._ctx.get_connection())
        return _append_with_retries()

    def get_message_images(self, message_id: str, *, strict: bool = False) -> list[dict[str, Any]]:
        """Fetch ordered images; strict reads propagate errors and reject gaps."""
        try:
            cursor = self._ctx.execute_query(
                "SELECT message_id, position, image_data, image_mime_type FROM message_images "
                "WHERE message_id = ? ORDER BY position ASC",
                (message_id,),
                read_only=True,
            )
            rows = cursor.fetchall()
            columns = [col[0] for col in cursor.description] if cursor.description else []
            images: list[dict[str, Any]] = []
            for row in rows:
                record = dict(row) if isinstance(row, dict) else {columns[idx]: row[idx] for idx in range(len(columns))}
                img_bytes = record.get("image_data")
                if isinstance(img_bytes, memoryview):
                    record["image_data"] = img_bytes.tobytes()
                if strict and (record["position"] != len(images) or not record.get("image_data")):
                    raise CharactersRAGDBError("Saved chat attachment positions or data are incomplete")
                images.append(record)
            return images  # noqa: TRY300
        except CharactersRAGDBError as e:
            if strict:
                raise
            logger.error(f"Failed to fetch images for message {message_id}: {e}")
            return []

    def get_message_images_map(self, message_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        """Fetch ordered images for many messages in batched queries (non-strict).

        Non-strict per-message semantics: a failed read contributes an empty
        list rather than raising. Mirrors ``get_message_images`` row shape.
        """
        unique_ids = list(dict.fromkeys(message_ids))
        images_by_message: dict[str, list[dict[str, Any]]] = {message_id: [] for message_id in unique_ids}
        if not unique_ids:
            return images_by_message
        try:
            for chunk_start in range(0, len(unique_ids), 500):
                chunk = unique_ids[chunk_start:chunk_start + 500]
                placeholders = ",".join("?" * len(chunk))
                cursor = self._ctx.execute_query(
                    "SELECT message_id, position, image_data, image_mime_type FROM message_images "
                    f"WHERE message_id IN ({placeholders}) ORDER BY message_id, position ASC",  # nosec B608 - placeholders only; values bound
                    tuple(chunk),
                )
                rows = cursor.fetchall()
                columns = [col[0] for col in cursor.description] if cursor.description else []
                for row in rows:
                    record = dict(row) if isinstance(row, dict) else {columns[idx]: row[idx] for idx in range(len(columns))}
                    img_bytes = record.get("image_data")
                    if isinstance(img_bytes, memoryview):
                        record["image_data"] = img_bytes.tobytes()
                    images_by_message.setdefault(str(record.get("message_id")), []).append(record)
            return images_by_message
        except CharactersRAGDBError as e:
            logger.error(f"Failed to fetch images for message batch: {e}")
            return images_by_message

    # ------------------------------------------------------------------
    # Message retrieval
    # ------------------------------------------------------------------

    def get_source_message_projection(
        self,
        conversation_id: str,
        *,
        max_chars: int,
        owner_user_id: str | None = None,
    ) -> dict[str, Any]:
        """Return one bounded, statement-consistent source-message snapshot."""
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise InputError("conversation_id cannot be empty.")  # noqa: TRY003
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            raise InputError("max_chars must be a positive integer.")  # noqa: TRY003
        if owner_user_id is not None and (not isinstance(owner_user_id, str) or not owner_user_id.strip()):
            raise InputError("owner_user_id must be a non-empty string.")  # noqa: TRY003

        is_postgres = self._ctx.backend_type == BackendType.POSTGRESQL
        if is_postgres and owner_user_id is None:
            raise InputError("owner_user_id is required for PostgreSQL source projections.")  # noqa: TRY003
        owner_clause = " AND c.client_id = ?" if is_postgres and owner_user_id else ""
        owner_params = [owner_user_id.strip()] if owner_clause else []
        false_literal = "FALSE" if is_postgres else "0"
        true_literal = "TRUE" if is_postgres else "1"
        invalid_expression = (
            "FALSE"
            if is_postgres
            else "(INSTR(COALESCE(m.sender, ''), CHAR(0)) > 0 "
            "OR INSTR(m.content, CHAR(0)) > 0)"
        )
        # Every eligible formatted message costs at least four characters, and
        # every message after the first also costs a one-character separator.
        # One row beyond the maximum possible fit is sufficient to prove overflow.
        row_limit = (max_chars + 2) // 5 + 1
        char_budget = max_chars + 1
        failure_type = "UnknownDatabaseError"

        try:
            cursor = self._ctx.execute_query(
                f"""
                    WITH settings AS (
                        SELECT CAST(? AS INTEGER) AS char_budget
                    ),
                    live_conversation AS (
                        SELECT c.id
                        FROM conversations c
                        WHERE c.id = ?
                          AND c.deleted = {false_literal}
                          {owner_clause}
                        LIMIT 1
                    ),
                    eligible AS (
                        SELECT
                            m.id,
                            m.timestamp,
                            m.last_modified,
                            COALESCE(NULLIF(m.sender, ''), 'unknown') || ': ' || m.content
                                AS formatted_text,
                            {invalid_expression} AS source_invalid
                        FROM messages m
                        JOIN live_conversation c ON c.id = m.conversation_id
                        WHERE m.deleted = {false_literal}
                          AND m.content IS NOT NULL
                          AND m.content != ''
                        ORDER BY m.timestamp ASC, m.last_modified ASC, m.id ASC
                        LIMIT ?
                    ),
                    numbered AS (
                        SELECT
                            id,
                            formatted_text,
                            source_invalid,
                            ROW_NUMBER() OVER (
                                ORDER BY timestamp ASC, last_modified ASC, id ASC
                            ) AS ordinal,
                            LENGTH(formatted_text) AS source_length
                        FROM eligible
                    ),
                    costed AS (
                        SELECT
                            ordinal,
                            formatted_text,
                            source_invalid,
                            source_length,
                            CASE WHEN ordinal = 1 THEN 0 ELSE 1 END AS separator_chars,
                            COALESCE(
                                SUM(
                                    source_length + CASE WHEN ordinal = 1 THEN 0 ELSE 1 END
                                ) OVER (
                                    ORDER BY ordinal ASC
                                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                                ),
                                0
                            ) AS prior_chars
                        FROM numbered
                    ),
                    allocated AS (
                        SELECT
                            costed.ordinal,
                            costed.formatted_text,
                            costed.source_invalid,
                            costed.source_length,
                            CASE
                                WHEN settings.char_budget
                                     - costed.prior_chars
                                     - costed.separator_chars <= 0
                                THEN NULL
                                WHEN costed.source_length <= settings.char_budget
                                     - costed.prior_chars
                                     - costed.separator_chars
                                THEN costed.source_length
                                ELSE settings.char_budget
                                     - costed.prior_chars
                                     - costed.separator_chars
                            END AS char_cap
                        FROM costed
                        CROSS JOIN settings
                    ),
                    stats AS (
                        SELECT
                            COALESCE(
                                MAX(CASE WHEN source_invalid THEN 1 ELSE 0 END),
                                0
                            ) AS source_invalid,
                            COALESCE(
                                MAX(
                                    CASE
                                        WHEN char_cap IS NULL OR source_length > char_cap
                                        THEN 1
                                        ELSE 0
                                    END
                                ),
                                0
                            ) AS source_truncated
                        FROM allocated
                    ),
                    projected AS (
                        SELECT
                            ordinal,
                            SUBSTR(
                                formatted_text,
                                1,
                                CAST(char_cap AS INTEGER)
                            ) AS source_text
                        FROM allocated
                        WHERE char_cap IS NOT NULL AND char_cap > 0
                    )
                    SELECT
                        projected.ordinal,
                        projected.source_text,
                        {true_literal} AS conversation_exists,
                        stats.source_invalid,
                        stats.source_truncated
                    FROM projected
                    CROSS JOIN stats
                    UNION ALL
                    SELECT
                        NULL AS ordinal,
                        NULL AS source_text,
                        {true_literal} AS conversation_exists,
                        stats.source_invalid,
                        stats.source_truncated
                    FROM live_conversation
                    CROSS JOIN stats
                    WHERE NOT EXISTS (SELECT 1 FROM projected)
                    ORDER BY ordinal ASC
                """,  # nosec B608 - interpolated fragments are fixed by backend type.
                (
                    char_budget,
                    conversation_id,
                    *owner_params,
                    row_limit,
                ),
                log_params=False,
                log_errors=False,
            )
            records = [dict(row) for row in cursor.fetchall()]
            if not records:
                return {
                    "rows": [],
                    "conversation_exists": False,
                    "invalid": False,
                    "truncated": False,
                }

            first = records[0]
            invalid = first.get("source_invalid")
            truncated = first.get("source_truncated")
            if not isinstance(invalid, (bool, int)) or invalid not in (0, 1):
                raise CharactersRAGDBError("Invalid source-message validation marker.")
            if not isinstance(truncated, (bool, int)) or truncated not in (0, 1):
                raise CharactersRAGDBError("Invalid source-message truncation marker.")

            projected_rows: list[dict[str, str]] = []
            for record in records:
                if record.get("source_invalid") != invalid or record.get("source_truncated") != truncated:
                    raise CharactersRAGDBError("Inconsistent source-message projection markers.")
                source_text = record.get("source_text")
                if source_text is None:
                    continue
                if not isinstance(source_text, str) or not source_text:
                    raise CharactersRAGDBError("Invalid bounded source-message projection.")
                projected_rows.append({"source_text": source_text})

            return {
                "rows": projected_rows,
                "conversation_exists": True,
                "invalid": bool(invalid),
                "truncated": bool(truncated),
            }
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            failure_type = type(exc).__name__

        logger.error(
            "Database error fetching bounded source messages ({})",
            failure_type,
        )
        raise CharactersRAGDBError("Source-message projection failed.")

    def get_continuation_window(
        self, conversation_id: str, anchor_id: str, limit: int, *, require_tip: bool
    ) -> list[dict[str, Any]]:
        """Validate active parent links, then hydrate just the newest selected messages."""
        # UNION visits each stable link once, even for a cycle. Stop at a foreign
        # parent so the caller can reject the edge without following its ancestry.
        cursor = self._ctx.execute_query(
            """
            WITH RECURSIVE ancestry(id, conversation_id, parent_id) AS (
                SELECT m.id, m.conversation_id, NULLIF(TRIM(m.parent_message_id), '')
                FROM messages m JOIN conversations c ON c.id = m.conversation_id
                WHERE m.id = ? AND m.conversation_id = ? AND m.deleted = FALSE AND c.deleted = FALSE
                UNION
                SELECT p.id, p.conversation_id, NULLIF(TRIM(p.parent_message_id), '')
                FROM ancestry a JOIN messages p ON p.id = a.parent_id
                JOIN conversations c ON c.id = p.conversation_id
                WHERE a.conversation_id = ? AND p.deleted = FALSE AND c.deleted = FALSE
            )
            SELECT id, conversation_id, parent_id FROM ancestry
            """,
            (anchor_id, conversation_id, conversation_id),
        )
        links = {
            self._row_value(row, "id"): (
                self._row_value(row, "conversation_id", 1),
                self._row_value(row, "parent_id", 2),
            )
            for row in cursor.fetchall()
        }
        if anchor_id not in links:
            raise NotFoundError("Continuation anchor message was not found.")
        if require_tip:
            tip = self._ctx.execute_query(
                """
                SELECT id FROM messages WHERE conversation_id = ? AND deleted = FALSE
                ORDER BY timestamp DESC, last_modified DESC, id DESC LIMIT 1
                """,
                (conversation_id,),
            ).fetchone()
            if not tip or self._row_value(tip, "id") != anchor_id:
                raise ConflictError(
                    "Append continuation requires the anchor to be the latest message in the conversation."
                )

        selected: list[str] = []
        visited: set[str] = set()
        current = anchor_id
        while current in links:
            if current in visited:
                raise ConflictError("Detected a cycle while resolving continuation ancestry.")
            visited.add(current)
            owner, parent = links[current]
            if owner != conversation_id:
                raise ConflictError("Continuation parent chain crossed conversation boundary.")
            if len(selected) < limit:
                selected.append(current)
            current = parent
        return self._load_continuation_messages(conversation_id, selected)

    def _load_continuation_messages(self, conversation_id: str, ids: list[str]) -> list[dict[str, Any]]:
        """Return the selected messages in chain order, independent of timestamps."""
        if not ids:
            return []
        messages: dict[str, dict[str, Any]] = {}
        for start in range(0, len(ids), 500):
            page = ids[start : start + 500]
            placeholders = ",".join("?" * len(page))
            cursor = self._ctx.execute_query(
                "SELECT m.id, m.conversation_id, m.parent_message_id, m.sender, m.content, "
                "m.image_data, m.image_mime_type, m.timestamp, m.ranking, m.last_modified, "
                "m.version, m.client_id, m.deleted FROM messages m "
                "JOIN conversations c ON c.id = m.conversation_id "
                "WHERE m.conversation_id = ? AND m.deleted = FALSE AND c.deleted = FALSE "
                f"AND m.id IN ({placeholders})",  # nosec B608 - placeholders only
                (conversation_id, *page),
            )
            columns = [column[0] for column in cursor.description]
            for row in cursor.fetchall():
                record = dict(row) if isinstance(row, dict) else dict(zip(columns, row, strict=True))
                if isinstance(record["image_data"], memoryview):
                    record["image_data"] = record["image_data"].tobytes()
                messages[record["id"]] = record

        if len(messages) != len(ids):
            raise ConflictError("Continuation history changed during selection.")
        images = self.get_message_images_map(ids)
        return [dict(messages[mid], images=images.get(mid, [])) for mid in ids]

    def get_message_conversation_id(self, message_id: str) -> str | None:
        """Return the conversation_id for a message if it exists and is not deleted."""
        query = "SELECT conversation_id FROM messages WHERE id = ? AND deleted = FALSE"
        try:
            cursor = self._ctx.execute_query(query, (message_id,))
            row = cursor.fetchone()
            if not row:
                return None
            if isinstance(row, dict):
                return row.get("conversation_id")
            return row[0] if row else None
        except CharactersRAGDBError as e:
            logger.error(f"Database error fetching conversation_id for message {message_id}: {e}")
            raise

    def get_message_by_id(self, message_id: str, include_deleted: bool = False, *, strict_images: bool = False) -> dict[str, Any] | None:
        """
        Retrieves a specific message by its UUID.

        Only non-deleted messages are returned. Includes all fields, such as
        `image_data` (BLOB) and `image_mime_type` if present.

        Args:
            message_id: The string UUID of the message.
            include_deleted: Include soft-deleted messages and conversations.
            strict_images: Propagate attachment read failures and reject missing
                attachment positions or bytes instead of returning partial data.

        Returns:
            A dictionary with message data if found and not deleted, else None.

        Raises:
            CharactersRAGDBError: For database errors.
        """
        deleted_clause = "" if include_deleted else "AND m.deleted = FALSE AND c.deleted = FALSE"
        query = (
            "SELECT m.id, m.conversation_id, m.parent_message_id, m.sender, m.content, "
            "m.image_data, m.image_mime_type, m.timestamp, m.ranking, m.last_modified, "
            "m.version, m.client_id, m.deleted "
            "FROM messages m "
            "JOIN conversations c ON c.id = m.conversation_id "
            f"WHERE m.id = ? {deleted_clause}"  # nosec B608
        )
        try:
            cursor = self._ctx.execute_query(query, (message_id,), read_only=True)
            row = cursor.fetchone()
            if not row:
                return None
            if isinstance(row, dict):
                record = dict(row)
            else:
                columns = [col[0] for col in cursor.description] if cursor.description else []
                record = {columns[idx]: row[idx] for idx in range(len(columns))}
            img_blob = record.get("image_data")
            if isinstance(img_blob, memoryview):
                record["image_data"] = img_blob.tobytes()
            record["images"] = self.get_message_images(message_id, **({"strict": True} if strict_images else {}))
            return record  # noqa: TRY300
        except CharactersRAGDBError as e:
            logger.error(f"Database error fetching message ID {message_id}: {e}")
            raise

    def append_message_from_sync(
        self,
        *,
        stable_message_id: str,
        conversation_id: str,
        sender: str,
        content: str | None,
        timestamp: str | None,
        sync_client_id: str,
        object_revision: int,
        payload_hash: str,
        parent_message_id: str | None = None,
        ranking: int | None = None,
        projection_message_id: str | None = None,
        original_files: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Append a chat message from Sync v2 with stable-ID dedupe and divergence preservation."""

        normalized_stable_id = str(stable_message_id).strip()
        if not normalized_stable_id:
            raise InputError("stable_message_id cannot be empty.")  # noqa: TRY003
        if object_revision < 1:
            raise InputError("object_revision must be greater than zero.")  # noqa: TRY003

        projection_id = projection_message_id or normalized_stable_id
        forced_conflict = projection_message_id is not None
        existing_versions = self.get_messages_by_sync_stable_id(normalized_stable_id, include_deleted=True)
        projection_id_blocked = False
        for version in existing_versions:
            sync_meta = ((version.get("metadata") or {}).get("extra") or {}).get("sync_v2") or {}
            if sync_meta.get("payload_hash") == payload_hash:
                return {
                    "message_id": version["id"],
                    "stable_message_id": normalized_stable_id,
                    "created": False,
                    "idempotent": True,
                    "conflict": bool(sync_meta.get("projection_conflict")),
                }
        for version in existing_versions:
            if version["id"] == projection_id:
                sync_meta = ((version.get("metadata") or {}).get("extra") or {}).get("sync_v2", {})
                sync_payload_hash = sync_meta.get("payload_hash")
                if sync_payload_hash and sync_payload_hash != payload_hash:
                    projection_id_blocked = True
                    continue
                if (
                    not sync_payload_hash
                    and not self._sync_projection_matches(
                        version,
                        conversation_id=conversation_id,
                        parent_message_id=parent_message_id,
                        sender=sender,
                        content=content,
                        timestamp=timestamp,
                        ranking=ranking,
                        sync_client_id=sync_client_id,
                    )
                ):
                    projection_id_blocked = True
                    continue
                projection_conflict = forced_conflict or bool(
                    sync_meta.get("projection_conflict")
                )
                self._set_sync_v2_message_metadata_or_raise(
                    message_id=projection_id,
                    stable_message_id=normalized_stable_id,
                    payload_hash=payload_hash,
                    object_revision=object_revision,
                    projection_conflict=projection_conflict,
                )
                return {
                    "message_id": projection_id,
                    "stable_message_id": normalized_stable_id,
                    "created": False,
                    "idempotent": True,
                    "conflict": projection_conflict,
                }

        is_conflict = forced_conflict or bool(existing_versions)
        if is_conflict and (projection_message_id is None or projection_id_blocked):
            projection_id = self._available_sync_conflict_projection_id(
                normalized_stable_id,
                object_revision,
                existing_versions,
            )

        with self._ctx.transaction() as conn:
            message_id = self.add_message(
                {
                    "id": projection_id,
                    "original_files": original_files,
                    "conversation_id": conversation_id,
                    "parent_message_id": parent_message_id,
                    "sender": sender,
                    "content": content or "",
                    "timestamp": timestamp,
                    "ranking": ranking,
                    "client_id": sync_client_id,
                },
                conn=conn,
            )
            if message_id is None:
                raise CharactersRAGDBError("Failed to append Sync v2 message projection.")  # noqa: TRY003
            if object_revision != 1:
                conn.execute(
                    "UPDATE messages SET version = ?, client_id = ? WHERE id = ?",
                    (object_revision, sync_client_id, message_id),
                )
            self._set_sync_v2_message_metadata_or_raise(
                message_id=message_id,
                stable_message_id=normalized_stable_id,
                payload_hash=payload_hash,
                object_revision=object_revision,
                projection_conflict=is_conflict,
                conn=conn,
            )
        return {
            "message_id": message_id,
            "stable_message_id": normalized_stable_id,
            "created": True,
            "idempotent": False,
            "conflict": is_conflict,
        }

    def tombstone_message_from_sync(
        self,
        *,
        stable_message_id: str,
        sync_client_id: str,
        object_revision: int,
        object_hash: str,
        owner_client_id: str | None = None,
    ) -> bool:
        """Soft-delete all projections for a stable message from an accepted Sync v2 tombstone.

        ``owner_client_id`` limits the projections to chats that owner holds; see
        ``get_messages_by_sync_stable_id``.
        """

        normalized_stable_id = str(stable_message_id).strip()
        if not normalized_stable_id:
            raise InputError("stable_message_id cannot be empty.")  # noqa: TRY003
        if object_revision < 1:
            raise InputError("object_revision must be greater than zero.")  # noqa: TRY003

        existing_versions = self.get_messages_by_sync_stable_id(
            normalized_stable_id, include_deleted=True, owner_client_id=owner_client_id
        )
        matched_versions = [
            version
            for version in existing_versions
            if (((version.get("metadata") or {}).get("extra") or {}).get("sync_v2") or {}).get("payload_hash")
            == object_hash
        ]
        if not matched_versions:
            matched_versions = [
                version
                for version in existing_versions
                if version["id"] == normalized_stable_id
                and not (((version.get("metadata") or {}).get("extra") or {}).get("sync_v2") or {}).get(
                    "payload_hash"
                )
            ]
        if not matched_versions:
            raise ConflictError(  # noqa: TRY003
                "Message projection matching Sync v2 tombstone base hash was not found.",
                entity="messages",
                entity_id=normalized_stable_id,
            )

        matched_ids = {str(version["id"]) for version in matched_versions}
        now = self._ctx.utc_now_iso()
        affected_conversation_ids = {
            str(version["conversation_id"])
            for version in existing_versions
            if not bool(version["deleted"])
        }
        with self._ctx.transaction() as conn:
            for conversation_id in sorted({str(version["conversation_id"]) for version in existing_versions}):
                self._lock_history_owner(conn, conversation_id, include_deleted=True)
            for version in existing_versions:
                if bool(version["deleted"]):
                    continue
                conn.execute(
                    """
                    UPDATE messages
                       SET deleted = ?,
                           last_modified = ?,
                           version = ?,
                           client_id = ?
                     WHERE id = ?
                    """,
                    (True, now, object_revision, sync_client_id, version["id"]),
                )
            for version in existing_versions:
                sync_meta = dict(((version.get("metadata") or {}).get("extra") or {}).get("sync_v2") or {})
                sync_meta.setdefault("stable_message_id", normalized_stable_id)
                sync_meta.setdefault("payload_hash", object_hash if str(version["id"]) in matched_ids else "")
                sync_meta.update(
                    {
                        "object_revision": object_revision,
                        "tombstoned": True,
                    }
                )
                persisted = self.set_message_metadata_extra(
                    version["id"],
                    {"sync_v2": sync_meta},
                    merge=True,
                    conn=conn,
                    _advance_history=False,
                )
                if not persisted:
                    raise CharactersRAGDBError(  # noqa: TRY003
                        f"Failed to persist Sync v2 tombstone metadata for message {version['id']}."
                    )
            for affected_conversation_id in sorted(affected_conversation_ids):
                self._advance_history_version(conn, affected_conversation_id)
        return True

    def tombstone_unsynced_message_from_sync(
        self,
        *,
        stable_message_id: str,
        sync_client_id: str,
        object_revision: int,
        object_hash: str,
    ) -> str:
        """Make a message the Sync dataset holds no state for absent, and report what that took.

        A device can tombstone a message this server never received through
        Sync. The end state it asks for is "gone", so there is nothing to
        conflict with: either no row carries the id, or the only rows are copies
        kept outside Sync, which the delete now reaches too.

        Rows that carry Sync history of their own are left alone. They were
        projected from an object state this dataset does not have, so this
        tombstone is not theirs to apply.

        Only chats owned by ``sync_client_id`` are looked at. The lookup is by
        message id, and on PostgreSQL one database holds every owner's messages;
        with no Sync state to tie the id to this owner, the chat's owner is the
        only thing that does.

        Args:
            stable_message_id: The message id the tombstone names.
            sync_client_id: The projection's client id: the owner whose chats are
                searched, and the id stamped on deleted rows.
            object_revision: The tombstone's revision.
            object_hash: The tombstone's payload hash, recorded on deleted rows so
                a replay of the same tombstone recognises its own work.

        Returns:
            ``"absent"`` when no row carries the id and nothing changed,
            ``"deleted"`` when the rows found are now soft-deleted, or
            ``"foreign"`` when a row belongs to other Sync history and nothing changed.
        """
        normalized_stable_id = str(stable_message_id).strip()
        if not normalized_stable_id:
            raise InputError("stable_message_id cannot be empty.")  # noqa: TRY003

        owner = str(sync_client_id)
        existing_versions = self.get_messages_by_sync_stable_id(
            normalized_stable_id, include_deleted=True, owner_client_id=owner
        )
        if not existing_versions:
            return "absent"
        for version in existing_versions:
            sync_meta = ((version.get("metadata") or {}).get("extra") or {}).get("sync_v2") or {}
            recorded_hash = sync_meta.get("payload_hash")
            applied_by_this_tombstone = bool(sync_meta.get("tombstoned")) and recorded_hash == object_hash
            if recorded_hash and not applied_by_this_tombstone:
                return "foreign"
        self.tombstone_message_from_sync(
            stable_message_id=normalized_stable_id,
            sync_client_id=sync_client_id,
            object_revision=object_revision,
            object_hash=object_hash,
            owner_client_id=owner,
        )
        return "deleted"

    def unsynced_message_is_foreign(self, *, stable_message_id: str, sync_client_id: str, object_hash: str) -> bool:
        """Return whether a row with the id belongs to other Sync history.

        Read-only twin of the ``"foreign"`` outcome of
        :meth:`tombstone_unsynced_message_from_sync`, so a device's tombstone of
        such a row is refused at push time instead of blocking the dataset.

        Args:
            stable_message_id: The message id the tombstone names.
            sync_client_id: The owner whose chats are searched.
            object_hash: The tombstone's payload hash; a row this very tombstone
                already deleted is not foreign.

        Returns:
            ``True`` when a row carries Sync history of its own.
        """

        normalized_stable_id = str(stable_message_id).strip()
        if not normalized_stable_id:
            return False
        for version in self.get_messages_by_sync_stable_id(
            normalized_stable_id, include_deleted=True, owner_client_id=str(sync_client_id)
        ):
            sync_meta = ((version.get("metadata") or {}).get("extra") or {}).get("sync_v2") or {}
            recorded_hash = sync_meta.get("payload_hash")
            applied_by_this_tombstone = bool(sync_meta.get("tombstoned")) and recorded_hash == object_hash
            if recorded_hash and not applied_by_this_tombstone:
                return True
        return False

    def get_messages_by_sync_stable_id(
        self,
        stable_message_id: str,
        *,
        include_deleted: bool = False,
        owner_client_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch message projections associated with a Sync v2 stable message ID.

        With ``owner_client_id``, only messages in chats that owner holds are
        returned. On PostgreSQL a None owner is the instance owner (``client_id``).
        On SQLite a None owner matches by id across every chat the connection can read.
        """

        self._ctx.db.ensure_message_metadata_table()
        if owner_client_id is None and self._ctx.backend_type == BackendType.POSTGRESQL:
            owner_client_id = str(self._ctx.client_id)
        # Use a half-open prefix range, so %, _ and case in a stable ID are
        # literal. The suffix always ends in ASCII "_" on both backends.
        prefix = f"{stable_message_id}__sync_conflict__"
        upper = prefix[:-1] + chr(ord("_") + 1)
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            candidates = (
                'SELECT id FROM messages WHERE id COLLATE "C" >= ? AND id COLLATE "C" < ? '
                "UNION ALL SELECT message_id FROM message_metadata WHERE chacha_sync_stable_id(extra_json) = ?"
            )
        else:
            candidates = (
                "SELECT id FROM messages WHERE id >= ? AND id < ? "
                "UNION ALL SELECT message_id FROM message_metadata WHERE "
                "CASE WHEN json_valid(extra_json) THEN json_extract(extra_json, '$.sync_v2.stable_message_id') END = ?"
            )
        query = (
            "SELECT m.id, m.conversation_id, m.parent_message_id, m.sender, m.content, "
            "m.image_data, m.image_mime_type, m.timestamp, m.ranking, m.last_modified, "
            "m.version, m.client_id, m.deleted, mm.tool_calls_json, mm.extra_json "
            "FROM messages m "
            "LEFT JOIN message_metadata mm ON mm.message_id = m.id "
            "JOIN conversations c ON c.id = m.conversation_id "
            "WHERE m.id IN (SELECT id FROM messages WHERE id = ? UNION ALL "
        )
        query += candidates + ")"
        params = [stable_message_id, prefix, upper, stable_message_id]
        if not include_deleted:
            query += " AND m.deleted = FALSE AND c.deleted = FALSE"
        if owner_client_id is not None:
            query += " AND c.client_id = ?"
            params.append(str(owner_client_id))
        query += " ORDER BY m.timestamp ASC, m.last_modified ASC, m.id ASC"
        cursor = self._ctx.execute_query(query, tuple(params))
        rows = cursor.fetchall()
        columns = [col[0] for col in cursor.description] if cursor.description else []
        results: list[dict[str, Any]] = []
        for row in rows:
            record = dict(row) if isinstance(row, dict) else {columns[idx]: row[idx] for idx in range(len(columns))}
            extra = json.loads(record.pop("extra_json") or "{}")
            if not isinstance(extra, dict):
                extra = {}
            tool_calls = json.loads(record.pop("tool_calls_json") or "null")
            metadata = {"tool_calls": tool_calls, "extra": extra}
            sync_meta = extra.get("sync_v2") if isinstance(extra, dict) else None
            fallback_match = record["id"] == stable_message_id or str(record["id"]).startswith(prefix)
            metadata_match = isinstance(sync_meta, dict) and sync_meta.get("stable_message_id") == stable_message_id
            if not metadata_match and not fallback_match:
                continue
            if not isinstance(sync_meta, dict):
                extra["sync_v2"] = {"stable_message_id": stable_message_id}
            img_blob = record.get("image_data")
            if isinstance(img_blob, memoryview):
                record["image_data"] = img_blob.tobytes()
            record["images"] = self.get_message_images(record["id"])
            record["metadata"] = metadata
            results.append(record)
        return results

    def _set_sync_v2_message_metadata_or_raise(
        self,
        *,
        message_id: str,
        stable_message_id: str,
        payload_hash: str,
        object_revision: int,
        projection_conflict: bool,
        conn: Any | None = None,
    ) -> None:
        persisted = self.set_message_metadata_extra(
            message_id,
            {
                "sync_v2": {
                    "stable_message_id": stable_message_id,
                    "payload_hash": payload_hash,
                    "object_revision": object_revision,
                    "projection_conflict": projection_conflict,
                }
            },
            merge=True,
            conn=conn,
            _advance_history=False,
        )
        if not persisted:
            raise CharactersRAGDBError(  # noqa: TRY003
                f"Failed to persist Sync v2 metadata for message {message_id}."
            )

    @staticmethod
    def _sync_projection_matches(
        version: dict[str, Any],
        *,
        conversation_id: str,
        parent_message_id: str | None,
        sender: str,
        content: str | None,
        timestamp: str | None,
        ranking: int | None,
        sync_client_id: str,
    ) -> bool:
        """Return whether a metadata-less row matches the incoming Sync v2 projection."""

        if version.get("conversation_id") != conversation_id:
            return False
        if version.get("parent_message_id") != parent_message_id:
            return False
        if version.get("sender") != sender:
            return False
        if version.get("content") != (content or ""):
            return False
        if timestamp is not None and version.get("timestamp") != timestamp:
            return False
        if version.get("ranking") != ranking:
            return False
        return version.get("client_id") == sync_client_id

    @staticmethod
    def _available_sync_conflict_projection_id(
        stable_message_id: str,
        object_revision: int,
        existing_versions: list[dict[str, Any]],
    ) -> str:
        existing_ids = {str(version["id"]) for version in existing_versions}
        base_projection_id = f"{stable_message_id}__sync_conflict__{object_revision}"
        projection_id = base_projection_id
        suffix = 2
        while projection_id in existing_ids:
            projection_id = f"{base_projection_id}_{suffix}"
            suffix += 1
        return projection_id

    # ------------------------------------------------------------------
    # Message listing / querying
    # ------------------------------------------------------------------

    def get_recent_conversation_text(self, conversation_id: str, limit: int) -> list[dict[str, Any]]:
        """Read recent active messages for a text prompt without fetching attachment bytes."""
        if limit <= 0:
            return []
        query = """
            SELECT m.sender, m.content, m.timestamp,
                   (m.image_mime_type IS NOT NULL OR EXISTS (
                       SELECT 1 FROM message_images mi WHERE mi.message_id = m.id
                   )) AS has_image
            FROM messages m JOIN conversations c ON c.id = m.conversation_id
            WHERE m.conversation_id = ? AND m.deleted = FALSE AND c.deleted = FALSE
        """
        owner_filter, owner_params = self._ctx.owner_filter(self._ctx.owner_user_id, "c", table="conversations")
        query += owner_filter + " ORDER BY m.timestamp DESC, m.last_modified DESC, m.id DESC LIMIT ?"
        cursor = self._ctx.execute_query(query, (conversation_id, *owner_params, limit), read_only=True)
        columns = [column[0] for column in cursor.description]
        return [dict(row) if isinstance(row, dict) else dict(zip(columns, row)) for row in cursor.fetchall()]

    def iter_live_message_id_pages(self, conversation_id: str) -> Iterator[list[str]]:
        """Page through live message IDs in conversation order without loading content or images."""
        page_size = 500
        owner_filter, owner_params = self._ctx.owner_filter(self._ctx.owner_user_id, "c", table="conversations")
        select = """
            SELECT m.id, m.timestamp, m.last_modified
            FROM messages m JOIN conversations c ON c.id = m.conversation_id
            WHERE m.conversation_id = ? AND m.deleted = FALSE AND c.deleted = FALSE
        """
        select += owner_filter
        after: tuple[Any, ...] = ()
        while True:
            query = select
            if after:
                query += " AND (m.timestamp, m.last_modified, m.id) > (?, ?, ?)"
            query += " ORDER BY m.timestamp, m.last_modified, m.id LIMIT ?"
            rows = self._ctx.execute_query(
                query, (conversation_id, *owner_params, *after, page_size), read_only=True,
            ).fetchall()
            if not rows:
                return
            yield [str(row["id"]) for row in rows]
            if len(rows) < page_size:
                return
            last = rows[-1]
            after = (last["timestamp"], last["last_modified"], last["id"])

    def get_messages_for_conversation(self, conversation_id: str, limit: int = 100, offset: int = 0,
                                      order_by_timestamp: str = "ASC", include_deleted: bool = False, *,
                                      strict_images: bool = False,
                                      image_byte_limit: int = MAX_CHAT_ATTACHMENT_READ_BYTES) -> list[dict[str, Any]]:
        """
        Lists messages for a specific conversation.
        Returns non-deleted messages, ordered by `timestamp` according to `order_by_timestamp`.
        Crucially, it also ensures the parent conversation is not soft-deleted.
        """
        if order_by_timestamp.upper() not in ["ASC", "DESC"]:
            raise InputError("order_by_timestamp must be 'ASC' or 'DESC'.")  # noqa: TRY003
        order_direction = order_by_timestamp.upper()

        # The new query joins with conversations to check its 'deleted' status.
        delete_clause = "" if include_deleted else "AND m.deleted = FALSE"

        query = """
            SELECT m.id, m.conversation_id, m.parent_message_id, m.sender, m.content,
                   m.image_data, m.image_mime_type, m.timestamp, m.ranking,
                   m.last_modified, m.version, m.client_id, m.deleted
            FROM messages m
            JOIN conversations c ON m.conversation_id = c.id
            WHERE m.conversation_id = ?
              {delete_clause}
              AND c.deleted = FALSE
            ORDER BY m.timestamp {order_direction}, m.last_modified {order_direction}, m.id {order_direction}
            LIMIT ? OFFSET ?
        """.format_map(locals())  # nosec B608
        try:
            if strict_images:
                # A single statement gives SQLite and PostgreSQL one snapshot.
                # Over-budget pages expose their size but no attachment blobs.
                strict_query = """
                    WITH page AS (
                        SELECT m.id, m.conversation_id, m.parent_message_id, m.sender, m.content,
                               m.timestamp, m.ranking, m.last_modified, m.version, m.client_id, m.deleted,
                               LENGTH(m.image_data) AS primary_bytes
                        FROM messages m JOIN conversations c ON m.conversation_id = c.id
                        WHERE m.conversation_id = ? {delete_clause} AND c.deleted = FALSE
                        ORDER BY m.timestamp {order_direction}, m.last_modified {order_direction}, m.id {order_direction}
                        LIMIT ? OFFSET ?
                    ), sizes AS (
                        SELECT COALESCE(SUM(CASE WHEN EXISTS (
                            SELECT 1 FROM message_images mi WHERE mi.message_id = page.id
                        ) THEN (SELECT COALESCE(SUM(LENGTH(mi.image_data)), 0)
                                FROM message_images mi WHERE mi.message_id = page.id)
                        ELSE COALESCE(page.primary_bytes, 0) END), 0) AS image_bytes FROM page
                    ), bounds AS (SELECT ? AS max_bytes)
                    SELECT page.*,
                           CASE WHEN sizes.image_bytes <= bounds.max_bytes AND mi.position IS NULL
                                THEN m.image_data ELSE NULL END AS image_data,
                           m.image_mime_type,
                           sizes.image_bytes AS page_image_bytes,
                           mi.position AS image_position,
                           CASE WHEN sizes.image_bytes <= bounds.max_bytes
                                THEN mi.image_data ELSE NULL END AS ordered_image_data,
                           mi.image_mime_type AS ordered_image_mime_type
                    FROM page JOIN messages m ON m.id = page.id CROSS JOIN sizes CROSS JOIN bounds
                    LEFT JOIN message_images mi ON mi.message_id = page.id AND sizes.image_bytes <= bounds.max_bytes
                    ORDER BY page.timestamp {order_direction}, page.last_modified {order_direction},
                             page.id {order_direction}, mi.position ASC
                """.format_map(locals())  # nosec B608
                cursor = self._ctx.execute_query(strict_query, (conversation_id, limit, offset, image_byte_limit))
                columns = [column[0] for column in cursor.description] if cursor.description else []
                by_id: dict[str, dict[str, Any]] = {}
                for row in cursor.fetchall():
                    record = dict(row) if isinstance(row, dict) else dict(zip(columns, row))
                    if record.pop("page_image_bytes") > image_byte_limit:
                        raise InputError("Chat attachment page exceeds the image read limit")
                    position = record.pop("image_position")
                    image_data = record.pop("ordered_image_data")
                    image_mime = record.pop("ordered_image_mime_type")
                    record.pop("primary_bytes")
                    if isinstance(record.get("image_data"), memoryview):
                        record["image_data"] = record["image_data"].tobytes()
                    message = by_id.setdefault(record["id"], {**record, "images": []})
                    if position is not None:
                        if position != len(message["images"]):
                            raise CharactersRAGDBError("Saved chat attachment positions are incomplete or invalid")
                        if isinstance(image_data, memoryview):
                            image_data = image_data.tobytes()
                        message["images"].append({"message_id": record["id"], "position": position,
                                                  "image_data": image_data, "image_mime_type": image_mime})
                        if position == 0:
                            message["image_data"] = image_data
                            message["image_mime_type"] = image_mime
                return list(by_id.values())
            cursor = self._ctx.execute_query(query, (conversation_id, limit, offset))
            raw_rows = cursor.fetchall()
            columns = [col[0] for col in cursor.description] if cursor.description else []
            results: list[dict[str, Any]] = []
            for row in raw_rows:
                record = dict(row) if isinstance(row, dict) else {columns[idx]: row[idx] for idx in range(len(columns))}
                image_blob = record.get("image_data")
                if isinstance(image_blob, memoryview):
                    record["image_data"] = image_blob.tobytes()
                results.append(record)
            page_images = self.get_message_images_map([str(record["id"]) for record in results])
            for record in results:
                record["images"] = page_images.get(str(record["id"]), [])
            return results  # noqa: TRY300
        except CharactersRAGDBError as e:
            logger.error(f"Database error fetching messages for conversation ID {conversation_id}: {e}")
            raise

    def get_recent_memory_messages(
        self, conversation_id: str, limit: int, *, conversation_client_id: str,
    ) -> list[dict[str, Any]]:
        """Read only the text of the latest live turns and return them in transcript order."""
        query = """
            SELECT m.sender, m.content FROM messages m
            JOIN conversations c ON m.conversation_id = c.id
            WHERE m.conversation_id = ? AND c.client_id = ? AND m.deleted = FALSE AND c.deleted = FALSE
            ORDER BY m.timestamp DESC, m.last_modified DESC, m.id DESC LIMIT ?
        """
        rows = self._ctx.execute_query(query, (conversation_id, conversation_client_id, limit), read_only=True).fetchall()
        return [dict(row) for row in reversed(rows)]

    def count_root_messages_for_conversation(self, conversation_id: str) -> int:
        """Count root (parentless) messages for a conversation."""
        query = (
            "SELECT COUNT(1) FROM messages m "
            "JOIN conversations c ON m.conversation_id = c.id "
            "WHERE m.conversation_id = ? AND m.parent_message_id IS NULL "
            "AND m.deleted = FALSE AND c.deleted = FALSE"
        )
        try:
            cursor = self._ctx.execute_query(query, (conversation_id,))
            row = cursor.fetchone()
            if row is None:
                return 0
            try:
                return int(row[0])
            except _CHACHA_NONCRITICAL_EXCEPTIONS:
                return int(row.get("COUNT(1)") or row.get("count") or 0)
        except CharactersRAGDBError as e:
            logger.error("Database error counting root messages for conversation {}: {}", conversation_id, e)
            raise

    def get_root_messages_for_conversation(
        self,
        conversation_id: str,
        *,
        limit: int,
        offset: int,
        order_by_timestamp: str = "ASC",
    ) -> list[dict[str, Any]]:
        """Fetch root (parentless) messages with minimal columns for tree building."""
        if order_by_timestamp.upper() not in ["ASC", "DESC"]:
            raise InputError("order_by_timestamp must be 'ASC' or 'DESC'.")  # noqa: TRY003
        order_direction = order_by_timestamp.upper()
        query = """
            SELECT m.id, m.parent_message_id, m.sender, m.content, m.timestamp
            FROM messages m
            JOIN conversations c ON m.conversation_id = c.id
            WHERE m.conversation_id = ?
              AND m.parent_message_id IS NULL
              AND m.deleted = FALSE
              AND c.deleted = FALSE
            ORDER BY m.timestamp {order_direction}, m.last_modified {order_direction}, m.id {order_direction}
            LIMIT ? OFFSET ?
        """.format_map(locals())  # nosec B608
        try:
            cursor = self._ctx.execute_query(query, (conversation_id, limit, offset))
            rows = cursor.fetchall()
            columns = [col[0] for col in cursor.description] if cursor.description else []
            results: list[dict[str, Any]] = []
            for row in rows:
                record = dict(row) if isinstance(row, dict) else {columns[idx]: row[idx] for idx in range(len(columns))}
                results.append(record)
            return results  # noqa: TRY300
        except CharactersRAGDBError as e:
            logger.error("Database error fetching root messages for conversation {}: {}", conversation_id, e)
            raise

    def get_messages_for_conversation_by_parent_ids(
        self,
        conversation_id: str,
        parent_ids: list[str],
        *,
        order_by_timestamp: str = "ASC",
    ) -> list[dict[str, Any]]:
        """Fetch child messages for the given parent IDs with minimal columns."""
        if not parent_ids:
            return []
        if order_by_timestamp.upper() not in ["ASC", "DESC"]:
            raise InputError("order_by_timestamp must be 'ASC' or 'DESC'.")  # noqa: TRY003
        order_direction = order_by_timestamp.upper()
        placeholders = ",".join(["?"] * len(parent_ids))
        query = """
            SELECT m.id, m.parent_message_id, m.sender, m.content, m.timestamp
            FROM messages m
            JOIN conversations c ON m.conversation_id = c.id
            WHERE m.conversation_id = ?
              AND m.parent_message_id IN ({placeholders})
              AND m.deleted = FALSE
              AND c.deleted = FALSE
            ORDER BY m.timestamp {order_direction}, m.last_modified {order_direction}, m.id {order_direction}
        """.format_map(locals())  # nosec B608
        params = [conversation_id, *parent_ids]
        try:
            cursor = self._ctx.execute_query(query, tuple(params))
            rows = cursor.fetchall()
            columns = [col[0] for col in cursor.description] if cursor.description else []
            results: list[dict[str, Any]] = []
            for row in rows:
                record = dict(row) if isinstance(row, dict) else {columns[idx]: row[idx] for idx in range(len(columns))}
                results.append(record)
            return results  # noqa: TRY300
        except CharactersRAGDBError as e:
            logger.error(
                'Database error fetching child messages for conversation {}: {}',
                conversation_id,
                e,
            )
            raise

    def add_retry_system_instruction_block(
        self,
        conversation_id: str,
        messages: list[dict[str, Any]],
        block_id: str,
    ) -> list[str]:
        """Persist an ordered retry instruction block and its metadata atomically.

        Args:
            conversation_id: Existing conversation owned by this database client.
            messages: Validated system-message dictionaries with string content;
                optional speaker names are retained. Empty/whitespace-only entries
                are ignored consistently with prompt comparison. Inputs are not mutated.
            block_id: Shared application-generated identity for the complete block.

        Returns:
            New message IDs in instruction order after all writes succeed. An
            enclosing transaction retains control of its final commit.

        Raises:
            InputError: The conversation is unavailable or a message is not a
                system message with string content.
            CharactersRAGDBError: Any row or metadata write fails. The transaction
                rolls back every member, preserving the previous instruction block.
        """
        try:
            self._ctx.db.ensure_message_metadata_table()
            message_ids: list[str] = []
            with self._ctx.transaction() as conn:
                owned = conn.execute(
                    "SELECT 1 FROM conversations WHERE id = ? AND client_id = ? AND deleted = FALSE",
                    (conversation_id, self._ctx.client_id),
                ).fetchone()
                if not owned:
                    raise InputError("Retry conversation is unavailable.")  # noqa: TRY003
                for message in messages:
                    if message.get("role") != "system" or not isinstance(message.get("content"), str):
                        raise InputError("Retry instructions require system messages with text content.")  # noqa: TRY003
                    if not message["content"].strip():
                        continue
                    message_id = self._ctx.db.add_message({
                        "conversation_id": conversation_id,
                        "sender": "system",
                        "content": message["content"],
                        "client_id": self._ctx.client_id,
                    }, conn=conn)
                    if not message_id:
                        raise CharactersRAGDBError("Failed to persist retry instruction.")  # noqa: TRY003
                    extra = {"sender_role": "system", "system_instruction_block_id": block_id}
                    if message.get("name"):
                        extra["sender_name"] = message["name"]
                    if not self._ctx.db.add_message_metadata(message_id, extra=extra, conn=conn):
                        raise CharactersRAGDBError("Failed to persist retry instruction metadata.")  # noqa: TRY003
                    message_ids.append(message_id)
            return message_ids
        except (sqlite3.Error, BackendDatabaseError) as exc:
            raise CharactersRAGDBError("Failed to persist retry instruction block.") from exc  # noqa: TRY003

    def get_retry_message_context(self, conversation_id: str) -> tuple[list[str], list[dict[str, Any]]]:
        """Read the non-system tail and latest instruction block without attachment blobs.

        System updates can follow an unanswered user. Count only non-system rows
        to locate that turn and the latest contiguous instruction block, regardless
        of the caller's LLM history limit. Block IDs separate consecutive updates;
        legacy unmarked rows retain their contiguous-block interpretation.
        """
        cursor = self._ctx.execute_query(
            """
            WITH ordered AS (
                SELECT m.id, m.sender, m.content, mm.extra_json,
                       m.timestamp, m.last_modified,
                       SUM(CASE WHEN lower(m.sender) = 'system' THEN 0 ELSE 1 END)
                           OVER (ORDER BY m.timestamp DESC, m.last_modified DESC, m.id DESC
                                 ROWS UNBOUNDED PRECEDING) AS non_system_count
                FROM messages m
                JOIN conversations c ON c.id = m.conversation_id
                LEFT JOIN message_metadata mm ON mm.message_id = m.id
                WHERE m.conversation_id = ? AND c.client_id = ?
                  AND m.deleted = FALSE AND c.deleted = FALSE
            )
            SELECT id, sender, content, extra_json FROM ordered
            WHERE (lower(sender) != 'system' AND non_system_count <= 2)
               OR (lower(sender) = 'system' AND non_system_count = (
                   SELECT MIN(non_system_count) FROM ordered WHERE lower(sender) = 'system'
               ))
            ORDER BY timestamp DESC, last_modified DESC, id DESC
            """,
            (conversation_id, self._ctx.client_id),
        )
        tail_ids: list[str] = []
        system_messages: list[dict[str, Any]] = []
        block_id = None
        block_finished = False
        for row in cursor.fetchall():
            if str(self._row_value(row, "sender", 1)).lower() != "system":
                tail_ids.append(str(self._row_value(row, "id")))
                continue
            if block_finished:
                continue
            extra = self._metadata_json_value(self._row_value(row, "extra_json", 3))
            row_block_id = extra.get("system_instruction_block_id") if isinstance(extra, dict) else None
            if system_messages and row_block_id != block_id:
                block_finished = True
                continue
            block_id = row_block_id
            system_messages.append({"role": "system", "content": self._row_value(row, "content", 2)})
        system_messages.reverse()
        return tail_ids, system_messages

    def has_system_message_for_conversation(
        self,
        conversation_id: str,
        include_deleted: bool = False,
    ) -> bool:
        """Check whether a conversation has at least one system message."""
        if include_deleted:
            query = """
                SELECT 1
                FROM messages m
                JOIN conversations c ON m.conversation_id = c.id
                WHERE m.conversation_id = ?
                  AND lower(m.sender) = 'system'
                  AND c.deleted = ?
                LIMIT 1
            """
            params = (conversation_id, False)
        else:
            query = """
                SELECT 1
                FROM messages m
                JOIN conversations c ON m.conversation_id = c.id
                WHERE m.conversation_id = ?
                  AND lower(m.sender) = 'system'
                  AND m.deleted = ?
                  AND c.deleted = ?
                LIMIT 1
            """
            params = (conversation_id, False, False)
        try:
            cursor = self._ctx.execute_query(query, params)
            return cursor.fetchone() is not None
        except CharactersRAGDBError as e:
            logger.error(
                'Database error checking system messages for conversation ID {}: {}',
                conversation_id,
                e,
            )
            raise

    # ------------------------------------------------------------------
    # Message update
    # ------------------------------------------------------------------

    def _metadata_after_shortening_reply(self, conn: Any, message_id: str, content: str) -> dict[str, Any] | None:
        """Trim a previously valid track only when the edit cuts off a cue."""
        row = conn.execute(
            "SELECT m.content, mm.extra_json FROM messages m "
            "JOIN message_metadata mm ON mm.message_id = m.id "
            "WHERE m.id = ? AND m.sender = 'assistant' AND mm.extra_json IS NOT NULL",
            (message_id,),
        ).fetchone()
        if row is None:
            return None
        previous = self._row_value(row, "content")
        if not isinstance(previous, str) or previous == content:
            return None

        from tldw_Server_API.app.core.Character_Chat.emote_directives import validate_emote_events_for_text

        try:
            extra = self._metadata_json_value(self._row_value(row, "extra_json", 1))
            if not isinstance(extra, dict) or extra.get("sender_role", "assistant") != "assistant":
                return None
            if "emote_events" not in extra:
                return None
            events = validate_emote_events_for_text(extra["emote_events"], previous)
        except ValueError:
            # A content edit cannot legitimize malformed metadata for a strict fork.
            return None
        if not events or events[-1].state != extra.get("mood_label"):
            return None
        end = len(content.encode("utf-16-le", errors="surrogatepass")) // 2
        if events[-1].at_char <= end:
            return None

        retained = [event.model_dump() for event in events if event.at_char <= end]
        if retained:
            return {**extra, "emote_events": retained, "mood_label": retained[-1]["state"]}
        return {key: value for key, value in extra.items() if key not in {"emote_events", "mood_label"}}

    def update_message(
        self,
        message_id: str,
        update_data: dict[str, Any],
        expected_version: int,
        *,
        conn: Any | None = None,
    ) -> bool | None:
        """
        Updates an existing message using optimistic locking.

        Succeeds if `expected_version` matches the current database version.
        `version` is incremented, `last_modified` updated, and `client_id` set.
        Updatable fields from `update_data`: 'content', 'ranking', 'parent_message_id'.
        Shortening an assistant reply trims out-of-range emotes and updates
        the mood to the last surviving cue, or clears it when none remain.
        Image data can also be updated: 'image_data' and 'image_mime_type'.
        If 'image_data' is set to `None` in `update_data`, both 'image_data' and
        'image_mime_type' columns will be set to NULL in the database.
        Other fields in `update_data` are ignored. `update_data` must not be empty.

        FTS updates (`messages_fts` for content changes) and `sync_log` entries
        are handled by SQL triggers.

        Args:
            message_id: The UUID of the message to update.
            update_data: Dictionary with fields to update. Must not be empty.
                         If 'image_data' is updated, 'image_mime_type' should also be
                         provided, unless 'image_data' is set to None.
            expected_version: The client's expected version of the record.

        Returns:
            True if the update was successful.

        Raises:
            InputError: If `update_data` is empty.
            ConflictError: If the message is not found, is soft-deleted, or if `expected_version`
                           does not match the current database version.
            CharactersRAGDBError: For database integrity errors (e.g., invalid `parent_message_id`)
                                  or other database issues.
        """
        if not update_data:
            raise InputError("No data provided for message update.")  # noqa: TRY003

        now = self._ctx.utc_now_iso()
        fields_to_update_sql = []
        params_for_set_clause = []

        allowed_to_update = ['content', 'ranking', 'parent_message_id', 'image_data', 'image_mime_type']

        # Special handling for clearing image
        if 'image_data' in update_data and update_data['image_data'] is None:
            fields_to_update_sql.append("image_data = NULL")
            fields_to_update_sql.append("image_mime_type = NULL")
            # Remove these keys from update_data to avoid processing them again
            # in the loop if they were explicitly set to None
            # This isn't strictly necessary with current loop logic but good for clarity
            update_data.pop('image_data', None)
            update_data.pop('image_mime_type', None)

        for key, value in update_data.items():
            if key in allowed_to_update:
                fields_to_update_sql.append(f"{key} = ?")
                params_for_set_clause.append(value)
            elif key not in ['id', 'conversation_id', 'sender', 'timestamp', 'last_modified', 'version', 'client_id', 'deleted']:
                logger.warning(
                    f"Attempted to update immutable or unknown field '{key}' in message ID {message_id}, skipping.")

        if not fields_to_update_sql:  # If only image was cleared, this list might be empty now if no other fields
            logger.info(f"No updatable content fields provided for message ID {message_id}, but metadata will be updated if version matches.")
            # Proceed to metadata update; SQL query will be constructed accordingly

        next_version_val = expected_version + 1

        current_fields_to_update_sql = list(fields_to_update_sql)
        current_params_for_set_clause = list(params_for_set_clause)

        current_fields_to_update_sql.extend(["last_modified = ?", "version = ?", "client_id = ?"])
        current_params_for_set_clause.extend([now, next_version_val, self._ctx.client_id])

        where_values = [message_id, expected_version]
        final_params_for_execute = tuple(current_params_for_set_clause + where_values)

        query = f"UPDATE messages SET {', '.join(current_fields_to_update_sql)} WHERE id = ? AND version = ? AND deleted = FALSE"  # nosec B608

        try:
            transaction = nullcontext(conn) if conn is not None else self._ctx.transaction()
            with transaction as transaction_conn:
                conversation_id = self._lock_message_conversation(transaction_conn, message_id)
                if conversation_id is not None and "parent_message_id" in update_data:
                    self._validate_live_message_parent(
                        transaction_conn, conversation_id, update_data["parent_message_id"]
                    )
                # OwnerScope.NOT_APPLICABLE: _lock_message_conversation locked the conversation with the owner above
                current_db_version = self._ctx.current_db_version(
                    transaction_conn,
                    "messages",
                    "id",
                    message_id,
                    owner_client_id=OwnerScope.NOT_APPLICABLE,
                )

                if current_db_version != expected_version:
                    raise ConflictError(  # noqa: TRY003, TRY301
                        f"Message ID {message_id} update failed: version mismatch (db has {current_db_version}, client expected {expected_version}).",
                        entity="messages", entity_id=message_id
                    )

                content = update_data.get("content")
                remaining = (
                    self._metadata_after_shortening_reply(transaction_conn, message_id, content)
                    if isinstance(content, str)
                    else None
                )
                cursor = transaction_conn.execute(query, final_params_for_execute)

                if cursor.rowcount == 0:
                    check_again_cursor = transaction_conn.execute(
                        "SELECT version, deleted FROM messages WHERE id = ?",
                        (message_id,),
                    )
                    final_state = check_again_cursor.fetchone()
                    msg = f"Update for message ID {message_id} (expected v{expected_version}) affected 0 rows."
                    if not final_state:
                        msg = f"Message ID {message_id} disappeared."
                    elif final_state['deleted']:
                        msg = f"Message ID {message_id} was soft-deleted concurrently."
                    elif final_state['version'] != expected_version:
                        msg = f"Message ID {message_id} version changed to {final_state['version']} concurrently."
                    raise ConflictError(msg, entity="messages", entity_id=message_id)  # noqa: TRY301

                if remaining is not None:
                    # Under the same owner lock and CAS, with one history advance.
                    updated = transaction_conn.execute(
                        "UPDATE message_metadata SET extra_json = ?, last_modified = CURRENT_TIMESTAMP "
                        "WHERE message_id = ?",
                        (json.dumps(remaining), message_id),
                    )
                    if updated.rowcount != 1:
                        raise CharactersRAGDBError("Failed to retire stale message emotes")

                self._advance_history_version(
                    transaction_conn,
                    conversation_id,
                )
                logger.info(
                    f"Updated message ID {message_id} from version {expected_version} to version {next_version_val}. Fields updated: {fields_to_update_sql if fields_to_update_sql else 'None'}")
                return True
        except sqlite3.IntegrityError as e:
            logger.error(f"SQLite integrity error updating message ID {message_id} (expected v{expected_version}): {e}",
                         exc_info=True)
            raise CharactersRAGDBError(f"Database integrity error updating message: {e}") from e  # noqa: TRY003
        except ConflictError:
            raise
        except InputError:  # Should not be raised from here directly, but for completeness
            raise
        except CharactersRAGDBError as e:
            logger.error(f"Database error updating message ID {message_id} (expected v{expected_version}): {e}",
                         exc_info=True)
            raise

    # ------------------------------------------------------------------
    # Soft delete
    # ------------------------------------------------------------------

    def soft_delete_message(
        self,
        message_id: str,
        expected_version: int,
        *,
        require_leaf: bool = False,
        expected_revision: str | None = None,
        conn: Any | None = None,
    ) -> bool | None:
        """
        Soft-deletes a message using optimistic locking.

        Sets `deleted` to 1, updates `last_modified`, increments `version`, and sets `client_id`.
        Succeeds if `expected_version` matches the current DB version and the record is active.
        If already soft-deleted, returns True (idempotent).

        FTS updates (removal from `messages_fts`) and `sync_log` entries are handled by SQL triggers.

        Args:
            message_id: The UUID of the message to soft-delete.
            expected_version: The client's expected version of the record.
            require_leaf: Refuse deletion while a live message references this parent.
            expected_revision: Require the exact H1 content, metadata and asset state.

        Returns:
            True if the soft-delete was successful or if the message was already soft-deleted.

        Raises:
            ConflictError: If not found (and not already deleted), or if active with a version mismatch.
            CharactersRAGDBError: For other database errors.
        """
        now = self._ctx.utc_now_iso()
        next_version_val = expected_version + 1

        query = "UPDATE messages SET deleted = TRUE, last_modified = ?, version = ?, client_id = ? WHERE id = ? AND version = ? AND deleted = FALSE"
        params = (now, next_version_val, self._ctx.client_id, message_id, expected_version)

        try:
            transaction = nullcontext(conn) if conn is not None else self._ctx.transaction()
            with transaction as transaction_conn:
                conversation_id = self._lock_message_conversation(transaction_conn, message_id)
                try:
                    # OwnerScope.NOT_APPLICABLE: _lock_message_conversation locked the conversation with the owner above
                    current_db_version = self._ctx.current_db_version(
                        transaction_conn,
                        "messages",
                        "id",
                        message_id,
                        owner_client_id=OwnerScope.NOT_APPLICABLE,
                    )
                except ConflictError:
                    check_status_cursor = transaction_conn.execute(
                        "SELECT deleted, version FROM messages WHERE id = ?",
                        (message_id,),
                    )
                    record_status = check_status_cursor.fetchone()
                    if record_status and record_status['deleted']:
                        logger.info(f"Message ID {message_id} already soft-deleted. Success (idempotent).")
                        return True
                    raise  # Re-raise if not found or other conflict

                if current_db_version != expected_version:
                    raise ConflictError(  # noqa: TRY003, TRY301
                        f"Soft delete for Message ID {message_id} failed: version mismatch (db has {current_db_version}, client expected {expected_version}).",
                        entity="messages", entity_id=message_id
                    )

                if expected_revision is not None:
                    owner = transaction_conn.execute(
                        "SELECT client_id FROM conversations WHERE id = ?", (conversation_id,)
                    ).fetchone()
                    current, _ = self._read_history_snapshot(
                        conversation_id,
                        owner_client_id=str(self._row_value(owner, "client_id")),
                        owner_key="native-delete-cas",
                        projection_id=None,
                        conn=transaction_conn,
                    )
                    target = next((node for node in current.nodes if node["id"] == message_id), None)
                    if target is None or target["revision"] != expected_revision:
                        raise ConflictError("message_changed", entity="messages", entity_id=message_id)
                if (
                    require_leaf
                    and transaction_conn.execute(
                        "SELECT id FROM messages WHERE parent_message_id = ? AND deleted = FALSE LIMIT 1",
                        (message_id,),
                    ).fetchone()
                    is not None
                ):
                    raise ConflictError("message_has_descendants", entity="messages", entity_id=message_id)
                cursor = transaction_conn.execute(query, params)

                if cursor.rowcount == 0:
                    check_again_cursor = transaction_conn.execute(
                        "SELECT version, deleted FROM messages WHERE id = ?",
                        (message_id,),
                    )
                    final_state = check_again_cursor.fetchone()
                    msg = f"Soft delete for message ID {message_id} (expected v{expected_version}) affected 0 rows."
                    if not final_state:
                        msg = f"Message ID {message_id} disappeared."
                    elif final_state['deleted']:
                        logger.info(f"Message ID {message_id} was soft-deleted concurrently. Success.")
                        return True
                    elif final_state['version'] != expected_version:
                        msg = f"Message ID {message_id} version changed to {final_state['version']} concurrently."
                    else:
                        msg = f"Soft delete for message ID {message_id} (expected v{expected_version}) affected 0 rows."
                    raise ConflictError(msg, entity="messages", entity_id=message_id)  # noqa: TRY301

                self._advance_history_version(
                    transaction_conn,
                    conversation_id,
                )
                logger.info(
                    f"Soft-deleted message ID {message_id} (was v{expected_version}), new version {next_version_val}.")
                return True
        except ConflictError:
            raise
        except CharactersRAGDBError as e:
            logger.error(f"Database error soft-deleting message ID {message_id} (expected v{expected_version}): {e}",
                         exc_info=True)
            raise

    # ------------------------------------------------------------------
    # Full-text search
    # ------------------------------------------------------------------

    def search_messages_by_content(
        self,
        content_query: str,
        conversation_id: str | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """
        Searches messages by content using FTS.

        Matches against the 'content' field in `messages_fts`.
        Optionally filters by `conversation_id`. Returns non-deleted messages,
        ordered by relevance (rank).

        Args:
            content_query: The search term for content. Supports FTS query syntax.
            conversation_id: Optional conversation UUID to filter results.
            limit: Maximum number of results. Defaults to 10.
            offset: Number of matching rows to skip. Defaults to 0.

        Returns:
            A list of matching message dictionaries. Can be empty.

        Raises:
            CharactersRAGDBError: For database search errors.
        """
        return self._query_message_content(content_query, conversation_id, limit=limit, offset=offset)

    def count_messages_by_content(self, content_query: str, conversation_id: str) -> int:
        """Count all eligible hits even when the requested page is empty."""
        rows = self._query_message_content(content_query, conversation_id, count_only=True)
        return int(rows[0]["total"]) if rows else 0

    def _query_message_content(
        self,
        content_query: str,
        conversation_id: str | None,
        *,
        limit: int = 10,
        offset: int = 0,
        count_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Use identical visibility filters and FTS normalization for counts and pages."""
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            tsquery = FTSQueryTranslator.normalize_query(content_query, 'postgresql')
            if not tsquery:
                logger.debug("Message content query normalized to empty tsquery for input '{}'", content_query)
                return []

            projection = (
                "SELECT COUNT(*) AS total"
                if count_only
                else "SELECT m.*, c.title AS conversation_title, "
                "ts_rank(m.messages_fts_tsv, to_tsquery('english', ?)) AS rank"
            )
            base_query = [
                projection,
                "FROM messages m",
                "JOIN conversations c ON c.id = m.conversation_id",
                "WHERE m.deleted = FALSE",
                "AND c.deleted = FALSE AND c.client_id = ?",
                "AND m.messages_fts_tsv @@ to_tsquery('english', ?)",
            ]
            params_list: list[Any] = [self._ctx.client_id, tsquery]
            if not count_only:
                params_list.insert(0, tsquery)

            if conversation_id:
                base_query.append("AND m.conversation_id = ?")
                params_list.append(conversation_id)

            if not count_only:
                base_query.append("ORDER BY rank DESC, m.last_modified DESC, m.id DESC")
                base_query.append("LIMIT ? OFFSET ?")
                params_list.extend([limit, offset])

            try:
                cursor = self._ctx.execute_query("\n".join(base_query), tuple(params_list))
                return [dict(row) for row in cursor.fetchall()]
            except CharactersRAGDBError as exc:
                logger.error("PostgreSQL FTS search failed for messages term '{}': {}", content_query, exc)
                raise

        safe_literal = content_query.replace('"', '""')
        safe_search_term = f'"{safe_literal}"' if '"' in content_query else safe_literal
        if not safe_search_term.strip():
            return []
        projection = "SELECT COUNT(*) AS total" if count_only else "SELECT m.*, c.title AS conversation_title"
        sqlite_query = projection + """
                     FROM messages_fts, messages m
                     JOIN conversations c ON c.id = m.conversation_id
                     WHERE messages_fts.rowid = m.rowid \
                       AND messages_fts MATCH ? \
                       AND m.deleted = FALSE \
                       AND c.deleted = FALSE \
                     """
        params_list = [safe_search_term]
        if conversation_id:
            sqlite_query += " AND m.conversation_id = ?"
            params_list.append(conversation_id)

        if not count_only:
            sqlite_query += " ORDER BY bm25(messages_fts) ASC, m.last_modified DESC, m.id DESC LIMIT ? OFFSET ?"
            params_list.extend([limit, offset])

        try:
            try:
                # Retain valid FTS syntax; normalize only prose parse failures.
                rows = self._ctx.get_connection().execute(sqlite_query, tuple(params_list)).fetchall()
            except sqlite3.OperationalError as exc:
                if not any(marker in str(exc).lower() for marker in ("fts5: syntax error", "no such column:")):
                    raise
                normalized = FTSQueryTranslator.normalize_query(content_query, "sqlite")
                if normalized == safe_search_term:
                    raise
                params_list[0] = normalized
                rows = self._ctx.get_connection().execute(sqlite_query, tuple(params_list)).fetchall()
            return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            # A malformed expression such as a bare AND has no page of hits after
            # normalization. Only that syntax failure can safely yield a zero count.
            if count_only and isinstance(exc, sqlite3.OperationalError) and "fts5: syntax error" in str(exc).lower():
                return []
            raise CharactersRAGDBError(f"Message search failed: {exc}") from exc  # noqa: TRY003
        except CharactersRAGDBError as e:
            logger.error("Error searching messages for content '{}': {}", safe_search_term, e)
            raise

    # ------------------------------------------------------------------
    # Message metadata
    # ------------------------------------------------------------------

    @staticmethod
    def _metadata_json_value(value: Any) -> Any:
        """Decode stored JSON text while accepting backend-decoded JSON values."""
        return json.loads(value) if isinstance(value, str) else value

    def _add_message_metadata_with_conn(
        self,
        message_id: str,
        tool_calls: Any | None,
        extra: Any | None,
        conn: Any,
        *,
        advance_history: bool = True,
    ) -> bool:
        cursor = conn.execute(
            "SELECT m.conversation_id, mm.message_id AS metadata_message_id, "
            "mm.tool_calls_json, mm.extra_json "
            "FROM messages m LEFT JOIN message_metadata mm ON mm.message_id = m.id "
            "WHERE m.id = ?",
            (message_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return False

        metadata_message_id = self._row_value(row, "metadata_message_id", 1)
        if metadata_message_id is not None:
            stored_tool_calls = self._metadata_json_value(self._row_value(row, "tool_calls_json", 2))
            stored_extra = self._metadata_json_value(self._row_value(row, "extra_json", 3))
            if stored_tool_calls == tool_calls and stored_extra == extra:
                return True

        conn.execute(
            "INSERT INTO message_metadata(message_id, tool_calls_json, extra_json, last_modified) "
            "VALUES (?, ?, ?, CURRENT_TIMESTAMP) "
            "ON CONFLICT(message_id) DO UPDATE SET tool_calls_json=excluded.tool_calls_json, "
            "extra_json=excluded.extra_json, last_modified=CURRENT_TIMESTAMP",
            (
                message_id,
                json.dumps(tool_calls) if tool_calls is not None else None,
                json.dumps(extra) if extra is not None else None,
            ),
        )
        if advance_history:
            if metadata_message_id is not None:
                # Undo must not restore an opaque revision within one timestamp tick.
                conn.execute("UPDATE messages SET version = version + 1 WHERE id = ?", (message_id,))
            conversation_id = str(self._row_value(row, "conversation_id"))
            self._advance_history_version(conn, conversation_id)
        return True

    def add_message_metadata(
        self,
        message_id: str,
        tool_calls: Any | None = None,
        extra: Any | None = None,
        *,
        conn: Any | None = None,
    ) -> bool:
        """Upsert per-message metadata such as tool calls.

        Stores JSON-serialized metadata in an auxiliary table `message_metadata`.
        The table is created on-demand if missing.
        """
        try:
            self._ctx.db.ensure_message_metadata_table()
            transaction = nullcontext(conn) if conn is not None else self._ctx.transaction()
            try:
                with transaction as transaction_conn:
                    if self._lock_message_conversation(transaction_conn, message_id) is None:
                        return False
                    return self._add_message_metadata_with_conn(
                        message_id,
                        tool_calls,
                        extra,
                        transaction_conn,
                    )
            except _CHACHA_NONCRITICAL_EXCEPTIONS as write_exc:
                if conn is not None or not self._heal_message_metadata_table_if_missing(write_exc):
                    raise
                with self._ctx.transaction() as transaction_conn:
                    if self._lock_message_conversation(transaction_conn, message_id) is None:
                        return False
                    return self._add_message_metadata_with_conn(
                        message_id,
                        tool_calls,
                        extra,
                        transaction_conn,
                    )
        except _CHACHA_NONCRITICAL_EXCEPTIONS as e:
            if conn is not None:
                raise
            logger.warning(f"add_message_metadata failed for message {message_id}: {e}")
            return False

    def _heal_message_metadata_table_if_missing(self, exc: Exception) -> bool:
        """Recreate message_metadata once when a read or write finds it dropped post-init.

        The once-per-instance guard in ``_ensure_message_metadata_table`` keeps
        the hot path free of per-call CREATE TABLE statements; this heal
        preserves the documented auto-create-on-access contract when the table
        disappears later in the instance's lifetime.
        """
        message = str(exc).lower()
        if "message_metadata" not in message:
            return False
        if not any(marker in message for marker in ("no such table", "does not exist", "undefined table", "doesn't exist")):
            return False
        self._ctx.db.ensure_message_metadata_table(force=True)
        return True

    def _message_metadata_from_row(self, row: Any) -> dict[str, Any]:
        """Decode the same three metadata columns on both backends."""
        return {
            "tool_calls": self._metadata_json_value(self._row_value(row, "tool_calls_json")),
            "extra": self._metadata_json_value(self._row_value(row, "extra_json", 1)),
            "last_modified": self._row_value(row, "last_modified", 2),
        }

    def get_message_metadata(
        self,
        message_id: str,
        *,
        conn: Any | None = None,
        strict: bool = True,
    ) -> dict[str, Any] | None:
        """Return stored metadata or None for a missing row. Best-effort readers can opt out of errors."""
        query = (
            "SELECT tool_calls_json, extra_json, last_modified "
            "FROM message_metadata WHERE message_id = ?"
        )
        try:
            self._ctx.db.ensure_message_metadata_table()

            def _fetch() -> Any:
                if conn is not None:
                    return conn.execute(query, (message_id,))
                return self._ctx.execute_query(query, (message_id,), read_only=True)

            try:
                cursor = _fetch()
            except _CHACHA_NONCRITICAL_EXCEPTIONS as fetch_exc:
                if conn is not None or not self._heal_message_metadata_table_if_missing(fetch_exc):
                    raise
                cursor = _fetch()
            row = cursor.fetchone()
            return self._message_metadata_from_row(row) if row is not None else None
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            if strict:
                raise CharactersRAGDBError("Message metadata could not be read completely.") from exc
            return None

    def get_message_metadata_map(self, message_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Read an arbitrary-size selection through the connection-owning facade."""
        unique_ids = list(dict.fromkeys(message_ids))
        if not unique_ids:
            return {}
        try:
            self._ctx.db.ensure_message_metadata_table()
            # One bound JSON array avoids a placeholder for every message in a chat export.
            if self._ctx.backend_type == BackendType.POSTGRESQL:
                selection = "SELECT jsonb_array_elements_text(CAST(? AS JSONB))"
            else:
                selection = "SELECT value FROM json_each(?)"
            query = (
                "SELECT tool_calls_json, extra_json, last_modified, message_id "
                f"FROM message_metadata WHERE message_id IN ({selection})"  # nosec B608
            )
            params = (json.dumps(unique_ids),)

            def _fetch() -> Any:
                return self._ctx.execute_query(
                    query,
                    params,
                    read_only=True,
                    log_params=False,
                )

            try:
                cursor = _fetch()
            except _CHACHA_NONCRITICAL_EXCEPTIONS as fetch_exc:
                if not self._heal_message_metadata_table_if_missing(fetch_exc):
                    raise
                cursor = _fetch()
            return {
                str(self._row_value(row, "message_id", 3)): self._message_metadata_from_row(row)
                for row in cursor.fetchall()
            }
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            raise CharactersRAGDBError("Message metadata could not be read completely.") from exc

    def _get_message_metadata_for_merge(
        self,
        message_id: str,
        conn: Any,
    ) -> dict[str, Any] | None:
        """Read metadata under the row lock used by PostgreSQL merge writers."""
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            query = (
                "SELECT tool_calls_json, extra_json, last_modified "
                "FROM message_metadata WHERE message_id = ? FOR UPDATE"
            )
        else:
            query = (
                "SELECT tool_calls_json, extra_json, last_modified "
                "FROM message_metadata WHERE message_id = ?"
            )

        row = conn.execute(query, (message_id,)).fetchone()
        if row is None:
            # The conversation lock serializes first writes on both backends.
            return {}
        return self._message_metadata_from_row(row)

    def set_message_metadata_extra(
        self,
        message_id: str,
        extra: dict[str, Any],
        merge: bool = True,
        *,
        conn: Any | None = None,
        _advance_history: bool = True,
    ) -> bool:
        """Set or merge structured extra metadata for a message.

        Expected shape for `extra`:
          {
            "tool_results": { "<tool_call_id>": <any-json-serializable> },
            ... other namespaced keys ...,
            "version": 1
          }

        If merge=True and existing extra exists, perform a shallow merge; nested maps like
        tool_results are merged key-wise.
        """
        try:
            self._ctx.db.ensure_message_metadata_table()
            transaction = nullcontext(conn) if conn is not None else self._ctx.transaction()
            try:
                with transaction as transaction_conn:
                    if self._lock_message_conversation(transaction_conn, message_id) is None:
                        return False
                    return self._set_message_metadata_extra_with_conn(
                        message_id, extra, merge, transaction_conn, _advance_history
                    )
            except _CHACHA_NONCRITICAL_EXCEPTIONS as write_exc:
                if conn is not None or not self._heal_message_metadata_table_if_missing(write_exc):
                    raise
                with self._ctx.transaction() as transaction_conn:
                    if self._lock_message_conversation(transaction_conn, message_id) is None:
                        return False
                    return self._set_message_metadata_extra_with_conn(
                        message_id, extra, merge, transaction_conn, _advance_history
                    )
        except _CHACHA_NONCRITICAL_EXCEPTIONS as e:
            if conn is not None:
                raise
            logger.warning(f"set_message_metadata_extra failed for {message_id}: {e}")
            return False

    def _set_message_metadata_extra_with_conn(
        self,
        message_id: str,
        extra: dict[str, Any],
        merge: bool,
        transaction_conn: Any,
        _advance_history: bool,
    ) -> bool:
        with nullcontext(transaction_conn):
            current = self._get_message_metadata_for_merge(message_id, transaction_conn)
            if current is None:
                return False
            current_extra = current.get('extra') or {}
            if merge and isinstance(current_extra, dict) and isinstance(extra, dict):
                merged = dict(current_extra)
                # Merge tool_results specially
                tr_existing = merged.get('tool_results') if isinstance(merged.get('tool_results'), dict) else {}
                tr_incoming = extra.get('tool_results') if isinstance(extra.get('tool_results'), dict) else {}
                if tr_existing or tr_incoming:
                    merged['tool_results'] = {**tr_existing, **tr_incoming}
                # Merge top-level keys (favor incoming)
                for k, v in extra.items():
                    if k == 'tool_results':
                        continue
                    merged[k] = v
                new_extra = merged
            else:
                new_extra = extra
            return self._add_message_metadata_with_conn(
                message_id,
                current.get('tool_calls'),
                new_extra,
                transaction_conn,
                advance_history=_advance_history,
            )

    def set_message_rag_context(
        self,
        message_id: str,
        rag_context: dict[str, Any],
        merge: bool = True,
        *,
        conn: Any | None = None,
    ) -> bool:
        """
        Store RAG context (citations, retrieved documents, search settings) with a message.

        This persists RAG search results and citations in message_metadata.extra_json
        under the 'rag_context' key for later retrieval and export.

        Args:
            message_id: The message ID to attach RAG context to
            rag_context: Dict containing:
                - search_query: The original search query
                - search_mode: Search mode used (fts/vector/hybrid)
                - settings_snapshot: Key RAG settings used
                - retrieved_documents: List of retrieved docs with scores/excerpts
                - generated_answer: AI-generated answer (if any)
                - citations: Citation metadata
                - claims_verified: Verification results (if any)
                - timestamp: ISO timestamp
                - feedback_id: Analytics ID
            merge: If True, merge with existing extra data; if False, replace entire extra
            conn: Optional active transaction connection to reuse

        Returns:
            bool: True if successful, False otherwise
        """
        return self.set_message_metadata_extra(
            message_id,
            {"rag_context": rag_context},
            merge=merge,
            conn=conn,
        )

    def get_message_rag_context(self, message_id: str) -> dict[str, Any] | None:
        """
        Retrieve RAG context stored with a message.

        Returns the rag_context dict from message_metadata.extra_json,
        or None if no RAG context is stored.
        """
        try:
            metadata = self.get_message_metadata(message_id)
            if not metadata:
                return None
            extra = metadata.get('extra')
            if not isinstance(extra, dict):
                return None
            return extra.get('rag_context')
        except _CHACHA_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"get_message_rag_context failed for {message_id}: {e}")
            return None

    def get_conversation_citations(self, conversation_id: str) -> list[dict[str, Any]]:
        """Read the active conversation's bibliography in message order in one snapshot."""
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            query = """
                SELECT m.id, m.timestamp,
                       CAST(CAST(mm.extra_json AS JSON) -> 'rag_context' -> 'retrieved_documents' AS TEXT) AS documents
            """
        else:
            query = """
                SELECT m.id, m.timestamp,
                       json_extract(mm.extra_json, '$.rag_context.retrieved_documents') AS documents
            """
        query += """
            FROM messages m
            JOIN conversations c ON c.id = m.conversation_id
            JOIN message_metadata mm ON mm.message_id = m.id
            WHERE m.conversation_id = ? AND m.deleted = FALSE AND c.deleted = FALSE
              AND mm.extra_json IS NOT NULL
        """
        owner_filter, owner_params = self._ctx.owner_filter(self._ctx.owner_user_id, "c", table="conversations")
        query += owner_filter + " ORDER BY m.timestamp, m.last_modified, m.id"
        citations: dict[Any, dict[str, Any]] = {}
        try:
            self._ctx.db.ensure_message_metadata_table()
            cursor = self._ctx.execute_query(
                query, (conversation_id, *owner_params), read_only=True, log_params=False, log_errors=False
            )
            while rows := cursor.fetchmany(256):
                for row in rows:
                    documents = self._metadata_json_value(self._row_value(row, "documents", 2))
                    if not isinstance(documents, list):
                        continue
                    message_id = self._row_value(row, "id")
                    for doc in documents:
                        if not isinstance(doc, dict):
                            continue
                        # Unidentified documents are independent, even alongside a real "anon_0" ID.
                        key = doc.get("id") or doc.get("chunk_id") or object()
                        if key not in citations:
                            citations[key] = {
                                **doc,
                                "message_ids": [message_id],
                                "first_cited_at": self._row_value(row, "timestamp", 1),
                            }
                        elif citations[key]["message_ids"][-1] != message_id:
                            # Every message contributes exactly one row, so repeats are contiguous.
                            citations[key]["message_ids"].append(message_id)
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            raise CharactersRAGDBError("Conversation citations could not be read completely.") from exc
        return list(citations.values())

    def get_messages_with_rag_context(
        self,
        conversation_id: str,
        limit: int = 100,
        offset: int = 0,
        include_rag_context: bool = True
    ) -> list[dict[str, Any]]:
        """
        Retrieve messages for a conversation with optional RAG context attached.

        This is optimized for the Knowledge QA page to load conversation history
        with full citation data.

        Args:
            conversation_id: The conversation to fetch messages from
            limit: Maximum number of messages to return
            offset: Number of messages to skip
            include_rag_context: If True, attach rag_context to each message

        Returns:
            List of message dicts, each optionally including 'rag_context' key
        """
        try:
            messages = self.get_messages_for_conversation(
                conversation_id,
                limit=limit,
                offset=offset
            )

            if not include_rag_context:
                return messages

            # Attach RAG context via one batched metadata query (was one
            # round-trip per message).
            message_ids = [msg.get('id') for msg in messages if msg.get('id')]
            if message_ids:
                metadata_map = self.get_message_metadata_map(message_ids)
                for msg in messages:
                    msg_id = msg.get('id')
                    if not msg_id:
                        continue
                    metadata = metadata_map.get(msg_id)
                    if not metadata:
                        continue
                    extra = metadata.get('extra')
                    if not isinstance(extra, dict):
                        continue
                    rag_context = extra.get('rag_context')
                    if rag_context:
                        msg['rag_context'] = rag_context

            return messages  # noqa: TRY300
        except _CHACHA_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"get_messages_with_rag_context failed for conversation {conversation_id}: {e}")
            return []

    # ------------------------------------------------------------------
    # Count / query helpers
    # ------------------------------------------------------------------

    def count_messages_for_conversation(self, conversation_id: str, include_deleted: bool = False) -> int:
        """
        Count messages for a conversation, ensuring the parent conversation is active.

        Args:
            conversation_id: Conversation UUID
            include_deleted: If True, include soft-deleted messages

        Returns:
            Integer count of messages.

        Raises:
            CharactersRAGDBError on database failure.
        """
        base_query = (
            "SELECT COUNT(1) FROM messages m "
            "JOIN conversations c ON m.conversation_id = c.id "
            "WHERE m.conversation_id = ? AND c.deleted = FALSE"
        )
        params = [conversation_id]
        if not include_deleted:
            base_query += " AND m.deleted = FALSE"
        try:
            cursor = self._ctx.execute_query(base_query, tuple(params))
            row = cursor.fetchone()
            # row may be tuple or dict depending on connection row factory
            if row is None:
                return 0
            try:
                return int(row[0])
            except _CHACHA_NONCRITICAL_EXCEPTIONS:
                return int(row.get("COUNT(1)") or row.get("count") or 0)
        except CharactersRAGDBError as e:
            logger.error(f"Database error counting messages for conversation {conversation_id}: {e}")
            raise

    def count_messages_for_conversations(
        self,
        conversation_ids: list[str],
        include_deleted: bool = False,
    ) -> dict[str, int]:
        """
        Count messages for multiple conversations in a single query.

        Args:
            conversation_ids: List of conversation UUIDs.
            include_deleted: If True, include soft-deleted messages.

        Returns:
            Mapping of conversation_id -> message count.
        """
        if not conversation_ids:
            return {}
        placeholders = ",".join(["?"] * len(conversation_ids))
        base_query = (
            f"SELECT m.conversation_id, COUNT(1) as cnt "  # nosec B608
            f"FROM messages m "
            f"JOIN conversations c ON m.conversation_id = c.id "
            f"WHERE m.conversation_id IN ({placeholders}) AND c.deleted = FALSE"
        )
        if not include_deleted:
            base_query += " AND m.deleted = FALSE"
        base_query += " GROUP BY m.conversation_id"
        try:
            cursor = self._ctx.execute_query(base_query, tuple(conversation_ids))
            rows = cursor.fetchall()
            result: dict[str, int] = dict.fromkeys(conversation_ids, 0)
            for row in rows:
                if isinstance(row, dict):
                    conv_id = row.get("conversation_id")
                    cnt = row.get("cnt") or row.get("COUNT(1)") or 0
                else:
                    conv_id = row[0]
                    cnt = row[1]
                if conv_id is not None:
                    result[str(conv_id)] = int(cnt or 0)
            return result  # noqa: TRY300
        except CharactersRAGDBError as e:
            logger.error("Database error counting messages for conversations: {}", e)
            raise

    def get_recent_tagging_messages(self, conversation_id: str, limit: int) -> list[dict[str, str]]:
        """Read the newest live message IDs and text in deterministic newest-first order."""
        rows = self._ctx.execute_query(
            "SELECT m.id, m.content FROM messages m JOIN conversations c ON c.id = m.conversation_id "
            "WHERE m.conversation_id = ? AND m.deleted = FALSE AND c.deleted = FALSE "
            "ORDER BY m.timestamp DESC, m.last_modified DESC, m.id DESC LIMIT ?",
            (conversation_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_latest_message_for_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        """Fetch the most recent non-deleted message for a conversation."""
        query = (
            "SELECT m.id, m.timestamp, m.content, m.sender "
            "FROM messages m JOIN conversations c ON m.conversation_id = c.id "
            "WHERE m.conversation_id = ? AND m.deleted = FALSE AND c.deleted = FALSE "
            "ORDER BY m.timestamp DESC, m.last_modified DESC, m.id DESC LIMIT 1"
        )
        try:
            cursor = self._ctx.execute_query(query, (conversation_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return dict(row) if isinstance(row, dict) else {
                "id": row[0],
                "timestamp": row[1],
                "content": row[2],
                "sender": row[3],
            }
        except CharactersRAGDBError as exc:
            logger.error("Database error fetching latest message for conversation {}: {}", conversation_id, exc)
            raise

    def count_messages_since(
        self,
        conversation_id: str,
        since_message_id: str | None,
    ) -> int:
        """Count messages after the given message_id within a conversation."""
        if not since_message_id:
            return self.count_messages_for_conversation(conversation_id)

        try:
            since_message = self.get_message_by_id(since_message_id)
        except CharactersRAGDBError:
            return self.count_messages_for_conversation(conversation_id)

        if not since_message:
            return self.count_messages_for_conversation(conversation_id)

        since_timestamp = since_message.get("timestamp")
        if not since_timestamp:
            return self.count_messages_for_conversation(conversation_id)

        query = (
            "SELECT COUNT(1) FROM messages m "
            "JOIN conversations c ON m.conversation_id = c.id "
            "WHERE m.conversation_id = ? AND m.deleted = FALSE AND c.deleted = FALSE "
            "AND m.timestamp > ?"
        )
        try:
            cursor = self._ctx.execute_query(query, (conversation_id, since_timestamp))
            row = cursor.fetchone()
            if row is None:
                return 0
            try:
                return int(row[0])
            except _CHACHA_NONCRITICAL_EXCEPTIONS:
                return int(row.get("COUNT(1)") or row.get("count") or 0)
        except CharactersRAGDBError as exc:
            logger.error("Database error counting messages after {}: {}", since_message_id, exc)
            raise
