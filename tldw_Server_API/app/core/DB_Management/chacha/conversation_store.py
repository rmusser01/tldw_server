"""Persist conversation identity, local startup history, lifecycle and settings."""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from tldw_Server_API.app.core.Chat.assistant_startup import AssistantStartup, encode_assistant_startup
from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.backends.base import (
    UniqueConstraintError,
)
from tldw_Server_API.app.core.DB_Management.backends.fts_translator import (
    note_search_phrases,
    postgres_note_search_tsquery,
    postgres_search_tsquery,
    sqlite_fts_rejected,
    sqlite_match_expression,
    sqlite_note_search_match,
    uses_search_operators,
)
from tldw_Server_API.app.core.DB_Management.chacha.conversation_search_snippets import (
    build_match_snippet,
    extract_search_terms,
)
from tldw_Server_API.app.core.DB_Management.chacha.schema_sql import (
    RETIRED_SYNC_PLACEHOLDER_ASSISTANT_ID,
    RETIRED_SYNC_PLACEHOLDER_ASSISTANT_KIND,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    _CHACHA_NONCRITICAL_EXCEPTIONS,
    BackendType,
    CharactersRAGDBError,
    ConflictError,
    InputError,
    logger,
)
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError
from tldw_Server_API.app.core.exceptions import ConversationSettingsTargetMissing

_UNSET_TOPIC_LABEL: Any = object()

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext

_CONVERSATION_SEARCH_FIELDS: tuple[str, ...] = ("title", "content")
_ALLOWED_CONVERSATION_STATES: tuple[str, ...] = ("in-progress", "resolved", "backlog", "non-viable")
_ALLOWED_CONVERSATION_CHARACTER_SCOPES: tuple[str, ...] = ("all", "character", "non_character")
_ALLOWED_CONVERSATION_SEARCH_ORDER: tuple[str, ...] = ("bm25", "recency", "hybrid", "topic")
_DEFAULT_CONVERSATION_STATE = "in-progress"
_ALLOWED_CONVERSATION_ASSISTANT_KINDS: tuple[str, ...] = ("character", "persona")
_ALLOWED_PERSONA_MEMORY_MODES: tuple[str, ...] = ("read_only", "read_write")
_ALLOWED_SCOPE_TYPES: tuple[str, ...] = ("global", "workspace")
_CONVERSATION_PROJECTION_COLUMNS: frozenset[str] = frozenset(
    {
        "id",
        "root_id",
        "forked_from_message_id",
        "parent_conversation_id",
        "character_id",
        "title",
        "rating",
        "created_at",
        "last_modified",
        "deleted",
        "client_id",
        "version",
        "state",
        "topic_label",
        "cluster_id",
        "source",
        "external_ref",
        "topic_label_source",
        "topic_last_tagged_at",
        "topic_last_tagged_message_id",
        "assistant_kind",
        "assistant_id",
        "persona_memory_mode",
        "scope_type",
        "workspace_id",
        "history_version",
        "assistant_startup_json",
        "required_projection_version",
        "native_creation_operation_kind",
        "native_creation_operation_id",
        "native_bundle_json",
        "create_request_fingerprint",
        "source_incarnation_id",
    }
)

_LIVE_DOCUMENT_CHAT_JOIN = """
    FROM document_chat_links AS link
    JOIN conversations AS c ON c.id = link.conversation_id
      AND c.source_incarnation_id = link.source_incarnation_id AND c.client_id = link.owner_id
    WHERE link.owner_id = ? AND link.media_uuid = ? AND NOT c.deleted AND c.scope_type = 'global'
"""


def _sync_cannot_carry_conversation(row: dict[str, Any]) -> bool:
    """Return whether Sync can never carry this chat row.

    A chat with native history state (a bundle, a pending projection or a
    native creation) is the server's own, and a workspace chat is kept out of
    Sync by the chat routes. A device's tombstone deletes neither.
    """

    if str(row.get("scope_type") or "global").strip().lower() == "workspace":
        return True
    return any(
        row.get(field) is not None
        for field in (
            "required_projection_version",
            "native_bundle_json",
            "native_creation_operation_kind",
            "native_creation_operation_id",
        )
    )

class _ReceiptAdmissionChanged(ConflictError):
    """A stale preflight may retry only after its independently owned rollback."""


_SHA256_HEX_CHARS = frozenset("0123456789abcdef")


def _is_sha256_hex(value: Any) -> bool:
    """Return True for a 64-character lowercase hexadecimal string."""
    return isinstance(value, str) and len(value) == 64 and set(value) <= _SHA256_HEX_CHARS


def _is_scope_revision_id(value: object) -> bool:
    return type(value) is str and bool(value.strip()) and "\0" not in value


@dataclass(frozen=True, slots=True)
class ConversationScopeRevision:
    """Internal evidence of an owned chat's scope, not Workspace access or a grant."""

    owner_id: str
    conversation_id: str
    scope_type: Literal["global", "workspace"]
    workspace_id: str | None
    source_incarnation_id: str
    scope_epoch: int

    def _is_well_formed(self) -> bool:
        if (
            not _is_scope_revision_id(self.owner_id)
            or not _is_scope_revision_id(self.conversation_id)
            or type(self.scope_type) is not str
            or not (
                (self.scope_type == "global" and self.workspace_id is None)
                or (self.scope_type == "workspace" and _is_scope_revision_id(self.workspace_id))
            )
            or type(self.scope_epoch) is not int
            or self.scope_epoch < 0
        ):
            return False
        incarnation = self.source_incarnation_id
        if type(incarnation) is not str or len(incarnation) not in (32, 36):
            return False
        try:
            canonical = UUID(incarnation)
        except ValueError:
            return False
        return incarnation in (canonical.hex, str(canonical))


@dataclass(frozen=True, slots=True)
class WorkspacePreviewConversation:
    """Owned scope and saved assistant identity observed in one committed read."""

    scope: ConversationScopeRevision
    assistant_kind: str | None
    assistant_id: str | None


class ConversationStore:
    """Focused persistence seam for conversation lifecycle and settings behavior."""

    def __init__(self, ctx: ChaChaContext) -> None:
        self._ctx = ctx

    @staticmethod
    def _result_row_to_dict(row: Any, result: Any | None = None) -> dict[str, Any] | None:
        """Convert mapping and tuple-style backend result rows into dictionaries."""
        if row is None:
            return None
        if isinstance(row, dict):
            return dict(row)
        row_mapping = getattr(row, "_mapping", None)
        if row_mapping is not None:
            return dict(row_mapping)
        try:
            return dict(row)
        except (TypeError, ValueError):
            pass

        keys_attr = getattr(result, "keys", None)
        keys = list(keys_attr() if callable(keys_attr) else (keys_attr or []))
        if not keys:
            description = getattr(result, "description", None)
            if description:
                keys = [column[0] for column in description]
        if not keys:
            raise CharactersRAGDBError("Database result row did not expose column names.")
        return dict(zip(keys, row, strict=False))

    def _ensure_conversation_settings_table(self, *, connection: Any | None = None) -> None:
        """Ensure the conversation_settings table exists for the active backend."""
        if self._ctx.backend_type == BackendType.SQLITE:
            self._ctx.execute_query(
                """
                CREATE TABLE IF NOT EXISTS conversation_settings(
                  conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
                  settings_json TEXT NOT NULL,
                  settings_version INTEGER NOT NULL DEFAULT 1 CHECK(settings_version >= 1),
                  last_modified DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """,
                script=False,
                commit=True,
            )
            return

        if self._ctx.backend_type == BackendType.POSTGRESQL:
            if self._ctx.backend.table_exists("conversation_settings", connection=connection):
                return
            self._ctx.backend.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_settings(
                  conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
                  settings_json TEXT NOT NULL,
                  settings_version INTEGER NOT NULL DEFAULT 1 CHECK(settings_version >= 1),
                  last_modified TIMESTAMP NOT NULL DEFAULT NOW()
                )
                """,
                connection=connection,
            )
            return

        raise NotImplementedError(
            "conversation_settings table creation not supported for backend "
            f"{self._ctx.backend_type.value}"
        )

    def upsert_conversation_settings(
        self,
        conversation_id: str,
        settings: dict[str, Any],
        *,
        conn: Any | None = None,
        expected_settings_version: int | None = None,
    ) -> bool:
        """Upsert settings and advance both settings and conversation versions atomically.

        Supplying ``expected_settings_version`` makes an existing-row replacement
        conditional so callers that merged a prior read cannot overwrite a newer
        settings document. Version ``0`` means the caller observed no settings row.
        """
        try:
            payload = json.dumps(settings)
            with self._ctx.savepoint_transaction(conn=conn) as transaction_conn:
                if self._ctx.backend_type == BackendType.POSTGRESQL:
                    locked = transaction_conn.execute(
                        """
                        SELECT id FROM conversations
                         WHERE id = ? AND deleted = FALSE
                         FOR UPDATE
                        """,
                        (conversation_id,),
                    ).fetchone()
                    if locked is None:
                        return False
                if self._ctx.code_schema_version < 65:
                    if expected_settings_version is not None:
                        raise ConflictError(
                            "Conversation settings versioning is unavailable before schema v65.",
                            entity="conversation_settings",
                            entity_id=conversation_id,
                        )
                    transaction_conn.execute(
                        """
                        INSERT INTO conversation_settings(
                            conversation_id, settings_json, last_modified
                        )
                        VALUES (?, ?, CURRENT_TIMESTAMP)
                        ON CONFLICT(conversation_id) DO UPDATE SET
                            settings_json = excluded.settings_json,
                            last_modified = CURRENT_TIMESTAMP
                        """,
                        (conversation_id, payload),
                    )
                elif expected_settings_version is None:
                    transaction_conn.execute(
                        """
                        INSERT INTO conversation_settings(
                            conversation_id, settings_json, settings_version, last_modified
                        )
                        VALUES (?, ?, 1, CURRENT_TIMESTAMP)
                        ON CONFLICT(conversation_id) DO UPDATE SET
                            settings_json = excluded.settings_json,
                            settings_version = conversation_settings.settings_version + 1,
                            last_modified = CURRENT_TIMESTAMP
                        """,
                        (conversation_id, payload),
                    )
                elif expected_settings_version == 0:
                    result = transaction_conn.execute(
                        """
                        INSERT INTO conversation_settings(
                            conversation_id, settings_json, settings_version, last_modified
                        )
                        VALUES (?, ?, 1, CURRENT_TIMESTAMP)
                        ON CONFLICT(conversation_id) DO NOTHING
                        """,
                        (conversation_id, payload),
                    )
                    if result.rowcount != 1:
                        raise ConflictError(
                            "Conversation settings were created after they were read.",
                            entity="conversation_settings",
                            entity_id=conversation_id,
                        )
                else:
                    result = transaction_conn.execute(
                        """
                        UPDATE conversation_settings
                           SET settings_json = ?,
                               settings_version = settings_version + 1,
                               last_modified = CURRENT_TIMESTAMP
                         WHERE conversation_id = ? AND settings_version = ?
                        """,
                        (
                            payload,
                            conversation_id,
                            expected_settings_version,
                        ),
                    )
                    if result.rowcount != 1:
                        raise ConflictError(
                            "Conversation settings changed after they were read.",
                            entity="conversation_settings",
                            entity_id=conversation_id,
                        )
                conversation_result = transaction_conn.execute(
                    """
                    UPDATE conversations
                       SET version = version + 1, last_modified = CURRENT_TIMESTAMP
                     WHERE id = ? AND deleted = FALSE
                    """,
                    (conversation_id,),
                )
                if conversation_result.rowcount != 1:
                    raise ConversationSettingsTargetMissing(conversation_id)
            return True
        except ConflictError:
            raise
        except ConversationSettingsTargetMissing:
            return False
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning(f"upsert_conversation_settings failed for {conversation_id}: {exc}")
            return False

    def get_conversation_settings(self, conversation_id: str) -> dict[str, Any] | None:
        """Fetch settings, returning None only for a missing row; raise on read failure."""
        try:
            cursor = self._ctx.execute_query(
                "SELECT settings_json, settings_version, last_modified "
                "FROM conversation_settings WHERE conversation_id = ?",
                (conversation_id,),
                read_only=True,
            )
            row = self._result_row_to_dict(cursor.fetchone(), cursor)
            if row is None:
                return None
            stored = row["settings_json"]
            settings = json.loads(stored) if isinstance(stored, str) else stored
            if not isinstance(settings, dict):
                raise CharactersRAGDBError("Stored conversation settings must be an object")
            return {
                "settings": settings,
                "settings_version": row["settings_version"],
                "last_modified": row["last_modified"],
            }
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning(f"get_conversation_settings failed for {conversation_id}: {exc}")
            raise CharactersRAGDBError("Failed to read conversation settings") from exc

    def get_conversation_settings_for_ids(self, conversation_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Fetch wrapped settings for many conversations in batched queries.

        Mirrors ``get_conversation_settings`` row shape; conversations without
        a settings row are absent from the result. An empty id list returns
        ``{}`` without touching the database.
        """
        settings_by_conversation_id: dict[str, dict[str, Any]] = {}
        unique_ids = list(dict.fromkeys(conversation_ids))
        if not unique_ids:
            return settings_by_conversation_id
        try:
            for chunk_start in range(0, len(unique_ids), 500):
                chunk = unique_ids[chunk_start:chunk_start + 500]
                placeholders = ",".join("?" * len(chunk))
                cursor = self._ctx.execute_query(
                    "SELECT conversation_id, settings_json, settings_version, last_modified "
                    f"FROM conversation_settings WHERE conversation_id IN ({placeholders})",  # nosec B608 - placeholders only; values bound
                    tuple(chunk),
                    read_only=True,
                )
                rows = cursor.fetchall()
                for row in rows:
                    record = row if isinstance(row, dict) else {
                        "conversation_id": row[0],
                        "settings_json": row[1],
                        "settings_version": row[2],
                        "last_modified": row[3],
                    }
                    settings_json = record.get("settings_json")
                    if isinstance(settings_json, str):
                        parsed_settings = json.loads(settings_json) if settings_json else {}
                    elif isinstance(settings_json, dict):
                        parsed_settings = settings_json
                    else:
                        parsed_settings = {}
                    settings_by_conversation_id[str(record.get("conversation_id"))] = {
                        "settings": parsed_settings,
                        "settings_version": record.get("settings_version"),
                        "last_modified": record.get("last_modified"),
                    }
            return settings_by_conversation_id
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning(f"get_conversation_settings_for_ids failed: {exc}")
            return settings_by_conversation_id

    def _normalize_conversation_state(self, state: str | None) -> str:
        if state is None:
            return _DEFAULT_CONVERSATION_STATE
        if not isinstance(state, str):
            raise InputError(f"Conversation state must be a string. Got: {state!r}")  # noqa: TRY003
        normalized = state.strip().lower()
        if not normalized:
            raise InputError("Conversation state cannot be empty.")  # noqa: TRY003
        if normalized not in _ALLOWED_CONVERSATION_STATES:
            raise InputError(
                f"Invalid conversation state '{state}'. Allowed: {', '.join(_ALLOWED_CONVERSATION_STATES)}"
            )  # noqa: TRY003
        return normalized

    def _normalize_conversation_character_scope(self, character_scope: str | None) -> str:
        if character_scope is None:
            return "all"
        if not isinstance(character_scope, str):
            raise InputError(
                f"Conversation character scope must be a string. Got: {character_scope!r}"
            )  # noqa: TRY003
        normalized = character_scope.strip().lower()
        if not normalized:
            raise InputError("Conversation character scope cannot be empty.")  # noqa: TRY003
        if normalized not in _ALLOWED_CONVERSATION_CHARACTER_SCOPES:
            raise InputError(
                "Invalid conversation character scope "
                f"'{character_scope}'. Allowed: {', '.join(_ALLOWED_CONVERSATION_CHARACTER_SCOPES)}"
            )  # noqa: TRY003
        return normalized

    def _conversation_character_scope_clause(
        self,
        character_scope: str | None,
        *,
        column: str = "character_id",
    ) -> str | None:
        normalized = self._normalize_conversation_character_scope(character_scope)
        if normalized == "all":
            return None
        # This helper returns only hardcoded SQL fragments that are interpolated
        # into higher-level query builders. Keep it limited to fixed predicates.
        if normalized == "character":
            return f"{column} IS NOT NULL"
        return f"{column} IS NULL"

    def _conversation_deleted_scope_clause(
        self,
        *,
        include_deleted: bool = False,
        deleted_only: bool = False,
        column: str = "deleted",
        true_literal: str = "1",
        false_literal: str = "0",
    ) -> str | None:
        if deleted_only:
            return f"{column} = {true_literal}"
        if include_deleted:
            return None
        return f"{column} = {false_literal}"

    def _normalize_scope(
        self,
        scope_type: str | None,
        workspace_id: str | None,
    ) -> tuple[str, str | None]:
        if scope_type is None:
            scope_type = "global"
        scope_type = scope_type.strip().lower()
        if scope_type not in _ALLOWED_SCOPE_TYPES:
            raise InputError(
                f"Invalid scope_type '{scope_type}'. Allowed: {', '.join(_ALLOWED_SCOPE_TYPES)}"
            )  # noqa: TRY003
        if scope_type == "workspace":
            if not workspace_id:
                raise InputError("workspace_id is required when scope_type is 'workspace'.")  # noqa: TRY003
        else:
            workspace_id = None
        return scope_type, workspace_id

    def _normalize_conversation_assistant_identity(
        self,
        *,
        character_id: Any,
        assistant_kind: Any,
        assistant_id: Any,
        persona_memory_mode: Any,
    ) -> tuple[str | None, str | None, int | None, str | None]:
        """Canonicalize the effective assistant binding, retaining Character precedence."""
        normalized_kind = self._ctx.normalize_nullable_text(assistant_kind)
        normalized_assistant_id = self._ctx.normalize_nullable_text(assistant_id)
        normalized_memory_mode = self._ctx.normalize_nullable_text(persona_memory_mode)

        if normalized_kind is None:
            normalized_kind = "character" if character_id is not None else None
        if normalized_kind is None:
            if character_id is None and normalized_assistant_id is None and normalized_memory_mode is None:
                return None, None, None, None
            raise InputError(
                "Conversation requires either 'character_id' or assistant identity fields."
            )  # noqa: TRY003

        normalized_kind = normalized_kind.strip().lower()
        if normalized_kind not in _ALLOWED_CONVERSATION_ASSISTANT_KINDS:
            raise InputError(
                f"Invalid assistant_kind '{normalized_kind}'. Allowed: {', '.join(_ALLOWED_CONVERSATION_ASSISTANT_KINDS)}"
            )  # noqa: TRY003

        if normalized_kind == "character":
            if character_id is None:
                if normalized_assistant_id is None:
                    raise InputError(
                        "Character conversations require 'character_id' or a numeric 'assistant_id'."
                    )  # noqa: TRY003
                try:
                    normalized_character_id = int(normalized_assistant_id)
                except (TypeError, ValueError) as exc:
                    raise InputError(
                        f"Character assistant_id must be numeric. Got: {normalized_assistant_id}"
                    ) from exc  # noqa: TRY003
            else:
                try:
                    normalized_character_id = int(character_id)
                except (TypeError, ValueError) as exc:
                    raise InputError(f"character_id must be numeric. Got: {character_id}") from exc  # noqa: TRY003

            if normalized_memory_mode is not None:
                raise InputError("persona_memory_mode is only valid for persona-backed conversations.")  # noqa: TRY003
            return "character", str(normalized_character_id), normalized_character_id, None

        if normalized_assistant_id is None:
            raise InputError("Persona conversations require a non-empty 'assistant_id'.")  # noqa: TRY003

        if normalized_memory_mode is not None:
            normalized_memory_mode = normalized_memory_mode.strip().lower()
            if normalized_memory_mode not in _ALLOWED_PERSONA_MEMORY_MODES:
                raise InputError(
                    f"Invalid persona_memory_mode '{normalized_memory_mode}'. Allowed: {', '.join(_ALLOWED_PERSONA_MEMORY_MODES)}"
                )  # noqa: TRY003

        return "persona", normalized_assistant_id, None, normalized_memory_mode

    def _assistant_identity_matches(
        self,
        current: Any,
        binding: tuple[str | None, str | None, int | None, str | None],
    ) -> bool:
        """Compare normalized bindings, treating invalid prior identity as non-equivalent."""
        try:
            previous = self._normalize_conversation_assistant_identity(
                character_id=current["character_id"],
                assistant_kind=current["assistant_kind"],
                assistant_id=current["assistant_id"],
                persona_memory_mode=current["persona_memory_mode"],
            )
        except InputError:
            return False
        return previous == binding

    def is_retired_sync_placeholder_assistant(
        self,
        *,
        assistant_kind: Any,
        assistant_id: Any,
        character_id: Any,
    ) -> bool:
        """Return whether an identity is the placeholder older Sync projections invented.

        The stored rows were cleared by a migration, but the identity also
        reached the Sync log: an upsert built from a stored placeholder row
        carried it, and a device may echo it. It means "no assistant" unless
        this owner has, or had, a persona profile with exactly that id, in
        which case the chat names their own persona. This is the same rule the
        migration applies, so a cleared chat cannot get the placeholder back.

        Args:
            assistant_kind: The identity's kind, as sent or stored.
            assistant_id: The identity's id, as sent or stored.
            character_id: The identity's character, which the placeholder never has.

        Returns:
            True only for the exact placeholder with no persona profile behind it.
        """
        kind = self._ctx.normalize_nullable_text(assistant_kind)
        identity = self._ctx.normalize_nullable_text(assistant_id)
        if (
            character_id is not None
            or kind is None
            or kind.lower() != RETIRED_SYNC_PLACEHOLDER_ASSISTANT_KIND
            or identity != RETIRED_SYNC_PLACEHOLDER_ASSISTANT_ID
        ):
            return False
        profile = self._ctx.db.get_persona_profile(
            RETIRED_SYNC_PLACEHOLDER_ASSISTANT_ID,
            user_id=self._ctx.owner_user_id,
            include_deleted=True,
        )
        return profile is None

    def add_conversation(
        self,
        conv_data: dict[str, Any],
        *,
        conn: Any | None = None,
        assistant_startup: AssistantStartup | None = None,
        create_request_fingerprint: str | None = None,
    ) -> str | None:
        """Insert identity and optional trusted local provenance in the same transaction.

        Args:
            conv_data: Conversation fields. A ``create_request_fingerprint`` key in
                it is ignored, so copied or imported rows never carry one.
            conn: Caller-owned connection whose transaction covers the insert.
            assistant_startup: Trusted local startup provenance.
            create_request_fingerprint: SHA-256 hex digest of a client-id create
                request (D7 P3), stored by the same INSERT.

        Raises:
            ConflictError: The conversation id already exists, on either backend.
        """
        if {"assistant_startup", "assistant_startup_json"}.intersection(conv_data):
            raise InputError("Conversation startup fields are reserved for internal creation.")
        if create_request_fingerprint is not None and not _is_sha256_hex(create_request_fingerprint):
            raise InputError("create_request_fingerprint must be a lowercase SHA-256 hex digest.")
        startup_json = encode_assistant_startup(assistant_startup) if assistant_startup is not None else None
        conv_id = conv_data.get("id") or self._ctx.new_uuid()
        root_id = conv_data.get("root_id") or conv_id

        client_id = conv_data.get("client_id") or self._ctx.client_id
        if not client_id:
            raise InputError(
                "Client ID is required for conversation (either in conv_data or DB instance)."
            )  # noqa: TRY003

        state = self._normalize_conversation_state(conv_data.get("state"))
        topic_label = self._ctx.normalize_nullable_text(conv_data.get("topic_label"))
        cluster_id = self._ctx.normalize_nullable_text(conv_data.get("cluster_id"))
        source = self._ctx.normalize_nullable_text(conv_data.get("source"))
        external_ref = self._ctx.normalize_nullable_text(conv_data.get("external_ref"))
        assistant_kind, assistant_id, character_id, persona_memory_mode = (
            self._normalize_conversation_assistant_identity(
                character_id=conv_data.get("character_id"),
                assistant_kind=conv_data.get("assistant_kind"),
                assistant_id=conv_data.get("assistant_id"),
                persona_memory_mode=conv_data.get("persona_memory_mode"),
            )
        )
        scope_type, workspace_id = self._normalize_scope(
            conv_data.get("scope_type"),
            conv_data.get("workspace_id"),
        )

        now = self._ctx.utc_now_iso()
        # Only client-id creates name the fingerprint column, so ordinary inserts are unchanged.
        fingerprint_column = ", create_request_fingerprint" if create_request_fingerprint is not None else ""
        fingerprint_placeholder = ", ?" if create_request_fingerprint is not None else ""
        query = f"""
                INSERT INTO conversations (id, root_id, forked_from_message_id, parent_conversation_id, \
                                           character_id, assistant_kind, assistant_id, persona_memory_mode, \
                                           title, state, topic_label, cluster_id, source, external_ref, rating, \
                                           created_at, last_modified, client_id, version, deleted, \
                                           scope_type, workspace_id, assistant_startup_json{fingerprint_column}) \
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?{fingerprint_placeholder}) \
                """  # nosec B608 - fixed column names, values are bound parameters
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            params = (
                conv_id,
                root_id,
                conv_data.get("forked_from_message_id"),
                conv_data.get("parent_conversation_id"),
                character_id,
                assistant_kind,
                assistant_id,
                persona_memory_mode,
                conv_data.get("title"),
                state,
                topic_label,
                cluster_id,
                source,
                external_ref,
                conv_data.get("rating"),
                now,
                now,
                client_id,
                1,
                False,
                scope_type,
                workspace_id,
                startup_json,
            )
        else:
            params = (
                conv_id,
                root_id,
                conv_data.get("forked_from_message_id"),
                conv_data.get("parent_conversation_id"),
                character_id,
                assistant_kind,
                assistant_id,
                persona_memory_mode,
                conv_data.get("title"),
                state,
                topic_label,
                cluster_id,
                source,
                external_ref,
                conv_data.get("rating"),
                now,
                now,
                client_id,
                1,
                0,
                scope_type,
                workspace_id,
                startup_json,
            )
        if create_request_fingerprint is not None:
            params = (*params, create_request_fingerprint)
        try:
            transaction = nullcontext(conn) if conn is not None else self._ctx.transaction()
            with transaction as transaction_conn:
                transaction_conn.execute(query, params)
            logger.info(f"Added conversation ID: {conv_id}.")
            return conv_id
        except sqlite3.IntegrityError as exc:
            if "UNIQUE constraint failed: conversations.id" in str(exc):
                raise ConflictError(
                    f"Conversation with ID '{conv_id}' already exists.",
                    entity="conversations",
                    entity_id=conv_id,
                ) from exc  # noqa: TRY003
            raise CharactersRAGDBError(f"Database integrity error adding conversation: {exc}") from exc  # noqa: TRY003
        except UniqueConstraintError as exc:
            # PostgreSQL reports the primary key without detail; it is the only unique key on this table.
            raise ConflictError(
                f"Conversation with ID '{conv_id}' already exists.",
                entity="conversations",
                entity_id=conv_id,
            ) from exc  # noqa: TRY003
        except CharactersRAGDBError:
            raise
        return None

    def lock_owned_global_conversation(self, conversation_id: str, owner_id: str, *, conn: Any) -> bool:
        """Keep an owned global chat visible for the caller's transaction."""
        query = "SELECT client_id, scope_type FROM conversations WHERE id = ? AND NOT deleted"
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        try:
            row = conn.execute(query, (conversation_id,)).fetchone()
        except (sqlite3.Error, BackendDatabaseError) as exc:
            logger.error(f"Database error locking conversation ID {conversation_id}: {exc}")
            raise CharactersRAGDBError("Failed to lock conversation") from exc
        return (
            row is not None
            and str(row["client_id"]).strip() == owner_id
            and (row["scope_type"] or "global") == "global"
        )

    def get_conversation_by_id(
        self,
        conversation_id: str,
        include_deleted: bool = False,
    ) -> dict[str, Any] | None:
        query = "SELECT * FROM conversations WHERE id = ?" if include_deleted else (
            "SELECT * FROM conversations WHERE id = ? AND deleted = 0"
        )
        try:
            cursor = self._ctx.execute_query(query, (conversation_id,), read_only=True)
            row = cursor.fetchone()
            return dict(row) if row else None
        except CharactersRAGDBError as exc:
            logger.error(f"Database error fetching conversation ID {conversation_id}: {exc}")
            raise

    def get_scope_revision(self, conversation_id: str, *, owner_id: str) -> ConversationScopeRevision | None:
        """Read committed scope evidence for an owned live row, without consulting receipts.

        A database read failure propagates rather than supplying default evidence.
        """
        row = self._read_scope_revision_row(conversation_id, owner_id=owner_id)
        return self._scope_revision_from_row(row) if row is not None else None

    def get_workspace_preview_conversation(
        self, conversation_id: str, *, owner_id: str,
    ) -> WorkspacePreviewConversation | None:
        """Recover the saved assistant, never Workspace defaults or caller claims."""
        row = self._read_scope_revision_row(conversation_id, owner_id=owner_id)
        if row is None:
            return None
        scope = self._scope_revision_from_row(row)
        if scope is None or scope.scope_type != "workspace":
            return None
        try:
            kind, assistant_id, _, _ = self._normalize_conversation_assistant_identity(
                character_id=row["character_id"], assistant_kind=row["assistant_kind"],
                assistant_id=row["assistant_id"], persona_memory_mode=row["persona_memory_mode"],
            )
        except InputError:
            return None
        return WorkspacePreviewConversation(scope, kind, assistant_id)

    def _read_scope_revision_row(self, conversation_id: str, *, owner_id: str) -> Any:
        if (
            not _is_scope_revision_id(owner_id)
            or owner_id != self._ctx.owner_user_id
            or not _is_scope_revision_id(conversation_id)
        ):
            return None
        query = (
            "SELECT id, client_id, scope_type, workspace_id, source_incarnation_id, scope_epoch, "
            "character_id, assistant_kind, assistant_id, persona_memory_mode "
            "FROM conversations WHERE id = ? AND client_id = ? AND deleted = FALSE"
        )
        return self._ctx.read_committed_revision_row(
            query, params=(conversation_id, owner_id), owner_id=owner_id,
            postgres_guard="""
                AND pg_catalog.current_setting('app.current_user_id', true) = conversations.client_id
                AND EXISTS (
                    SELECT 1 FROM pg_catalog.pg_trigger
                    WHERE tgrelid = 'conversations'::regclass
                      AND tgname = 'conversation_scope_epoch_advance'
                      AND tgenabled IN ('O', 'A')
                )
                """,
            sqlite_guard="""
                AND EXISTS (
                    SELECT 1 FROM sqlite_master
                    WHERE type = 'trigger' AND tbl_name = 'conversations'
                      AND name = 'conversation_scope_epoch_advance'
                )
                """,
        )

    @staticmethod
    def _scope_revision_from_row(row: Any) -> ConversationScopeRevision | None:
        revision = ConversationScopeRevision(
            owner_id=row["client_id"],
            conversation_id=row["id"],
            scope_type=row["scope_type"],
            workspace_id=row["workspace_id"],
            source_incarnation_id=row["source_incarnation_id"],
            scope_epoch=row["scope_epoch"],
        )
        return revision if revision._is_well_formed() else None

    def is_scope_revision_current(
        self, conversation_id: str, observed: ConversationScopeRevision | None, *, owner_id: str,
    ) -> bool:
        """Compare the observation with the owned target at the current read boundary."""
        if type(observed) is not ConversationScopeRevision or not observed._is_well_formed():
            return False
        return self.get_scope_revision(conversation_id, owner_id=owner_id) == observed

    @staticmethod
    def document_chat_record(conversation: dict[str, Any]) -> str:
        """Project the original Chat record as an opaque attachment precondition."""
        identity = f"document-chat-v1\0{conversation['id']}\0{conversation['source_incarnation_id']}"
        return hashlib.sha256(identity.encode()).hexdigest()

    def attach_document_chat(
        self, conversation_id: str, *, owner_id: str, media_uuid: str, expected_record: str,
    ) -> None:
        """Attach a live owned conversation once, allowing exact replays."""
        with self._ctx.transaction(preserve_existing=True) as conn:
            lock = " FOR UPDATE" if self._ctx.backend_type == BackendType.POSTGRESQL else ""
            row = conn.execute(
                "SELECT id, source_incarnation_id FROM conversations "  # nosec B608 - fixed dialect lock suffix.
                "WHERE id = ? AND client_id = ? AND NOT deleted AND scope_type = 'global'" + lock,
                (conversation_id, owner_id),
            ).fetchone()
            if not row or not hmac.compare_digest(self.document_chat_record(dict(row)), expected_record):
                raise NotFoundError("Document chat unavailable")
            existing = conn.execute(
                "SELECT media_uuid, owner_id, source_incarnation_id FROM document_chat_links WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if existing:
                if (
                    existing["media_uuid"], existing["owner_id"], existing["source_incarnation_id"],
                ) != (media_uuid, owner_id, row["source_incarnation_id"]):
                    raise ConflictError("Document chat already linked", entity="conversations", entity_id=conversation_id)
                return
            conn.execute(
                "INSERT INTO document_chat_links (conversation_id, source_incarnation_id, owner_id, media_uuid) "
                "VALUES (?, ?, ?, ?)",
                (conversation_id, row["source_incarnation_id"], owner_id, media_uuid),
            )

    def get_document_chat_link(
        self, conversation_id: str, *, owner_id: str, media_uuid: str, conn: Any = None,
    ) -> dict[str, Any] | None:
        """Read a live link even before its first saved message."""
        lock = " FOR UPDATE OF c" if conn is not None and self._ctx.backend_type == BackendType.POSTGRESQL else ""
        sql = "SELECT link.* " + _LIVE_DOCUMENT_CHAT_JOIN + " AND c.id = ?" + lock  # nosec B608 - fixed SQL fragments.
        params = (owner_id, media_uuid, conversation_id)
        row = (
            conn.execute(sql, params) if conn is not None else self._ctx.execute_query(sql, params, read_only=True)
        ).fetchone()
        return dict(row) if row else None

    def list_document_chats(
        self, *, owner_id: str, media_uuid: str, limit: int, offset: int,
    ) -> list[dict[str, Any]]:
        """Read recent, nonempty, live conversations for this owner and document."""
        rows = self._ctx.execute_query(
            "SELECT c.id, c.title, c.last_modified " + _LIVE_DOCUMENT_CHAT_JOIN  # nosec B608 - fixed SQL fragments.
            + " AND EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id AND NOT m.deleted)"
            " ORDER BY c.last_modified DESC, c.id DESC LIMIT ? OFFSET ?",
            (owner_id, media_uuid, limit, offset), read_only=True,
        ).fetchall()
        return [dict(row) for row in rows]

    def _lock_receipt_admission(
        self, conversation_id: str, destination: tuple[str, str | None], *, conn: Any,
    ) -> bool:
        """Fence receipt-bound admission before any explicit or implicit chat lock."""
        store = self._ctx.db.workspace_chat_startups
        associated = store.has_receipt(conversation_id, conn=conn)
        if associated and destination[0] == "workspace":
            workspace = store.lock_receipt_workspace(destination[1], conn=conn)
            if (
                workspace is None or workspace["deleted"]
                or workspace["native_chat_admission_closed"] or workspace["system_operation_state"] is not None
            ):
                raise ConflictError("workspace_chat_admission_unavailable", entity="workspaces", entity_id=destination[1])
        return associated

    def _run_receipt_admission(self, mutation: Callable[[Any], Any]) -> Any:
        """Retry at most once, never rolling back or retrying a caller-owned unit."""
        from tldw_Server_API.app.core.DB_Management.chacha.workspace_chat_startup_store import WorkspaceStartupError

        owned = True
        try:
            self._ctx.db.workspace_chat_startups.require_outermost()
        except WorkspaceStartupError:
            owned = False
        for attempt in range(2):
            try:
                with self._ctx.transaction(preserve_existing=True) as conn:
                    result = mutation(conn)
            except _ReceiptAdmissionChanged as error:
                if not owned or attempt == 1:
                    raise
                # Managers can log a failed rollback without closing the unit.
                try:
                    self._ctx.db.workspace_chat_startups.require_outermost()
                except WorkspaceStartupError:
                    raise error from None
            else:
                return result
        raise AssertionError("Receipt admission retry exhausted")

    def _recheck_receipt_admission(
        self, conversation_id: str, preflight: Any, current: Any, associated: bool, *, conn: Any,
    ) -> None:
        """Never discover and acquire a new Workspace lock after locking the chat."""
        final_associated = self._ctx.db.workspace_chat_startups.has_receipt(conversation_id, conn=conn)
        if final_associated != associated or ((associated or final_associated) and (
            preflight is None or current is None
            or (preflight["scope_type"], preflight["workspace_id"]) != (current["scope_type"], current["workspace_id"])
        )):
            raise _ReceiptAdmissionChanged("workspace_chat_admission_changed", entity="conversations", entity_id=conversation_id)

    def upsert_conversation_from_sync(
        self,
        *,
        conversation_id: str,
        title: str | None,
        sync_client_id: str,
        object_revision: int,
        object_hash: str,
        root_id: str | None = None,
        created_at: str | None = None,
        assistant_kind: str | None = None,
        assistant_id: str | None = None,
        character_id: int | str | None = None,
        persona_memory_mode: str | None = None,
        state: str | None = None,
        topic_label: str | None = None,
        cluster_id: str | None = None,
        source: str | None = None,
        external_ref: str | None = None,
        rating: int | None = None,
        scope_type: str | None = None,
        workspace_id: str | None = None,
    ) -> bool:
        """Replace Sync fields and invalidate receipts atomically on binding changes."""

        del object_hash
        normalized_id = str(conversation_id).strip()
        if not normalized_id:
            raise InputError("conversation_id cannot be empty.")  # noqa: TRY003
        if object_revision < 1:
            raise InputError("object_revision must be greater than zero.")  # noqa: TRY003
        if rating is not None and not (1 <= rating <= 5):
            raise InputError(f"Rating must be between 1 and 5. Got: {rating}")  # noqa: TRY003

        assistant_kind, assistant_id, normalized_character_id, persona_memory_mode = (
            self._normalize_conversation_assistant_identity(
                character_id=character_id,
                assistant_kind=assistant_kind,
                assistant_id=assistant_id,
                persona_memory_mode=persona_memory_mode,
            )
        )
        normalized_scope_type, normalized_workspace_id = self._normalize_scope(scope_type, workspace_id)
        normalized_state = self._normalize_sync_conversation_state(state)
        now = self._ctx.utc_now_iso()
        normalized_title = None if title is None else str(title)
        normalized_root_id = str(root_id).strip() if root_id else normalized_id

        query = """
            INSERT INTO conversations (
                id, root_id, character_id, assistant_kind, assistant_id, persona_memory_mode,
                title, state, topic_label, cluster_id, source, external_ref, rating,
                created_at, last_modified, client_id, version, deleted, scope_type, workspace_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO NOTHING
        """
        params = (
            normalized_id,
            normalized_root_id,
            normalized_character_id,
            assistant_kind,
            assistant_id,
            persona_memory_mode,
            normalized_title,
            normalized_state,
            self._ctx.normalize_nullable_text(topic_label),
            self._ctx.normalize_nullable_text(cluster_id),
            self._ctx.normalize_nullable_text(source),
            self._ctx.normalize_nullable_text(external_ref),
            rating,
            created_at or now,
            now,
            sync_client_id,
            object_revision,
            False,
            normalized_scope_type,
            normalized_workspace_id,
        )
        try:
            def replace(conn: Any) -> None:
                """Replace one Sync object only after destination and binding revalidation."""
                preflight = conn.execute(
                    "SELECT scope_type, workspace_id FROM conversations WHERE id = ?", (normalized_id,),
                ).fetchone()
                associated = self._lock_receipt_admission(
                    normalized_id, (normalized_scope_type, normalized_workspace_id), conn=conn,
                )
                inserted = conn.execute(query, params)
                if inserted.rowcount == 0:
                    current_query = "SELECT * FROM conversations WHERE id = ?"
                    if self._ctx.backend_type == BackendType.POSTGRESQL:
                        current_query += " FOR UPDATE"
                    current = conn.execute(current_query, (normalized_id,)).fetchone()
                    if current is None:
                        raise ConflictError(
                            "Conversation disappeared during Sync replacement; retry the operation.",
                            entity="conversations", entity_id=normalized_id,
                        )
                    if any(current[field] is not None for field in (
                        "required_projection_version", "native_bundle_json",
                        "native_creation_operation_kind", "native_creation_operation_id",
                    )):
                        raise ConflictError(
                            "native_conversation_sync_unsupported", entity="conversations", entity_id=normalized_id,
                        )
                    self._recheck_receipt_admission(normalized_id, preflight, current, associated, conn=conn)
                    binding = (assistant_kind, assistant_id, normalized_character_id, persona_memory_mode)
                    startup_json = (
                        current["assistant_startup_json"]
                        if self._assistant_identity_matches(current, binding) else None
                    )
                    conn.execute(
                        """
                        UPDATE conversations SET
                            root_id = ?, character_id = ?, assistant_kind = ?, assistant_id = ?,
                            persona_memory_mode = ?, title = ?, state = ?, topic_label = ?,
                            cluster_id = ?, source = ?, external_ref = ?, rating = ?,
                            last_modified = ?, client_id = ?, version = ?, deleted = ?,
                            scope_type = ?, workspace_id = ?, assistant_startup_json = ?
                        WHERE id = ?
                        """,
                        # Preserve created_at; replace every other existing Sync field.
                        (*params[1:13], *params[14:], startup_json, normalized_id),
                    )
                    after = conn.execute("SELECT * FROM conversations WHERE id = ?", (normalized_id,)).fetchone()
                    self._ctx.db.workspace_chat_startups.invalidate_changed_binding(
                        normalized_id, dict(current), dict(after), conn=conn,
                    )
            self._run_receipt_admission(replace)
            logger.info("Upserted conversation projection from Sync v2 for ID: {}.", normalized_id)
            return True
        except sqlite3.IntegrityError as exc:
            raise CharactersRAGDBError(
                f"Database integrity error upserting synced conversation: {exc}"
            ) from exc  # noqa: TRY003
        except CharactersRAGDBError:
            logger.error("Database error upserting synced conversation ID {}.", normalized_id, exc_info=True)
            raise

    def tombstone_conversation_from_sync(
        self,
        *,
        conversation_id: str,
        sync_client_id: str,
        object_revision: int,
        object_hash: str,
    ) -> bool:
        """Soft-delete a conversation projection from an accepted Sync v2 tombstone."""

        del object_hash
        normalized_id = str(conversation_id).strip()
        if not normalized_id:
            raise InputError("conversation_id cannot be empty.")  # noqa: TRY003
        if object_revision < 1:
            raise InputError("object_revision must be greater than zero.")  # noqa: TRY003

        now = self._ctx.utc_now_iso()
        query = """
            UPDATE conversations
               SET deleted = ?,
                   last_modified = ?,
                   version = ?,
                   client_id = ?
             WHERE id = ?
               AND required_projection_version IS NULL
               AND native_bundle_json IS NULL
               AND native_creation_operation_kind IS NULL
               AND native_creation_operation_id IS NULL
        """
        try:
            with self._ctx.transaction() as conn:
                cursor = conn.execute(query, (True, now, object_revision, sync_client_id, normalized_id))
                if cursor.rowcount == 0:
                    protected = conn.execute(
                        "SELECT id FROM conversations WHERE id = ? AND "
                        "(required_projection_version IS NOT NULL OR native_bundle_json IS NOT NULL "
                        "OR native_creation_operation_kind IS NOT NULL OR native_creation_operation_id IS NOT NULL)",
                        (normalized_id,),
                    ).fetchone()
                    if protected is not None:
                        raise ConflictError(
                            "native_conversation_sync_unsupported", entity="conversations", entity_id=normalized_id
                        )
                    raise ConflictError(  # noqa: TRY003
                        "Conversation not found for Sync v2 tombstone.",
                        entity="conversations",
                        entity_id=normalized_id,
                    )
            logger.info("Soft-deleted conversation projection from Sync v2 for ID: {}.", normalized_id)
            return True
        except ConflictError:
            raise
        except CharactersRAGDBError:
            logger.error("Database error tombstoning synced conversation ID {}.", normalized_id, exc_info=True)
            raise

    def tombstone_unsynced_conversation_from_sync(
        self,
        *,
        conversation_id: str,
        sync_client_id: str,
        object_revision: int,
        object_hash: str,
    ) -> str:
        """Make a chat the Sync dataset holds no state for absent, and report what that took.

        A device can tombstone a chat this server never received through Sync,
        and the server publishes such a tombstone when it deletes a chat Sync
        never saw. The end state it asks for is "gone", so there is nothing to
        conflict with: either no row carries the id, or the row is a copy kept
        outside Sync, which the delete now reaches too.

        Only a chat owned by ``sync_client_id`` is looked at. The lookup is by
        id, and on PostgreSQL one database holds every owner's chats; with no
        Sync state to tie the id to this owner, the chat's owner is the only
        thing that does. A chat Sync cannot carry (a native bundle or a pending
        projection) is not this tombstone's to delete.

        Messages are not touched, as for any Sync chat tombstone: the chat's
        deleted flag hides them, and their own tombstones delete them.

        Args:
            conversation_id: The chat id the tombstone names.
            sync_client_id: The projection's client id: the owner whose chats are
                searched, and the id stamped on a deleted row.
            object_revision: The tombstone's revision, stored as the row version.
            object_hash: The tombstone's payload hash. Chats keep no Sync
                metadata on the row, so it is not recorded.

        Returns:
            ``"absent"`` when this owner has no chat with the id and nothing
            changed, ``"deleted"`` when the chat is now (or already was)
            soft-deleted, or ``"foreign"`` when the chat is one Sync cannot
            carry and nothing changed.
        """

        del object_hash
        normalized_id = str(conversation_id).strip()
        if not normalized_id:
            raise InputError("conversation_id cannot be empty.")  # noqa: TRY003
        if object_revision < 1:
            raise InputError("object_revision must be greater than zero.")  # noqa: TRY003

        owner = str(sync_client_id)
        lock_suffix = " FOR UPDATE" if self._ctx.backend_type == BackendType.POSTGRESQL else ""
        now = self._ctx.utc_now_iso()
        try:
            with self._ctx.transaction() as conn:
                row = conn.execute(
                    "SELECT deleted, scope_type, required_projection_version, native_bundle_json, "
                    "native_creation_operation_kind, native_creation_operation_id "
                    "FROM conversations WHERE id = ? AND client_id = ?" + lock_suffix,  # nosec B608
                    (normalized_id, owner),
                ).fetchone()
                if row is None:
                    return "absent"
                if _sync_cannot_carry_conversation(dict(row)):
                    return "foreign"
                if bool(row["deleted"]):
                    return "deleted"
                conn.execute(
                    "UPDATE conversations SET deleted = ?, last_modified = ?, version = ?, client_id = ? "
                    "WHERE id = ? AND client_id = ?",
                    (True, now, object_revision, owner, normalized_id, owner),
                )
        except CharactersRAGDBError:
            logger.error("Database error tombstoning unsynced conversation ID {}.", normalized_id, exc_info=True)
            raise
        logger.info("Soft-deleted conversation kept outside Sync v2 for ID: {}.", normalized_id)
        return "deleted"

    def unsynced_conversation_is_foreign(self, *, conversation_id: str, sync_client_id: str) -> bool:
        """Return whether this owner's chat with the id is one Sync cannot carry.

        Read-only twin of the ``"foreign"`` outcome of
        :meth:`tombstone_unsynced_conversation_from_sync`, so a device's
        tombstone of a native chat is refused at push time instead of blocking
        the dataset.

        Args:
            conversation_id: The chat id the tombstone names.
            sync_client_id: The owner whose chats are searched.

        Returns:
            ``True`` when the owner holds a chat with the id that Sync cannot
            carry (native history state, or a workspace chat); ``False`` when
            there is no such chat or it is a plain one.
        """

        normalized_id = str(conversation_id).strip()
        if not normalized_id:
            return False
        row = self._ctx.execute_query(
            "SELECT scope_type, required_projection_version, native_bundle_json, "
            "native_creation_operation_kind, native_creation_operation_id "
            "FROM conversations WHERE id = ? AND client_id = ?",
            (normalized_id, str(sync_client_id)),
            read_only=True,
        ).fetchone()
        return row is not None and _sync_cannot_carry_conversation(dict(row))

    def _normalize_sync_conversation_state(self, state: str | None) -> str:
        """Map portable Sync v2 chat states into the local conversation state enum."""

        if state is None:
            return self._normalize_conversation_state(None)
        normalized = str(state).strip().lower()
        state_aliases = {
            "active": "in-progress",
            "open": "in-progress",
            "archived": "resolved",
            "closed": "resolved",
        }
        return self._normalize_conversation_state(state_aliases.get(normalized, normalized))

    def get_conversation_by_source_ref(
        self,
        source: str,
        external_ref: str,
        client_id: str | None = None,
        include_deleted: bool = False,
    ) -> dict[str, Any] | None:
        """Fetch one conversation by imported source identity scoped to a client."""
        normalized_source = self._ctx.normalize_nullable_text(source)
        normalized_ref = self._ctx.normalize_nullable_text(external_ref)
        if not normalized_source or not normalized_ref:
            return None

        client_filter = self._ctx.client_id if client_id is None else client_id
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            if client_filter is not None and not include_deleted:
                query = (
                    "SELECT * FROM conversations "
                    "WHERE source = %s AND external_ref = %s AND client_id = %s AND deleted = FALSE "
                    "ORDER BY last_modified DESC LIMIT 1"
                )
                params: list[Any] = [normalized_source, normalized_ref, client_filter]
            elif client_filter is not None:
                query = (
                    "SELECT * FROM conversations "
                    "WHERE source = %s AND external_ref = %s AND client_id = %s "
                    "ORDER BY last_modified DESC LIMIT 1"
                )
                params = [normalized_source, normalized_ref, client_filter]
            elif not include_deleted:
                query = (
                    "SELECT * FROM conversations "
                    "WHERE source = %s AND external_ref = %s AND deleted = FALSE "
                    "ORDER BY last_modified DESC LIMIT 1"
                )
                params = [normalized_source, normalized_ref]
            else:
                query = (
                    "SELECT * FROM conversations "
                    "WHERE source = %s AND external_ref = %s "
                    "ORDER BY last_modified DESC LIMIT 1"
                )
                params = [normalized_source, normalized_ref]
            try:
                result = self._ctx.backend.execute(query, tuple(params))
                return self._result_row_to_dict(result.first, result)
            except CharactersRAGDBError as exc:
                logger.error(f"Database error fetching conversation source ref {normalized_source}:{normalized_ref}: {exc}")
                raise

        if client_filter is not None and not include_deleted:
            query = (
                "SELECT * FROM conversations "
                "WHERE source = ? AND external_ref = ? AND client_id = ? AND deleted = 0 "
                "ORDER BY last_modified DESC LIMIT 1"
            )
            params = [normalized_source, normalized_ref, client_filter]
        elif client_filter is not None:
            query = (
                "SELECT * FROM conversations "
                "WHERE source = ? AND external_ref = ? AND client_id = ? "
                "ORDER BY last_modified DESC LIMIT 1"
            )
            params = [normalized_source, normalized_ref, client_filter]
        elif not include_deleted:
            query = (
                "SELECT * FROM conversations "
                "WHERE source = ? AND external_ref = ? AND deleted = 0 "
                "ORDER BY last_modified DESC LIMIT 1"
            )
            params = [normalized_source, normalized_ref]
        else:
            query = (
                "SELECT * FROM conversations "
                "WHERE source = ? AND external_ref = ? "
                "ORDER BY last_modified DESC LIMIT 1"
            )
            params = [normalized_source, normalized_ref]
        try:
            cursor = self._ctx.execute_query(query, tuple(params))
            row = cursor.fetchone()
            return dict(row) if row else None
        except CharactersRAGDBError as exc:
            logger.error(f"Database error fetching conversation source ref {normalized_source}:{normalized_ref}: {exc}")
            raise

    def recent_chats_with_title(self, title: str, *, limit: int) -> list[dict[str, Any]]:
        """Return a bounded window of live, exact-title import candidates for this client."""
        rows = self._ctx.execute_query(
            "SELECT id, created_at FROM conversations WHERE title = ? AND client_id = ? AND deleted = FALSE "
            "ORDER BY last_modified DESC, id DESC LIMIT ?",
            (title, str(self._ctx.client_id), limit),
            read_only=True,
        ).fetchall()
        return [dict(row) for row in rows]

    def conversation_title_exists(
        self,
        title: str,
        client_id: str | None = None,
        include_deleted: bool = False,
    ) -> bool:
        """Return whether an exact conversation title exists for the selected client."""
        normalized_title = self._ctx.normalize_nullable_text(title)
        if not normalized_title:
            return False

        client_filter = self._ctx.client_id if client_id is None else client_id
        if self._ctx.backend_type == BackendType.POSTGRESQL:
            if client_filter is not None and not include_deleted:
                query = (
                    "SELECT id FROM conversations "
                    "WHERE title = %s AND client_id = %s AND deleted = FALSE "
                    "LIMIT 1"
                )
                params: list[Any] = [normalized_title, client_filter]
            elif client_filter is not None:
                query = "SELECT id FROM conversations WHERE title = %s AND client_id = %s LIMIT 1"
                params = [normalized_title, client_filter]
            elif not include_deleted:
                query = "SELECT id FROM conversations WHERE title = %s AND deleted = FALSE LIMIT 1"
                params = [normalized_title]
            else:
                query = "SELECT id FROM conversations WHERE title = %s LIMIT 1"
                params = [normalized_title]
            try:
                result = self._ctx.backend.execute(query, tuple(params))
                return bool(result.first)
            except CharactersRAGDBError as exc:
                logger.error(f"Database error checking conversation title {normalized_title}: {exc}")
                raise

        if client_filter is not None and not include_deleted:
            query = "SELECT id FROM conversations WHERE title = ? AND client_id = ? AND deleted = 0 LIMIT 1"
            params = [normalized_title, client_filter]
        elif client_filter is not None:
            query = "SELECT id FROM conversations WHERE title = ? AND client_id = ? LIMIT 1"
            params = [normalized_title, client_filter]
        elif not include_deleted:
            query = "SELECT id FROM conversations WHERE title = ? AND deleted = 0 LIMIT 1"
            params = [normalized_title]
        else:
            query = "SELECT id FROM conversations WHERE title = ? LIMIT 1"
            params = [normalized_title]
        try:
            cursor = self._ctx.execute_query(query, tuple(params))
            return cursor.fetchone() is not None
        except CharactersRAGDBError as exc:
            logger.error(f"Database error checking conversation title {normalized_title}: {exc}")
            raise

    def get_conversations_for_character(
        self,
        character_id: int,
        limit: int = 50,
        offset: int = 0,
        client_id: str | None = None,
    ) -> list[dict[str, Any]]:
        client_filter = self._ctx.client_id if client_id is None else client_id
        query = "SELECT * FROM conversations WHERE character_id = ? AND deleted = 0"
        params: list[Any] = [character_id]
        if client_filter is not None:
            query += " AND client_id = ?"
            params.append(client_filter)
        query += " ORDER BY last_modified DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        try:
            cursor = self._ctx.execute_query(query, tuple(params))
            return [dict(row) for row in cursor.fetchall()]
        except CharactersRAGDBError as exc:
            logger.error(f"Database error fetching conversations for character ID {character_id}: {exc}")
            raise

    def count_conversations_for_user(
        self,
        client_id: str,
        include_deleted: bool = False,
        deleted_only: bool = False,
        character_scope: str | None = None,
        scope_type: str | None = None,
        workspace_id: str | None = None,
    ) -> int:
        if deleted_only:
            deleted_clause = "deleted = 1"
        elif include_deleted:
            deleted_clause = "1 = 1"
        else:
            deleted_clause = "deleted = 0"
        clauses = ["client_id = ?", deleted_clause]
        params: list[Any] = [client_id]
        character_scope_clause = self._conversation_character_scope_clause(character_scope)
        if character_scope_clause:
            clauses.append(character_scope_clause)
        normalized_workspace_id = self._ctx.normalize_nullable_text(workspace_id)
        normalized_scope, normalized_workspace_id = self._normalize_scope(scope_type, normalized_workspace_id)
        clauses.append("scope_type = ?")
        params.append(normalized_scope)
        if normalized_workspace_id is not None:
            clauses.append("workspace_id = ?")
            params.append(normalized_workspace_id)
        query = f"SELECT COUNT(*) as cnt FROM conversations WHERE {' AND '.join(clauses)}"  # nosec B608
        try:
            cursor = self._ctx.execute_query(query, tuple(params))
            row = cursor.fetchone()
            return int(row["cnt"] if row else 0)
        except CharactersRAGDBError as exc:
            logger.error(f"Database error counting conversations for client_id {client_id}: {exc}")
            raise

    def get_conversations_for_user(
        self,
        client_id: str,
        limit: int = 50,
        offset: int = 0,
        include_deleted: bool = False,
        deleted_only: bool = False,
        scope_type: str | None = None,
        workspace_id: str | None = None,
        character_scope: str | None = None,
    ) -> list[dict[str, Any]]:
        if deleted_only:
            deleted_clause = "deleted = 1"
        elif include_deleted:
            deleted_clause = "1 = 1"
        else:
            deleted_clause = "deleted = 0"

        clauses = ["client_id = ?", deleted_clause]
        params: list[Any] = [client_id]
        character_scope_clause = self._conversation_character_scope_clause(character_scope)
        if character_scope_clause:
            clauses.append(character_scope_clause)
        normalized_workspace_id = self._ctx.normalize_nullable_text(workspace_id)
        normalized_scope, normalized_workspace_id = self._normalize_scope(scope_type, normalized_workspace_id)
        clauses.append("scope_type = ?")
        params.append(normalized_scope)
        if normalized_workspace_id is not None:
            clauses.append("workspace_id = ?")
            params.append(normalized_workspace_id)
        query = (
            "SELECT * FROM conversations "  # nosec B608
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY last_modified DESC LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])
        try:
            cursor = self._ctx.execute_query(query, tuple(params), read_only=True)
            return [dict(row) for row in cursor.fetchall()]
        except CharactersRAGDBError as exc:
            logger.error(f"Database error listing conversations for client_id {client_id}: {exc}")
            raise

    def count_conversations_for_user_by_character(
        self,
        client_id: str,
        character_id: int,
        include_deleted: bool = False,
        deleted_only: bool = False,
        scope_type: str | None = None,
        workspace_id: str | None = None,
    ) -> int:
        if deleted_only:
            deleted_clause = "deleted = 1"
        elif include_deleted:
            deleted_clause = "1 = 1"
        else:
            deleted_clause = "deleted = 0"
        normalized_workspace_id = self._ctx.normalize_nullable_text(workspace_id)
        normalized_scope, normalized_workspace_id = self._normalize_scope(scope_type, normalized_workspace_id)
        query = (
            f"SELECT COUNT(1) AS cnt FROM conversations WHERE client_id = ? AND character_id = ? AND {deleted_clause} "  # nosec B608
            "AND scope_type = ?"
        )
        params: list[Any] = [client_id, character_id, normalized_scope]
        if normalized_workspace_id is not None:
            query += " AND workspace_id = ?"
            params.append(normalized_workspace_id)
        try:
            cursor = self._ctx.execute_query(query, tuple(params))
            row = cursor.fetchone()
            return int(row["cnt"]) if row is not None else 0
        except CharactersRAGDBError as exc:
            logger.error(
                f"Database error counting conversations for client_id {client_id} and character_id {character_id}: {exc}"
            )
            raise

    def count_conversations_grouped(
        self,
        client_id: str,
        start_date: str,
        end_date: str,
        group_expr: str = "day",
    ) -> list[dict[str, Any]]:
        """Aggregate conversation counts per (bucket, topic_label, state) in SQL.

        Replaces the analytics endpoint's materialize-all-rows Python
        bucketing (TASK-13516). Mirrors that bucketing exactly:

        - the effective timestamp is ``last_modified`` when parseable,
          otherwise ``created_at``;
        - rows outside the inclusive ``[start_date, end_date]`` window are
          excluded (both bounds are ISO-8601 strings);
        - ``group_expr='day'`` buckets by UTC calendar day,
          ``group_expr='week'`` by the ISO week starting Monday;
        - an empty state counts as ``in-progress``; a missing topic stays
          ``None``.

        Returns rows with keys ``bucket_date`` (``YYYY-MM-DD``), ``state``,
        ``topic_label`` and ``cnt``.
        """
        query = self._grouped_conversation_counts_sql(group_expr) + (
            " ORDER BY bucket_date, (topic_label IS NULL), topic_label, state"
        )
        params: tuple[Any, ...] = (client_id, start_date, end_date)
        try:
            cursor = self._ctx.execute_query(query, params)
            return [dict(row) for row in cursor.fetchall()]
        except CharactersRAGDBError as exc:
            logger.error("Database error grouping conversations for client_id {}: {}", client_id, exc)
            raise

    def get_conversation_analytics_page(
        self,
        *,
        client_id: str,
        start_date: str,
        end_date: str,
        group_expr: str,
        limit: int,
        offset: int,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return one ordered bucket page and the full bucket count in one snapshot."""
        if limit < 1 or offset < 0:
            raise InputError("Analytics requires a positive limit and non-negative offset")

        grouped = self._grouped_conversation_counts_sql(group_expr)
        # Match Python's code-point order even when PostgreSQL uses a locale.
        collation = ' COLLATE "C"' if self._ctx.backend_type == BackendType.POSTGRESQL else ""
        order = f"bucket_date, (topic_label IS NULL), topic_label{collation}, state{collation}"
        # The count side always yields one row. A left join keeps its total
        # available for empty ranges and offsets beyond the last bucket.
        query = (
            f"WITH grouped AS ({grouped}), "  # nosec B608 - internal SQL fragments only, all values bound
            f"page AS (SELECT * FROM grouped ORDER BY {order} LIMIT ? OFFSET ?) "
            "SELECT page.bucket_date, page.topic_label, page.state, page.cnt, totals.total "
            "FROM (SELECT COUNT(*) AS total FROM grouped) totals "
            f"LEFT JOIN page ON TRUE ORDER BY {order}"
        )
        # HTTP offsets are unbounded, but neither database can count or
        # address more buckets than the maximum signed 64-bit integer.
        params = (client_id, start_date, end_date, limit, min(offset, 2**63 - 1))
        cursor = self._ctx.execute_query(query, params, read_only=True)
        rows = [dict(row) for row in cursor.fetchall()]
        total = int(rows[0]["total"])
        if rows[0]["cnt"] is None:
            return [], total
        for row in rows:
            del row["total"]
        return rows, total

    def _grouped_conversation_counts_sql(self, group_expr: str) -> str:
        """Share owner, visibility and UTC grouping semantics across analytics reads."""
        if group_expr not in {"day", "week"}:
            raise InputError("group_expr must be 'day' or 'week'")

        if self._ctx.backend_type == BackendType.POSTGRESQL:
            eff_ts = "COALESCE(c.last_modified, c.created_at)"
            eff_ts_utc = f"({eff_ts} AT TIME ZONE 'UTC')"
            bucket_expr = (
                f"to_char(date_trunc('week', {eff_ts_utc}), 'YYYY-MM-DD')"
                if group_expr == "week"
                else f"to_char({eff_ts_utc}, 'YYYY-MM-DD')"
            )
            range_clause = f"{eff_ts} >= ? AND {eff_ts} <= ?"
            deleted_false = "FALSE"
        else:
            # datetime() normalizes the stored timestamp to UTC; a NULL
            # (unparseable/empty last_modified) falls back to created_at,
            # matching the endpoint's old _coerce_datetime fallback.
            eff_ts = (
                "COALESCE(datetime(COALESCE(NULLIF(c.last_modified, ''), c.created_at)), c.created_at)"
            )
            if group_expr == "week":
                # strftime('%w') is 0=Sunday..6=Saturday; (w+6)%7 yields
                # Python's Monday=0 weekday offset.
                bucket_expr = (
                    f"strftime('%Y-%m-%d', {eff_ts}, "
                    f"'-' || ((CAST(strftime('%w', {eff_ts}) AS INTEGER) + 6) % 7) || ' days')"
                )
            else:
                bucket_expr = f"strftime('%Y-%m-%d', {eff_ts})"
            range_clause = f"datetime({eff_ts}) >= datetime(?) AND datetime({eff_ts}) <= datetime(?)"
            deleted_false = "0"

        return (
            f"SELECT {bucket_expr} AS bucket_date, "  # nosec B608 - expressions are internal constants
            "COALESCE(NULLIF(c.state, ''), 'in-progress') AS state, "
            "c.topic_label AS topic_label, COUNT(*) AS cnt "
            "FROM conversations c "
            "WHERE c.client_id = ? AND c.deleted = " + deleted_false + " "
            f"AND {range_clause} "
            "GROUP BY 1, 2, 3"
        )

    def assign_cluster_to_conversations(
        self,
        conversation_ids: Sequence[str],
        cluster_id: str,
        *,
        client_id: str | None = None,
        scope_type: str | None = None,
        expected_topic_label: Any = _UNSET_TOPIC_LABEL,
        expected_cluster_ids: Mapping[str, str | None] | None = None,
        allow_opt_out: bool = False,
        opt_out_value: str = "opt-out",
        conn: Any | None = None,
    ) -> int:
        """Assign ``cluster_id`` to active conversations in chunked transactions.

        Increments ``version`` and updates ``last_modified`` on every updated row
        so optimistic concurrency and sync triggers stay consistent. When
        ``allow_opt_out`` is True, rows currently marked with ``opt_out_value``
        are left untouched. Optional ``expected_topic_label`` and
        ``expected_cluster_ids`` guard against overwriting concurrent manual
        topic or cluster edits committed between discovery and write.
        """
        unique_ids = list(dict.fromkeys(str(cid) for cid in (conversation_ids or []) if cid))
        if not unique_ids:
            return 0
        normalized_cluster_id = self._ctx.normalize_nullable_text(cluster_id)
        owner = self._ctx.client_id if client_id is None else client_id
        deleted_false = "FALSE" if self._ctx.backend_type == BackendType.POSTGRESQL else "0"
        now = self._ctx.utc_now_iso()
        chunk_size = 200 if expected_cluster_ids is not None else 500
        updated = 0
        for chunk_start in range(0, len(unique_ids), chunk_size):
            chunk = unique_ids[chunk_start:chunk_start + chunk_size]
            placeholders = ",".join("?" * len(chunk))
            sql = (
                "UPDATE conversations "
                "SET cluster_id = ?, version = version + 1, last_modified = ? "
                f"WHERE id IN ({placeholders}) AND deleted = {deleted_false} AND client_id = ?"  # nosec B608 - placeholders only; values bound
            )
            params: list[Any] = [normalized_cluster_id, now, *chunk, owner]
            if scope_type is not None:
                sql += " AND scope_type = ?"
                params.append(scope_type)
            if expected_topic_label is not _UNSET_TOPIC_LABEL:
                if expected_topic_label is None:
                    sql += " AND topic_label IS NULL"
                else:
                    sql += " AND topic_label = ?"
                    params.append(expected_topic_label)
            if expected_cluster_ids is not None:
                ids_expecting_none: list[str] = []
                ids_by_expected_cid: dict[str, list[str]] = {}
                unconstrained_ids: list[str] = []
                for cid in chunk:
                    if cid not in expected_cluster_ids:
                        unconstrained_ids.append(cid)
                    else:
                        exp_cid = expected_cluster_ids[cid]
                        if exp_cid is None:
                            ids_expecting_none.append(cid)
                        else:
                            ids_by_expected_cid.setdefault(exp_cid, []).append(cid)
                group_clauses: list[str] = []
                if ids_expecting_none:
                    ph = ",".join("?" * len(ids_expecting_none))
                    group_clauses.append(f"(cluster_id IS NULL AND id IN ({ph}))")
                    params.extend(ids_expecting_none)
                for exp_cid, group_ids in ids_by_expected_cid.items():
                    ph = ",".join("?" * len(group_ids))
                    group_clauses.append(f"(cluster_id = ? AND id IN ({ph}))")
                    params.append(exp_cid)
                    params.extend(group_ids)
                if unconstrained_ids:
                    ph = ",".join("?" * len(unconstrained_ids))
                    group_clauses.append(f"id IN ({ph})")
                    params.extend(unconstrained_ids)
                if group_clauses:
                    sql += " AND (" + " OR ".join(group_clauses) + ")"
            # Forced passes include rows already in this cluster at discovery.
            # Avoid incrementing their versions if they still match at write time.
            if normalized_cluster_id is not None:
                sql += " AND (cluster_id IS NULL OR cluster_id != ?)"
                params.append(normalized_cluster_id)
            else:
                sql += " AND cluster_id IS NOT NULL"
            if allow_opt_out:
                sql += " AND (cluster_id IS NULL OR cluster_id != ?)"
                params.append(opt_out_value)
            tx = nullcontext(conn) if conn is not None else self._ctx.transaction()
            with tx as tx_conn:
                cursor = tx_conn.execute(sql, tuple(params))
                updated += int(getattr(cursor, "rowcount", 0) or 0)
        return updated

    def global_cluster_sizes(
        self,
        *,
        client_id: str | None = None,
        conn: Any | None = None,
    ) -> dict[str, int]:
        """Count live global members for one client and include its non-zero stored clusters."""
        owner = self._ctx.client_id if client_id is None else client_id
        deleted_false = "FALSE" if self._ctx.backend_type == BackendType.POSTGRESQL else "0"
        sql = (
            "SELECT cluster_id, COUNT(member) AS size FROM ("
            "SELECT cluster_id, 1 AS member FROM conversations "
            f"WHERE client_id = ? AND scope_type = 'global' AND deleted = {deleted_false} AND cluster_id IS NOT NULL "  # nosec B608 - fixed literal boolean
            "UNION ALL SELECT cluster_id, NULL AS member FROM conversation_clusters "
            "WHERE client_id = ? AND size <> 0"
            ") AS memberships GROUP BY cluster_id"
        )
        if conn is not None:
            rows = conn.execute(sql, (owner, owner)).fetchall()
        else:
            rows = self._ctx.execute_query(sql, (owner, owner), read_only=True).fetchall()
        return {row["cluster_id"]: int(row["size"]) for row in rows}

    def clear_empty_cluster_sizes(
        self,
        cluster_ids: Sequence[str],
        *,
        client_id: str | None = None,
        conn: Any | None = None,
    ) -> int:
        """Reset stale non-zero counts for one client, preserving titles, centroids, and other clients."""
        if not cluster_ids:
            return 0
        owner = self._ctx.client_id if client_id is None else client_id
        deleted_false = "FALSE" if self._ctx.backend_type == BackendType.POSTGRESQL else "0"
        updated = 0
        now = self._ctx.utc_now_iso()
        tx = nullcontext(conn) if conn is not None else self._ctx.transaction(preserve_existing=True)
        with tx as tx_conn:
            for start in range(0, len(cluster_ids), 500):
                chunk = cluster_ids[start : start + 500]
                placeholders = ",".join("?" * len(chunk))
                cursor = tx_conn.execute(
                    "UPDATE conversation_clusters SET size = 0, updated_at = ? "
                    f"WHERE client_id = ? AND size <> 0 AND cluster_id IN ({placeholders}) "  # nosec B608 - placeholders only
                    "AND NOT EXISTS ("
                    "SELECT 1 FROM conversations c "
                    f"WHERE c.client_id = ? AND c.scope_type = 'global' AND c.deleted = {deleted_false} "  # nosec B608 - fixed literal boolean
                    "AND c.cluster_id = conversation_clusters.cluster_id"
                    ")",
                    (now, owner, *chunk, owner),
                )
                updated += int(cursor.rowcount or 0)
        return updated

    def upsert_conversation_cluster(
        self,
        cluster_id: str,
        *,
        title: str | None = None,
        centroid: str | None = None,
        size: int = 0,
        client_id: str | None = None,
        preserve_existing_metadata: bool = False,
        conn: Any | None = None,
    ) -> bool:
        """Insert or update a tenant-scoped conversation cluster metadata row."""
        owner = self._ctx.client_id if client_id is None else client_id
        now = self._ctx.utc_now_iso()
        if preserve_existing_metadata:
            update_clause = (
                "title = COALESCE(conversation_clusters.title, excluded.title), "
                "centroid = COALESCE(conversation_clusters.centroid, excluded.centroid), "
                "size = excluded.size, "
                "updated_at = excluded.updated_at"
            )
        else:
            update_clause = (
                "title = excluded.title, "
                "centroid = excluded.centroid, "
                "size = excluded.size, "
                "updated_at = excluded.updated_at"
            )
        query = (
            "INSERT INTO conversation_clusters "
            "(client_id, cluster_id, title, centroid, size, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(client_id, cluster_id) DO UPDATE SET "
            f"{update_clause}"  # nosec B608 - fixed static update clause
        )
        tx = nullcontext(conn) if conn is not None else self._ctx.transaction(preserve_existing=True)
        with tx as tx_conn:
            tx_conn.execute(query, (owner, cluster_id, title, centroid, int(size), now, now))
        return True

    def get_conversation_cluster(
        self,
        cluster_id: str,
        *,
        client_id: str | None = None,
        conn: Any | None = None,
    ) -> dict[str, Any] | None:
        owner = self._ctx.client_id if client_id is None else client_id
        query = (
            "SELECT client_id, cluster_id, title, centroid, size, created_at, updated_at "
            "FROM conversation_clusters WHERE client_id = ? AND cluster_id = ?"
        )
        try:
            if conn is not None:
                cursor = conn.execute(query, (owner, cluster_id))
            else:
                cursor = self._ctx.execute_query(query, (owner, cluster_id), read_only=True)
            row = cursor.fetchone()
            if not row:
                return None
            return dict(row) if isinstance(row, dict) else {
                "client_id": row[0],
                "cluster_id": row[1],
                "title": row[2],
                "centroid": row[3],
                "size": row[4],
                "created_at": row[5],
                "updated_at": row[6],
            }
        except CharactersRAGDBError as exc:
            logger.error("Failed to fetch conversation cluster {}: {}", cluster_id, exc)
            raise

    def get_conversations_for_user_and_character(
        self,
        client_id: str,
        character_id: int,
        limit: int = 50,
        offset: int = 0,
        include_deleted: bool = False,
        deleted_only: bool = False,
        scope_type: str | None = None,
        workspace_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if deleted_only:
            deleted_clause = "deleted = 1"
        elif include_deleted:
            deleted_clause = "1 = 1"
        else:
            deleted_clause = "deleted = 0"

        normalized_workspace_id = self._ctx.normalize_nullable_text(workspace_id)
        normalized_scope, normalized_workspace_id = self._normalize_scope(scope_type, normalized_workspace_id)
        query = (
            "SELECT * FROM conversations "  # nosec B608
            f"WHERE client_id = ? AND character_id = ? AND {deleted_clause} "
            "AND scope_type = ? "
        )
        params: list[Any] = [client_id, character_id, normalized_scope]
        if normalized_workspace_id is not None:
            query += "AND workspace_id = ? "
            params.append(normalized_workspace_id)
        query += "ORDER BY last_modified DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        try:
            cursor = self._ctx.execute_query(query, tuple(params))
            return [dict(row) for row in cursor.fetchall()]
        except CharactersRAGDBError as exc:
            logger.error(
                f"Database error listing conversations for client_id {client_id} and character_id {character_id}: {exc}"
            )
            raise

    def update_conversation(self, conversation_id: str, update_data: dict[str, Any], expected_version: int) -> bool | None:
        """CAS-update a locked binding, invalidating startup only on actual identity changes."""
        if {"assistant_startup", "assistant_startup_json"}.intersection(update_data):
            raise InputError("Conversation startup fields cannot be updated directly.")
        logger.debug(
            "Starting update_conversation for ID {}, expected_version {} (FTS handled by DB triggers)",
            conversation_id,
            expected_version,
        )

        if "rating" in update_data and update_data["rating"] is not None and not (1 <= update_data["rating"] <= 5):
            raise InputError(f"Rating must be between 1 and 5. Got: {update_data['rating']}")  # noqa: TRY003

        if "state" in update_data:
            state_val = update_data.get("state")
            if state_val is None:
                raise InputError("Conversation state cannot be empty.")  # noqa: TRY003
            update_data["state"] = self._normalize_conversation_state(state_val)

        if "topic_label_source" in update_data:
            source_val = update_data.get("topic_label_source")
            if source_val is None:
                update_data["topic_label_source"] = None
            else:
                normalized_source = str(source_val).strip().lower()
                if normalized_source not in {"manual", "auto"}:
                    raise InputError("topic_label_source must be 'manual' or 'auto'.")  # noqa: TRY003
                update_data["topic_label_source"] = normalized_source

        if "topic_last_tagged_at" in update_data:
            tag_val = update_data.get("topic_last_tagged_at")
            if isinstance(tag_val, datetime):
                if tag_val.tzinfo is None:
                    tag_val = tag_val.replace(tzinfo=timezone.utc)
                tag_val = tag_val.astimezone(timezone.utc).isoformat()
            update_data["topic_last_tagged_at"] = tag_val

        now = self._ctx.utc_now_iso()

        try:
            with self._ctx.transaction() as conn:
                current_query = "SELECT * FROM conversations WHERE id = ?"
                if self._ctx.backend_type == BackendType.POSTGRESQL:
                    current_query += " FOR UPDATE"
                current_state = conn.execute(
                    current_query,
                    (conversation_id,),
                ).fetchone()

                if not current_state:
                    raise ConflictError(
                        f"Conversation ID {conversation_id} not found for update.",
                        entity="conversations",
                        entity_id=conversation_id,
                    )  # noqa: TRY003
                if current_state["deleted"]:
                    raise ConflictError(
                        f"Conversation ID {conversation_id} is deleted, cannot update.",
                        entity="conversations",
                        entity_id=conversation_id,
                    )  # noqa: TRY003

                current_db_version = current_state["version"]
                current_title = current_state["title"]
                assistant_update_requested = any(
                    field in update_data
                    for field in ("assistant_kind", "assistant_id", "character_id", "persona_memory_mode")
                )
                if assistant_update_requested and any(
                    current_state[field] is not None
                    for field in (
                        "required_projection_version",
                        "native_bundle_json",
                        "native_creation_operation_kind",
                        "native_creation_operation_id",
                    )
                ):
                    raise ConflictError(
                        "native_assistant_identity_locked",
                        entity="conversations",
                        entity_id=conversation_id,
                    )
                normalized_assistant_kind = current_state["assistant_kind"]
                normalized_assistant_id = current_state["assistant_id"]
                normalized_character_id = current_state["character_id"]
                normalized_persona_memory_mode = current_state["persona_memory_mode"]

                if assistant_update_requested:
                    (
                        normalized_assistant_kind,
                        normalized_assistant_id,
                        normalized_character_id,
                        normalized_persona_memory_mode,
                    ) = self._normalize_conversation_assistant_identity(
                        character_id=update_data.get("character_id", current_state["character_id"]),
                        assistant_kind=update_data.get("assistant_kind", current_state["assistant_kind"]),
                        assistant_id=update_data.get("assistant_id", current_state["assistant_id"]),
                        persona_memory_mode=update_data.get(
                            "persona_memory_mode",
                            current_state["persona_memory_mode"],
                        ),
                    )

                if current_db_version != expected_version:
                    raise ConflictError(
                        f"Conversation ID {conversation_id} update failed: version mismatch "
                        f"(db has {current_db_version}, client expected {expected_version}).",
                        entity="conversations",
                        entity_id=conversation_id,
                    )  # noqa: TRY003

                fields_to_update_sql: list[str] = []
                params_for_set_clause: list[Any] = []
                title_changed_flag = False

                if "title" in update_data:
                    fields_to_update_sql.append("title = ?")
                    params_for_set_clause.append(update_data["title"])
                    if update_data["title"] != current_title:
                        title_changed_flag = True
                if "rating" in update_data:
                    fields_to_update_sql.append("rating = ?")
                    params_for_set_clause.append(update_data["rating"])
                if "state" in update_data:
                    fields_to_update_sql.append("state = ?")
                    params_for_set_clause.append(update_data["state"])
                if "topic_label" in update_data:
                    fields_to_update_sql.append("topic_label = ?")
                    params_for_set_clause.append(self._ctx.normalize_nullable_text(update_data.get("topic_label")))
                if "topic_label_source" in update_data:
                    fields_to_update_sql.append("topic_label_source = ?")
                    params_for_set_clause.append(update_data.get("topic_label_source"))
                if "topic_last_tagged_at" in update_data:
                    fields_to_update_sql.append("topic_last_tagged_at = ?")
                    params_for_set_clause.append(update_data.get("topic_last_tagged_at"))
                if "topic_last_tagged_message_id" in update_data:
                    fields_to_update_sql.append("topic_last_tagged_message_id = ?")
                    params_for_set_clause.append(
                        self._ctx.normalize_nullable_text(update_data.get("topic_last_tagged_message_id"))
                    )
                if "cluster_id" in update_data:
                    fields_to_update_sql.append("cluster_id = ?")
                    params_for_set_clause.append(self._ctx.normalize_nullable_text(update_data.get("cluster_id")))
                if "source" in update_data:
                    fields_to_update_sql.append("source = ?")
                    params_for_set_clause.append(self._ctx.normalize_nullable_text(update_data.get("source")))
                if "external_ref" in update_data:
                    fields_to_update_sql.append("external_ref = ?")
                    params_for_set_clause.append(self._ctx.normalize_nullable_text(update_data.get("external_ref")))

                if assistant_update_requested:
                    binding = (
                        normalized_assistant_kind, normalized_assistant_id,
                        normalized_character_id, normalized_persona_memory_mode,
                    )
                    if not self._assistant_identity_matches(current_state, binding):
                        fields_to_update_sql.append("assistant_startup_json = NULL")
                    fields_to_update_sql.extend(
                        [
                            "character_id = ?",
                            "assistant_kind = ?",
                            "assistant_id = ?",
                            "persona_memory_mode = ?",
                        ]
                    )
                    params_for_set_clause.extend(
                        [
                            normalized_character_id,
                            normalized_assistant_kind,
                            normalized_assistant_id,
                            normalized_persona_memory_mode,
                        ]
                    )

                next_version_val = expected_version + 1
                if not fields_to_update_sql:
                    main_update_query = (
                        "UPDATE conversations SET last_modified = ?, version = ? "
                        "WHERE id = ? AND version = ? AND deleted = 0"
                    )
                    main_update_params = (now, next_version_val, conversation_id, expected_version)
                else:
                    fields_to_update_sql.extend(["last_modified = ?", "version = ?"])
                    final_set_values = params_for_set_clause[:] + [now, next_version_val]
                    main_update_query = (
                        f"UPDATE conversations SET {', '.join(fields_to_update_sql)} "  # nosec B608
                        "WHERE id = ? AND version = ? AND deleted = 0"
                    )
                    main_update_params = tuple(final_set_values + [conversation_id, expected_version])

                if assistant_update_requested:
                    main_update_query += (
                        " AND required_projection_version IS NULL AND native_bundle_json IS NULL"
                        " AND native_creation_operation_kind IS NULL AND native_creation_operation_id IS NULL"
                    )

                cursor_main = conn.execute(main_update_query, main_update_params)
                if cursor_main.rowcount == 0:
                    final_state = conn.execute(
                        "SELECT version, deleted FROM conversations WHERE id = ?",
                        (conversation_id,),
                    ).fetchone()
                    msg = (
                        f"Main update for conversation ID {conversation_id} (expected v{expected_version}) affected 0 rows."
                    )
                    if not final_state:
                        msg = (
                            f"Conversation ID {conversation_id} disappeared before update completion "
                            f"(expected v{expected_version})."
                        )
                    elif final_state["deleted"]:
                        msg = (
                            f"Conversation ID {conversation_id} was soft-deleted concurrently "
                            f"(expected v{expected_version} for update)."
                        )
                    elif final_state["version"] != expected_version:
                        msg = (
                            f"Conversation ID {conversation_id} version changed to {final_state['version']} "
                            f"concurrently (expected v{expected_version} for update)."
                        )
                    raise ConflictError(msg, entity="conversations", entity_id=conversation_id)

                if assistant_update_requested:
                    after = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
                    self._ctx.db.workspace_chat_startups.invalidate_changed_binding(
                        conversation_id, dict(current_state), dict(after), conn=conn,
                    )

                logger.info(
                    "Updated conversation ID {} from version {} to version {} (FTS handled by DB triggers). "
                    "Title changed: {}",
                    conversation_id,
                    expected_version,
                    next_version_val,
                    title_changed_flag,
                )
                return True

        except sqlite3.IntegrityError as exc:
            raise CharactersRAGDBError(f"Database integrity error during update_conversation: {exc}") from exc  # noqa: TRY003
        except sqlite3.DatabaseError as exc:
            logger.critical(
                "DATABASE ERROR during update_conversation (FTS handled by DB triggers): {}",
                exc,
            )
            raise CharactersRAGDBError(f"Database error during update_conversation: {exc}") from exc  # noqa: TRY003
        except ConflictError:
            raise
        except InputError:
            raise
        except CharactersRAGDBError:
            raise
        except _CHACHA_NONCRITICAL_EXCEPTIONS as exc:
            logger.error(
                f"Unexpected Python error in update_conversation for ID {conversation_id}: {exc}",
                exc_info=True,
            )
            raise CharactersRAGDBError(f"Unexpected error during update_conversation: {exc}") from exc  # noqa: TRY003

    def soft_delete_conversation(self, conversation_id: str, expected_version: int) -> bool | None:
        """Move a conversation to Trash by flagging only its own row deleted.

        Messages are deliberately left as they are. Message reads join on the
        conversation's ``deleted`` flag, so they stay hidden while it is in
        Trash, and ``restore_conversation`` brings back exactly the messages
        that were active when it was trashed.
        """
        now = self._ctx.utc_now_iso()
        next_version_val = expected_version + 1
        query = (
            "UPDATE conversations SET deleted = 1, last_modified = ?, version = ?, client_id = ? "
            "WHERE id = ? AND version = ? AND deleted = 0"
        )
        params = (now, next_version_val, self._ctx.client_id, conversation_id, expected_version)

        try:
            with self._ctx.transaction() as conn:
                self._ctx.db.native_forks.mark_child_gone(self._ctx.client_id, conversation_id, conn=conn)
                try:
                    current_db_version = self._ctx.current_db_version(
                        conn,
                        "conversations",
                        "id",
                        conversation_id,
                        owner_client_id=self._ctx.client_id,
                    )
                except ConflictError:
                    record_status = conn.execute(
                        "SELECT deleted, version FROM conversations WHERE id = ?",
                        (conversation_id,),
                    ).fetchone()
                    if record_status and record_status["deleted"]:
                        logger.info(f"Conversation ID {conversation_id} already soft-deleted. Success (idempotent).")
                        return True
                    raise

                if current_db_version != expected_version:
                    raise ConflictError(
                        (
                            f"Soft delete for Conversation ID {conversation_id} failed: "
                            f"version mismatch (db has {current_db_version}, client expected {expected_version})."
                        ),
                        entity="conversations",
                        entity_id=conversation_id,
                    )

                cursor = conn.execute(query, params)
                if cursor.rowcount == 0:
                    final_state = conn.execute(
                        "SELECT version, deleted FROM conversations WHERE id = ?",
                        (conversation_id,),
                    ).fetchone()
                    msg = (
                        f"Soft delete for conversation ID {conversation_id} "
                        f"(expected v{expected_version}) affected 0 rows."
                    )
                    if not final_state:
                        msg = f"Conversation ID {conversation_id} disappeared."
                    elif final_state["deleted"]:
                        logger.info(f"Conversation ID {conversation_id} was soft-deleted concurrently. Success.")
                        return True
                    elif final_state["version"] != expected_version:
                        msg = (
                            f"Conversation ID {conversation_id} version changed to {final_state['version']} "
                            "concurrently."
                        )
                    raise ConflictError(msg, entity="conversations", entity_id=conversation_id)

                logger.info(
                    f"Soft-deleted conversation ID {conversation_id} (was v{expected_version}), "
                    f"new version {next_version_val}."
                )
                return True
        except ConflictError:
            raise
        except CharactersRAGDBError:
            raise

    def restore_conversation(
        self, conversation_id: str, expected_version: int, *, require_already_active: bool = False
    ) -> bool | None:
        """Restore under current native and permanent receipt-association admission.

        Only the conversation row is undeleted. Message ``deleted`` flags are
        not touched, so messages deleted individually stay deleted.
        """
        now = self._ctx.utc_now_iso()
        next_version_val = expected_version + 1
        query = (
            "UPDATE conversations "
            "SET deleted = 0, last_modified = ?, version = ?, client_id = ? "
            "WHERE id = ? AND version = ? AND deleted = 1"
        )
        params = (now, next_version_val, self._ctx.client_id, conversation_id, expected_version)

        try:
            def restore(conn: Any) -> bool:
                """Restore or acknowledge the current row under its admitted destination."""
                restore_columns = (
                    "deleted, version, client_id, scope_type, workspace_id, "
                    "required_projection_version, native_bundle_json, "
                    "native_creation_operation_kind, native_creation_operation_id"
                )
                preflight = conn.execute(
                    f"SELECT {restore_columns} FROM conversations WHERE id = ?",  # nosec B608 - fixed column list.
                    (conversation_id,),
                ).fetchone()
                if not preflight:
                    raise ConflictError(
                        f"Conversation ID {conversation_id} not found.",
                        entity="conversations",
                        entity_id=conversation_id,
                    )
                associated = self._lock_receipt_admission(
                    conversation_id, (preflight["scope_type"], preflight["workspace_id"]), conn=conn,
                )
                protected_columns = (
                    "required_projection_version", "native_bundle_json",
                    "native_creation_operation_kind", "native_creation_operation_id",
                )
                protected = any(preflight[column] is not None for column in protected_columns)
                if protected:
                    if preflight["client_id"] != self._ctx.client_id:
                        raise ConflictError("native_conversation_owner_mismatch", entity="conversations", entity_id=conversation_id)
                    if preflight["scope_type"] == "workspace":
                        workspace_lock = " FOR UPDATE" if self._ctx.backend_type == BackendType.POSTGRESQL else ""
                        workspace = conn.execute(
                            "SELECT id FROM workspaces WHERE id = ? AND client_id = ? AND deleted = ? "
                            "AND system_operation_state IS NULL AND native_chat_admission_closed = ?" + workspace_lock,  # nosec B608 - fixed backend-only lock suffix.
                            (preflight["workspace_id"], self._ctx.client_id, False, False),
                        ).fetchone()
                        if workspace is None:
                            raise ConflictError("workspace_native_unavailable", entity="workspaces", entity_id=preflight["workspace_id"])
                    elif preflight["scope_type"] != "global":
                        raise ConflictError("native_conversation_scope_invalid", entity="conversations", entity_id=conversation_id)
                conversation_lock = " FOR UPDATE" if self._ctx.backend_type == BackendType.POSTGRESQL else ""
                record_status = conn.execute(
                    f"SELECT {restore_columns} FROM conversations WHERE id = ?{conversation_lock}",  # nosec B608 - fixed column list and backend-only lock suffix.
                    (conversation_id,),
                ).fetchone()
                if not record_status:
                    raise ConflictError(
                        f"Conversation ID {conversation_id} not found.",
                        entity="conversations",
                        entity_id=conversation_id,
                    )
                self._recheck_receipt_admission(conversation_id, preflight, record_status, associated, conn=conn)
                if protected:
                    if (
                        record_status["client_id"] != preflight["client_id"]
                        or record_status["scope_type"] != preflight["scope_type"]
                        or record_status["workspace_id"] != preflight["workspace_id"]
                        or any(record_status[column] != preflight[column] for column in protected_columns)
                    ):
                        raise ConflictError("native_conversation_scope_changed", entity="conversations", entity_id=conversation_id)
                elif any(record_status[column] is not None for column in protected_columns):
                    raise ConflictError("native_conversation_scope_changed", entity="conversations", entity_id=conversation_id)
                if not record_status["deleted"]:
                    logger.info(
                        f"Conversation ID {conversation_id} already active. Restore successful (idempotent)."
                    )
                    return True
                if require_already_active:
                    raise ConflictError("chat_restore_state_changed", entity="conversations", entity_id=conversation_id)

                current_db_version = record_status["version"]
                if current_db_version != expected_version:
                    raise ConflictError(
                        (
                            f"Restore for Conversation ID {conversation_id} failed: "
                            f"version mismatch (db has {current_db_version}, client expected {expected_version})."
                        ),
                        entity="conversations",
                        entity_id=conversation_id,
                    )

                cursor = conn.execute(query, params)
                if cursor.rowcount == 0:
                    final_state = conn.execute(
                        "SELECT version, deleted FROM conversations WHERE id = ?",
                        (conversation_id,),
                    ).fetchone()
                    msg = (
                        f"Restore for conversation ID {conversation_id} "
                        f"(expected v{expected_version}) affected 0 rows."
                    )
                    if not final_state:
                        msg = f"Conversation ID {conversation_id} disappeared."
                    elif not final_state["deleted"]:
                        logger.info(f"Conversation ID {conversation_id} was restored concurrently. Success.")
                        return True
                    elif final_state["version"] != expected_version:
                        msg = (
                            f"Conversation ID {conversation_id} version changed to "
                            f"{final_state['version']} concurrently."
                        )
                    raise ConflictError(msg, entity="conversations", entity_id=conversation_id)

                logger.info(
                    f"Restored conversation ID {conversation_id} (was v{expected_version}), "
                    f"new version {next_version_val}."
                )
                return True
            return self._run_receipt_admission(restore)
        except ConflictError:
            raise
        except CharactersRAGDBError:
            raise

    def hard_delete_conversation(self, conversation_id: str) -> bool:
        """Burn native and Workspace receipts in their shared lock order before deletion."""
        try:
            with self._ctx.transaction() as conn:
                self._ctx.db.native_forks.mark_child_gone(self._ctx.client_id, conversation_id, conn=conn)
                self._ctx.db.workspace_chat_startups.lock_conversation(conversation_id, conn=conn)
                self._ctx.db.workspace_chat_startups.mark_hard_deleted(conversation_id, conn=conn)
                rowcount = conn.execute(
                    "DELETE FROM conversations WHERE id = ?",
                    (conversation_id,),
                ).rowcount
                return bool(rowcount and rowcount > 0)
        except CharactersRAGDBError as exc:
            logger.error(f"Database error hard-deleting conversation ID {conversation_id}: {exc}", exc_info=True)
            raise

    def search_conversations_by_title(
        self,
        title_query: str,
        character_id: int | None = None,
        character_scope: str | None = None,
        limit: int = 10,
        offset: int = 0,
        client_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Page live title hits, normalizing each score against the full filtered set."""
        if not title_query.strip():
            logger.warning("Empty title_query provided for conversation search. Returning empty list.")
            return []

        client_filter = self._ctx.client_id if client_id is None else client_id
        scope = self._conversation_character_scope_clause(character_scope, column="c.character_id")
        if limit <= 0 or offset < 0:
            return []

        if self._ctx.backend_type == BackendType.POSTGRESQL:
            tsquery = self._postgres_tsquery(title_query)
            if not tsquery:
                return []
            candidates = """
                SELECT c.id AS hit_id, COALESCE(c.last_modified, c.created_at) AS modified,
                       ts_rank(c.conversations_fts_tsv, to_tsquery('english', ?)) AS bm25_raw
                FROM conversations c
                WHERE c.deleted = FALSE AND c.conversations_fts_tsv @@ to_tsquery('english', ?)
            """
            params: list[Any] = [tsquery, tsquery]
            strongest = "MAX"
            ordering = 'bm25_raw DESC, modified DESC, hit_id COLLATE "C" ASC'
        else:
            if uses_search_operators(title_query):  # Syntax the index rejects searches as a literal.
                match = self._resolve_sqlite_fts_match_query("conversations_fts", title_query)
            else:  # Plain text by the search box rules; no words means no query.
                match = sqlite_note_search_match(title_query) if note_search_phrases(title_query)[0] else ""
            if not match:
                return []
            candidates = """
                SELECT c.id AS hit_id,
                       COALESCE(tldw_utc_timestamp(COALESCE(NULLIF(c.last_modified, ''), c.created_at)),
                                '1970-01-01T00:00:00.000000+00:00') AS modified,
                       bm25(conversations_fts) AS bm25_raw
                FROM conversations_fts JOIN conversations c ON conversations_fts.rowid = c.rowid
                WHERE conversations_fts MATCH ? AND c.deleted = 0
            """
            params = [match]
            # SQLite BM25 scores are negative. Preserve their sign in the public raw score.
            strongest = "MIN"
            ordering = "bm25_raw ASC, modified DESC, hit_id ASC"

        if character_id is not None:
            candidates += " AND c.character_id = ?"
            params.append(character_id)
        elif scope:
            candidates += " AND " + scope
        if client_filter is not None:
            candidates += " AND c.client_id = ?"
            params.append(client_filter)

        # Materialize only the ranking keys. SQLite FTS5 needs bm25() evaluated
        # in the MATCH query before the window function can consume its result.
        query = f"""
            WITH hits AS MATERIALIZED ({candidates}),
            page AS (
                SELECT hits.*, {strongest}(bm25_raw) OVER () AS top_score
                FROM hits ORDER BY {ordering} LIMIT ? OFFSET ?
            )
            SELECT c.*, page.bm25_raw, page.top_score
            FROM page JOIN conversations c ON c.id = page.hit_id
            ORDER BY {ordering}
        """  # nosec B608 - only fixed dialect and scope fragments, values are bound
        cursor = self._ctx.execute_query(query, (*params, limit, offset), read_only=True)
        rows = [dict(row) for row in cursor.fetchall()]
        for row in rows:
            top = row.pop("top_score")
            row["bm25_norm"] = (row["bm25_raw"] or 0) / top if top else 0
        return rows

    def _normalize_conversation_search_order(self, order_by: str | None) -> str:
        if order_by is None:
            return "recency"
        if not isinstance(order_by, str):
            raise InputError(f"Conversation search order must be a string. Got: {order_by!r}")  # noqa: TRY003
        normalized = order_by.strip().lower()
        if not normalized:
            raise InputError("Conversation search order cannot be empty.")  # noqa: TRY003
        if normalized not in _ALLOWED_CONVERSATION_SEARCH_ORDER:
            raise InputError(
                "Invalid conversation search order "
                f"'{order_by}'. Allowed: {', '.join(_ALLOWED_CONVERSATION_SEARCH_ORDER)}"
            )  # noqa: TRY003
        return normalized

    def _build_conversation_search_filters(
        self,
        *,
        alias: str,
        client_filter: str | None,
        include_deleted: bool,
        deleted_only: bool,
        character_id: int | None,
        character_scope: str | None,
        scope_type: str | None,
        workspace_id: str | None,
        state: str | None,
        topic_label: str | None,
        topic_prefix: bool,
        cluster_id: str | None,
        keywords: list[str] | None,
        start_date: str | None,
        end_date: str | None,
        date_expr: str,
        keyword_table: str,
        keyword_deleted_literal: str,
        deleted_true_literal: str,
        deleted_false_literal: str,
    ) -> tuple[list[str], list[Any]]:
        normalized_character_scope = self._normalize_conversation_character_scope(character_scope)
        filters: list[str] = []
        params: list[Any] = []

        deleted_clause = self._conversation_deleted_scope_clause(
            include_deleted=include_deleted,
            deleted_only=deleted_only,
            column=f"{alias}.deleted",
            true_literal=deleted_true_literal,
            false_literal=deleted_false_literal,
        )
        if deleted_clause:
            filters.append(deleted_clause)

        if character_id is not None:
            filters.append(f"{alias}.character_id = ?")
            params.append(character_id)
        elif normalized_character_scope != "all":
            filters.append(
                self._conversation_character_scope_clause(
                    normalized_character_scope,
                    column=f"{alias}.character_id",
                )
            )

        normalized_workspace_id = self._ctx.normalize_nullable_text(workspace_id)
        normalized_scope, normalized_workspace_id = self._normalize_scope(scope_type, normalized_workspace_id)
        filters.append(f"{alias}.scope_type = ?")
        params.append(normalized_scope)
        if normalized_workspace_id is not None:
            filters.append(f"{alias}.workspace_id = ?")
            params.append(normalized_workspace_id)

        if client_filter is not None:
            filters.append(f"{alias}.client_id = ?")
            params.append(client_filter)

        if state is not None:
            filters.append(f"{alias}.state = ?")
            params.append(self._normalize_conversation_state(state))

        if topic_label:
            normalized_topic = topic_label.rstrip("*").strip().lower()
            if normalized_topic:
                if topic_prefix:
                    filters.append(f"LOWER({alias}.topic_label) LIKE ?")
                    params.append(f"{normalized_topic}%")
                else:
                    filters.append(f"LOWER({alias}.topic_label) = ?")
                    params.append(normalized_topic)

        if cluster_id:
            filters.append(f"{alias}.cluster_id = ?")
            params.append(cluster_id)

        if start_date:
            filters.append(f"{date_expr} >= ?")
            params.append(start_date)
        if end_date:
            filters.append(f"{date_expr} <= ?")
            params.append(end_date)
        if keywords:
            for keyword in keywords:
                filters.append(
                    f"EXISTS (SELECT 1 FROM conversation_keywords ck "  # nosec B608
                    f"JOIN {keyword_table} k ON k.id = ck.keyword_id "
                    f"WHERE ck.conversation_id = {alias}.id AND k.deleted = {keyword_deleted_literal} "
                    "AND LOWER(k.keyword) = ?)"
                )
                params.append(keyword.lower())
        return filters, params

    def _conversation_deleted_text_search_clause(
        self,
        *,
        alias: str,
        query: str,
    ) -> tuple[str, list[str]]:
        normalized_query = query.strip().lower()
        like_pattern = f"%{normalized_query}%"
        clause = (
            f"(LOWER(COALESCE({alias}.title, '')) LIKE ? "
            f"OR LOWER(COALESCE({alias}.topic_label, '')) LIKE ? "
            f"OR LOWER(COALESCE({alias}.state, '')) LIKE ?)"
        )
        return clause, [like_pattern, like_pattern, like_pattern]

    @staticmethod
    def _sqlite_fts_literal_after_parse_error(query: str, exc: CharactersRAGDBError) -> str | None:
        """Interpret rejected MATCH syntax as a literal, preserving valid FTS queries."""
        cause = exc.__cause__
        if not isinstance(cause, sqlite3.OperationalError):
            return None
        return ConversationStore._sqlite_fts_literal_for_operational_error(query, cause)

    @staticmethod
    def _sqlite_fts_literal_for_operational_error(query: str, cause: sqlite3.OperationalError) -> str | None:
        """Return ``query`` as a quoted FTS literal when ``cause`` is a MATCH parse error, else None."""
        if not sqlite_fts_rejected(query, cause):
            return None
        return '"' + query.replace('"', '""') + '"'

    @staticmethod
    def _normalize_conversation_search_fields(search_in: Sequence[str] | str | None) -> tuple[str, ...]:
        """Return the validated search fields in canonical order; title only when unspecified."""
        if search_in is None:
            return ("title",)
        raw_fields = search_in.split(",") if isinstance(search_in, str) else list(search_in)
        normalized = {str(field).strip().lower() for field in raw_fields}
        if not normalized or not normalized.issubset(_CONVERSATION_SEARCH_FIELDS):
            raise InputError(
                f"Invalid conversation search fields {search_in!r}. "
                f"Allowed: {', '.join(_CONVERSATION_SEARCH_FIELDS)}"
            )  # noqa: TRY003
        return tuple(field for field in _CONVERSATION_SEARCH_FIELDS if field in normalized)

    def _postgres_tsquery(self, query: str) -> str:
        """The tsquery for search box text; operator text PostgreSQL rejects (``(``, ``NEAR(``) searches as plain text."""
        tsquery = postgres_search_tsquery(query)
        if not (tsquery and uses_search_operators(query)):
            return tsquery
        try:
            self._ctx.execute_query("SELECT to_tsquery('english', ?)", (tsquery,), read_only=True)
        except CharactersRAGDBError:
            return postgres_note_search_tsquery(query)
        return tsquery

    @staticmethod
    def _sqlite_match(query: str) -> str:
        """Plain text by the search box rules; text with FTS operators as written (rejected syntax retries as a literal)."""
        return sqlite_match_expression(query) if uses_search_operators(query) else sqlite_note_search_match(query)

    def _resolve_sqlite_fts_match_query(self, fts_table: str, query: str) -> str:
        """Return plain text by the search box rules; FTS syntax when ``fts_table`` accepts it, else its literal phrase.

        The title and message indexes are checked separately because a column
        filter such as ``title:word`` is valid for one and a parse error for the
        other. The probe reads at most one row and never writes to the index.
        """
        if not uses_search_operators(query):
            return sqlite_note_search_match(query)
        match_query = sqlite_match_expression(query)
        probe = f"SELECT 1 FROM {fts_table} WHERE {fts_table} MATCH ? LIMIT 1"  # nosec B608 - fixed table names
        try:
            self._ctx.get_connection().execute(probe, (match_query,)).fetchone()
        except sqlite3.OperationalError as exc:
            if not sqlite_fts_rejected(match_query, exc):
                raise CharactersRAGDBError(f"Query execution failed: {exc}") from exc  # noqa: TRY003
            return '"' + query.replace('"', '""') + '"'
        return match_query

    def _conversation_content_search_joins(
        self,
        query: str,
        *,
        fields: tuple[str, ...],
        client_filter: str | None,
    ) -> tuple[str, list[Any]] | None:
        """Return the joins, and their parameters, that mark title and message matches.

        ``title_hits`` has one row per conversation whose title matches, with its
        relevance score. ``content_hits`` has one row per conversation with at
        least one live matching message, and the earliest such message as
        ``match_ref``. Message matches are limited to the owner's untrashed
        conversations inside the subquery itself: a trashed chat keeps its
        messages live, so the message flag alone does not hide them.

        ``None`` means the query has no searchable terms on this backend.
        """
        joins: list[str] = []
        params: list[Any] = []
        owner_clause = " AND mc.client_id = ?" if client_filter is not None else ""

        if self._ctx.backend_type == BackendType.POSTGRESQL:
            tsquery = self._postgres_tsquery(query)
            if not tsquery:
                return None
            if "title" in fields:
                joins.append(
                    "LEFT JOIN ("
                    "SELECT tc.id AS conv_key, "
                    "ts_rank(tc.conversations_fts_tsv, to_tsquery('english', ?)) AS title_score "
                    "FROM conversations tc "
                    "WHERE tc.conversations_fts_tsv @@ to_tsquery('english', ?)"
                    ") title_hits ON title_hits.conv_key = c.id"
                )
                params.extend([tsquery, tsquery])
            joins.append(
                "LEFT JOIN ("
                "SELECT m.conversation_id AS conversation_id, "
                "(ARRAY_AGG(m.id ORDER BY m.timestamp ASC, m.id ASC))[1] AS match_ref "
                "FROM messages m "
                "JOIN conversations mc ON mc.id = m.conversation_id "
                "WHERE m.messages_fts_tsv @@ to_tsquery('english', ?) "
                f"AND m.deleted = FALSE AND mc.deleted = FALSE{owner_clause} "
                "GROUP BY m.conversation_id"
                ") content_hits ON content_hits.conversation_id = c.id"
            )
            params.append(tsquery)
        else:
            if "title" in fields:
                joins.append(
                    "LEFT JOIN ("
                    "SELECT conversations_fts.rowid AS conv_key, "
                    "(bm25(conversations_fts) * -1) AS title_score "
                    "FROM conversations_fts "
                    "WHERE conversations_fts MATCH ?"
                    ") title_hits ON title_hits.conv_key = c.rowid"
                )
                params.append(self._resolve_sqlite_fts_match_query("conversations_fts", query))
            joins.append(
                "LEFT JOIN ("
                "SELECT m.conversation_id AS conversation_id, MIN(m.rowid) AS match_ref "
                "FROM messages_fts "
                "JOIN messages m ON m.rowid = messages_fts.rowid "
                "JOIN conversations mc ON mc.id = m.conversation_id "
                "WHERE messages_fts MATCH ? "
                f"AND m.deleted = 0 AND mc.deleted = 0{owner_clause} "
                "GROUP BY m.conversation_id"
                ") content_hits ON content_hits.conversation_id = c.id"
            )
            params.append(self._resolve_sqlite_fts_match_query("messages_fts", query))

        if client_filter is not None:
            params.append(client_filter)
        return " ".join(joins), params

    def _attach_conversation_match_details(self, rows: list[dict[str, Any]], query: str) -> None:
        """Add ``matched_in``, ``match_message_id`` and ``match_snippet`` to content-search rows.

        Only the messages referenced by this page are read, so the cost is
        bounded by the page size rather than by the number of matches.
        """
        refs = [row["match_message_ref"] for row in rows if row.get("match_message_ref") is not None]
        messages: dict[Any, dict[str, Any]] = {}
        if refs:
            placeholders = ",".join(["?"] * len(refs))
            if self._ctx.backend_type == BackendType.POSTGRESQL:
                message_query = (
                    "SELECT m.id AS match_ref, m.id AS message_id, m.content AS content "  # nosec B608
                    f"FROM messages m WHERE m.id IN ({placeholders}) AND m.deleted = FALSE"
                )
            else:
                message_query = (
                    "SELECT m.rowid AS match_ref, m.id AS message_id, m.content AS content "  # nosec B608
                    f"FROM messages m WHERE m.rowid IN ({placeholders}) AND m.deleted = 0"
                )
            cursor = self._ctx.execute_query(message_query, tuple(refs), read_only=True)
            for message_row in cursor.fetchall():
                fetched = dict(message_row)
                messages[fetched["match_ref"]] = fetched

        terms = extract_search_terms(query)
        for row in rows:
            message = messages.get(row.pop("match_message_ref", None))
            row["matched_in"] = [
                field
                for field, flag in (("title", "title_match"), ("content", "content_match"))
                if row.get(flag)
            ]
            row["match_message_id"] = message["message_id"] if message else None
            row["match_snippet"] = (build_match_snippet(message["content"], terms) or None) if message else None

    def search_conversations(
        self,
        query: str | None,
        *,
        client_id: str | None = None,
        include_deleted: bool = False,
        deleted_only: bool = False,
        character_id: int | None = None,
        character_scope: str | None = None,
        state: str | None = None,
        topic_label: str | None = None,
        topic_prefix: bool = False,
        cluster_id: str | None = None,
        keywords: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        date_field: str = "last_modified",
        scope_type: str | None = None,
        workspace_id: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        projection: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        client_filter = self._ctx.client_id if client_id is None else client_id
        safe_query = (query or "").strip() or None
        # Narrow column projection validated against an explicit allowlist and
        # qualified with the table alias to prevent SQL injection and FTS ambiguity.
        if projection:
            validated_cols: list[str] = []
            for raw_col in projection:
                col_name = str(raw_col).strip()
                if not col_name:
                    continue
                if col_name not in _CONVERSATION_PROJECTION_COLUMNS:
                    raise InputError(f"Unsupported conversation projection column: {col_name!r}")
                validated_cols.append(f"c.{col_name}")
            select_columns = ", ".join(validated_cols) if validated_cols else "c.*"
        else:
            select_columns = "c.*"

        is_postgres = self._ctx.backend_type == BackendType.POSTGRESQL
        order_sql = " ORDER BY c.last_modified DESC, c.id ASC"
        pagination_sql = ""
        pagination_params: list[Any] = []
        if limit is not None:
            pagination_sql = " LIMIT ? OFFSET ?"
            pagination_params = [limit, offset]
        elif offset:
            pagination_sql = " LIMIT ALL OFFSET ?" if is_postgres else " LIMIT -1 OFFSET ?"
            pagination_params = [offset]

        if date_field not in {"last_modified", "created_at"}:
            raise InputError("date_field must be 'last_modified' or 'created_at'")  # noqa: TRY003

        keyword_table = self._ctx.map_table("keywords")
        use_deleted_text_search = safe_query is not None and (include_deleted or deleted_only)

        if self._ctx.backend_type == BackendType.POSTGRESQL:
            date_expr = "c.created_at" if date_field == "created_at" else "COALESCE(c.last_modified, c.created_at)"
            base_query = f"SELECT {select_columns}, 0.0 AS bm25_raw FROM conversations c WHERE TRUE"  # nosec B608 - projection is internal-only (no user input reaches it)
            params: list[Any] = []
            if safe_query:
                if use_deleted_text_search:
                    text_clause, text_params = self._conversation_deleted_text_search_clause(alias="c", query=safe_query)
                    base_query += f" AND {text_clause}"
                    params.extend(text_params)
                else:
                    tsquery = self._postgres_tsquery(safe_query)
                    if not tsquery:
                        return []
                    base_query = (
                        f"SELECT {select_columns}, ts_rank(c.conversations_fts_tsv, to_tsquery('english', ?)) AS bm25_raw "  # nosec B608 - projection is internal-only (no user input reaches it)
                        "FROM conversations c "
                        "WHERE c.conversations_fts_tsv @@ to_tsquery('english', ?)"
                    )
                    params.extend([tsquery, tsquery])

            filters, filter_params = self._build_conversation_search_filters(
                alias="c",
                client_filter=client_filter,
                include_deleted=include_deleted or deleted_only,
                deleted_only=deleted_only,
                character_id=character_id,
                character_scope=character_scope,
                state=state,
                topic_label=topic_label,
                topic_prefix=topic_prefix,
                cluster_id=cluster_id,
                keywords=keywords,
                start_date=start_date,
                end_date=end_date,
                date_expr=date_expr,
                keyword_table=keyword_table,
                keyword_deleted_literal="FALSE",
                deleted_true_literal="TRUE",
                deleted_false_literal="FALSE",
                scope_type=scope_type,
                workspace_id=workspace_id,
            )
            params.extend(filter_params)
            if filters:
                base_query += " AND " + " AND ".join(filters)
            base_query += order_sql + pagination_sql
            params.extend(pagination_params)
            cursor = self._ctx.execute_query(base_query, tuple(params), read_only=True)
            return [dict(row) for row in cursor.fetchall()]

        date_expr = "c.created_at" if date_field == "created_at" else "COALESCE(NULLIF(c.last_modified,''), c.created_at)"
        params: list[Any] = []
        filters: list[str] = []

        if safe_query:
            if use_deleted_text_search:
                text_clause, text_params = self._conversation_deleted_text_search_clause(alias="c", query=safe_query)
                filters.append(text_clause)
                params.extend(text_params)
                base_query = f"SELECT {select_columns}, 0.0 AS bm25_raw FROM conversations c WHERE 1 = 1"  # nosec B608 - projection is internal-only (no user input reaches it)
            else:
                filters.append("conversations_fts MATCH ?")
                params.append(self._sqlite_match(safe_query))
                base_query = (
                    f"SELECT {select_columns}, (bm25(conversations_fts) * -1) AS bm25_raw "  # nosec B608 - projection is internal-only (no user input reaches it)
                    "FROM conversations_fts JOIN conversations c ON conversations_fts.rowid = c.rowid "
                    "WHERE 1 = 1"
                )
        else:
            base_query = f"SELECT {select_columns}, 0.0 AS bm25_raw FROM conversations c WHERE 1 = 1"  # nosec B608 - projection is internal-only (no user input reaches it)

        extra_filters, extra_params = self._build_conversation_search_filters(
            alias="c",
            client_filter=client_filter,
            include_deleted=include_deleted or deleted_only,
            deleted_only=deleted_only,
            character_id=character_id,
            character_scope=character_scope,
            state=state,
            topic_label=topic_label,
            topic_prefix=topic_prefix,
            cluster_id=cluster_id,
            keywords=keywords,
            start_date=start_date,
            end_date=end_date,
            date_expr=date_expr,
            keyword_table=keyword_table,
            keyword_deleted_literal="0",
            deleted_true_literal="1",
            deleted_false_literal="0",
            scope_type=scope_type,
            workspace_id=workspace_id,
        )
        filters.extend(extra_filters)
        params.extend(extra_params)
        if filters:
            base_query += " AND " + " AND ".join(filters)
        base_query += order_sql + pagination_sql
        params.extend(pagination_params)

        try:
            cursor = self._ctx.execute_query(base_query, tuple(params), read_only=True)
        except CharactersRAGDBError as exc:
            literal_query = (
                self._sqlite_fts_literal_after_parse_error(safe_query, exc)
                if safe_query and not use_deleted_text_search
                else None
            )
            if literal_query is None:
                raise
            params[0] = literal_query
            cursor = self._ctx.execute_query(base_query, tuple(params), read_only=True)
        return [dict(row) for row in cursor.fetchall()]

    def search_conversations_page(
        self,
        query: str | None,
        *,
        client_id: str | None = None,
        include_deleted: bool = False,
        deleted_only: bool = False,
        character_id: int | None = None,
        character_scope: str | None = None,
        state: str | None = None,
        topic_label: str | None = None,
        topic_prefix: bool = False,
        cluster_id: str | None = None,
        keywords: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        date_field: str = "last_modified",
        order_by: str = "recency",
        limit: int = 50,
        offset: int = 0,
        as_of: datetime | None = None,
        half_life_days: float = 14.0,
        bm25_weight: float = 0.65,
        recency_weight: float = 0.35,
        scope_type: str | None = None,
        workspace_id: str | None = None,
        search_in: Sequence[str] | str | None = None,
    ) -> tuple[list[dict[str, Any]], int, float]:
        """Return one page of the owner's conversations, the total match count and the top title score.

        ``search_in`` selects what ``query`` is matched against: ``title`` (the
        default), ``content`` (the text of live messages) or both. With
        ``content``, title matches rank ahead of content-only matches and each
        row gains ``matched_in``, ``match_message_id`` and ``match_snippet``.
        Content search covers live conversations only: with ``include_deleted``
        or ``deleted_only`` the query stays a title, topic and state text search.
        """
        client_filter = self._ctx.client_id if client_id is None else client_id
        safe_query = (query or "").strip() or None

        if date_field not in {"last_modified", "created_at"}:
            raise InputError("date_field must be 'last_modified' or 'created_at'")  # noqa: TRY003

        search_fields = self._normalize_conversation_search_fields(search_in)
        normalized_order = self._normalize_conversation_search_order(order_by)
        as_of_dt = as_of or datetime.now(timezone.utc)
        if as_of_dt.tzinfo is None:
            as_of_dt = as_of_dt.replace(tzinfo=timezone.utc)
        else:
            as_of_dt = as_of_dt.astimezone(timezone.utc)

        normalized_limit = max(1, int(limit))
        normalized_offset = max(0, int(offset))
        bm25_weight = max(bm25_weight or 0.0, 0.0)
        recency_weight = max(recency_weight or 0.0, 0.0)
        total_weight = bm25_weight + recency_weight
        if total_weight <= 0:
            normalized_bm25_weight = 0.65
            normalized_recency_weight = 0.35
        else:
            normalized_bm25_weight = bm25_weight / total_weight
            normalized_recency_weight = recency_weight / total_weight

        keyword_table = self._ctx.map_table("keywords")
        use_deleted_text_search = safe_query is not None and (include_deleted or deleted_only)
        # The query to match against message text, or None when content search does not apply.
        content_query = safe_query if "content" in search_fields and not use_deleted_text_search else None
        use_content_search = content_query is not None
        match_joins = ""
        match_join_params: list[Any] = []
        if content_query is not None:
            resolved_joins = self._conversation_content_search_joins(
                content_query,
                fields=search_fields,
                client_filter=client_filter,
            )
            if resolved_joins is None:
                return [], 0, 0.0
            match_joins, match_join_params = resolved_joins

        if self._ctx.backend_type == BackendType.POSTGRESQL:
            date_expr = "c.created_at" if date_field == "created_at" else "COALESCE(c.last_modified, c.created_at)"
            bm25_expr = "0.0"
            where_clauses = ["TRUE"]
            base_params: list[Any] = []
            count_params: list[Any] = []
            if safe_query and not use_content_search:
                if use_deleted_text_search:
                    text_clause, text_params = self._conversation_deleted_text_search_clause(
                        alias="c",
                        query=safe_query,
                    )
                    where_clauses.append(text_clause)
                    base_params.extend(text_params)
                    count_params.extend(text_params)
                else:
                    tsquery = self._postgres_tsquery(safe_query)
                    if not tsquery:
                        return [], 0, 0.0
                    bm25_expr = "ts_rank(c.conversations_fts_tsv, to_tsquery('english', ?))"
                    base_params.append(tsquery)
                    where_clauses.append("c.conversations_fts_tsv @@ to_tsquery('english', ?)")
                    base_params.append(tsquery)
                    count_params.append(tsquery)

            extra_filters, extra_params = self._build_conversation_search_filters(
                alias="c",
                client_filter=client_filter,
                include_deleted=include_deleted or deleted_only,
                deleted_only=deleted_only,
                character_id=character_id,
                character_scope=character_scope,
                scope_type=scope_type,
                workspace_id=workspace_id,
                state=state,
                topic_label=topic_label,
                topic_prefix=topic_prefix,
                cluster_id=cluster_id,
                keywords=keywords,
                start_date=start_date,
                end_date=end_date,
                date_expr=date_expr,
                keyword_table=keyword_table,
                keyword_deleted_literal="FALSE",
                deleted_true_literal="TRUE",
                deleted_false_literal="FALSE",
            )
            where_clauses.extend(extra_filters)
            base_params.extend(extra_params)
            count_params.extend(extra_params)
            topic_sort_expr = "NULLIF(LOWER(BTRIM(c.topic_label)), '')"
            recency_expr = (
                "CASE WHEN sort_timestamp IS NULL OR ? <= 0 THEN 0.0 "
                "ELSE EXP(-GREATEST(EXTRACT(EPOCH FROM (?::timestamptz - sort_timestamp)) / 86400.0, 0.0) / ?) END"
            )
            from_clause = "conversations c"
        else:
            date_expr = "c.created_at" if date_field == "created_at" else "COALESCE(NULLIF(c.last_modified,''), c.created_at)"
            bm25_expr = "0.0"
            where_clauses = ["1 = 1"]
            base_params = []
            count_params = []
            if safe_query and not use_content_search:
                if use_deleted_text_search:
                    text_clause, text_params = self._conversation_deleted_text_search_clause(
                        alias="c",
                        query=safe_query,
                    )
                    where_clauses.append(text_clause)
                    base_params.extend(text_params)
                    count_params.extend(text_params)
                else:
                    bm25_expr = "(bm25(conversations_fts) * -1)"
                    where_clauses.append("conversations_fts MATCH ?")
                    base_params.append(self._sqlite_match(safe_query))
                    count_params.append(base_params[-1])

            extra_filters, extra_params = self._build_conversation_search_filters(
                alias="c",
                client_filter=client_filter,
                include_deleted=include_deleted or deleted_only,
                deleted_only=deleted_only,
                character_id=character_id,
                character_scope=character_scope,
                scope_type=scope_type,
                workspace_id=workspace_id,
                state=state,
                topic_label=topic_label,
                topic_prefix=topic_prefix,
                cluster_id=cluster_id,
                keywords=keywords,
                start_date=start_date,
                end_date=end_date,
                date_expr=date_expr,
                keyword_table=keyword_table,
                keyword_deleted_literal="0",
                deleted_true_literal="1",
                deleted_false_literal="0",
            )
            where_clauses.extend(extra_filters)
            base_params.extend(extra_params)
            count_params.extend(extra_params)
            topic_sort_expr = "NULLIF(LOWER(TRIM(c.topic_label)), '')"
            recency_expr = (
                "CASE WHEN sort_timestamp IS NULL OR ? <= 0 THEN 0.0 "
                "ELSE exp(-MAX(julianday(?) - julianday(sort_timestamp), 0.0) / ?) END"
            )
            from_clause = (
                "conversations_fts JOIN conversations c ON conversations_fts.rowid = c.rowid"
                if safe_query and not use_deleted_text_search and not use_content_search
                else "conversations c"
            )

        match_columns = ""
        if use_content_search:
            # Both backends expose the same title_hits/content_hits joins, so the
            # outer query is shared. Join parameters precede the WHERE parameters.
            searches_title = "title" in search_fields
            match_clause = "content_hits.conversation_id IS NOT NULL"
            if searches_title:
                match_clause = f"(title_hits.conv_key IS NOT NULL OR {match_clause})"
                bm25_expr = "COALESCE(title_hits.title_score, 0.0)"
            title_match_expr = (
                "CASE WHEN title_hits.conv_key IS NOT NULL THEN 1 ELSE 0 END" if searches_title else "0"
            )
            match_columns = (
                f", {title_match_expr} AS title_match, "
                "CASE WHEN content_hits.conversation_id IS NOT NULL THEN 1 ELSE 0 END AS content_match, "
                "content_hits.match_ref AS match_message_ref"
            )
            from_clause = f"conversations c {match_joins}"
            where_clauses.append(match_clause)
            base_params = [*match_join_params, *base_params]
            count_params = [*match_join_params, *count_params]

        base_query = (
            "SELECT c.*, "
            f"{date_expr} AS sort_timestamp, "
            f"{topic_sort_expr} AS topic_sort_key, "
            f"{bm25_expr} AS bm25_raw"
            f"{match_columns} "
            f"FROM {from_clause} "  # nosec B608
            f"WHERE {' AND '.join(where_clauses)}"
        )  # nosec B608
        count_query = (
            "SELECT COUNT(*) AS total "
            f"FROM {from_clause} "  # nosec B608
            f"WHERE {' AND '.join(where_clauses)}"
        )  # nosec B608

        needs_global_bm25 = (
            safe_query is not None
            and not use_deleted_text_search
            and normalized_order in {"bm25", "hybrid", "topic"}
        )
        try:
            count_cursor = self._ctx.execute_query(count_query, tuple(count_params), read_only=True)
            count_row = count_cursor.fetchone()
        except CharactersRAGDBError as exc:
            # Content search resolved its MATCH expressions up front, so it never retries here.
            literal_query = (
                self._sqlite_fts_literal_after_parse_error(safe_query, exc)
                if self._ctx.backend_type == BackendType.SQLITE
                and safe_query
                and not use_deleted_text_search
                and not use_content_search
                else None
            )
            if literal_query is None:
                logger.error("Error counting paged conversation search rows: {}", exc)
                raise
            # Count, global rank, and page rows must all search the same literal.
            count_params[0] = base_params[0] = literal_query
            count_cursor = self._ctx.execute_query(count_query, tuple(count_params), read_only=True)
            count_row = count_cursor.fetchone()

        if count_row is None:
            return [], 0, 0.0

        try:
            total = int(count_row[0] or 0)
        except _CHACHA_NONCRITICAL_EXCEPTIONS:
            total = int(count_row.get("total") or count_row.get("count") or 0)

        max_bm25 = 0.0
        if total > 0 and needs_global_bm25:
            if self._ctx.backend_type == BackendType.POSTGRESQL:
                max_query = (
                    f"WITH candidate_rows AS ({base_query}) "  # nosec B608
                    "SELECT COALESCE(MAX(bm25_raw), 0.0) AS max_bm25 FROM candidate_rows"
                )
                max_params = list(base_params)
            else:
                max_query = (
                    f"WITH candidate_rows AS ({base_query}) "  # nosec B608
                    "SELECT bm25_raw FROM candidate_rows "
                    "ORDER BY bm25_raw DESC, sort_timestamp DESC, id ASC LIMIT 1"
                )
                max_params = list(base_params)

            try:
                max_cursor = self._ctx.execute_query(max_query, tuple(max_params), read_only=True)
                max_row = max_cursor.fetchone()
            except CharactersRAGDBError as exc:
                logger.error("Error fetching paged conversation search max bm25: {}", exc)
                raise

            if max_row is not None:
                try:
                    max_bm25 = float(max_row[0] or 0.0)
                except _CHACHA_NONCRITICAL_EXCEPTIONS:
                    max_bm25 = float(max_row.get("max_bm25") or max_row.get("bm25_raw") or 0.0)

        if total == 0:
            return [], 0, max_bm25

        page_params = list(base_params)
        page_params.extend([half_life_days, as_of_dt.isoformat(), half_life_days, max_bm25, max_bm25])

        # A chat named after the query outranks one that only mentions it, in every ordering.
        title_first = "title_match DESC, " if use_content_search else ""
        if normalized_order == "bm25" and safe_query:
            order_clause = f"{title_first}bm25_norm DESC, sort_timestamp DESC, id ASC"
        elif normalized_order == "topic":
            if safe_query:
                order_clause = (
                    "topic_sort_is_null ASC, topic_sort_key ASC, "
                    f"{title_first}bm25_norm DESC, recency_score DESC, id ASC"
                )
            else:
                order_clause = "topic_sort_is_null ASC, topic_sort_key ASC, recency_score DESC, id ASC"
        elif normalized_order == "hybrid" and safe_query:
            order_clause = f"{title_first}((bm25_norm * ?) + (recency_score * ?)) DESC, sort_timestamp DESC, id ASC"
            page_params.extend([normalized_bm25_weight, normalized_recency_weight])
        else:
            order_clause = f"{title_first}recency_score DESC, sort_timestamp DESC, id ASC"

        page_params.extend([normalized_limit, normalized_offset])
        page_query = (
            f"WITH candidate_rows AS ({base_query}), "  # nosec B608
            "scored_rows AS ("
            "SELECT candidate_rows.*, "
            f"{recency_expr} AS recency_score, "
            "CASE WHEN topic_sort_key IS NULL THEN 1 ELSE 0 END AS topic_sort_is_null, "
            "CASE WHEN ? > 0 THEN bm25_raw / ? ELSE 0.0 END AS bm25_norm "
            "FROM candidate_rows"
            ") "
            "SELECT * FROM scored_rows "
            f"ORDER BY {order_clause} LIMIT ? OFFSET ?"
        )  # nosec B608

        try:
            cursor = self._ctx.execute_query(page_query, tuple(page_params), read_only=True)
            rows = [dict(row) for row in cursor.fetchall()]
            if content_query is not None:
                self._attach_conversation_match_details(rows, content_query)
        except CharactersRAGDBError as exc:
            logger.error("Error fetching paged conversation search rows: {}", exc)
            raise

        return rows, total, max_bm25
