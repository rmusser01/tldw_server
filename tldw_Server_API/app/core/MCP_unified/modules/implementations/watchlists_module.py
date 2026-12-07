"""Watchlists Module for Unified MCP.

Exposes per-user Watchlists management (watchlists, groups, and tags; Task 4
extends this module with sources/feeds and scraped items) through BaseModule.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
import contextlib
import json
import os
from pathlib import Path
import re
from typing import Any, TypeVar

from loguru import logger

from ....config import load_comprehensive_config
from ....DB_Management.backends.base import (
    BackendType,
    DatabaseConfig,
    DatabaseError as _DatabaseError,
    UniqueConstraintError,
)
from ....DB_Management.backends.sqlite_backend import SQLiteBackend
from ....DB_Management.content_backend import load_content_db_settings
from ....DB_Management.db_path_utils import DatabasePaths
from ....DB_Management.Watchlists_DB import (
    GroupRow,
    TagRow,
    WatchlistRow,
    WatchlistsDatabase,
)
from ....exceptions import InvalidStoragePathError, StorageUnavailableError
from ....Watchlists.source_validation import SourceValidationError, validate_group_parent
from ..base import BaseModule, create_tool_definition
from ..disk_space import get_free_disk_space_gb

T = TypeVar("T")

_AUTH_USER_ERROR = "Authenticated numeric user_id is required for Watchlists access"

_VALID_WATCHLIST_DOMAINS = frozenset(
    {"general", "news", "cti_osint", "sports", "culture", "creator"}
)
_VALID_WATCHLIST_STATUSES = frozenset({"active", "paused", "archived"})
_VALID_WATCHLIST_PRIORITIES = frozenset({"low", "medium", "high", "critical"})

_WATCHLIST_MUTABLE_FIELDS = (
    "name",
    "description",
    "objective",
    "domain",
    "status",
    "priority",
    "tags",
)
_GROUP_MUTABLE_FIELDS = ("name", "description", "parent_group_id")

_DEFAULT_RESTORE_WINDOW_SECONDS = 604800
_DEFAULT_SOURCE_UNDO_WINDOW_SECONDS = 86400
_MIN_RESTORE_WINDOW_SECONDS = 60
_MAX_RESTORE_WINDOW_SECONDS = 2592000

_SAFE_ERROR_CODE_RE = re.compile(r"[A-Za-z0-9_.:-]{1,128}")

_WATCHLISTS_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    json.JSONDecodeError,
)


def _make_tool(
    name: str,
    description: str,
    properties: dict[str, Any],
    *,
    required: list[str] | None = None,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    tool = create_tool_definition(
        name=name,
        description=description,
        parameters={
            "properties": properties,
            "required": required or [],
        },
        metadata=metadata,
    )
    tool["inputSchema"]["additionalProperties"] = False
    return tool


def _validate_positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _validate_int_range(
    value: Any,
    field: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        if maximum is not None:
            raise ValueError(f"{field} must be {minimum}..{maximum}")
        raise ValueError(f"{field} must be >= {minimum}")
    return value


def _validate_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean")
    return value


def _validate_non_empty_str(
    value: Any,
    field: str,
    *,
    max_len: int | None = None,
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a non-empty string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field} must be a non-empty string")
    if max_len is not None and len(cleaned) > max_len:
        raise ValueError(f"{field} must be <= {max_len} chars")
    return cleaned


def _validate_optional_str(
    value: Any,
    field: str,
    *,
    max_len: int | None = None,
    allow_none: bool = True,
) -> str | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field} must be a string")
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    if max_len is not None and len(value) > max_len:
        raise ValueError(f"{field} must be <= {max_len} chars")
    return value


def _validate_enum(value: Any, field: str, allowed: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        opts = ", ".join(sorted(allowed))
        raise ValueError(f"{field} must be one of: {opts}")
    return value


def _validate_tags(value: Any, *, field: str = "tags") -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of strings")
    if len(value) > 100:
        raise ValueError(f"{field} must contain <= 100 items")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field} items must be non-empty strings")
        stripped = item.strip()
        if len(stripped) > 100:
            raise ValueError(f"each item in {field} must be <= 100 chars")
        cleaned.append(stripped)
    return cleaned


def _check_allowed_keys(arguments: dict[str, Any], allowed_keys: frozenset[str]) -> None:
    unknown = sorted(set(arguments) - allowed_keys)
    if unknown:
        raise ValueError(f"unknown arguments: {', '.join(unknown)}")


class WatchlistsModule(BaseModule):
    """Watchlists management module for Unified MCP."""

    async def on_initialize(self) -> None:
        logger.info(f"Initializing Watchlists module: {self.name}")

    async def on_shutdown(self) -> None:
        logger.info(f"Shutting down Watchlists module: {self.name}")

    async def check_health(self) -> dict[str, bool]:
        checks = {
            "initialized": True,
            "driver_available": WatchlistsDatabase is not None,
            "disk_space": False,
        }
        try:
            try:
                from tldw_Server_API.app.core.Utils.Utils import get_project_root

                base = Path(get_project_root())
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
                base = Path(__file__).resolve().parents[5]
            free_gb = get_free_disk_space_gb(base)
            checks["disk_space"] = free_gb > 1
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            checks["disk_space"] = False
        return checks

    # ------------------------------------------------------------------
    # Tool definitions
    # ------------------------------------------------------------------

    @staticmethod
    def _watchlist_tools() -> list[dict[str, Any]]:
        read_meta = {"category": "retrieval", "readOnlyHint": True, "auth_required": True}
        write_meta = {"category": "management", "auth_required": True}
        return [
            _make_tool(
                name="watchlists.list",
                description="List the authenticated user's watchlists with optional summaries.",
                properties={
                    "status": {"type": "string", "enum": ["active", "paused", "archived"]},
                    "include_deleted": {"type": "boolean", "default": False},
                    "include_summary": {"type": "boolean", "default": True},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 50},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                },
                metadata=dict(read_meta),
            ),
            _make_tool(
                name="watchlists.get",
                description="Get a single watchlist by ID with optional summary counts.",
                properties={
                    "watchlist_id": {"type": "integer", "minimum": 1},
                    "include_summary": {"type": "boolean", "default": True},
                    "include_deleted": {"type": "boolean", "default": False},
                },
                required=["watchlist_id"],
                metadata=dict(read_meta),
            ),
            _make_tool(
                name="watchlists.create",
                description="Create a new watchlist container.",
                properties={
                    "name": {"type": "string", "minLength": 1, "maxLength": 200},
                    "description": {"type": ["string", "null"]},
                    "objective": {"type": ["string", "null"]},
                    "domain": {
                        "type": "string",
                        "enum": ["general", "news", "cti_osint", "sports", "culture", "creator"],
                        "default": "general",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["active", "paused", "archived"],
                        "default": "active",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "critical"],
                        "default": "medium",
                    },
                    "tags": {"type": "array", "items": {"type": "string"}, "default": []},
                },
                required=["name"],
                metadata=dict(write_meta),
            ),
            _make_tool(
                name="watchlists.update",
                description="Update fields on an existing watchlist.",
                properties={
                    "watchlist_id": {"type": "integer", "minimum": 1},
                    "name": {"type": "string", "minLength": 1, "maxLength": 200},
                    "description": {"type": ["string", "null"]},
                    "objective": {"type": ["string", "null"]},
                    "domain": {
                        "type": "string",
                        "enum": ["general", "news", "cti_osint", "sports", "culture", "creator"],
                    },
                    "status": {"type": "string", "enum": ["active", "paused", "archived"]},
                    "priority": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                required=["watchlist_id"],
                metadata=dict(write_meta),
            ),
            _make_tool(
                name="watchlists.delete",
                description="Reversibly soft-delete a watchlist within a configurable restore window.",
                properties={
                    "watchlist_id": {"type": "integer", "minimum": 1},
                    "restore_window_seconds": {
                        "type": "integer",
                        "minimum": _MIN_RESTORE_WINDOW_SECONDS,
                        "maximum": _MAX_RESTORE_WINDOW_SECONDS,
                    },
                },
                required=["watchlist_id"],
                metadata=dict(write_meta),
            ),
            _make_tool(
                name="watchlists.restore",
                description="Restore a soft-deleted watchlist before its restore window expires.",
                properties={
                    "watchlist_id": {"type": "integer", "minimum": 1},
                },
                required=["watchlist_id"],
                metadata=dict(write_meta),
            ),
        ]

    @staticmethod
    def _group_and_tag_tools() -> list[dict[str, Any]]:
        read_meta = {"category": "retrieval", "readOnlyHint": True, "auth_required": True}
        write_meta = {"category": "management", "auth_required": True}
        return [
            _make_tool(
                name="watchlists.groups.list",
                description="List the authenticated user's source groups.",
                properties={
                    "q": {"type": ["string", "null"], "maxLength": 500},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 50},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                },
                metadata=dict(read_meta),
            ),
            _make_tool(
                name="watchlists.groups.create",
                description="Create a source group (idempotent by name for the current user).",
                properties={
                    "name": {"type": "string", "minLength": 1, "maxLength": 200},
                    "description": {"type": ["string", "null"]},
                    "parent_group_id": {"type": ["integer", "null"], "minimum": 1},
                },
                required=["name"],
                metadata=dict(write_meta),
            ),
            _make_tool(
                name="watchlists.groups.update",
                description="Update a source group's name, description, or parent group (pass null to clear parent).",
                properties={
                    "group_id": {"type": "integer", "minimum": 1},
                    "name": {"type": "string", "minLength": 1, "maxLength": 200},
                    "description": {"type": "string", "maxLength": 5000},
                    "parent_group_id": {"type": ["integer", "null"], "minimum": 1},
                },
                required=["group_id"],
                metadata=dict(write_meta),
            ),
            _make_tool(
                name="watchlists.groups.delete",
                description="Permanently delete a source group record without deleting its sources.",
                properties={
                    "group_id": {"type": "integer", "minimum": 1},
                },
                required=["group_id"],
                metadata={"category": "management", "auth_required": True, "destructiveHint": True},
            ),
            _make_tool(
                name="watchlists.tags.list",
                description="List the authenticated user's source tags.",
                properties={
                    "q": {"type": ["string", "null"], "maxLength": 200},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 50},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                },
                metadata=dict(read_meta),
            ),
        ]

    async def get_tools(self) -> list[dict[str, Any]]:
        return [
            *self._watchlist_tools(),
            *self._group_and_tag_tools(),
        ]

    # ------------------------------------------------------------------
    # Argument validation
    # ------------------------------------------------------------------

    def _validate_watchlists_list(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(
            arguments,
            frozenset({"status", "include_deleted", "include_summary", "limit", "offset"}),
        )
        if arguments.get("status") is not None:
            _validate_enum(arguments["status"], "status", _VALID_WATCHLIST_STATUSES)
        if arguments.get("include_deleted") is not None:
            _validate_bool(arguments["include_deleted"], "include_deleted")
        if arguments.get("include_summary") is not None:
            _validate_bool(arguments["include_summary"], "include_summary")
        if arguments.get("limit") is not None:
            _validate_int_range(arguments["limit"], "limit", minimum=1, maximum=100)
        if arguments.get("offset") is not None:
            _validate_int_range(arguments["offset"], "offset", minimum=0)

    def _validate_watchlists_get(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(
            arguments,
            frozenset({"watchlist_id", "include_summary", "include_deleted"}),
        )
        _validate_positive_int(arguments.get("watchlist_id"), "watchlist_id")
        if arguments.get("include_summary") is not None:
            _validate_bool(arguments["include_summary"], "include_summary")
        if arguments.get("include_deleted") is not None:
            _validate_bool(arguments["include_deleted"], "include_deleted")

    def _validate_watchlists_create(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(
            arguments,
            frozenset({"name", "description", "objective", "domain", "status", "priority", "tags"}),
        )
        _validate_non_empty_str(arguments.get("name"), "name", max_len=200)
        if "description" in arguments:
            _validate_optional_str(arguments["description"], "description")
        if "objective" in arguments:
            _validate_optional_str(arguments["objective"], "objective")
        if arguments.get("domain") is not None:
            _validate_enum(arguments["domain"], "domain", _VALID_WATCHLIST_DOMAINS)
        if arguments.get("status") is not None:
            _validate_enum(arguments["status"], "status", _VALID_WATCHLIST_STATUSES)
        if arguments.get("priority") is not None:
            _validate_enum(arguments["priority"], "priority", _VALID_WATCHLIST_PRIORITIES)
        if arguments.get("tags") is not None:
            _validate_tags(arguments["tags"])

    def _validate_watchlists_update(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(
            arguments,
            frozenset(
                {"watchlist_id", "name", "description", "objective", "domain", "status", "priority", "tags"}
            ),
        )
        _validate_positive_int(arguments.get("watchlist_id"), "watchlist_id")
        if not any(field in arguments for field in _WATCHLIST_MUTABLE_FIELDS):
            raise ValueError("At least one field to update must be provided")
        if "name" in arguments:
            _validate_non_empty_str(arguments["name"], "name", max_len=200)
        if "description" in arguments:
            _validate_optional_str(arguments["description"], "description")
        if "objective" in arguments:
            _validate_optional_str(arguments["objective"], "objective")
        if "domain" in arguments:
            _validate_enum(arguments["domain"], "domain", _VALID_WATCHLIST_DOMAINS)
        if "status" in arguments:
            _validate_enum(arguments["status"], "status", _VALID_WATCHLIST_STATUSES)
        if "priority" in arguments:
            _validate_enum(arguments["priority"], "priority", _VALID_WATCHLIST_PRIORITIES)
        if "tags" in arguments:
            _validate_tags(arguments["tags"])

    def _validate_watchlists_delete(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(arguments, frozenset({"watchlist_id", "restore_window_seconds"}))
        _validate_positive_int(arguments.get("watchlist_id"), "watchlist_id")
        if arguments.get("restore_window_seconds") is not None:
            _validate_int_range(
                arguments["restore_window_seconds"],
                "restore_window_seconds",
                minimum=_MIN_RESTORE_WINDOW_SECONDS,
                maximum=_MAX_RESTORE_WINDOW_SECONDS,
            )

    def _validate_watchlists_restore(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(arguments, frozenset({"watchlist_id"}))
        _validate_positive_int(arguments.get("watchlist_id"), "watchlist_id")

    def _validate_groups_list(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(arguments, frozenset({"q", "limit", "offset"}))
        if arguments.get("q") is not None:
            _validate_optional_str(arguments["q"], "q", max_len=500)
        if arguments.get("limit") is not None:
            _validate_int_range(arguments["limit"], "limit", minimum=1, maximum=100)
        if arguments.get("offset") is not None:
            _validate_int_range(arguments["offset"], "offset", minimum=0)

    def _validate_groups_create(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(arguments, frozenset({"name", "description", "parent_group_id"}))
        _validate_non_empty_str(arguments.get("name"), "name", max_len=200)
        if "description" in arguments:
            _validate_optional_str(arguments["description"], "description")
        if arguments.get("parent_group_id") is not None:
            _validate_positive_int(arguments["parent_group_id"], "parent_group_id")

    def _validate_groups_update(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(
            arguments,
            frozenset({"group_id", "name", "description", "parent_group_id"}),
        )
        _validate_positive_int(arguments.get("group_id"), "group_id")
        if not any(field in arguments for field in _GROUP_MUTABLE_FIELDS):
            raise ValueError("At least one field to update must be provided")
        if "name" in arguments:
            _validate_non_empty_str(arguments["name"], "name", max_len=200)
        if "description" in arguments:
            _validate_optional_str(
                arguments["description"],
                "description",
                max_len=5000,
                allow_none=False,
            )
        if arguments.get("parent_group_id") is not None:
            _validate_positive_int(arguments["parent_group_id"], "parent_group_id")

    def _validate_groups_delete(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(arguments, frozenset({"group_id"}))
        _validate_positive_int(arguments.get("group_id"), "group_id")

    def _validate_tags_list(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(arguments, frozenset({"q", "limit", "offset"}))
        if arguments.get("q") is not None:
            _validate_optional_str(arguments["q"], "q", max_len=200)
        if arguments.get("limit") is not None:
            _validate_int_range(arguments["limit"], "limit", minimum=1, maximum=100)
        if arguments.get("offset") is not None:
            _validate_int_range(arguments["offset"], "offset", minimum=0)

    def _validators(self) -> dict[str, Callable[[dict[str, Any]], None]]:
        return {
            "watchlists.list": self._validate_watchlists_list,
            "watchlists.get": self._validate_watchlists_get,
            "watchlists.create": self._validate_watchlists_create,
            "watchlists.update": self._validate_watchlists_update,
            "watchlists.delete": self._validate_watchlists_delete,
            "watchlists.restore": self._validate_watchlists_restore,
            "watchlists.groups.list": self._validate_groups_list,
            "watchlists.groups.create": self._validate_groups_create,
            "watchlists.groups.update": self._validate_groups_update,
            "watchlists.groups.delete": self._validate_groups_delete,
            "watchlists.tags.list": self._validate_tags_list,
        }

    def validate_tool_arguments(self, tool_name: str, arguments: dict[str, Any]) -> None:
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")
        validator = self._validators().get(tool_name)
        if validator is None:
            raise ValueError(f"Unknown tool: {tool_name}")
        validator(arguments)

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def _handlers(self) -> dict[str, Callable[[dict[str, Any], Any], Any]]:
        return {
            "watchlists.list": self._list_watchlists,
            "watchlists.get": self._get_watchlist,
            "watchlists.create": self._create_watchlist,
            "watchlists.update": self._update_watchlist,
            "watchlists.delete": self._delete_watchlist,
            "watchlists.restore": self._restore_watchlist,
            "watchlists.groups.list": self._list_groups,
            "watchlists.groups.create": self._create_group,
            "watchlists.groups.update": self._update_group,
            "watchlists.groups.delete": self._delete_group,
            "watchlists.tags.list": self._list_tags,
        }

    async def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        context: Any = None,
    ) -> Any:
        raw_args = {} if arguments is None else arguments
        args = self.sanitize_input(raw_args)
        try:
            self.validate_tool_arguments(tool_name, args)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid arguments for {tool_name}: {exc}") from exc

        self._require_user_id(context)
        handler = self._handlers().get(tool_name)
        if handler is None:
            raise ValueError(f"Unknown tool: {tool_name}")
        return await handler(args, context)

    # ------------------------------------------------------------------
    # Context, DB lifecycle, and config helpers
    # ------------------------------------------------------------------

    def _require_user_id(self, context: Any) -> int:
        if context is None:
            raise ValueError(_AUTH_USER_ERROR)
        raw_uid = getattr(context, "user_id", None)
        if raw_uid is None or isinstance(raw_uid, bool):
            raise ValueError(_AUTH_USER_ERROR)
        if isinstance(raw_uid, int):
            uid = raw_uid
        elif isinstance(raw_uid, str):
            token = raw_uid.strip()
            if not token or not token.isascii() or not token.isdigit():
                raise ValueError(_AUTH_USER_ERROR)
            uid = int(token)
        else:
            raise ValueError(_AUTH_USER_ERROR)
        if uid < 1:
            raise ValueError(_AUTH_USER_ERROR)
        return uid

    @staticmethod
    def _resolve_tenant_id(context: Any | None) -> str:
        metadata = getattr(context, "metadata", None)
        if not isinstance(metadata, Mapping):
            return "default"
        for key in ("tenant_id", "org_id"):
            raw = metadata.get(key)
            if raw is None or isinstance(raw, (bool, dict, list, tuple, set)):
                continue
            text = str(raw).strip()
            if text:
                return text
        return "default"

    @staticmethod
    def _is_postgres_content_backend() -> bool:
        backend_mode_env = (os.getenv("TLDW_CONTENT_DB_BACKEND") or "").strip().lower()
        if backend_mode_env in {"postgres", "postgresql"}:
            return True
        if backend_mode_env in {"sqlite", "sqlite3"}:
            return False
        try:
            parser = load_comprehensive_config()
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            parser = None
        if parser is not None:
            try:
                content_settings = load_content_db_settings(parser)
                return content_settings.backend_type == BackendType.POSTGRESQL
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
                return False
        return False

    def _open_db(self, context: Any) -> tuple[WatchlistsDatabase, bool]:
        user_id = self._require_user_id(context)
        if self._is_postgres_content_backend():
            db = WatchlistsDatabase.for_user(user_id)
            db.ensure_schema_once()
            return db, False

        db_paths = getattr(context, "db_paths", None)
        raw_media_path = db_paths.get("media") if isinstance(db_paths, Mapping) else None
        media_path = str(raw_media_path).strip() if raw_media_path else ""
        if not media_path:
            try:
                media_path = str(DatabasePaths.get_media_db_path(user_id))
            except (InvalidStoragePathError, StorageUnavailableError, ValueError) as exc:
                logger.debug("Failed to resolve media DB path: {}", type(exc).__name__)
                raise ValueError("watchlists_storage_unavailable") from None

        # Instantiate an owner-managed per-call SQLiteBackend (isolated from the
        # global factory registry) so _close_db can safely close its pool in
        # finally without poisoning subsequent or concurrent requests.
        backend = SQLiteBackend(
            DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=media_path)
        )
        try:
            db = WatchlistsDatabase(user_id=user_id, backend=backend)
        except Exception:
            with contextlib.suppress(*_WATCHLISTS_NONCRITICAL_EXCEPTIONS):
                backend.get_pool().close_all()
            raise
        return db, True

    def _close_db(self, db: WatchlistsDatabase | None, owns_backend: bool) -> None:
        if not owns_backend or db is None:
            return
        try:
            backend = getattr(db, "backend", None)
            if backend is not None:
                pool = backend.get_pool()
                if pool is not None:
                    pool.close_all()
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            logger.debug("Failed to close Watchlists DB connections; details redacted")

    def _config_int_clamped(self, key: str, default: int, *, minimum: int, maximum: int) -> int:
        settings_map = getattr(self.config, "settings", None) or {}
        raw = settings_map.get(key, default)
        if raw is None or isinstance(raw, bool):
            return default
        try:
            parsed = int(raw)
        except (TypeError, ValueError):
            return default
        return max(minimum, min(maximum, parsed))

    def _default_restore_window_seconds(self) -> int:
        return self._config_int_clamped(
            "default_restore_window_seconds",
            _DEFAULT_RESTORE_WINDOW_SECONDS,
            minimum=_MIN_RESTORE_WINDOW_SECONDS,
            maximum=_MAX_RESTORE_WINDOW_SECONDS,
        )

    def _default_source_undo_window_seconds(self) -> int:
        return self._config_int_clamped(
            "default_source_undo_window_seconds",
            _DEFAULT_SOURCE_UNDO_WINDOW_SECONDS,
            minimum=_MIN_RESTORE_WINDOW_SECONDS,
            maximum=_MAX_RESTORE_WINDOW_SECONDS,
        )

    @staticmethod
    def _sanitize_key_error(exc: KeyError) -> str:
        raw = str(exc.args[0]).strip() if exc.args else ""
        if raw and _SAFE_ERROR_CODE_RE.fullmatch(raw):
            return raw
        return "resource_not_found"

    def _run_db_sync(
        self,
        context: Any,
        operation: Callable[[WatchlistsDatabase], T],
    ) -> T:
        db: WatchlistsDatabase | None = None
        owns_backend = False
        try:
            try:
                db, owns_backend = self._open_db(context)
            except (_DatabaseError, RuntimeError) as exc:
                logger.debug("Failed to open Watchlists DB: {}", type(exc).__name__)
                raise ValueError("watchlists_storage_unavailable") from None
            return operation(db)
        except SourceValidationError as exc:
            raise ValueError(str(exc)) from None
        except KeyError as exc:
            raise ValueError(self._sanitize_key_error(exc)) from None
        except UniqueConstraintError:
            raise ValueError("resource_conflict") from None
        except _DatabaseError as exc:
            logger.debug("Watchlists database error: {}", type(exc).__name__)
            raise ValueError("watchlists_database_error") from None
        finally:
            if db is not None:
                self._close_db(db, owns_backend)

    # ------------------------------------------------------------------
    # Serialization & pagination helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _paginated_response(
        items: list[dict[str, Any]],
        *,
        total: int,
        offset: int,
    ) -> dict[str, Any]:
        consumed = offset + len(items)
        has_more = consumed < total
        return {
            "items": items,
            "total": total,
            "has_more": has_more,
            "next_offset": consumed if has_more else None,
        }

    @staticmethod
    def _watchlist_to_dict(
        row: WatchlistRow,
        *,
        summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tags: list[str] = []
        raw_tags = getattr(row, "tags_json", None)
        if raw_tags:
            try:
                parsed = json.loads(raw_tags)
                if isinstance(parsed, list):
                    tags = [str(tag) for tag in parsed if isinstance(tag, str)]
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
                tags = []
        data: dict[str, Any] = {
            "id": int(row.id),
            "name": row.name,
            "description": getattr(row, "description", None),
            "objective": getattr(row, "objective", None),
            "domain": getattr(row, "domain", "general"),
            "status": getattr(row, "status", "active"),
            "priority": getattr(row, "priority", "medium"),
            "tags": tags,
            "archived_at": getattr(row, "archived_at", None),
            "deleted_at": getattr(row, "deleted_at", None),
            "restore_expires_at": getattr(row, "restore_expires_at", None),
            "created_at": row.created_at,
            "updated_at": row.updated_at,
        }
        if summary is not None:
            data["summary"] = summary
        return data

    @staticmethod
    def _group_to_dict(row: GroupRow) -> dict[str, Any]:
        parent = getattr(row, "parent_group_id", None)
        return {
            "id": int(row.id),
            "name": row.name,
            "description": getattr(row, "description", None),
            "parent_group_id": int(parent) if parent is not None else None,
        }

    @staticmethod
    def _tag_to_dict(row: TagRow) -> dict[str, Any]:
        return {
            "id": int(row.id),
            "name": row.name,
        }

    # ------------------------------------------------------------------
    # Watchlists handlers
    # ------------------------------------------------------------------

    async def _list_watchlists(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        status = args.get("status")
        include_deleted = bool(args.get("include_deleted", False))
        include_summary = True if args.get("include_summary") is None else bool(args["include_summary"])
        limit = 50 if args.get("limit") is None else int(args["limit"])
        offset = 0 if args.get("offset") is None else int(args["offset"])

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            db.ensure_default_watchlist_for_unscoped_content()
            rows, total = db.list_watchlists(
                status=status,
                include_deleted=include_deleted,
                limit=limit,
                offset=offset,
            )
            summaries = (
                db.get_watchlist_summaries([int(r.id) for r in rows])
                if include_summary and rows
                else {}
            )
            items = [
                self._watchlist_to_dict(
                    row,
                    summary=summaries.get(int(row.id)) if include_summary else None,
                )
                for row in rows
            ]
            return self._paginated_response(items, total=total, offset=offset)

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _get_watchlist(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        watchlist_id = int(args["watchlist_id"])
        include_summary = True if args.get("include_summary") is None else bool(args["include_summary"])
        include_deleted = bool(args.get("include_deleted", False))

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            row = db.get_watchlist(watchlist_id, include_deleted=include_deleted)
            summary = db.get_watchlist_summaries([int(row.id)]).get(int(row.id)) if include_summary else None
            return self._watchlist_to_dict(row, summary=summary)

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _create_watchlist(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        name = str(args["name"]).strip()
        description = args.get("description")
        objective = args.get("objective")
        domain = args.get("domain") or "general"
        status = args.get("status") or "active"
        priority = args.get("priority") or "medium"
        raw_tags = args.get("tags")
        tags = [str(t).strip() for t in raw_tags] if isinstance(raw_tags, list) else []

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            row = db.create_watchlist(
                name=name,
                description=description,
                objective=objective,
                domain=domain,
                status=status,
                priority=priority,
                tags=tags,
            )
            return self._watchlist_to_dict(row)

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _update_watchlist(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        watchlist_id = int(args["watchlist_id"])
        patch: dict[str, Any] = {}
        for field in _WATCHLIST_MUTABLE_FIELDS:
            if field not in args:
                continue
            val = args[field]
            if field == "name":
                val = str(val).strip()
            elif field == "tags":
                val = [str(t).strip() for t in val]
            patch[field] = val

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            row = db.update_watchlist(watchlist_id, patch)
            return self._watchlist_to_dict(row)

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _delete_watchlist(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        watchlist_id = int(args["watchlist_id"])
        raw_window = args.get("restore_window_seconds")
        window = int(raw_window) if raw_window is not None else self._default_restore_window_seconds()

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            deleted, restore_expires_at = db.delete_watchlist(
                watchlist_id,
                restore_window_seconds=window,
            )
            return {
                "deleted": bool(deleted),
                "watchlist_id": watchlist_id,
                "restore_expires_at": restore_expires_at if deleted else None,
            }

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _restore_watchlist(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        watchlist_id = int(args["watchlist_id"])

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            row = db.restore_watchlist(watchlist_id)
            return self._watchlist_to_dict(row)

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    # ------------------------------------------------------------------
    # Groups and tags handlers
    # ------------------------------------------------------------------

    async def _list_groups(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        raw_q = args.get("q")
        q = str(raw_q).strip() or None if isinstance(raw_q, str) else None
        limit = 50 if args.get("limit") is None else int(args["limit"])
        offset = 0 if args.get("offset") is None else int(args["offset"])

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            rows, total = db.list_groups(q=q, limit=limit, offset=offset)
            items = [self._group_to_dict(row) for row in rows]
            return self._paginated_response(items, total=total, offset=offset)

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _create_group(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        name = str(args["name"]).strip()
        description = args.get("description")
        parent_group_id = args.get("parent_group_id")

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            validated_parent = validate_group_parent(
                db,
                group_id=None,
                parent_group_id=parent_group_id,
            )
            row = db.create_group(
                name=name,
                description=description,
                parent_group_id=validated_parent,
            )
            return self._group_to_dict(row)

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _update_group(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        group_id = int(args["group_id"])

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            db.get_group(group_id)
            patch: dict[str, Any] = {}
            if "name" in args:
                patch["name"] = str(args["name"]).strip()
            if "description" in args:
                patch["description"] = args["description"]
            if "parent_group_id" in args:
                patch["parent_group_id"] = validate_group_parent(
                    db,
                    group_id=group_id,
                    parent_group_id=args["parent_group_id"],
                )
            try:
                row = db.update_group(group_id, patch)
            except UniqueConstraintError:
                raise ValueError("group_name_already_exists") from None
            return self._group_to_dict(row)

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _delete_group(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        group_id = int(args["group_id"])

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            deleted = db.delete_group(group_id)
            return {"deleted": bool(deleted), "group_id": group_id}

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _list_tags(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        raw_q = args.get("q")
        q = str(raw_q).strip() or None if isinstance(raw_q, str) else None
        limit = 50 if args.get("limit") is None else int(args["limit"])
        offset = 0 if args.get("offset") is None else int(args["offset"])

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            rows, total = db.list_tags(q=q, limit=limit, offset=offset)
            items = [self._tag_to_dict(row) for row in rows]
            return self._paginated_response(items, total=total, offset=offset)

        return await asyncio.to_thread(self._run_db_sync, context, _op)
