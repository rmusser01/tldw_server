"""Watchlists Module for Unified MCP.

Exposes per-user Watchlists management (watchlists, sources/feeds, groups,
tags, and scraped items) through BaseModule.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar

from loguru import logger

from ....config import load_comprehensive_config
from ....config_sections.database import content_db_backend_env
from ....DB_Management.backends.base import (
    BackendType,
    DatabaseConfig,
    UniqueConstraintError,
)
from ....DB_Management.backends.base import (
    DatabaseError as _DatabaseError,
)
from ....DB_Management.backends.sqlite_backend import SQLiteBackend
from ....DB_Management.content_backend import load_content_db_settings
from ....DB_Management.db_path_utils import DatabasePaths
from ....DB_Management.Watchlists_DB import (
    GroupRow,
    ScrapedItemRow,
    SourceRow,
    TagRow,
    WatchlistRow,
    WatchlistsDatabase,
)
from ....exceptions import InvalidStoragePathError, StorageUnavailableError
from ....Personalization.companion_activity import (
    record_watchlist_item_updated,
    record_watchlist_source_created,
    record_watchlist_source_deleted,
    record_watchlist_source_restored,
    record_watchlist_source_updated,
)
from ....Watchlists.source_preview import (
    SourcePreviewError,
    build_source_preview,
    strip_html_to_text,
)
from ....Watchlists.source_validation import (
    ForumSourcesDisabledError,
    SourceValidationError,
    create_or_attach_source_non_clobbering,
    ensure_forum_enabled,
    normalize_and_validate_source_url,
    validate_group_parent,
    validate_http_url,
    validate_source_settings,
)
from ....Watchlists.starter_lists import (
    StarterListsUnavailableError,
    filter_and_annotate_starter_packs,
    load_starter_lists_catalog,
)
from ..base import BaseModule, create_tool_definition
from ..disk_space import get_free_disk_space_gb

T = TypeVar("T")

_AUTH_USER_ERROR = "Authenticated numeric user_id is required for Watchlists access"

_VALID_WATCHLIST_DOMAINS = frozenset(
    {"general", "news", "cti_osint", "sports", "culture", "creator"}
)
_VALID_WATCHLIST_STATUSES = frozenset({"active", "paused", "archived"})
_VALID_WATCHLIST_PRIORITIES = frozenset({"low", "medium", "high", "critical"})
_VALID_SOURCE_TYPES = frozenset({"rss", "site", "forum"})
_VALID_ITEM_MUTABLE_STATUSES = frozenset({"ingested", "filtered", "ignored", "reviewed"})
_VALID_ITEM_SORTS = frozenset(
    {
        "created_desc",
        "created_asc",
        "published_desc",
        "published_asc",
        "unread_first",
        "source_asc",
        "alert_severity_desc",
        "newest",
        "oldest",
        "unreadFirst",
    }
)

_WATCHLIST_MUTABLE_FIELDS = (
    "name",
    "description",
    "objective",
    "domain",
    "status",
    "priority",
    "tags",
)
_SOURCE_CREATE_KEYS = frozenset(
    {"name", "url", "source_type", "watchlist_id", "active", "tags", "group_ids", "settings"}
)
_SOURCE_MUTABLE_FIELDS = (
    "name",
    "url",
    "source_type",
    "active",
    "tags",
    "group_ids",
    "settings",
    "watchlist_id",
)
_GROUP_MUTABLE_FIELDS = ("name", "description", "parent_group_id")
_ITEM_MUTABLE_FIELDS = ("reviewed", "status", "queued_for_briefing")

_DEFAULT_RESTORE_WINDOW_SECONDS = 604800
_DEFAULT_SOURCE_UNDO_WINDOW_SECONDS = 86400
_MIN_RESTORE_WINDOW_SECONDS = 60
_MAX_RESTORE_WINDOW_SECONDS = 2592000
_MAX_PREVIEW_LIMIT_CAP = 20
_DEFAULT_PREVIEW_TIMEOUT_SECONDS = 8.0
_MIN_PREVIEW_TIMEOUT_SECONDS = 1.0
_MAX_PREVIEW_TIMEOUT_SECONDS = 12.0
_MAX_BULK_CREATE_CAP = 25
_MAX_SETTINGS_BYTES_DEFAULT = 16384
_MAX_SETTINGS_BYTES_CAP = 65536
_CONTENT_TRUST_UNTRUSTED = "untrusted_external"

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


def _validate_positive_int_list(value: Any, *, field: str = "group_ids") -> list[int]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of positive integers")
    if len(value) > 100:
        raise ValueError(f"{field} must contain <= 100 items")
    return [_validate_positive_int(item, f"{field} items") for item in value]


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

    def _source_tools(self) -> list[dict[str, Any]]:
        read_meta = {"category": "retrieval", "readOnlyHint": True, "auth_required": True}
        write_meta = {"category": "management", "auth_required": True}
        max_bulk = self._max_bulk_create()
        max_preview = self._max_preview_limit()
        default_preview = min(10, max_preview)

        source_item_props = {
            "name": {"type": "string", "minLength": 1, "maxLength": 200},
            "url": {"type": "string", "minLength": 1},
            "source_type": {
                "type": "string",
                "enum": ["rss", "site", "forum"],
                "default": "rss",
            },
            "watchlist_id": {"type": ["integer", "null"], "minimum": 1},
            "active": {"type": "boolean", "default": True},
            "tags": {"type": "array", "items": {"type": "string"}, "default": []},
            "group_ids": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1},
                "default": [],
            },
            "settings": {"type": ["object", "null"]},
        }

        tools = [
            _make_tool(
                name="watchlists.sources.list",
                description="List the authenticated user's watchlist sources/feeds with health fields.",
                properties={
                    "watchlist_id": {"type": ["integer", "null"], "minimum": 1},
                    "q": {"type": ["string", "null"], "maxLength": 500},
                    "tags": {"type": ["array", "null"], "items": {"type": "string"}},
                    "group_ids": {
                        "type": ["array", "null"],
                        "items": {"type": "integer", "minimum": 1},
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 50},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                },
                metadata=dict(read_meta),
            ),
            _make_tool(
                name="watchlists.sources.get",
                description="Get a single watchlist source by ID including parsed settings and health fields.",
                properties={
                    "source_id": {"type": "integer", "minimum": 1},
                },
                required=["source_id"],
                metadata=dict(read_meta),
            ),
            _make_tool(
                name="watchlists.sources.create",
                description="Create a source or non-destructively merge tags/groups/watchlist on an existing URL.",
                properties=dict(source_item_props),
                required=["name", "url"],
                metadata=dict(write_meta),
            ),
            _make_tool(
                name="watchlists.sources.create_bulk",
                description="Batch-create up to 25 sources with shared defaults and per-entry outcomes.",
                properties={
                    "sources": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": max_bulk,
                        "items": {
                            "type": "object",
                            "properties": dict(source_item_props),
                            "required": ["name", "url"],
                            "additionalProperties": False,
                        },
                    },
                    "watchlist_id": {"type": ["integer", "null"], "minimum": 1},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "group_ids": {"type": "array", "items": {"type": "integer", "minimum": 1}},
                    "source_type": {"type": "string", "enum": ["rss", "site", "forum"]},
                    "active": {"type": "boolean"},
                },
                required=["sources"],
                metadata=dict(write_meta),
            ),
            _make_tool(
                name="watchlists.sources.update",
                description="Update source fields, attach to a watchlist, or cleanly resume an auto-paused feed.",
                properties={
                    "source_id": {"type": "integer", "minimum": 1},
                    "name": {"type": "string", "minLength": 1, "maxLength": 200},
                    "url": {"type": "string", "minLength": 1},
                    "source_type": {"type": "string", "enum": ["rss", "site", "forum"]},
                    "active": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "group_ids": {"type": "array", "items": {"type": "integer", "minimum": 1}},
                    "settings": {"type": ["object", "null"]},
                    "watchlist_id": {"type": "integer", "minimum": 1},
                },
                required=["source_id"],
                metadata=dict(write_meta),
            ),
            _make_tool(
                name="watchlists.sources.delete",
                description="Reversibly soft-delete a source within a configurable undo window.",
                properties={
                    "source_id": {"type": "integer", "minimum": 1},
                    "undo_window_seconds": {
                        "type": "integer",
                        "minimum": _MIN_RESTORE_WINDOW_SECONDS,
                        "maximum": _MAX_RESTORE_WINDOW_SECONDS,
                    },
                },
                required=["source_id"],
                metadata=dict(write_meta),
            ),
            _make_tool(
                name="watchlists.sources.restore",
                description="Restore a soft-deleted source before its undo window expires.",
                properties={
                    "source_id": {"type": "integer", "minimum": 1},
                },
                required=["source_id"],
                metadata=dict(write_meta),
            ),
        ]
        if self._allow_network_preview():
            tools.append(
                _make_tool(
                    name="watchlists.sources.test",
                    description="Run an egress-guarded bounded preview on a URL or saved source ID.",
                    properties={
                        "url": {"type": "string", "minLength": 1},
                        "source_type": {
                            "type": "string",
                            "enum": ["rss", "site", "forum"],
                            "default": "rss",
                        },
                        "settings": {"type": ["object", "null"]},
                        "source_id": {"type": "integer", "minimum": 1},
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": max_preview,
                            "default": default_preview,
                        },
                    },
                    metadata={
                        "category": "retrieval",
                        "readOnlyHint": True,
                        "openWorldHint": True,
                        "uses_network": True,
                        "auth_required": True,
                    },
                )
            )
        tools.append(
            _make_tool(
                name="watchlists.starter_lists.list",
                description="List curated starter feed packs with user subscription and watchlist annotations.",
                properties={
                    "domain": {
                        "type": "string",
                        "enum": ["general", "news", "cti_osint", "sports", "culture", "creator"],
                    },
                    "q": {"type": ["string", "null"], "maxLength": 200},
                    "watchlist_id": {"type": ["integer", "null"], "minimum": 1},
                },
                metadata=dict(read_meta),
            )
        )
        return tools

    @staticmethod
    def _item_tools() -> list[dict[str, Any]]:
        read_meta = {"category": "retrieval", "readOnlyHint": True, "auth_required": True}
        write_meta = {"category": "management", "auth_required": True}
        return [
            _make_tool(
                name="watchlists.items.list",
                description="List scraped watchlist items with plain-text summaries (full content omitted).",
                properties={
                    "watchlist_id": {"type": ["integer", "null"], "minimum": 1},
                    "source_id": {"type": ["integer", "null"], "minimum": 1},
                    "job_id": {"type": ["integer", "null"], "minimum": 1},
                    "run_id": {"type": ["integer", "null"], "minimum": 1},
                    "status": {"type": ["string", "null"], "maxLength": 64},
                    "reviewed": {"type": ["boolean", "null"]},
                    "queued_for_briefing": {"type": ["boolean", "null"]},
                    "search": {"type": ["string", "null"], "maxLength": 500},
                    "since": {"type": ["string", "null"], "maxLength": 100},
                    "until": {"type": ["string", "null"], "maxLength": 100},
                    "sort": {
                        "type": "string",
                        "enum": [
                            "created_desc",
                            "created_asc",
                            "published_desc",
                            "published_asc",
                            "unread_first",
                            "source_asc",
                            "alert_severity_desc",
                        ],
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                },
                metadata=dict(read_meta),
            ),
            _make_tool(
                name="watchlists.items.get",
                description="Get a single scraped item with bounded plain-text content.",
                properties={
                    "item_id": {"type": "integer", "minimum": 1},
                    "max_content_chars": {
                        "type": "integer",
                        "minimum": 256,
                        "maximum": 16000,
                        "default": 4000,
                    },
                },
                required=["item_id"],
                metadata=dict(read_meta),
            ),
            _make_tool(
                name="watchlists.items.update",
                description="Update review/briefing/status flags on a scraped item.",
                properties={
                    "item_id": {"type": "integer", "minimum": 1},
                    "reviewed": {"type": "boolean"},
                    "status": {
                        "type": "string",
                        "enum": ["ingested", "filtered", "ignored", "reviewed"],
                    },
                    "queued_for_briefing": {"type": "boolean"},
                },
                required=["item_id"],
                metadata=dict(write_meta),
            ),
        ]

    async def get_tools(self) -> list[dict[str, Any]]:
        return [
            *self._watchlist_tools(),
            *self._source_tools(),
            *self._group_and_tag_tools(),
            *self._item_tools(),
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

    def _validate_sources_list(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(
            arguments,
            frozenset({"watchlist_id", "q", "tags", "group_ids", "limit", "offset"}),
        )
        if arguments.get("watchlist_id") is not None:
            _validate_positive_int(arguments["watchlist_id"], "watchlist_id")
        if arguments.get("q") is not None:
            _validate_optional_str(arguments["q"], "q", max_len=500)
        if arguments.get("tags") is not None:
            _validate_tags(arguments["tags"], field="tags")
        if arguments.get("group_ids") is not None:
            _validate_positive_int_list(arguments["group_ids"], field="group_ids")
        if arguments.get("limit") is not None:
            _validate_int_range(arguments["limit"], "limit", minimum=1, maximum=100)
        if arguments.get("offset") is not None:
            _validate_int_range(arguments["offset"], "offset", minimum=0)

    def _validate_sources_get(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(arguments, frozenset({"source_id"}))
        _validate_positive_int(arguments.get("source_id"), "source_id")

    def _validate_sources_create(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(arguments, _SOURCE_CREATE_KEYS)
        _validate_non_empty_str(arguments.get("name"), "name", max_len=200)
        raw_url = _validate_non_empty_str(arguments.get("url"), "url")
        raw_type = arguments.get("source_type")
        source_type = "rss" if raw_type is None else _validate_enum(raw_type, "source_type", _VALID_SOURCE_TYPES)
        normalize_and_validate_source_url(raw_url, source_type)
        if arguments.get("watchlist_id") is not None:
            _validate_positive_int(arguments["watchlist_id"], "watchlist_id")
        if arguments.get("active") is not None:
            _validate_bool(arguments["active"], "active")
        if arguments.get("tags") is not None:
            _validate_tags(arguments["tags"], field="tags")
        if arguments.get("group_ids") is not None:
            _validate_positive_int_list(arguments["group_ids"], field="group_ids")
        if arguments.get("settings") is not None:
            validate_source_settings(arguments["settings"], max_bytes=self._max_settings_bytes())

    def _validate_sources_create_bulk(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(
            arguments,
            frozenset({"sources", "watchlist_id", "tags", "group_ids", "source_type", "active"}),
        )
        sources = arguments.get("sources")
        if not isinstance(sources, list):
            raise ValueError("sources must be a list")
        max_bulk = self._max_bulk_create()
        if not (1 <= len(sources) <= max_bulk):
            raise ValueError(f"sources must contain 1..{max_bulk} items")
        for idx, entry in enumerate(sources):
            if not isinstance(entry, dict):
                raise ValueError(f"sources[{idx}] must be an object")
        if arguments.get("watchlist_id") is not None:
            _validate_positive_int(arguments["watchlist_id"], "watchlist_id")
        if arguments.get("tags") is not None:
            _validate_tags(arguments["tags"], field="tags")
        if arguments.get("group_ids") is not None:
            _validate_positive_int_list(arguments["group_ids"], field="group_ids")
        if arguments.get("source_type") is not None:
            _validate_enum(arguments["source_type"], "source_type", _VALID_SOURCE_TYPES)
        if arguments.get("active") is not None:
            _validate_bool(arguments["active"], "active")

    def _validate_sources_update(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(
            arguments,
            frozenset({"source_id", *_SOURCE_MUTABLE_FIELDS}),
        )
        _validate_positive_int(arguments.get("source_id"), "source_id")
        if not any(field in arguments for field in _SOURCE_MUTABLE_FIELDS):
            raise ValueError("At least one field to update must be provided")
        if "name" in arguments:
            _validate_non_empty_str(arguments["name"], "name", max_len=200)
        if "url" in arguments:
            raw_url = _validate_non_empty_str(arguments["url"], "url")
            validate_http_url(raw_url, field_name="url")
        if "source_type" in arguments:
            st = _validate_enum(arguments["source_type"], "source_type", _VALID_SOURCE_TYPES)
            ensure_forum_enabled(st)
        if "active" in arguments:
            _validate_bool(arguments["active"], "active")
        if "tags" in arguments:
            _validate_tags(arguments["tags"], field="tags")
        if "group_ids" in arguments:
            _validate_positive_int_list(arguments["group_ids"], field="group_ids")
        if "settings" in arguments:
            validate_source_settings(arguments["settings"], max_bytes=self._max_settings_bytes())
        if "watchlist_id" in arguments:
            _validate_positive_int(arguments["watchlist_id"], "watchlist_id")

    def _validate_sources_delete(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(arguments, frozenset({"source_id", "undo_window_seconds"}))
        _validate_positive_int(arguments.get("source_id"), "source_id")
        if arguments.get("undo_window_seconds") is not None:
            _validate_int_range(
                arguments["undo_window_seconds"],
                "undo_window_seconds",
                minimum=_MIN_RESTORE_WINDOW_SECONDS,
                maximum=_MAX_RESTORE_WINDOW_SECONDS,
            )

    def _validate_sources_restore(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(arguments, frozenset({"source_id"}))
        _validate_positive_int(arguments.get("source_id"), "source_id")

    def _validate_sources_test(self, arguments: dict[str, Any]) -> None:
        if not self._allow_network_preview():
            raise ValueError("network_preview_disabled")
        _check_allowed_keys(
            arguments,
            frozenset({"url", "source_type", "settings", "source_id", "limit"}),
        )
        has_url = arguments.get("url") is not None
        has_source_id = arguments.get("source_id") is not None
        if has_url == has_source_id:
            raise ValueError("provide_exactly_one_of_url_or_source_id")
        if has_source_id:
            _validate_positive_int(arguments["source_id"], "source_id")
            if arguments.get("source_type") is not None or arguments.get("settings") is not None:
                raise ValueError("source_type and settings cannot be combined with source_id")
        else:
            raw_url = _validate_non_empty_str(arguments["url"], "url")
            raw_type = arguments.get("source_type")
            source_type = (
                "rss" if raw_type is None else _validate_enum(raw_type, "source_type", _VALID_SOURCE_TYPES)
            )
            normalize_and_validate_source_url(raw_url, source_type)
            if arguments.get("settings") is not None:
                validate_source_settings(
                    arguments["settings"],
                    max_bytes=self._max_settings_bytes(),
                    check_selectors=False,
                )
        if arguments.get("limit") is not None:
            _validate_int_range(
                arguments["limit"],
                "limit",
                minimum=1,
                maximum=self._max_preview_limit(),
            )

    def _validate_items_list(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(
            arguments,
            frozenset(
                {
                    "watchlist_id",
                    "source_id",
                    "job_id",
                    "run_id",
                    "status",
                    "reviewed",
                    "queued_for_briefing",
                    "search",
                    "since",
                    "until",
                    "sort",
                    "limit",
                    "offset",
                }
            ),
        )
        for id_field in ("watchlist_id", "source_id", "job_id", "run_id"):
            if arguments.get(id_field) is not None:
                _validate_positive_int(arguments[id_field], id_field)
        if arguments.get("status") is not None:
            _validate_optional_str(arguments["status"], "status", max_len=64)
        if arguments.get("reviewed") is not None:
            _validate_bool(arguments["reviewed"], "reviewed")
        if arguments.get("queued_for_briefing") is not None:
            _validate_bool(arguments["queued_for_briefing"], "queued_for_briefing")
        if arguments.get("search") is not None:
            _validate_optional_str(arguments["search"], "search", max_len=500)
        if arguments.get("since") is not None:
            _validate_optional_str(arguments["since"], "since", max_len=100)
        if arguments.get("until") is not None:
            _validate_optional_str(arguments["until"], "until", max_len=100)
        if arguments.get("sort") is not None:
            _validate_enum(arguments["sort"], "sort", _VALID_ITEM_SORTS)
        if arguments.get("limit") is not None:
            _validate_int_range(arguments["limit"], "limit", minimum=1, maximum=50)
        if arguments.get("offset") is not None:
            _validate_int_range(arguments["offset"], "offset", minimum=0)

    def _validate_items_get(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(arguments, frozenset({"item_id", "max_content_chars"}))
        _validate_positive_int(arguments.get("item_id"), "item_id")
        if arguments.get("max_content_chars") is not None:
            _validate_int_range(
                arguments["max_content_chars"],
                "max_content_chars",
                minimum=256,
                maximum=16000,
            )

    def _validate_items_update(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(
            arguments,
            frozenset({"item_id", *_ITEM_MUTABLE_FIELDS}),
        )
        _validate_positive_int(arguments.get("item_id"), "item_id")
        if not any(field in arguments for field in _ITEM_MUTABLE_FIELDS):
            raise ValueError("At least one field to update must be provided")
        if "reviewed" in arguments:
            _validate_bool(arguments["reviewed"], "reviewed")
        if "status" in arguments:
            _validate_enum(arguments["status"], "status", _VALID_ITEM_MUTABLE_STATUSES)
        if "queued_for_briefing" in arguments:
            _validate_bool(arguments["queued_for_briefing"], "queued_for_briefing")

    def _validate_starter_lists_list(self, arguments: dict[str, Any]) -> None:
        _check_allowed_keys(arguments, frozenset({"domain", "q", "watchlist_id"}))
        if arguments.get("domain") is not None:
            _validate_enum(arguments["domain"], "domain", _VALID_WATCHLIST_DOMAINS)
        if arguments.get("q") is not None:
            _validate_optional_str(arguments["q"], "q", max_len=200)
        if arguments.get("watchlist_id") is not None:
            _validate_positive_int(arguments["watchlist_id"], "watchlist_id")

    def _validators(self) -> dict[str, Callable[[dict[str, Any]], None]]:
        return {
            "watchlists.list": self._validate_watchlists_list,
            "watchlists.get": self._validate_watchlists_get,
            "watchlists.create": self._validate_watchlists_create,
            "watchlists.update": self._validate_watchlists_update,
            "watchlists.delete": self._validate_watchlists_delete,
            "watchlists.restore": self._validate_watchlists_restore,
            "watchlists.sources.list": self._validate_sources_list,
            "watchlists.sources.get": self._validate_sources_get,
            "watchlists.sources.create": self._validate_sources_create,
            "watchlists.sources.create_bulk": self._validate_sources_create_bulk,
            "watchlists.sources.update": self._validate_sources_update,
            "watchlists.sources.delete": self._validate_sources_delete,
            "watchlists.sources.restore": self._validate_sources_restore,
            "watchlists.sources.test": self._validate_sources_test,
            "watchlists.starter_lists.list": self._validate_starter_lists_list,
            "watchlists.groups.list": self._validate_groups_list,
            "watchlists.groups.create": self._validate_groups_create,
            "watchlists.groups.update": self._validate_groups_update,
            "watchlists.groups.delete": self._validate_groups_delete,
            "watchlists.tags.list": self._validate_tags_list,
            "watchlists.items.list": self._validate_items_list,
            "watchlists.items.get": self._validate_items_get,
            "watchlists.items.update": self._validate_items_update,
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
            "watchlists.sources.list": self._list_sources,
            "watchlists.sources.get": self._get_source,
            "watchlists.sources.create": self._create_source,
            "watchlists.sources.create_bulk": self._create_sources_bulk,
            "watchlists.sources.update": self._update_source,
            "watchlists.sources.delete": self._delete_source,
            "watchlists.sources.restore": self._restore_source,
            "watchlists.sources.test": self._test_source,
            "watchlists.starter_lists.list": self._list_starter_lists,
            "watchlists.groups.list": self._list_groups,
            "watchlists.groups.create": self._create_group,
            "watchlists.groups.update": self._update_group,
            "watchlists.groups.delete": self._delete_group,
            "watchlists.tags.list": self._list_tags,
            "watchlists.items.list": self._list_items,
            "watchlists.items.get": self._get_item,
            "watchlists.items.update": self._update_item,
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
        backend_mode_env = (content_db_backend_env() or "").strip().lower()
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
        except (TypeError, ValueError, OverflowError):
            return default
        return max(minimum, min(maximum, parsed))

    def _allow_network_preview(self) -> bool:
        settings_map = getattr(self.config, "settings", None) or {}
        if "allow_network_preview" not in settings_map:
            return True
        raw = settings_map.get("allow_network_preview")
        if raw is None:
            return True
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, int):
            return raw != 0
        if isinstance(raw, str):
            text = raw.strip().lower()
            if not text:
                return True
            if text in {"1", "true", "t", "yes", "y", "on"}:
                return True
            if text in {"0", "false", "f", "no", "n", "off"}:
                return False
            return False
        return False

    def _max_preview_limit(self) -> int:
        return self._config_int_clamped(
            "max_preview_limit",
            _MAX_PREVIEW_LIMIT_CAP,
            minimum=1,
            maximum=_MAX_PREVIEW_LIMIT_CAP,
        )

    def _preview_timeout_seconds(self) -> float:
        settings_map = getattr(self.config, "settings", None) or {}
        raw = settings_map.get("preview_timeout_seconds", _DEFAULT_PREVIEW_TIMEOUT_SECONDS)
        if raw is None or isinstance(raw, bool):
            return _DEFAULT_PREVIEW_TIMEOUT_SECONDS
        try:
            parsed = float(raw)
        except (TypeError, ValueError, OverflowError):
            return _DEFAULT_PREVIEW_TIMEOUT_SECONDS
        if not math.isfinite(parsed):
            return _DEFAULT_PREVIEW_TIMEOUT_SECONDS
        return max(_MIN_PREVIEW_TIMEOUT_SECONDS, min(_MAX_PREVIEW_TIMEOUT_SECONDS, parsed))

    def _max_bulk_create(self) -> int:
        return self._config_int_clamped(
            "max_bulk_create",
            _MAX_BULK_CREATE_CAP,
            minimum=1,
            maximum=_MAX_BULK_CREATE_CAP,
        )

    def _max_settings_bytes(self) -> int:
        settings_map = getattr(self.config, "settings", None) or {}
        raw = settings_map.get("max_settings_bytes", _MAX_SETTINGS_BYTES_DEFAULT)
        if raw is None or isinstance(raw, bool):
            return _MAX_SETTINGS_BYTES_DEFAULT
        try:
            parsed = int(raw)
        except (TypeError, ValueError, OverflowError):
            return _MAX_SETTINGS_BYTES_DEFAULT
        if parsed <= 0:
            return _MAX_SETTINGS_BYTES_DEFAULT
        return min(_MAX_SETTINGS_BYTES_CAP, parsed)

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

    @staticmethod
    def _parse_settings_json(raw_settings: Any) -> dict[str, Any]:
        if isinstance(raw_settings, str) and raw_settings.strip():
            try:
                parsed = json.loads(raw_settings)
                if isinstance(parsed, dict):
                    return parsed
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
                return {}
        return {}

    @classmethod
    def _source_to_dict(
        cls,
        db: WatchlistsDatabase,
        row: SourceRow,
        *,
        include_settings: bool = False,
        group_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        sid = int(row.id)
        resolved_groups = (
            list(group_ids) if group_ids is not None else db.get_source_group_ids(sid)
        )
        data: dict[str, Any] = {
            "id": sid,
            "name": row.name,
            "url": row.url,
            "source_type": row.source_type,
            "active": bool(row.active),
            "status": getattr(row, "status", None),
            "consec_errors": int(getattr(row, "consec_errors", 0) or 0),
            "consec_not_modified": int(getattr(row, "consec_not_modified", 0) or 0),
            "defer_until": getattr(row, "defer_until", None),
            "last_scraped_at": getattr(row, "last_scraped_at", None),
            "last_success_at": getattr(row, "last_success_at", None),
            "created_at": row.created_at,
            "updated_at": row.updated_at,
            "tags": [str(t) for t in (getattr(row, "tags", None) or []) if isinstance(t, str)],
            "group_ids": resolved_groups,
            "watchlist_ids": db.list_source_watchlist_ids(sid),
        }
        if include_settings:
            data["settings"] = cls._parse_settings_json(getattr(row, "settings_json", None))
        return data

    @staticmethod
    def _item_to_dict(
        row: ScrapedItemRow,
        *,
        include_content: bool = False,
        max_content_chars: int = 4000,
    ) -> dict[str, Any]:
        raw_content = getattr(row, "content", None)
        data: dict[str, Any] = {
            "id": int(row.id),
            "run_id": int(row.run_id),
            "job_id": int(row.job_id),
            "source_id": int(row.source_id),
            "media_id": int(row.media_id) if row.media_id is not None else None,
            "media_uuid": getattr(row, "media_uuid", None),
            "url": getattr(row, "url", None),
            "title": strip_html_to_text(row.title, max_chars=200) if row.title else None,
            "summary": strip_html_to_text(row.summary, max_chars=400) if row.summary else None,
            "published_at": getattr(row, "published_at", None),
            "tags": row.tags(),
            "status": row.status,
            "reviewed": bool(row.reviewed),
            "queued_for_briefing": bool(row.queued_for_briefing),
            "created_at": row.created_at,
            "has_content": bool(raw_content),
        }
        if include_content:
            if raw_content is None:
                data["content"] = None
                data["truncated"] = False
            else:
                cleaned = strip_html_to_text(raw_content, max_chars=max_content_chars + 2)
                truncated = len(cleaned) > max_content_chars
                data["content"] = cleaned[:max_content_chars].rstrip() if truncated else cleaned
                data["truncated"] = truncated
            data["content_trust"] = _CONTENT_TRUST_UNTRUSTED
        return data

    @staticmethod
    def _emit_companion_event(fn: Callable[..., Any], **kwargs: Any) -> None:
        try:
            fn(**kwargs)
        except (*_WATCHLISTS_NONCRITICAL_EXCEPTIONS, _DatabaseError) as exc:
            logger.debug("Watchlists MCP companion telemetry skipped: {}", type(exc).__name__)

    @classmethod
    def _emit_companion_bulk_created(
        cls, user_id: int, created_sources: list[dict[str, Any]]
    ) -> None:
        for src_dict in created_sources:
            cls._emit_companion_event(
                record_watchlist_source_created,
                user_id=user_id,
                source=SimpleNamespace(**src_dict),
                route="mcp://watchlists.sources.create_bulk",
                surface="mcp.watchlists",
            )

    def _sanitize_entry_error(self, exc: Exception) -> str:
        if isinstance(exc, KeyError):
            return self._sanitize_key_error(exc)
        if isinstance(exc, UniqueConstraintError):
            return "resource_conflict"
        if isinstance(exc, _DatabaseError):
            return "watchlists_database_error"
        if isinstance(exc, TypeError):
            return "invalid_source_configuration"
        return str(exc) or type(exc).__name__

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

    # ------------------------------------------------------------------
    # Sources / Feeds handlers
    # ------------------------------------------------------------------

    def _create_single_source_in_db(
        self,
        db: WatchlistsDatabase,
        *,
        name: str,
        raw_url: str,
        source_type: str,
        active: bool,
        tags: list[str],
        group_ids: list[int],
        watchlist_id: int | None,
        fallback_watchlist_id: int | None,
        settings: dict[str, Any] | None,
        max_settings_bytes: int,
    ) -> tuple[dict[str, Any], bool, bool]:
        canonical_url, youtube_normalized = normalize_and_validate_source_url(
            raw_url, source_type
        )
        validated_settings = validate_source_settings(settings, max_bytes=max_settings_bytes)
        settings_json = (
            json.dumps(validated_settings, ensure_ascii=False) if validated_settings else None
        )
        clean_tags = list(dict.fromkeys(tags))
        clean_group_ids = list(dict.fromkeys(group_ids))
        for gid in clean_group_ids:
            db.get_group(gid)

        if watchlist_id is not None:
            db.get_watchlist(watchlist_id)
            resolved_watchlist_id: int | None = watchlist_id
        else:
            resolved_watchlist_id = fallback_watchlist_id

        row, was_created = create_or_attach_source_non_clobbering(
            db,
            name=name,
            url=canonical_url,
            source_type=source_type,
            active=active,
            settings_json=settings_json,
            tags=clean_tags,
            group_ids=clean_group_ids,
            watchlist_id=resolved_watchlist_id,
        )
        return (
            self._source_to_dict(db, row, include_settings=True),
            was_created,
            youtube_normalized,
        )

    async def _list_sources(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        watchlist_id = (
            int(args["watchlist_id"]) if args.get("watchlist_id") is not None else None
        )
        raw_q = args.get("q")
        q = str(raw_q).strip() or None if isinstance(raw_q, str) else None
        tags = (
            [str(t).strip() for t in args["tags"]]
            if args.get("tags") is not None
            else None
        )
        group_ids = (
            [int(gid) for gid in args["group_ids"]]
            if args.get("group_ids") is not None
            else None
        )
        limit = 50 if args.get("limit") is None else int(args["limit"])
        offset = 0 if args.get("offset") is None else int(args["offset"])

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            rows, total = db.list_sources(
                q=q,
                tag_names=tags,
                limit=limit,
                offset=offset,
                group_ids=group_ids,
                watchlist_id=watchlist_id,
            )
            source_ids = [int(row.id) for row in rows]
            groups_map = db.get_source_group_ids_batch(source_ids) if source_ids else {}
            items = [
                self._source_to_dict(
                    db, row, group_ids=groups_map.get(int(row.id), [])
                )
                for row in rows
            ]
            return self._paginated_response(items, total=total, offset=offset)

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _get_source(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        source_id = int(args["source_id"])

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            row = db.get_source(source_id)
            return self._source_to_dict(db, row, include_settings=True)

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _create_source(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        user_id = self._require_user_id(context)
        name = str(args["name"]).strip()
        raw_url = str(args["url"]).strip()
        source_type = str(args.get("source_type") or "rss")
        watchlist_id = (
            int(args["watchlist_id"]) if args.get("watchlist_id") is not None else None
        )
        active = True if args.get("active") is None else bool(args["active"])
        tags = [str(t).strip() for t in (args.get("tags") or [])]
        group_ids = [int(gid) for gid in (args.get("group_ids") or [])]
        settings = args.get("settings")
        max_settings_bytes = self._max_settings_bytes()

        def _op(db: WatchlistsDatabase) -> tuple[dict[str, Any], bool, bool]:
            default_wl = (
                db.ensure_default_watchlist_for_unscoped_content()
                if watchlist_id is None
                else None
            )
            fallback_wl_id = int(default_wl.id) if default_wl is not None else None
            return self._create_single_source_in_db(
                db,
                name=name,
                raw_url=raw_url,
                source_type=source_type,
                active=active,
                tags=tags,
                group_ids=group_ids,
                watchlist_id=watchlist_id,
                fallback_watchlist_id=fallback_wl_id,
                settings=settings,
                max_settings_bytes=max_settings_bytes,
            )

        source_dict, was_created, youtube_normalized = await asyncio.to_thread(
            self._run_db_sync, context, _op
        )
        if was_created:
            await asyncio.to_thread(
                self._emit_companion_event,
                record_watchlist_source_created,
                user_id=user_id,
                source=SimpleNamespace(**source_dict),
                route="mcp://watchlists.sources.create",
                surface="mcp.watchlists",
            )
        return {
            "source": source_dict,
            "created": was_created,
            "youtube_normalized": youtube_normalized,
        }

    async def _create_sources_bulk(
        self, args: dict[str, Any], context: Any
    ) -> dict[str, Any]:
        user_id = self._require_user_id(context)
        entries = list(args["sources"])
        shared_watchlist_id = (
            int(args["watchlist_id"]) if args.get("watchlist_id") is not None else None
        )
        shared_tags = [str(t).strip() for t in (args.get("tags") or [])]
        shared_group_ids = [int(gid) for gid in (args.get("group_ids") or [])]
        shared_source_type = str(args.get("source_type") or "rss")
        shared_active = True if args.get("active") is None else bool(args["active"])
        max_settings_bytes = self._max_settings_bytes()

        def _op(db: WatchlistsDatabase) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            default_wl = db.ensure_default_watchlist_for_unscoped_content()
            fallback_wl_id = int(default_wl.id) if default_wl is not None else None
            results: list[dict[str, Any]] = []
            created_sources: list[dict[str, Any]] = []
            created_count = 0
            existing_count = 0
            failed_count = 0

            for idx, entry in enumerate(entries):
                raw_url_display = (
                    entry.get("url") if isinstance(entry.get("url"), str) else None
                )
                try:
                    _check_allowed_keys(entry, _SOURCE_CREATE_KEYS)
                    name = _validate_non_empty_str(entry.get("name"), "name", max_len=200)
                    raw_url = _validate_non_empty_str(entry.get("url"), "url")
                    raw_type = entry.get("source_type")
                    effective_type = (
                        shared_source_type
                        if raw_type is None
                        else _validate_enum(raw_type, "source_type", _VALID_SOURCE_TYPES)
                    )
                    raw_active = entry.get("active")
                    effective_active = (
                        shared_active
                        if raw_active is None
                        else _validate_bool(raw_active, "active")
                    )
                    entry_tags = (
                        _validate_tags(entry["tags"], field="tags")
                        if entry.get("tags") is not None
                        else []
                    )
                    merged_tags = list(dict.fromkeys([*shared_tags, *entry_tags]))
                    entry_group_ids = (
                        _validate_positive_int_list(
                            entry["group_ids"], field="group_ids"
                        )
                        if entry.get("group_ids") is not None
                        else []
                    )
                    merged_group_ids = list(
                        dict.fromkeys([*shared_group_ids, *entry_group_ids])
                    )
                    raw_wl = entry.get("watchlist_id")
                    effective_wl_id = (
                        _validate_positive_int(raw_wl, "watchlist_id")
                        if raw_wl is not None
                        else shared_watchlist_id
                    )
                    source_dict, was_created, _ = self._create_single_source_in_db(
                        db,
                        name=name,
                        raw_url=raw_url,
                        source_type=effective_type,
                        active=effective_active,
                        tags=merged_tags,
                        group_ids=merged_group_ids,
                        watchlist_id=effective_wl_id,
                        fallback_watchlist_id=fallback_wl_id,
                        settings=entry.get("settings"),
                        max_settings_bytes=max_settings_bytes,
                    )
                    if was_created:
                        created_count += 1
                        created_sources.append(source_dict)
                    else:
                        existing_count += 1
                    results.append(
                        {
                            "index": idx,
                            "url": source_dict["url"],
                            "source_id": int(source_dict["id"]),
                            "created": was_created,
                            "error": None,
                        }
                    )
                except (
                    SourceValidationError,
                    ForumSourcesDisabledError,
                    ValueError,
                    KeyError,
                    TypeError,
                    UniqueConstraintError,
                    _DatabaseError,
                ) as exc:
                    failed_count += 1
                    results.append(
                        {
                            "index": idx,
                            "url": raw_url_display,
                            "source_id": None,
                            "created": False,
                            "error": self._sanitize_entry_error(exc),
                        }
                    )

            return (
                {
                    "created_count": created_count,
                    "existing_count": existing_count,
                    "failed_count": failed_count,
                    "results": results,
                },
                created_sources,
            )

        response, created_sources = await asyncio.to_thread(
            self._run_db_sync, context, _op
        )
        if created_sources:
            await asyncio.to_thread(
                self._emit_companion_bulk_created, user_id, created_sources
            )
        return response

    async def _update_source(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        user_id = self._require_user_id(context)
        source_id = int(args["source_id"])
        max_settings_bytes = self._max_settings_bytes()
        activity_patch = {
            field: args[field] for field in _SOURCE_MUTABLE_FIELDS if field in args
        }

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            existing = db.get_source(source_id)
            effective_type = str(
                args["source_type"] if "source_type" in args else existing.source_type
            )
            patch: dict[str, Any] = {}
            if "name" in args:
                patch["name"] = str(args["name"]).strip()
            if "source_type" in args:
                patch["source_type"] = effective_type
            if "url" in args or "source_type" in args:
                candidate_url = str(args["url"]) if "url" in args else str(existing.url)
                canonical_url, _ = normalize_and_validate_source_url(
                    candidate_url, effective_type
                )
                if "url" in args or canonical_url != existing.url:
                    conflict = db.get_source_by_url(canonical_url)
                    if conflict is not None and int(conflict.id) != source_id:
                        raise ValueError("source_url_already_exists")
                    patch["url"] = canonical_url
            if "active" in args:
                patch["active"] = bool(args["active"])
            if "settings" in args:
                validated_settings = validate_source_settings(
                    args["settings"], max_bytes=max_settings_bytes
                )
                patch["settings_json"] = json.dumps(
                    validated_settings, ensure_ascii=False
                )

            group_ids: list[int] | None = None
            if "group_ids" in args:
                group_ids = list(dict.fromkeys(int(gid) for gid in args["group_ids"]))
                for gid in group_ids:
                    db.get_group(gid)

            watchlist_id: int | None = None
            if "watchlist_id" in args:
                watchlist_id = int(args["watchlist_id"])
                db.get_watchlist(watchlist_id)

            if patch:
                db.update_source(source_id, patch)
            if "tags" in args:
                clean_tags = list(dict.fromkeys(str(t).strip() for t in args["tags"]))
                db.set_source_tags(source_id, clean_tags)
            if group_ids is not None:
                db.set_source_groups(source_id, group_ids)
            if watchlist_id is not None:
                db.add_source_to_watchlist(watchlist_id, source_id)

            updated = db.get_source(source_id)
            return self._source_to_dict(db, updated, include_settings=True)

        updated_dict = await asyncio.to_thread(self._run_db_sync, context, _op)
        await asyncio.to_thread(
            self._emit_companion_event,
            record_watchlist_source_updated,
            user_id=user_id,
            source=SimpleNamespace(**updated_dict),
            patch=activity_patch,
            route="mcp://watchlists.sources.update",
            surface="mcp.watchlists",
        )
        return updated_dict

    async def _delete_source(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        user_id = self._require_user_id(context)
        source_id = int(args["source_id"])
        raw_window = args.get("undo_window_seconds")
        window = (
            int(raw_window)
            if raw_window is not None
            else self._default_source_undo_window_seconds()
        )

        def _op(db: WatchlistsDatabase) -> tuple[dict[str, Any], dict[str, Any] | None]:
            src = db.get_source(source_id)
            snapshot = self._source_to_dict(db, src, include_settings=True)
            deleted, restore_expires_at = db.delete_source_reversible(
                source_id,
                undo_window_seconds=window,
            )
            return (
                {
                    "deleted": bool(deleted),
                    "source_id": source_id,
                    "restore_expires_at": restore_expires_at if deleted else None,
                },
                snapshot if deleted else None,
            )

        result, snapshot = await asyncio.to_thread(self._run_db_sync, context, _op)
        if result["deleted"] and snapshot is not None:
            await asyncio.to_thread(
                self._emit_companion_event,
                record_watchlist_source_deleted,
                user_id=user_id,
                source=SimpleNamespace(**snapshot),
                restore_window_seconds=window,
                route="mcp://watchlists.sources.delete",
                surface="mcp.watchlists",
                hard_delete=False,
            )
        return result

    async def _restore_source(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        user_id = self._require_user_id(context)
        source_id = int(args["source_id"])

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            try:
                row = db.restore_source(source_id)
            except KeyError as exc:
                code = self._sanitize_key_error(exc)
                if code == "source_restore_expired":
                    raise ValueError("source_restore_expired") from None
                raise ValueError("source_not_found") from None
            return self._source_to_dict(db, row, include_settings=True)

        restored_dict = await asyncio.to_thread(self._run_db_sync, context, _op)
        await asyncio.to_thread(
            self._emit_companion_event,
            record_watchlist_source_restored,
            user_id=user_id,
            source=SimpleNamespace(**restored_dict),
        )
        return restored_dict

    async def _test_source(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        if not self._allow_network_preview():
            raise ValueError("network_preview_disabled")

        max_limit = self._max_preview_limit()
        limit = min(10, max_limit) if args.get("limit") is None else int(args["limit"])
        max_settings_bytes = self._max_settings_bytes()
        tenant_id = self._resolve_tenant_id(context)
        timeout_seconds = self._preview_timeout_seconds()

        if args.get("source_id") is not None:
            target_source_id = int(args["source_id"])

            def _load(db: WatchlistsDatabase) -> tuple[str, str, dict[str, Any], str | None, str | None]:
                row = db.get_source(target_source_id)
                return (
                    str(row.url),
                    str(row.source_type),
                    self._parse_settings_json(getattr(row, "settings_json", None)),
                    getattr(row, "etag", None),
                    getattr(row, "last_modified", None),
                )

            resolved_url, resolved_type, resolved_settings, etag, last_modified = (
                await asyncio.to_thread(self._run_db_sync, context, _load)
            )
            preview_source_id = target_source_id
        else:
            resolved_type = str(args.get("source_type") or "rss")
            try:
                resolved_url, _ = normalize_and_validate_source_url(
                    str(args["url"]).strip(), resolved_type
                )
                resolved_settings = validate_source_settings(
                    args.get("settings"),
                    max_bytes=max_settings_bytes,
                    check_selectors=False,
                )
            except (SourceValidationError, ForumSourcesDisabledError) as exc:
                raise ValueError(str(exc)) from None
            preview_source_id = 0
            etag = None
            last_modified = None

        try:
            preview = await build_source_preview(
                source_id=preview_source_id,
                source_url=resolved_url,
                source_type=resolved_type,
                settings=resolved_settings,
                limit=limit,
                tenant_id=tenant_id,
                etag=etag,
                last_modified=last_modified,
                timeout_seconds=timeout_seconds,
                clamp_scrape_pages=True,
                max_settings_bytes=max_settings_bytes,
            )
        except (SourceValidationError, ForumSourcesDisabledError, SourcePreviewError) as exc:
            raise ValueError(str(exc)) from None
        except _DatabaseError:
            raise ValueError("watchlists_database_error") from None

        return {
            "resolved_url": resolved_url,
            "source_type": resolved_type,
            "feed_title": (
                strip_html_to_text(preview.feed_title, max_chars=200)
                if preview.feed_title
                else None
            ),
            "discovered_feeds": (
                list(preview.diagnostics.suggested_feed_urls)
                if preview.diagnostics
                else []
            ),
            "items": [
                {
                    "title": (
                        strip_html_to_text(item.title, max_chars=200)
                        if item.title
                        else None
                    ),
                    "url": item.url,
                    "published": item.published_at,
                    "summary": (
                        strip_html_to_text(item.summary, max_chars=400)
                        if item.summary
                        else None
                    ),
                    "decision": item.decision,
                }
                for item in preview.items
            ],
            "diagnostics": (
                preview.diagnostics.model_dump(exclude_none=True)
                if preview.diagnostics
                else None
            ),
            "content_trust": _CONTENT_TRUST_UNTRUSTED,
        }

    # ------------------------------------------------------------------
    # Scraped Items handlers
    # ------------------------------------------------------------------

    async def _list_starter_lists(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        domain = args.get("domain")
        raw_q = args.get("q")
        q = str(raw_q).strip() or None if isinstance(raw_q, str) else None
        watchlist_id = (
            int(args["watchlist_id"]) if args.get("watchlist_id") is not None else None
        )

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            try:
                catalog = load_starter_lists_catalog()
            except StarterListsUnavailableError:
                raise ValueError("starter_lists_unavailable") from None

            watchlist_urls: list[str] | tuple[str, ...] = ()
            if watchlist_id is not None:
                db.get_watchlist(watchlist_id)
                watchlist_urls = db.list_source_urls(watchlist_id=watchlist_id)

            all_user_urls = db.list_source_urls()
            packs = filter_and_annotate_starter_packs(
                catalog,
                domain=domain,
                q=q,
                all_user_urls=all_user_urls,
                watchlist_urls=watchlist_urls,
            )
            return {
                "schema_version": catalog.schema_version,
                "packs": packs,
                "total": len(packs),
            }

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _list_items(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        watchlist_id = (
            int(args["watchlist_id"]) if args.get("watchlist_id") is not None else None
        )
        source_id = int(args["source_id"]) if args.get("source_id") is not None else None
        job_id = int(args["job_id"]) if args.get("job_id") is not None else None
        run_id = int(args["run_id"]) if args.get("run_id") is not None else None
        status = args.get("status")
        reviewed = args.get("reviewed")
        queued_for_briefing = args.get("queued_for_briefing")
        raw_search = args.get("search")
        search = str(raw_search).strip() or None if isinstance(raw_search, str) else None
        since = args.get("since")
        until = args.get("until")
        sort = args.get("sort")
        limit = 20 if args.get("limit") is None else int(args["limit"])
        offset = 0 if args.get("offset") is None else int(args["offset"])

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            rows, total = db.list_items(
                watchlist_id=watchlist_id,
                source_id=source_id,
                job_id=job_id,
                run_id=run_id,
                status=status,
                reviewed=reviewed,
                queued_for_briefing=queued_for_briefing,
                search=search,
                since=since,
                until=until,
                sort=sort,
                limit=limit,
                offset=offset,
            )
            items = [self._item_to_dict(row, include_content=False) for row in rows]
            return {
                **self._paginated_response(items, total=total, offset=offset),
                "content_trust": _CONTENT_TRUST_UNTRUSTED,
            }

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _get_item(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        item_id = int(args["item_id"])
        max_content_chars = (
            4000
            if args.get("max_content_chars") is None
            else int(args["max_content_chars"])
        )

        def _op(db: WatchlistsDatabase) -> dict[str, Any]:
            row = db.get_item(item_id)
            return self._item_to_dict(
                row, include_content=True, max_content_chars=max_content_chars
            )

        return await asyncio.to_thread(self._run_db_sync, context, _op)

    async def _update_item(self, args: dict[str, Any], context: Any) -> dict[str, Any]:
        user_id = self._require_user_id(context)
        item_id = int(args["item_id"])
        reviewed = args.get("reviewed") if "reviewed" in args else None
        status = args.get("status") if "status" in args else None
        queued_for_briefing = (
            args.get("queued_for_briefing") if "queued_for_briefing" in args else None
        )
        requested_patch = {
            field: args[field] for field in _ITEM_MUTABLE_FIELDS if field in args
        }

        def _op(db: WatchlistsDatabase) -> tuple[ScrapedItemRow, dict[str, Any], dict[str, Any]]:
            before = db.get_item(item_id)
            row = db.update_item_flags(
                item_id,
                reviewed=reviewed,
                status=status,
                queued_for_briefing=queued_for_briefing,
            )
            changed_patch: dict[str, Any] = {}
            if reviewed is not None and bool(before.reviewed) != bool(row.reviewed):
                changed_patch["reviewed"] = bool(row.reviewed)
            if status is not None and before.status != row.status:
                changed_patch["status"] = row.status
            if queued_for_briefing is not None and bool(before.queued_for_briefing) != bool(
                row.queued_for_briefing
            ):
                changed_patch["queued_for_briefing"] = bool(row.queued_for_briefing)
            result = {
                **self._item_to_dict(row, include_content=False),
                "content_trust": _CONTENT_TRUST_UNTRUSTED,
            }
            return row, changed_patch or requested_patch, result

        row, patch, result = await asyncio.to_thread(self._run_db_sync, context, _op)
        await asyncio.to_thread(
            self._emit_companion_event,
            record_watchlist_item_updated,
            user_id=user_id,
            item=row,
            patch=patch,
        )
        return result
